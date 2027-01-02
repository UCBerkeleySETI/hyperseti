"""Tests of ``dedoppler.kernel: jetsum``, the search with the ESAM package."""
import sys

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.config import config_warnings, drift_plan, merge_config, resolve_config
from hyperseti.core.data_array import from_metadata
from hyperseti.processing.dedoppler import drift_grid
from hyperseti.utils.drift import drift_offsets
from hyperseti.utils.gpu import HAS_CUPY, cp, require_jetsum

try:
    require_jetsum()
    HAS_JETSUM = True
except ImportError:
    HAS_JETSUM = False

needs_jetsum = pytest.mark.skipif(not (HAS_CUPY and HAS_JETSUM), reason="needs CuPy and the ESAM package")

N_TIME, N_CHAN = 16, 2**14
TSAMP, FOFF = 18.253611008, -2.7939677238464355
DRIFT_STEP = abs(FOFF) / ((N_TIME - 1) * TSAMP)        # Hz/s for a shift of one channel


# ------------------------------------------------------------------ helpers
def make_data(n_beam=1, seed=1):
    """Unit-variance noise, shape (time, beam, channel)."""
    return np.random.default_rng(seed).standard_normal((N_TIME, n_beam, N_CHAN)).astype('float32')


def add_signal(x, chan, shift, amp, width=1, beam=0):
    """Add ``amp`` to ``width`` channels per time sample, centred on a drift path that starts at ``chan``."""
    start = chan - width // 2 + drift_offsets(shift, np.arange(N_TIME), N_TIME)
    for t in range(N_TIME):
        x[t, beam, start[t]:start[t] + width] += amp


def to_data_array(x):
    return from_metadata(cp.asarray(x), {
        'dims': ('time', 'beam_id', 'frequency'),
        'time_start': Time(59046.0, format='mjd'), 'time_step': TSAMP * u.s, 'beam_id_start': 0, 'beam_id_step': 1,
        'frequency_start': 8421.0 * u.MHz, 'frequency_step': FOFF * u.Hz,
    })


def config(kernel='jetsum', n_boxcar=1, smearing='boxcar', **kwargs):
    """Search settings for data that are already normalized."""
    settings = {'max_dd': 2.0, 'threshold': 12, 'n_blank': 1, **kwargs}
    return resolve_config('standard', kernel=kernel, n_boxcar=n_boxcar, normalize=False,
                          set_values={'dedoppler.jetsum.smearing': smearing}, **settings)


@pytest.fixture
def smearing_as_jetsum(monkeypatch):
    """Make the smearing correction of the other kernels round down, as jetsum's 'boxcar' does.

    hyperseti has no such setting. With equal widths, the S/N of the two implementations must agree exactly.
    """
    from hyperseti.kernels import smear_corr
    monkeypatch.setitem(smear_corr.SMEARING_WIDTHS, 'next', 0.0)


def search(x, **kwargs):
    from hyperseti.pipeline import GulpPipeline
    pipeline = GulpPipeline(to_data_array(x), config(**kwargs))
    hits = pipeline.run().sort_values(['beam_idx', 'gulp_channel_idx'], ignore_index=True)
    return hits, pipeline


def crowded_data(n_beam=1):
    """Tones and wide signals, at rest and drifting, including one at each edge of the band."""
    x = make_data(n_beam)
    for i, (shift, width) in enumerate([(0, 1), (12, 1), (-60, 1), (95, 2), (30, 12), (-20, 40), (0, 100)]):
        add_signal(x, 1500 + 2000 * i, shift, 12 / width**0.5, width, beam=i % n_beam)
    add_signal(x, 3, 0, 12)
    add_signal(x, N_CHAN - 2, 0, 12)
    return x


# ------------------------------------------------------------------ configuration (CPU)
def test_default_kernel():
    assert merge_config({})['dedoppler']['kernel'] == 'jetsum'


def test_config_options():
    cfg = merge_config({'dedoppler': {'kernel': 'jetsum'}})
    assert cfg['dedoppler']['jetsum'] == {
        'smearing': 'exact',
        'planner': 'estimate',
        'lorentzian': {'enabled': False, 'widths': [1, 3, 8, 20, 50, 120], 'width_tol': 0.03},
    }
    assert config_warnings(cfg) == []
    with pytest.raises(ValueError, match='smearing'):
        merge_config({'dedoppler': {'kernel': 'jetsum', 'jetsum': {'smearing': 'none'}}})


def test_config_warns_about_unused_options():
    options = {'jetsum': {'smearing': 'boxcar'}}
    unused = config_warnings(merge_config({'dedoppler': {**options, 'kernel': 'ddsk'}}))
    assert len(unused) == 1 and "'dedoppler.kernel' is 'ddsk'" in unused[0]
    no_smearing = config_warnings(merge_config(
        {'dedoppler': {**options, 'kernel': 'jetsum', 'apply_smearing_corr': False}}))
    assert len(no_smearing) == 1 and 'apply_smearing_corr' in no_smearing[0]
    assert config_warnings(merge_config({'dedoppler': {**options, 'kernel': 'jetsum'}})) == []


def test_config_limits_boxcars():
    boxcars = {'boxcar_search': {'enabled': True, 'n_trials': 12}}
    merge_config({'dedoppler': {'kernel': 'ddsk'}, 'hitsearch': boxcars})      # fine for the other kernels
    with pytest.raises(ValueError, match='n_trials'):
        merge_config({'dedoppler': {'kernel': 'jetsum'}, 'hitsearch': boxcars})


def test_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, 'jetsum', None)            # None makes the import fail
    with pytest.raises(ImportError, match='pip install jetsum'):
        require_jetsum()


# ------------------------------------------------------------------ search (GPU)
@needs_jetsum
@pytest.mark.parametrize('n_beam', [1, 3])
@pytest.mark.parametrize('smearing_corr', [True, False])
def test_same_hits_as_ddsk(n_beam, smearing_corr, smearing_as_jetsum):
    """With equal smearing widths, the search gives the hit table of the ddsk kernel."""
    x = crowded_data(n_beam)
    ref, _ = search(x, kernel='ddsk', plan='hybrid', apply_smearing_corr=smearing_corr)     # not its default plan
    hits, _ = search(x, kernel='jetsum', apply_smearing_corr=smearing_corr)
    assert len(ref) >= 5
    assert set(hits.columns) == set(ref.columns)
    pd.testing.assert_frame_equal(hits[ref.columns], ref, rtol=1e-4)


@needs_jetsum
@pytest.mark.parametrize('blanked', [False, True])
def test_combined_filter_matches_smear_corr(blanked, smearing_as_jetsum):
    """The S/N of the best combination is the maximum over hyperseti's filtered planes."""
    from hyperseti.processing.dedoppler import apply_matched_filter, dedoppler
    from hyperseti.processing.dedoppler.jetsum import JetsumMan
    n_boxcar, threshold = 5, 8
    x = crowded_data()
    mask = None
    if blanked:                                                 # every path crosses 3 blanked samples
        mask = cp.zeros(x.shape, dtype=bool)
        mask[4:7] = True
        x[4:7] = 0
    d = to_data_array(x)
    cfg = config(n_boxcar=n_boxcar)
    man = JetsumMan()
    man.init(d, cfg)
    narrow, wide = man.execute(d, threshold, mask)
    assert int(narrow.width.max()) == 1

    raw = dedoppler(d, max_dd=2.0, plan=drift_plan(cfg), blank_mask=mask)
    planes = [cp.asnumpy(apply_matched_filter(raw, 2**i, smear=True).data)[:, 0] for i in range(n_boxcar)]
    snr, trial, width = (cp.asnumpy(a)[0] for a in wide[:3])
    # Away from the edges: a boxcar of width w at channel c is centred on c + w // 2
    c = np.arange(300, N_CHAN - 300)
    best = np.max([plane[:, c + 2**i // 2].max(axis=0) for i, plane in enumerate(planes)], axis=0)
    above = best > threshold
    assert above.sum() > 100
    np.testing.assert_allclose(snr[c][above], best[above], rtol=2e-4)
    chosen = np.array([planes[int(np.log2(width[i]))][trial[i], i + width[i] // 2] for i in c[above]])
    np.testing.assert_allclose(chosen, best[above], rtol=2e-4)


@needs_jetsum
@pytest.mark.parametrize('smearing', ['exact', 'boxcar'])
def test_drifting_tone_keeps_its_drift_rate(smearing):
    """A wide boxcar at a lower drift rate must not displace a smeared narrow tone."""
    from hyperseti.injection import inject_signals
    # Drift of about 2.4 channels per time sample, as Voyager 1
    x = make_data() * 0.05 + 1
    d = inject_signals(to_data_array(x), {'channel': 8000, 'drift_rate': 36 * DRIFT_STEP, 'snr': 60.0})
    y = (cp.asarray(d.data) - 1) / 0.05
    hits, _ = search(cp.asnumpy(y), n_boxcar=8, smearing=smearing)
    best = hits.loc[hits['snr'].idxmax()]
    assert best['drift_rate'] == pytest.approx(36 * DRIFT_STEP, abs=1.5 * DRIFT_STEP)
    assert best['boxcar_size'] <= 4


@needs_jetsum
def test_boxcar_search_keeps_narrow_hits():
    """A tone beside brighter, wide interference is found with and without the boxcar search.

    Only one hit is kept within ``min_fdistance`` in each pass, so the tone is lost if the best of
    all widths is searched alone.
    """
    x = make_data()
    add_signal(x, 8000, 0, 2.5, width=64)
    add_signal(x, 8150, 40, 9.0)
    for n_boxcar in (1, 7):
        hits, _ = search(x, n_boxcar=n_boxcar, threshold=20)
        near = hits[(hits['gulp_channel_idx'] - 8150).abs() <= 2]
        assert len(near) == 1
        assert near['drift_rate'].iloc[0] == pytest.approx(-40 * DRIFT_STEP, abs=1.5 * DRIFT_STEP)
    assert hits['boxcar_size'].max() == 64


@needs_jetsum
def test_wide_signal_is_not_pulled_to_high_drift():
    """A signal at rest that is wider than the widest boxcar is reported near zero drift."""
    x = make_data()
    add_signal(x, 8000, 0, 2.0, width=1200)
    hits, _ = search(x, n_boxcar=4)
    best = hits.loc[hits['snr'].idxmax()]
    assert best['boxcar_size'] == 8
    # Smearing is at most one channel for drifts below foff / tsamp
    assert abs(best['drift_rate']) <= 2 * abs(FOFF) / TSAMP


@needs_jetsum
@pytest.mark.parametrize('n_blank', [1, 3])
def test_combined_search_finds_all_signals(n_blank, smearing_as_jetsum):
    """The boxcar search finds what the ddsk kernel finds, with the same S/N and extent."""
    x = crowded_data()
    ref, _ = search(x, kernel='ddsk', plan='hybrid', n_boxcar=8, n_blank=n_blank)
    hits, _ = search(x, n_boxcar=8, n_blank=n_blank)
    for _, a in ref[ref['snr'] > 30].iterrows():
        near = hits[(hits['gulp_channel_idx'] - a['gulp_channel_idx']).abs() <= max(a['boxcar_size'], 2)]
        assert len(near), a
        b = near.loc[near['snr'].idxmax()]
        assert b['snr'] >= 0.999 * a['snr']
        if b['boxcar_size'] == a['boxcar_size'] and b['gulp_channel_idx'] == a['gulp_channel_idx'] \
                and b['driftrate_idx'] == a['driftrate_idx']:
            assert abs(b['extent_lower'] - a['extent_lower']) <= 1
            assert abs(b['extent_upper'] - a['extent_upper']) <= 1


@needs_jetsum
def test_combs_are_blanked():
    """Comb blanking works as with ddsk, and computes the dedoppler planes only when it needs them."""
    x = make_data()
    add_signal(x, 8000, 20, 12)
    _, pipeline = search(x, n_blank=2)
    assert not hasattr(pipeline, 'dedopp_raw')

    x = make_data()
    for i in range(30):
        add_signal(x, 1000 + 500 * i, 0, 12)
    ref, _ = search(x, kernel='ddsk', n_blank=2, max_dd=0.5)
    hits, pipeline = search(x, n_blank=2, max_dd=0.5)
    assert ref['comb_n_teeth'].max() >= 25
    assert hits['comb_n_teeth'].max() == ref['comb_n_teeth'].max()
    assert hasattr(pipeline, 'dedopp_raw')


@needs_jetsum
def test_planes_of_stepwise_use():
    """The pipeline stages can still be called one by one."""
    from hyperseti.pipeline import GulpPipeline
    pipeline = GulpPipeline(to_data_array(crowded_data()), config())
    pipeline.dedoppler()
    pipeline.filter_dedoppler()
    pipeline.hitsearch()
    assert pipeline.dedopp_sk is not None and 'ddsk' in pipeline.peaks and len(pipeline.peaks) > 3


@needs_jetsum
def test_plan_is_reused():
    from hyperseti.processing.dedoppler.jetsum import JetsumMan
    d = to_data_array(make_data())
    man = JetsumMan()
    man.init(d, config(n_boxcar=3))
    search_, n = man.search, man.nbytes
    man.init(d, config(n_boxcar=3))
    assert man.search is search_ and man.nbytes == n > 0
    man.init(d, config(n_boxcar=4))
    assert man.search is not search_
    man.free()
    assert man.nbytes == 0


@needs_jetsum
def test_single_spectrum_is_rejected():
    from hyperseti.pipeline import GulpPipeline
    with pytest.raises(ValueError, match='at least 2 time samples'):
        GulpPipeline(to_data_array(make_data()[:1]), config()).run()


@needs_jetsum
@pytest.mark.parametrize('plan', ['stepped', 'optimal', 'hybrid'])
@pytest.mark.parametrize('boxcar', [None, 1, 2, 5, 16])
def test_same_filtered_plane_as_hyperseti(plan, boxcar, smearing_as_jetsum):
    """Trial by trial, jetsum's sums are the dedoppler plane, filtered for smearing and a boxcar (None: unfiltered)."""
    from jetsum import NarrowbandSearch, plan_masks

    from hyperseti.processing.dedoppler import apply_matched_filter, dedoppler
    from hyperseti.processing.dedoppler.jetsum import search_config
    d = to_data_array(crowded_data())
    cfg = config(plan=plan, max_dd=2.0, apply_smearing_corr=boxcar is not None)
    bank = NarrowbandSearch(search_config(d, cfg)).bank
    if boxcar is not None:
        bank = bank.widened(boxcar)
    with plan_masks(bank, N_CHAN, 1, output='plane', normalize=True) as masks:
        ours = cp.asnumpy(masks(cp.ascontiguousarray(d.data)))[:, 0]
    theirs = dedoppler(d, max_dd=2.0, plan=plan)
    if boxcar is not None:
        theirs = apply_matched_filter(theirs, boxcar, smear=True)
    theirs = cp.asnumpy(theirs.data)[:, 0]
    # Paths cut off by the band edge are scaled differently, so compare away from the edges
    inner = slice(400, -400)
    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours[:, inner], theirs[:, inner], atol=5e-4, rtol=5e-6)


# ------------------------------------------------------------------ hybrid plan
def test_default_plan_depends_on_kernel():
    """'auto' is the hybrid plan for jetsum only, because the other kernels cannot share sums between trials."""
    assert merge_config({})['dedoppler']['plan'] == 'auto'
    for kernel, plan in (('jetsum', 'hybrid'), ('ddsk', 'stepped'), ('dedoppler', 'stepped')):
        assert drift_plan(resolve_config('standard', kernel=kernel)) == plan
        assert drift_plan(resolve_config('standard', kernel=kernel, plan='optimal')) == 'optimal'
        assert drift_plan(resolve_config('cadence', kernel=kernel)) == 'optimal'
        assert drift_plan(merge_config({'dedoppler': {'kernel': kernel, 'plan': None}})) == plan


@needs_jetsum
@pytest.mark.parametrize('kernel, plan', [('jetsum', 'hybrid'), ('ddsk', 'stepped')])
def test_default_plan_is_searched(kernel, plan):
    """The default gives the hits of the plan that it stands for, and stored configs name that plan."""
    from hyperseti.pipeline import resolve_runtime_config
    x = crowded_data()
    pd.testing.assert_frame_equal(search(x, kernel=kernel)[0], search(x, kernel=kernel, plan=plan)[0])
    stored = resolve_runtime_config(config(kernel=kernel), to_data_array(x), N_CHAN, 0)
    assert stored['dedoppler']['plan'] == plan
    # The planes of the individual stages have the trials of the same plan
    _, pipeline = search(x, kernel=kernel)
    pipeline.dedoppler()
    n_trial = len(drift_grid(to_data_array(x), 2.0, plan=plan).drift_rate)
    assert pipeline.dedopp_raw.shape[0] == n_trial


def needs_shared_tracks():
    from dataclasses import fields

    from jetsum import NarrowbandConfig
    if 'tracks' not in {f.name for f in fields(NarrowbandConfig)}:
        pytest.skip("needs a jetsum with shared tracks")


@needs_jetsum
def test_hybrid_plan_shares_tracks():
    """The hybrid plan uses shared tracks with exact smearing only, and its trials are jetsum's own."""
    from jetsum import NarrowbandConfig, NarrowbandSearch

    from hyperseti.processing.dedoppler.jetsum import search_config
    needs_shared_tracks()
    d = to_data_array(make_data())
    for plan, smearing, correct, shared in (('hybrid', 'exact', True, True), ('hybrid', 'boxcar', True, False),
                                            ('hybrid', 'exact', False, False), ('stepped', 'exact', True, False)):
        settings = search_config(d, config(plan=plan, smearing=smearing, apply_smearing_corr=correct))
        assert settings.shares_tracks == shared
    ours = NarrowbandSearch(search_config(d, config(plan='hybrid', smearing='exact', max_dd=4.0)))
    own = NarrowbandSearch(NarrowbandConfig(n_time=N_TIME, tsamp=TSAMP, foff=FOFF, max_drift=4.0, plan='hybrid'))
    np.testing.assert_array_equal(ours.trials['shift'], own.trials['shift'])
    assert ours.bank.digest() == own.bank.digest()


@needs_jetsum
@pytest.mark.parametrize('n_boxcar', [1, 4])
def test_hybrid_plan_finds_fast_tones(n_boxcar):
    """Swept tones at drift rates between trials are found with the right drift rate, and S/N as good as stepped."""
    snr = {}
    for plan in ('stepped', 'hybrid', 'optimal'):
        x = make_data()
        for i, shift in enumerate(SWEPT):
            add_swept_tone(x, 1500.3 + 2000 * i, shift, 100)
        hits, _ = search(x, plan=plan, smearing='exact', max_dd=4.0, n_boxcar=n_boxcar, threshold=10)
        best = []
        for i, shift in enumerate(SWEPT):
            near = hits[(hits['gulp_channel_idx'] - (1500 + 2000 * i)).abs() <= abs(shift) / 15 + 8]
            assert len(near), (plan, shift)
            hit = near.loc[near['snr'].idxmax()]
            assert hit['drift_rate'] == pytest.approx(shift * np.sign(FOFF) * DRIFT_STEP, abs=0.05 + 0.03 * abs(shift) * DRIFT_STEP)
            best.append(hit['snr'])
        snr[plan] = np.array(best)
    assert np.all(snr['hybrid'] > 0.85 * snr['optimal'])
    assert snr['hybrid'].mean() > 0.99 * snr['stepped'].mean()


SWEPT = (37.4, -91.7, 141.3, -205.6, 333.1, -386.2)     # total shifts, channels


def add_swept_tone(x, chan, shift, snr):
    """Add a tone that drifts steadily through its channels, with total S/N ``snr`` before smearing."""
    rate, edge = shift / (N_TIME - 1), np.arange(x.shape[2] + 1)
    for t in range(N_TIME):
        lo, hi = sorted((chan + rate * (t - 0.5), chan + rate * (t + 0.5)))
        x[t, 0] += np.diff(np.clip((edge - lo) / (hi - lo), 0, 1)) * snr / np.sqrt(N_TIME)


@needs_jetsum
def test_hybrid_plan_with_older_jetsum(monkeypatch):
    """Without shared tracks in jetsum, the search still works, and a warning says that it is slower."""
    from hyperseti.processing.dedoppler import jetsum as jetsum_search
    monkeypatch.setattr(jetsum_search, '_can_share_tracks', lambda jetsum: False)
    x = make_data()
    add_signal(x, 8000, 100, 14, width=6)
    messages = []
    monkeypatch.setattr(jetsum_search.logger, 'warning', messages.append)
    hits, _ = search(x, plan='hybrid', smearing='exact')
    assert (hits['gulp_channel_idx'] - 8000).abs().min() <= 6
    assert len(messages) == 1 and '--upgrade jetsum' in messages[0]


# ------------------------------------------------------------------ Lorentzian bank
def add_lorentzian(x, chan, shift, amp, fwhm, beam=0):
    """Add a drifting Lorentzian profile of FWHM ``fwhm`` channels starting at ``chan``."""
    f = np.arange(x.shape[2], dtype=np.float32)
    for t in range(x.shape[0]):
        ct = chan + shift * t / (x.shape[0] - 1)
        x[t, beam, :] += amp / (1.0 + (2.0 * (f - ct) / fwhm) ** 2)


def test_lorentzian_config_validation():
    cfg = merge_config({'dedoppler': {'kernel': 'jetsum', 'jetsum': {'lorentzian': True}}})
    assert cfg['dedoppler']['jetsum']['lorentzian'] == {
        'enabled': True, 'widths': [1, 3, 8, 20, 50, 120], 'width_tol': 0.03,
    }
    assert config_warnings(cfg) == []

    # Warns when kernel != 'jetsum'
    unused = config_warnings(merge_config({'dedoppler': {'kernel': 'ddsk', 'jetsum': {'lorentzian': True}}}))
    assert any("'dedoppler.kernel' is 'ddsk'" in w for w in unused)

    # Mutually exclusive with boxcar_search when kernel == 'jetsum'
    with pytest.raises(ValueError, match="cannot both be enabled"):
        merge_config({
            'dedoppler': {'kernel': 'jetsum', 'jetsum': {'lorentzian': True}},
            'hitsearch': {'boxcar_search': True},
        })

    # Invalid widths and width_tol
    with pytest.raises(ValueError, match="widths"):
        merge_config({'dedoppler': {'kernel': 'jetsum', 'jetsum': {'lorentzian': {'widths': []}}}})
    with pytest.raises(ValueError, match="strictly increasing"):
        merge_config({'dedoppler': {'kernel': 'jetsum', 'jetsum': {'lorentzian': {'widths': [8, 3, 20]}}}})
    with pytest.raises(ValueError, match="width_tol"):
        merge_config({'dedoppler': {'kernel': 'jetsum', 'jetsum': {'lorentzian': {'width_tol': 1.0}}}})

    # Warning when disabled with non-default options
    warns = config_warnings(merge_config({
        'dedoppler': {'kernel': 'jetsum', 'jetsum': {'lorentzian': {'enabled': False, 'widths': [1, 8, 20]}}},
    }))
    assert any('lorentzian' in w for w in warns)


@needs_jetsum
def test_lorentzian_search_recovers_broadened_drifting_signal():
    """Lorentzian bank recovers both a broadened drifting signal and a narrow tone, with iterative blanking."""
    from hyperseti.pipeline import GulpPipeline
    x = make_data(seed=7)
    # Broadened drifting signal: FWHM=20 ch, shift=+25 ch
    add_lorentzian(x, 6000.0, 25.0, amp=1.6, fwhm=20.0)
    # Narrow drifting tone elsewhere in the band
    add_signal(x, 11000, -30, amp=8.0, width=1)

    cfg = resolve_config(
        'standard', kernel='jetsum', normalize=False, max_dd=2.0, threshold=12, n_blank=2,
        set_values={
            'dedoppler.jetsum.lorentzian': {'enabled': True, 'widths': [1, 3, 8, 20, 50], 'width_tol': 0.03},
        },
    )
    hits = GulpPipeline(to_data_array(x), cfg).run()
    assert len(hits) >= 2
    assert 'ddsk' in hits.columns

    # Broadened signal recovered near channel 6000 with FWHM 20 and high S/N
    broad = hits[(hits['gulp_channel_idx'] - 6000).abs() <= 5]
    assert len(broad) >= 1
    best_broad = broad.loc[broad['snr'].idxmax()]
    assert best_broad['boxcar_size'] == 20
    assert best_broad['snr'] > 25.0
    assert best_broad['drift_rate'] == pytest.approx(25 * FOFF / ((N_TIME - 1) * TSAMP), abs=2 * DRIFT_STEP)
    assert np.isfinite(best_broad['ddsk'])
    assert best_broad['extent_lower'] <= 0 <= best_broad['extent_upper']

    # Narrow tone also recovered near channel 11000
    narrow = hits[(hits['gulp_channel_idx'] - 11000).abs() <= 3]
    assert len(narrow) >= 1
    best_narrow = narrow.loc[narrow['snr'].idxmax()]
    assert best_narrow['boxcar_size'] <= 3
    assert best_narrow['drift_rate'] == pytest.approx(-30 * FOFF / ((N_TIME - 1) * TSAMP), abs=2 * DRIFT_STEP)


@needs_jetsum
def test_lorentzian_search_without_width_1():
    """Even if widths omits 1, the narrow pass still reports boxcar_size == 1."""
    from hyperseti.pipeline import GulpPipeline
    x = make_data(seed=11)
    add_signal(x, 8000, 15, amp=9.0, width=1)
    cfg = resolve_config(
        'standard', kernel='jetsum', normalize=False, max_dd=2.0, threshold=12, n_blank=1,
        set_values={'dedoppler.jetsum.lorentzian': {'enabled': True, 'widths': [3, 8, 20]}},
    )
    hits = GulpPipeline(to_data_array(x), cfg).run()
    near = hits[(hits['gulp_channel_idx'] - 8000).abs() <= 3]
    assert len(near) >= 1
    assert 1 in set(near['boxcar_size'])


@needs_jetsum
def test_lorentzian_plan_reuse():
    from hyperseti.processing.dedoppler.jetsum import JetsumMan
    d = to_data_array(make_data())
    cfg1 = resolve_config(
        'standard', kernel='jetsum', normalize=False, max_dd=2.0,
        set_values={'dedoppler.jetsum.lorentzian': {'enabled': True, 'widths': [1, 8, 20], 'width_tol': 0.03}},
    )
    cfg2 = resolve_config(
        'standard', kernel='jetsum', normalize=False, max_dd=2.0,
        set_values={'dedoppler.jetsum.lorentzian': {'enabled': True, 'widths': [1, 8, 50], 'width_tol': 0.03}},
    )
    man = JetsumMan()
    man.init(d, cfg1)
    plan1, nbytes1 = man._plan, man.nbytes
    man.init(d, cfg1)
    assert man._plan is plan1 and man.nbytes == nbytes1 > 0
    man.init(d, cfg2)
    assert man._plan is not plan1
    man.free()
    assert man.nbytes == 0


@needs_jetsum
def test_jetsum_execute_uses_valid_mask_with_blanking():
    """Partly blanked stronger drifting tone beats weaker unblanked competing tone when blank_mask is given."""
    from hyperseti.processing.dedoppler.jetsum import JetsumMan
    x = np.zeros((N_TIME, 1, 4096), dtype='float32')
    offs = drift_offsets(10, np.arange(N_TIME), N_TIME)
    for t in range(N_TIME):
        x[t, 0, 2000 + offs[t]] += 15.0 / np.sqrt(9)
    x[:, 0, 2000] += 12.0 / np.sqrt(N_TIME)
    blank = cp.zeros(x.shape, dtype=cp.bool_)
    for t in range(1, 8):
        blank[t, 0, 2000 + offs[t]] = True
        x[t, 0, 2000 + offs[t]] = 0.0
    d = to_data_array(x)
    man = JetsumMan()
    man.init(d, config(n_boxcar=6))
    narrow, _ = man.execute(d, threshold=10.0, blank_mask=blank)
    t_true = int(np.argmin(np.abs(man.search.trials['shift'] - 10)))
    assert int(narrow.trial[0, 2000]) == t_true
    assert float(narrow.snr[0, 2000]) == pytest.approx(16.0, abs=0.2)


@needs_jetsum
def test_jetsum_extents_with_blanking_and_boxcar():
    """extents() computes exact trapezoid extents for width > 1 when blank_mask blanks >50% of some channels."""
    from hyperseti.processing.dedoppler.jetsum import JetsumMan
    x = np.zeros((N_TIME, 1, 4096), dtype='float32')
    x[:, 0, 2000:2016] = 1.6
    blank = cp.zeros(x.shape, dtype=cp.bool_)
    blank[:9, 0, 2000:2010] = True
    x[:9, 0, 2000:2010] = 0.0
    d = to_data_array(x)
    man = JetsumMan()
    man.init(d, config(n_boxcar=6))
    t0 = int(np.argmin(np.abs(man.search.trials['shift'])))
    el, eu = man.extents(d, np.array([t0]), np.array([0]), np.array([2008]), np.array([16]),
                         threshold=10.0, max_extent=64, blank_mask=blank)
    exact_row = [float(man._track_snr(cp.asarray(x), blank, cp.array([t0]), cp.array([0]),
                                      cp.array([2000 + o]), cp.array([16]))[0]) for o in range(-64, 65)]
    exact_above = np.array(exact_row) > 10.0
    assert int(eu[0]) == int(np.argmin(exact_above[64:]))
    assert int(el[0]) == -int(np.argmin(exact_above[64::-1]))
    assert el[0] < 0 < eu[0]


@needs_jetsum
def test_jetsum_refine_preserves_trial_when_all_below_threshold():
    """Borderline widest-boxcar hits keep their original (trial, snr) if no trial exceeds threshold in refine()."""
    from hyperseti.processing.dedoppler.jetsum import JetsumMan
    x = np.zeros((N_TIME, 1, 4096), dtype='float32')
    x[:, 0, 4064:4096] = 4.0
    d = to_data_array(x)
    man = JetsumMan()
    man.init(d, config(n_boxcar=6))
    _, wide = man.execute(d, threshold=10.0)
    c_peak = int(cp.argmax(wide.snr[0]))
    peak_snr = float(wide.snr[0, c_peak])
    t0 = int(np.argmin(np.abs(man.search.trials['shift'])))
    snr_r, _, tr_r, w_r = man.refine(
        d, wide, threshold=peak_snr + 1.0, blank_mask=None, beam=0,
        snr=np.array([peak_snr], dtype='float32'),
        channel=np.array([c_peak], dtype='int32'),
        trial=np.array([t0], dtype='int32'),
    )
    assert int(w_r[0]) == 32
    assert int(tr_r[0]) == t0
    assert float(snr_r[0]) == pytest.approx(peak_snr)


# ------------------------------------------------------------------ Lorentzian bank with blanked and bad samples
LORENTZIAN_WIDTHS = [1, 3, 8, 20, 50]


def lorentzian_config(**kwargs):
    return resolve_config(
        'standard', kernel='jetsum', max_dd=2.0, threshold=12, n_blank=1, **{'normalize': False, **kwargs},
        set_values={'dedoppler.jetsum.lorentzian': {'enabled': True, 'widths': LORENTZIAN_WIDTHS}},
    )


def exact_lorentzian_snr(man, x, blank, trial, width, channels):
    """Matched-filter S/N of one trial and template at some channels, from valid samples only.

    0 where less than half of the noise variance of the filter falls on valid samples, as in the search.
    """
    kernel = man._plan.kernels[LORENTZIAN_WIDTHS.index(width)].astype('float64')
    start, length = (man.workspace[name].get()[trial] for name in ('start', 'len'))
    out = []
    for c in channels:
        total = var = full = 0.0
        for t in range(N_TIME):
            weights = np.convolve(np.ones(length[t]), kernel)
            f = c + start[t] - kernel.size // 2 + np.arange(weights.size)
            full += np.sum(weights**2)
            weights = weights * ~blank[t, 0, f]
            total += np.sum(weights * x[t, 0, f])
            var += np.sum(weights**2)
        out.append(total / np.sqrt(var) if var >= 0.5 * full else 0.0)
    return np.array(out)


@needs_jetsum
@pytest.mark.parametrize('rows, lo, hi', [(7, 7800, 8200), (9, 8010, 8060)])
def test_lorentzian_snr_and_extent_with_blanking(rows, lo, hi):
    """Blanked samples lower neither the S/N of the Lorentzian bank nor the extents of its hits."""
    from hyperseti.processing.dedoppler.jetsum import JetsumMan
    x = make_data(seed=3)
    add_lorentzian(x, 8000.0, 0.0, amp=1.4, fwhm=20.0)
    blank = np.zeros(x.shape, dtype=bool)
    blank[:rows, 0, lo:hi] = True
    x[blank] = 0
    d, man = to_data_array(x), JetsumMan()
    man.init(d, lorentzian_config())
    _, wide = man.execute(d, threshold=12.0, blank_mask=cp.asarray(blank))
    c = 7980 + int(wide.snr[0, 7980:8020].argmax())
    trial, width = int(wide.trial[0, c]), int(wide.width[0, c])
    exact = exact_lorentzian_snr(man, x, blank, trial, width, range(c - 64, c + 65))
    assert float(wide.snr[0, c]) == pytest.approx(exact[64], rel=0.02)

    el, eu = man.extents(d, np.array([trial]), np.array([0]), np.array([c]), np.array([width]),
                         threshold=6.0, max_extent=64, blank_mask=cp.asarray(blank))
    above = exact > 6.0
    assert abs(int(eu[0]) - int(np.argmin(above[64:]))) <= 1
    assert abs(int(el[0]) + int(np.argmin(above[64::-1]))) <= 1


@needs_jetsum
@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_lorentzian_search_survives_bad_sample(bad):
    """A bad sample far from a broad signal does not hide it, also when normalization is off."""
    from hyperseti.pipeline import GulpPipeline
    x = make_data(seed=2)
    add_lorentzian(x, 8000.0, 0.0, amp=1.3, fwhm=20.0)
    x[3, 0, 3000] = bad
    hits = GulpPipeline(to_data_array(x), lorentzian_config()).run()
    assert ((hits['gulp_channel_idx'] - 8000).abs() < 30).any()


@needs_jetsum
def test_lorentzian_needs_recent_jetsum(monkeypatch):
    """jetsum 0.5.0 runs the other searches, but its lack of a Lorentzian bank gives a clear error."""
    import jetsum

    from hyperseti.processing.dedoppler.jetsum import JetsumMan
    monkeypatch.delattr(jetsum, 'LorentzianPlan')
    require_jetsum()
    with pytest.raises(ImportError, match='lorentzian'):
        JetsumMan().init(to_data_array(make_data()), lorentzian_config())


@needs_jetsum
def test_lorentzian_narrow_pass_extents_use_unfiltered_track():
    """Unfiltered narrow-pass hits in a Lorentzian search use single-channel extents, not the FWHM=1 kernel."""
    from hyperseti.processing.dedoppler.jetsum import JetsumMan
    # Pure 1-channel tone at channel 8000 (S/N = 160); FWHM=1 Lorentzian wings would stay > threshold
    # across multiple adjacent channels, whereas the unfiltered track has extent_lower = -1, extent_upper = 1.
    x = np.zeros((N_TIME, 1, N_CHAN), dtype='float32')
    x[:, 0, 8000] = 40.0
    d, man = to_data_array(x), JetsumMan()
    man.init(d, lorentzian_config())
    narrow, wide = man.execute(d, threshold=12.0)
    assert not narrow.lorentzian
    assert wide.lorentzian
    t0 = int(narrow.trial[0, 8000])
    el_n, eu_n = man.extents(d, np.array([t0]), np.array([0]), np.array([8000]), np.array([1]),
                             threshold=10.0, max_extent=64, lorentzian=narrow.lorentzian)
    el_w, eu_w = man.extents(d, np.array([t0]), np.array([0]), np.array([8000]), np.array([1]),
                             threshold=10.0, max_extent=64, lorentzian=wide.lorentzian)
    assert int(el_n[0]) == -1 and int(eu_n[0]) == 1
    assert int(eu_w[0]) > 1 and int(el_w[0]) < -1


@needs_jetsum
@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_jetsum_boxcar_search_survives_bad_sample(bad):
    """Non-Lorentzian jetsum search skips NaN/Inf samples instead of poisoning the signal."""
    x = make_data(seed=5)
    add_signal(x, 8000, 12, amp=10.0, width=1)
    x[3, 0, 8000 + drift_offsets(12, 3, N_TIME)] = bad
    hits, _ = search(x, n_boxcar=4, threshold=12)
    near = hits[(hits['gulp_channel_idx'] - 8000).abs() <= 2]
    assert len(near) >= 1
    assert np.isfinite(near['snr']).all()

