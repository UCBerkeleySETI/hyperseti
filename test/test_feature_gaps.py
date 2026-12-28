""" Tests for gulp overlap/ownership, the combined boxcar + smearing filter, the drift grid,
config defaults, hit database appends, multi-GPU / multi-file searches, the findET CLI and
lazy imports. """
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.config import DEFAULT_CONFIG, merge_config
from hyperseti.core.data_array import from_metadata
from hyperseti.utils.gpu import HAS_CUPY

gpu = pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")


def _array(data, foff=2.7939677238464355, tsamp=18.253611008, xp=np):
    md = {'frequency_start': 1500 * u.MHz, 'time_start': Time(60000.0, format='mjd'),
          'time_step': tsamp * u.s, 'frequency_step': foff * u.Hz, 'dims': ('time', 'beam_id', 'frequency')}
    return from_metadata(xp.asarray(data), md)


# ---------------------------------------------------------------- config defaults

def test_merge_config_defaults_and_overrides():
    cfg = merge_config({'dedoppler': {'max_dd': 2.0}, 'preprocess': {'sk_flag': False}})
    assert cfg['dedoppler']['max_dd'] == 2.0
    assert cfg['dedoppler']['plan'] == DEFAULT_CONFIG['dedoppler']['plan']
    assert cfg['preprocess']['flagging']['enabled'] is False
    assert cfg['preprocess']['normalize']['enabled'] is True
    assert cfg['preprocess']['normalize']['bandpass']['method'] == 'moving_median'
    assert cfg['preprocess']['normalize']['method'] == 'mad'
    assert cfg['pipeline']['n_overlap'] == 'auto'
    assert cfg['pipeline']['gulp_size'] == 'auto'
    assert cfg['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 4, 'padding': 8}
    # Old-style configs that pick a polynomial bandpass keep it (with DeprecationWarning)
    with pytest.warns(DeprecationWarning):
        poly_cfg = merge_config({'preprocess': {'poly_fit': 5}})
    assert poly_cfg['preprocess']['normalize']['bandpass']['method'] == 'poly'
    assert poly_cfg['preprocess']['normalize']['bandpass']['poly']['order'] == 5
    # Input is not modified
    user = {'hitsearch': {'threshold': 7}}
    merge_config(user)
    assert user == {'hitsearch': {'threshold': 7}}


def test_config_schema_completeness_and_validation():
    from hyperseti.config import schema_defaults, validate_config

    assert schema_defaults() == DEFAULT_CONFIG
    assert validate_config(DEFAULT_CONFIG) is DEFAULT_CONFIG

    # Legacy migration covers renamed keys cleanly
    with pytest.warns(DeprecationWarning):
        migrated = merge_config({
            'preprocess': {
                'bandpass': 'moving_average',
                'bandpass_n_points': 4096,
                'bandpass_window': 256,
                'noise': 'std',
                'blk_sk': True,
                'blank_edges': {'n_chan': 16, 'coarse_only': False},
            },
            'sk_flag': {'n_sigma': 7},
            'pipeline': {'blank_hits': {'n_blank': 3, 'padding': 12}},
        })
    bp = migrated['preprocess']['normalize']['bandpass']
    assert bp['method'] == 'moving_average'
    assert bp['moving_average']['n_points'] == 4096
    assert bp['moving_average']['window_size'] == 256
    assert migrated['preprocess']['normalize']['method'] == 'std'
    assert migrated['preprocess']['block_sk']['enabled'] is True
    assert migrated['preprocess']['preflag']['edges']['mode'] == 'gulp'
    assert migrated['preprocess']['flagging']['sk']['n_sigma_upper'] == 7
    assert migrated['preprocess']['flagging']['sk']['n_sigma_lower'] == 7
    assert migrated['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 3, 'padding': 12}

    # Invalid configs are rejected
    with pytest.raises(ValueError, match='Unknown config section'):
        merge_config({'bogus': {}})
    with pytest.raises(ValueError, match='Unknown config key'):
        merge_config({'dedoppler': {'unknown_opt': 1}})
    with pytest.raises(ValueError, match='must be one of'):
        merge_config({'preprocess': {'normalize': {'method': 'rms'}}})
    with pytest.raises(ValueError, match='must be >='):
        merge_config({'hitsearch': {'iterative_blanking': {'padding': -1}}})
    with pytest.raises(ValueError, match='threshold'):
        merge_config({'preprocess': {'blank_extrema': {'enabled': True}}})
    with pytest.raises(ValueError, match='min_dd'):
        merge_config({'dedoppler': {'max_dd': 1.0, 'min_dd': 2.0}})
    with pytest.raises(ValueError, match='screening.rules'):
        merge_config({'screening': {'enabled': True}})


def test_resolve_runtime_config_fills_effective_defaults():
    import yaml
    from hyperseti.config import validate_config
    from hyperseti.pipeline import resolve_runtime_config

    da = _array(np.zeros((16, 1, 2**18), dtype='float32'))
    cfg = merge_config({'dedoppler': {'max_dd': 2.0}, 'preprocess': {'block_sk': {'enabled': True}}})
    full = resolve_runtime_config(cfg, da, gulp_size=2**16, n_overlap=512, nfpc=2**18)

    # Original dict is not mutated
    assert cfg['dedoppler']['min_dd'] == 'auto'
    assert cfg['preprocess']['normalize']['bandpass']['moving_median']['window_size'] == 'auto'
    assert cfg['preprocess']['dc_spike']['enabled'] == 'auto'

    # Effective runtime defaults are filled in
    assert full['observation']['nfpc'] == 2**18
    assert full['preprocess']['dc_spike'] == {'enabled': True, 'n_chan': 'auto', 'padding': 2, 'n_avg': 4, 'dc_bin': 'auto'}
    assert full['preprocess']['preflag']['edges'] == {'n_chan': 32, 'mode': 'coarse'}
    bp = full['preprocess']['normalize']['bandpass']
    assert bp['method'] == 'moving_median'
    assert bp['moving_median']['window_size'] == 625
    assert bp['moving_average']['window_size'] == 'auto'          # inactive block left as is
    assert full['preprocess']['normalize']['method'] == 'mad'
    assert full['preprocess']['block_sk'] == {'enabled': True, 'n_chan_subband': 8192, 'n_dilate': 3, 'z_det': 5.0}
    assert full['preprocess']['flagging'] == DEFAULT_CONFIG['preprocess']['flagging']
    assert full['dedoppler']['min_dd'] == -2.0
    assert isinstance(full['hitsearch']['min_fdistance'], int) and full['hitsearch']['min_fdistance'] > 0
    assert full['pipeline']['gulp_size'] == 2**16
    assert full['pipeline']['n_overlap'] == 512
    assert full['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 4, 'padding': 8}

    # Validates and round-trips cleanly through YAML and merge_config
    validate_config(full)
    dumped = yaml.safe_dump(full, sort_keys=False)
    reloaded = yaml.safe_load(dumped)
    assert reloaded == full
    assert merge_config(reloaded) == full

    # dc_spike 'auto' resolves to False when nfpc is unknown; SK flagging is off for one time step
    full_ns = resolve_runtime_config(cfg, da, gulp_size=2**16, n_overlap=0, nfpc=None)
    assert full_ns['preprocess']['dc_spike']['enabled'] is False
    assert full_ns['observation']['nfpc'] == 'auto'
    da1 = _array(np.zeros((1, 1, 2**12), dtype='float32'))
    full_1 = resolve_runtime_config(cfg, da1, gulp_size=2**12, n_overlap=0, nfpc=None)
    assert full_1['preprocess']['flagging']['enabled'] is False


# ---------------------------------------------------------------- gulp planning

def test_plan_gulps_partition_and_alignment():
    from hyperseti.pipeline import plan_gulps
    n_chan, nfpc, gulp, ov = 3 * 4096, 4096, 1024, 200
    gulps = plan_gulps(n_chan, gulp, ov, nfpc=nfpc)
    for g in gulps:
        assert g.stop - g.start == gulp                      # every gulp full size
        assert g.start // nfpc == (g.stop - 1) // nfpc       # never straddles a coarse channel
    # Ownership ranges tile each coarse channel without gaps or overlaps
    for cc in range(3):
        cg = [g for g in gulps if g.start // nfpc == cc]
        assert np.isinf(cg[0].own_lo) and np.isinf(cg[-1].own_hi)
        for a, b in zip(cg[:-1], cg[1:]):
            assert a.own_hi == b.own_lo
            assert b.start < a.own_hi < a.stop              # boundary inside the overlap
            assert a.stop - b.start >= ov
    # Gulps of whole coarse channels need no overlap
    big = plan_gulps(n_chan, 2 * nfpc, ov, nfpc=nfpc)
    assert [(g.start, g.stop) for g in big] == [(0, 8192), (8192, 12288)]


def test_auto_overlap_covers_drift():
    from hyperseti.pipeline import auto_overlap
    from hyperseti.utils.drift import calc_ndrift
    da = _array(np.zeros((16, 1, 4096), dtype='float32'))
    cfg = merge_config({'dedoppler': {'max_dd': 4.0}})
    ov = auto_overlap(da, cfg)
    assert ov % 64 == 0
    assert ov // 2 >= calc_ndrift(da, 4.0) / 2 + 16


# ---------------------------------------------------------------- drift grid

def test_drift_grid_uses_n_minus_one_intervals():
    from hyperseti.utils.drift import calc_delta_dd, drift_offsets, drift_to_shift
    da = _array(np.zeros((16, 1, 64), dtype='float32'), foff=3.0, tsamp=10.0)
    path_len, delta_dd = calc_delta_dd(da)
    assert path_len == pytest.approx(150.0)
    assert delta_dd == pytest.approx(3.0 / 150.0)
    # A shift of s channels ends exactly s channels away at the last sample
    for s in (-37, -1, 1, 5, 37):
        assert drift_offsets(s, 15, 16) == s
        assert drift_to_shift(s * delta_dd, 16, 10.0, 3.0) == s


# ---------------------------------------------------------------- edge blanking

def test_blank_edges_follow_coarse_channels():
    from hyperseti.processing.preprocess import blank_edges
    nfpc, n_cc = 1024, 3
    da = _array(np.ones((4, 1, nfpc * n_cc), dtype='float32'))
    da.attrs['nfpc'] = nfpc
    # A gulp in the middle of coarse channel 1 is untouched
    g = da.sel({'frequency': slice(nfpc + 200, nfpc + 800)})
    g.data = g.data.copy()
    blank_edges(g, 16)
    assert (g.data == 1).all()
    # A gulp spanning the 1|2 boundary is blanked only around the boundary
    g = da.sel({'frequency': slice(2 * nfpc - 100, 2 * nfpc + 100)})
    g.data = g.data.copy()
    blank_edges(g, 16)
    zero = np.flatnonzero(g.data[0, 0] == 0)
    assert list(zero) == list(range(100 - 16, 100 + 16))
    # 'gulp' mode keeps the old behaviour
    g = da.sel({'frequency': slice(nfpc + 200, nfpc + 800)})
    g.data = g.data.copy()
    blank_edges(g, 16, mode='gulp')
    assert (g.data[..., :16] == 0).all() and (g.data[..., -16:] == 0).all()


# ---------------------------------------------------------------- matched filter

def test_boxcar_smear_sumsq():
    from hyperseti.utils.filter import boxcar_smear_sumsq
    for b in (1, 2, 4, 7):
        for s in (1, 3, 4, 9):
            w = np.convolve(np.ones(b), np.ones(s))
            assert boxcar_smear_sumsq(b, s) == pytest.approx((w ** 2).sum())


@gpu
def test_matched_filter_keeps_unit_noise_and_commutes():
    import cupy as cp
    from hyperseti.processing.dedoppler import dedoppler
    rng = np.random.default_rng(3)
    T, F = 32, 8192
    noise = rng.normal(0, 1, (T, 1, F)).astype('float32')
    # Fast drift so the smearing correction is active on most rows
    da = _array(cp.asarray(noise), foff=1.0, tsamp=1.0, xp=cp)
    for B in (1, 4, 16):
        out = dedoppler(da, max_dd=8.0, plan='optimal', boxcar_size=B, apply_smearing_corr=True)
        d = cp.asnumpy(out.data)[:, 0, 64:-64]
        assert np.std(d) == pytest.approx(1.0, abs=0.05), B
        assert out.attrs['boxcar_size'] == B

    # Filtering the dedoppler output equals filtering the input (old method), away from edges
    from hyperseti.utils.filter import apply_boxcar
    B = 8
    after = dedoppler(da, max_dd=4.0, plan='optimal', boxcar_size=B)
    da_in = _array(apply_boxcar(cp.asarray(noise), B, axis=2, mode='gaussian'), foff=1.0, tsamp=1.0, xp=cp)
    before = dedoppler(da_in, max_dd=4.0, plan='optimal')
    a, b = cp.asnumpy(after.data)[:, 0, 256:-256], cp.asnumpy(before.data)[:, 0, 256:-256]
    assert np.allclose(a, b, atol=1e-3)


# ---------------------------------------------------------------- gulp ownership (search)

@gpu
def test_signal_across_gulp_boundary_found_once():
    from hyperseti.injection import inject_signals, make_background
    from hyperseti.pipeline import find_et, plan_gulps
    bg = make_background(n_chan=2**15, n_time=16, noise='gaussian', seed=5)
    gulp = 2**13
    cfg = {'dedoppler': {'max_dd': 2.0, 'apply_smearing_corr': False}, 'hitsearch': {'threshold': 20},
           'preprocess': {'dc_spike': False}}
    # Signals whose drift paths cross the nominal (non-overlapping) gulp edges
    foff_mhz = bg.frequency.step.to('MHz').value
    f0 = bg.frequency.start.to('MHz').value
    chans = [gulp - 40, 2 * gulp - 10, 3 * gulp - 60]
    control = gulp + gulp // 2                           # same signal well inside a gulp
    sigs = [{'channel': c, 'drift_rate': -1.0, 'snr': 60.0, 'width_chans': 0} for c in chans + [control]]
    da = inject_signals(bg, sigs, smear=False)
    hb = find_et(da, cfg, gulp_size=gulp)
    hits = hb.hit_table
    assert hb.config['pipeline']['n_overlap'] > 0
    ref = hits[np.abs(hits['channel_idx'] - control) < 4]['snr'].max()
    for c in chans:
        near = hits[np.abs(hits['channel_idx'] - c) < 4]
        assert len(near) == 1, (c, hits[['channel_idx', 'drift_rate', 'snr']])
        # Full S/N, as for a signal in the middle of a gulp
        assert near['snr'].iloc[0] == pytest.approx(ref, rel=0.1)
    # With overlap disabled the old behaviour loses S/N on the crossing paths
    hb0 = find_et(da, cfg, gulp_size=gulp, n_overlap=0)
    near0 = hb0.hit_table[np.abs(hb0.hit_table['channel_idx'] - chans[1]) < 4]
    assert len(near0) == 0 or near0['snr'].max() < hits[np.abs(hits['channel_idx'] - chans[1]) < 4]['snr'].max()


# ---------------------------------------------------------------- outputs and parallel paths

@gpu
def test_hitdb_appends_and_multi_gpu_matches(tmp_path):
    from hyperseti.io.hit_db import HitDatabase
    from hyperseti.pipeline import find_et
    from hyperseti.test_data import voyager_h5
    cfg = {'dedoppler': {'max_dd': 1.0}, 'hitsearch': {'threshold': 30}}
    db = tmp_path / 'survey.hitdb'
    hb = find_et(voyager_h5, cfg, gulp_size=2**18, filename_out=str(db), obs_id='scan_a')
    ref = hb.hit_table.copy()
    hb.close()
    find_et(voyager_h5, cfg, gulp_size=2**18, filename_out=str(db), obs_id='scan_b').close()
    with HitDatabase(str(db), mode='r') as h:
        assert sorted(h.list_obs()) == ['scan_a', 'scan_b']
    with pytest.raises(FileExistsError):
        find_et(voyager_h5, cfg, gulp_size=2**18, filename_out=str(db), obs_id='scan_a', overwrite_obs=False)

    # Two workers (on the same GPU here) split the gulps and give the same hits
    hb2 = find_et(voyager_h5, cfg, gulp_size=2**18, gpu_id=[0, 0])
    cols = ['channel_idx', 'driftrate_idx', 'snr']
    a = ref[cols].sort_values('channel_idx').reset_index(drop=True)
    b = hb2.hit_table[cols].sort_values('channel_idx').reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    hb2.close()


@gpu
def test_find_et_batch_and_cli(tmp_path):
    from hyperseti.cli.findET import cmd_tool
    from hyperseti.io.hit_db import HitDatabase
    from hyperseti.pipeline import find_et_batch
    from hyperseti.test_data import voyager_h5
    files = []
    for name in ('a.h5', 'b.h5'):
        p = tmp_path / name
        os.symlink(voyager_h5, p)
        files.append(str(p))
    cfg = {'dedoppler': {'max_dd': 1.0}, 'hitsearch': {'threshold': 30}}
    summary = find_et_batch(files, cfg, filename_out=str(tmp_path / 'b.hitdb'), gpu_id=[0, 0],
                            out_dir=str(tmp_path / 'per_file'), per_file_type='csv')
    assert list(summary['obs_id']) == ['a.h5', 'b.h5']
    assert (summary['n_hits'] > 0).all()
    assert os.path.exists(tmp_path / 'per_file' / 'a.csv')

    out = tmp_path / 'cli.hitdb'
    assert cmd_tool(files + ['--max-dd', '1', '--threshold', '30', '-o', str(out), '-q']) is None
    with HitDatabase(str(out), mode='r') as h:
        assert sorted(h.list_obs()) == ['a.h5', 'b.h5']
        saved = h.get_obs_config('a.h5')
        assert saved is not None
        bp = saved['preprocess']['normalize']['bandpass']
        assert bp['method'] == 'moving_median'
        assert saved['preprocess']['normalize']['method'] == 'mad'
        assert isinstance(bp['moving_median']['window_size'], int)
        assert isinstance(saved['preprocess']['dc_spike'], dict)
        assert saved['preprocess']['flagging']['sk']['n_sigma_upper'] == 10.0
        assert saved['dedoppler']['min_dd'] == -1.0
        assert isinstance(saved['hitsearch']['min_fdistance'], int)
        assert isinstance(saved['pipeline']['gulp_size'], int)
        assert isinstance(saved['pipeline']['n_overlap'], int)
        assert saved['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 4, 'padding': 8}

    # Single file, explicit output type + --log-config writes full YAML sidecar
    import yaml
    dat = tmp_path / 'one.dat'
    cmd_tool([files[0], '--max-dd', '1', '--threshold', '30', '-o', str(dat), '--log-config', '-q'])
    assert dat.read_text().count('\n') > 9
    yaml_path = tmp_path / 'one.yaml'
    assert yaml_path.exists()
    cli_cfg = yaml.safe_load(yaml_path.read_text())
    assert cli_cfg['pipeline']['gulp_size'] == saved['pipeline']['gulp_size']
    assert (cli_cfg['preprocess']['normalize']['bandpass']['moving_median']['window_size']
            == saved['preprocess']['normalize']['bandpass']['moving_median']['window_size'])
    assert cli_cfg['dedoppler']['min_dd'] == -1.0


@gpu
def test_cli_cadence(tmp_path):
    from hyperseti.cli.findET import cmd_tool, run
    from hyperseti.test_data import voyager_h5
    files = []
    for ii in range(6):
        p = tmp_path / f's{ii}.h5'
        os.symlink(voyager_h5, p)
        files.append(str(p))
    events_csv = tmp_path / 'events.csv'
    events = run(files + ['--cadence', 'ABACAD', '--max-dd', '1', '--threshold', '30',
                               '-o', str(tmp_path / 'cad.hitdb'), '--events-out', str(events_csv), '-q'])
    # The same file in every scan: every signal is also in the OFF scans, so no events
    assert len(events) == 0
    assert events_csv.exists()


# ---------------------------------------------------------------- start-up cost

def test_import_is_lazy():
    code = ("import sys, hyperseti; "
            "print(int('sklearn' in sys.modules), int('matplotlib.pyplot' in sys.modules))")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                         env={**os.environ, 'PYTHONPATH': os.path.dirname(os.path.dirname(__file__))})
    assert out.stdout.split() == ['0', '0']
    import hyperseti
    assert hyperseti.HitBrowser.__name__ == 'HitBrowser'
    with pytest.raises(AttributeError):
        hyperseti.not_a_name
