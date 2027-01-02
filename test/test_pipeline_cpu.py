"""CPU-collectable tests for pipeline helpers, gulp planning, CLI findET, and CPU normalize validation."""
import logbook
import numpy as np
import pytest

import hyperseti
from hyperseti.cli.findET import cmd_tool as findet_cmd
from hyperseti.core.data_array import DataArray
from hyperseti.core.dimension_scale import DimensionScale, TimeScale
from hyperseti.observation.coarse_channel import check_gulp_size
from hyperseti.processing.preprocess import normalize
from hyperseti.utils.gpu import HAS_CUPY

from ._helpers import _make_synthetic_h5


def _darr(n_time=16, n_chan=256, f_start=1.42e9, f_step=-1.0, f_units='Hz', tsamp=10.0):
    data = np.ones((n_time, 1, n_chan), dtype='float32')
    scales = {
        'time': TimeScale('time', 60000.0, tsamp, n_time, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 0, 1, units=''),
        'frequency': DimensionScale('frequency', f_start, f_step, n_chan, units=f_units),
    }
    return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {}, 'counts')


def test_normalize_rejects_unknown_noise():
    darr = _darr()
    darr.data += np.random.default_rng(1).normal(size=darr.data.shape).astype('float32')
    for bandpass in (None, 'poly', 'moving_average', 'moving_median'):
        with pytest.raises(ValueError, match='noise estimator'):
            normalize(darr, bandpass=bandpass, noise='rms')


@pytest.fixture
def cc_debug(monkeypatch):
    """Let the coarse_channel logger emit debug records for the duration of a test."""
    from hyperseti.observation import coarse_channel
    monkeypatch.setattr(coarse_channel.logger, 'level', logbook.DEBUG)


def _gulp_records(**kwargs):
    with logbook.TestHandler(level=logbook.DEBUG) as handler:
        check_gulp_size(1048576, 262144, 2 * 1048576, n_overlap=1088, **kwargs)
    return [r for r in handler.records if 'does not divide' in r.message]


def test_check_gulp_size_auto_overlap_is_debug(cc_debug):
    recs = _gulp_records(overlap_is_auto=True)
    assert len(recs) == 1 and recs[0].level == logbook.DEBUG


def test_check_gulp_size_explicit_overlap_warns(cc_debug):
    recs = _gulp_records()
    assert len(recs) == 1 and recs[0].level == logbook.WARNING


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_find_et_defaults_and_cli_no_config(tmp_path, monkeypatch):
    h5_path = tmp_path / "cli_obs.h5"
    _make_synthetic_h5(h5_path, n_time=16, n_beam=2, n_chan=512)
    out_csv = tmp_path / "cli_hits.csv"

    # Python 1-line find_et with default config
    with hyperseti.find_et(str(h5_path), max_dd=2.0, threshold=10.0, verbose=False) as hb:
        assert len(hb) >= 1

    # CLI without --config, using --preset and -o, and NOT creating hits.log
    monkeypatch.chdir(tmp_path)
    findet_cmd([str(h5_path), "--preset", "standard", "--max-dd", "2.0", "--snr", "10.0", "-o", str(out_csv), "--quiet"])
    assert out_csv.exists()
    assert not (tmp_path / "hits.log").exists()


@pytest.mark.skipif(not HAS_CUPY, reason='find_et needs CuPy')
def test_find_et_overrides(tmp_path):
    from hyperseti import find_et
    h5_path = tmp_path / 'obs.h5'
    _make_synthetic_h5(h5_path)
    with pytest.raises(ValueError, match='Unknown config override'):
        find_et(str(h5_path), 'standard', not_an_option=1, verbose=False)
    hb = find_et(str(h5_path), 'gbt', screening=None, min_dd=None, verbose=False)
    assert not hb.config['screening']['enabled']
    assert hb.config['screening']['rules'] is None
    assert hb.config['dedoppler']['min_dd'] == -10.0
    # Any option can be set by dotted key
    hb = find_et(str(h5_path), 'standard', verbose=False,
                 set_values={'preprocess.flagging.sk.n_sigma_upper': 8.0, 'dedoppler.plan': 'optimal'})
    assert hb.config['preprocess']['flagging']['sk']['n_sigma_upper'] == 8.0
    assert hb.config['dedoppler']['plan'] == 'optimal'


def _cli_config(*args):
    from hyperseti.cli.findET import build_config, build_parser
    return build_config(build_parser().parse_args(['x.h5', *args]))


def test_cli_overlap_defaults_to_config():
    from hyperseti.cli.findET import build_parser

    assert build_parser().parse_args(['x.h5']).n_overlap is None
    assert build_parser().parse_args(['x.h5', '--n-overlap', '64']).n_overlap == 64


def test_cli_screening_and_set_values(tmp_path):
    from hyperseti.config import resolve_config

    scr = _cli_config('--screening', 'gbt_seticore2', '--set', 'screening.drop=true')['screening']
    assert scr['drop'] is True and scr['rules'] == 'gbt_seticore2'
    assert _cli_config('--screening', 'gbt_seticore2', '--set', 'screening.rules=multibeam')['screening']['rules'] == 'multibeam'
    path = tmp_path / 'c.yaml'
    path.write_text('screening: {rules: gbt_seticore2, drop: true}\n')
    assert _cli_config('-c', str(path), '--screening', 'multibeam')['screening']['drop'] is True
    assert _cli_config('--screening', 'multibeam', '--screening-drop')['screening']['drop'] is True
    assert resolve_config(str(path), screening='multibeam')['screening']['drop'] is True


def test_duplicate_names_are_rejected_before_searching(tmp_path, monkeypatch):
    import os
    from hyperseti.cadence import run_cadence
    from hyperseti.pipeline import survey

    def no_search(*args, **kwargs):
        raise AssertionError('searched')

    monkeypatch.setattr(survey, '_search_file', no_search)
    files = ['x/obs.h5', 'y/obs.h5']
    db = str(tmp_path / 'o.hitdb')
    with pytest.raises(ValueError, match="observation 'obs.h5'"):
        survey.find_et_batch(files, filename_out=db)
    with pytest.raises(ValueError, match="observation 'obs.h5'"):
        run_cadence(files, pattern='AB', filename_out=db)
    with pytest.raises(ValueError, match='output file'):
        list(survey.iter_find_et(['obs.h5', 'obs.fil'], out_dir=str(tmp_path / 'out'), per_file_type='csv'))
    assert not os.path.exists(db)


def test_failed_search_cancels_queued_files(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from hyperseti.pipeline import survey

    searched = []
    failed = threading.Event()

    def fake_search(filename, *args):
        searched.append(filename)
        if filename == 'bad.h5':
            failed.set()
            raise RuntimeError('bad file')
        failed.wait(10)
        threading.Event().wait(0.2)
        return {'filename': filename, 'hits': None, 'config': {}, 'elapsed': 0.0, 'gpu': 0}

    pytest.importorskip('cupy')         # iter_find_et imports the pipeline for several GPUs
    monkeypatch.setattr(survey, '_search_file', fake_search)
    monkeypatch.setattr(survey, 'ProcessPoolExecutor',
                        lambda max_workers, **kwargs: ThreadPoolExecutor(max_workers))
    files = ['bad.h5'] + [f'{i}.h5' for i in range(20)]
    with pytest.raises(RuntimeError, match='bad file'):
        list(survey.iter_find_et(files, gpu_id=[0, 1]))
    assert len(searched) < 10


def test_owned_respects_channel_offset_for_sliced_data_array():
    import pandas as pd
    from hyperseti.pipeline import Gulp
    from hyperseti.pipeline.gulps import _owned

    gulp = Gulp(start=0, stop=256, own_lo=-np.inf, own_hi=200.0)
    hits = pd.DataFrame({'channel_idx': [1150, 1220], 'drift_rate': [0.0, 0.0]})
    keep = _owned(hits, gulp, n_time=16, tsamp=18.25, foff_hz=-2.79, channel_offset=1000)
    assert keep.tolist() == [True, False]


def test_min_fdistance_auto_uses_min_dd_for_asymmetric_negative_range():
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.config import merge_config
    from hyperseti.core.data_array import from_metadata
    from hyperseti.pipeline import resolve_runtime_config

    da = from_metadata(np.ones((16, 1, 512), dtype='float32'), {
        'dims': ('time', 'beam_id', 'frequency'),
        'time_start': Time(59046.0, format='mjd'),
        'time_step': 18.253611008 * u.s,
        'beam_id_start': 0,
        'beam_id_step': 1,
        'frequency_start': 1420.0 * u.MHz,
        'frequency_step': -2.7939677238464355 * u.Hz,
    })
    cfg = merge_config({'dedoppler': {'min_dd': -10.0, 'max_dd': 0.0}})
    resolved = resolve_runtime_config(cfg, da, gulp_size=512, n_overlap=0)
    assert resolved['hitsearch']['min_fdistance'] > 0


def test_findet_summary_nullable_screen_pass():
    import pandas as pd
    from hyperseti.cli.findET import format_hit_summary

    hits = pd.DataFrame({
        'f_start': [1420.1, 1420.2, 1420.3],
        'drift_rate': [0.1, 0.2, 0.3],
        'snr': [30.0, 20.0, 15.0],
        'screen_pass': pd.Series([True, False, pd.NA], dtype='boolean'),
    })
    txt = format_hit_summary(hits)
    assert '1 / 3 passed' in txt
    assert '-' in txt


def _make_gamma_da(n_time=16, n_beam=1, n_chan=4096, seed=0):
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata

    foff_hz, tsamp_s = 2.79, 18.25
    n_acc = round(2 * foff_hz * tsamp_s)
    data = np.random.default_rng(seed).gamma(n_acc, 1.0, (n_time, n_beam, n_chan)).astype('float32')
    return from_metadata(data, {
        'dims': ('time', 'beam_id', 'frequency'),
        'frequency_start': 1000 * u.MHz, 'frequency_step': foff_hz * u.Hz,
        'time_start': Time(59000, format='mjd'), 'time_step': tsamp_s * u.s,
    })


def test_plan_gulps_partition_and_alignment():
    from hyperseti.pipeline import plan_gulps
    n_chan, nfpc, gulp, ov = 3 * 4096, 4096, 1024, 200
    gulps = plan_gulps(n_chan, gulp, ov, nfpc=nfpc)
    for g in gulps:
        assert g.stop - g.start == gulp
        assert g.start // nfpc == (g.stop - 1) // nfpc
    for cc in range(3):
        cg = [g for g in gulps if g.start // nfpc == cc]
        assert np.isinf(cg[0].own_lo) and np.isinf(cg[-1].own_hi)
        for a, b in zip(cg[:-1], cg[1:]):
            assert a.own_hi == b.own_lo
            assert b.start < a.own_hi < a.stop
            assert a.stop - b.start >= ov
    big = plan_gulps(n_chan, 2 * nfpc, ov, nfpc=nfpc)
    assert [(g.start, g.stop) for g in big] == [(0, 8192), (8192, 12288)]


def test_auto_overlap_covers_drift():
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.config import merge_config
    from hyperseti.core.data_array import from_metadata
    from hyperseti.pipeline import auto_overlap
    from hyperseti.utils.drift import calc_ndrift

    da = from_metadata(np.zeros((16, 1, 4096), dtype='float32'), {
        'frequency_start': 1500 * u.MHz, 'time_start': Time(60000.0, format='mjd'),
        'time_step': 18.253611008 * u.s, 'frequency_step': 2.7939677238464355 * u.Hz,
        'dims': ('time', 'beam_id', 'frequency'),
    })
    cfg = merge_config({'dedoppler': {'max_dd': 4.0}})
    ov = auto_overlap(da, cfg)
    assert ov % 64 == 0
    assert ov // 2 >= calc_ndrift(da, 4.0) / 2 + 16


def test_adjust_auto_gulp_size_across_channelizations():
    from hyperseti.pipeline import plan_gulps
    from hyperseti.pipeline.gulps import _adjust_auto_gulp_size

    for nfpc in (1048576, 1033216, 999424):
        base = min(nfpc // 4, 2**18)
        adj = _adjust_auto_gulp_size(base, nfpc, 4 * nfpc, 1152)
        assert adj > base and adj <= int(base * 1.15)
        assert len(plan_gulps(nfpc, adj, 1152, nfpc=nfpc)) == 4

    adj_21 = _adjust_auto_gulp_size(2**18, 2**21, 2**22, 1152)
    assert len(plan_gulps(2**21, adj_21, 1152, nfpc=2**21)) == 8
    assert _adjust_auto_gulp_size(256, 1024, 4096, 64) == 256
    assert _adjust_auto_gulp_size(2**18, None, 2**20, 1152) == 2**18


def test_format_hit_summary():
    import pandas as pd
    from hyperseti.cli.findET import format_hit_summary

    empty = pd.DataFrame(columns=['f_start', 'drift_rate', 'snr'])
    assert format_hit_summary(empty, out='hits.csv') == 'No hits found -> hits.csv'

    df = pd.DataFrame({
        'f_start': [1500.123456 + i * 0.1 for i in range(15)],
        'drift_rate': [-0.3674 + i * 0.01 for i in range(15)],
        'snr': [1000.0 - i * 10.0 for i in range(15)],
        'signal_extent': [27.9] * 15,
        'hit_sk': [2.29] * 14 + [float('nan')],
        'coarse_channel': [0] * 15,
        'beam_idx': [0] * 15,
        'boxcar_size': [1] * 15,
    })
    txt = format_hit_summary(df, max_rows=10, out='out.csv')
    lines = txt.splitlines()
    assert lines[0] == 'Hits summary -> out.csv'
    assert any('Total hits : 15' in line for line in lines)
    assert any('S/N        : max 1000.0' in line for line in lines)
    assert 'Top 10 hits by S/N:' in lines
    assert max(len(line) for line in lines) < 90


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_preflagged_channels_do_not_count_towards_max_flag_frac():
    from hyperseti import find_et

    da = _make_gamma_da()
    da.data[:, 0, 3500] *= 3
    f_lo, f_hi = 1000.0, 1000.0 + 3000 * 2.79 / 1e6
    ranges = [{'f_lo': f_lo, 'f_hi': f_hi, 'name': 'rfi'}]
    hits = find_et(da, set_values={'preprocess.preflag.ranges': ranges, 'preprocess.preflag.enabled': True},
                   threshold=10, max_dd=1.0, verbose=False).hit_table
    assert 3500 in set(hits['channel_idx'])


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_configured_nfpc_sets_coarse_channel_columns():
    from hyperseti import find_et

    da = _make_gamma_da()
    da.data[:, 0, 2700] *= 3
    hits = find_et(da, nfpc=1024, dc_spike=False, blank_edges=0, threshold=10, max_dd=0.5,
                   gulp_size=1024, verbose=False).hit_table
    top = hits[hits['channel_idx'] == 2700].iloc[0]
    assert (top['coarse_channel'], top['coarse_channel_idx']) == (2, 652)
    assert 'nfpc' not in da.attrs


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_companion_files_of_a_directory_output(tmp_path):
    from hyperseti import find_et

    find_et(_make_gamma_da(), filename_out=f"{tmp_path / 'out.hitdb'}/", log_config=True, verbose=False)
    assert (tmp_path / 'out.yaml').is_file()


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
@pytest.mark.parametrize('options, error', [
    ({'screening': 'no_such_rules'}, 'no_such_rules'),
    ({'classification': 'no_such_catalog'}, 'no_such_catalog'),
    ({'telescope': 'GBTT'}, 'GBTT'),
    ({'filetype_out': 'xlsx'}, 'xlsx'),
])
def test_bad_options_fail_before_the_search(tmp_path, monkeypatch, options, error):
    from hyperseti import find_et
    from hyperseti.pipeline import workers

    monkeypatch.setattr(workers, 'search_gulps', lambda *args, **kwargs: pytest.fail('searched first'))
    with pytest.raises(ValueError, match=error):
        find_et(_make_gamma_da(), filename_out=str(tmp_path / 'out'), verbose=False, **options)


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_existing_observation_is_refused_before_the_search(tmp_path, monkeypatch):
    from hyperseti import find_et
    from hyperseti.pipeline import workers

    out = str(tmp_path / 'out.hitdb')
    find_et(_make_gamma_da(), filename_out=out, obs_id='a', verbose=False)
    monkeypatch.setattr(workers, 'search_gulps', lambda *args, **kwargs: pytest.fail('searched first'))
    with pytest.raises(FileExistsError, match="'a'"):
        find_et(_make_gamma_da(), filename_out=out, obs_id='a', overwrite_obs=False, verbose=False)


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_signal_across_gulp_boundary_found_once():
    from hyperseti.injection import inject_signals, make_background
    from hyperseti.pipeline import find_et

    bg = make_background(n_chan=2**15, n_time=16, noise='gaussian', seed=5)
    gulp = 2**13
    cfg = {'dedoppler': {'max_dd': 2.0, 'apply_smearing_corr': False}, 'hitsearch': {'threshold': 20},
           'preprocess': {'dc_spike': False}}
    chans = [gulp - 40, 2 * gulp - 10, 3 * gulp - 60]
    control = gulp + gulp // 2
    sigs = [{'channel': c, 'drift_rate': -1.0, 'snr': 60.0, 'width_chans': 0} for c in chans + [control]]
    da = inject_signals(bg, sigs, smear=False)
    hb = find_et(da, cfg, gulp_size=gulp)
    hits = hb.hit_table
    assert hb.config['pipeline']['n_overlap'] > 0
    ref = hits[np.abs(hits['channel_idx'] - control) < 4]['snr'].max()
    for c in chans:
        near = hits[np.abs(hits['channel_idx'] - c) < 4]
        assert len(near) == 1, (c, hits[['channel_idx', 'drift_rate', 'snr']])
        assert near['snr'].iloc[0] == pytest.approx(ref, rel=0.1)
    hb0 = find_et(da, cfg, gulp_size=gulp, n_overlap=0)
    near0 = hb0.hit_table[np.abs(hb0.hit_table['channel_idx'] - chans[1]) < 4]
    assert len(near0) == 0 or near0['snr'].max() < hits[np.abs(hits['channel_idx'] - chans[1]) < 4]['snr'].max()


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_hitdb_appends_and_multi_gpu_matches(tmp_path):
    import pandas as pd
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

    hb2 = find_et(voyager_h5, cfg, gulp_size=2**18, gpu_id=[0, 0])
    cols = ['channel_idx', 'driftrate_idx', 'snr']
    a = ref[cols].sort_values('channel_idx').reset_index(drop=True)
    b = hb2.hit_table[cols].sort_values('channel_idx').reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    hb2.close()


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_find_et_batch_and_cli(tmp_path):
    import os
    import yaml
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
        assert saved['hitsearch']['iterative_blanking'] == {'enabled': True, 'max_iter': 16, 'padding': 8}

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


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_cli_cadence(tmp_path):
    import os
    from hyperseti.cli.findET import run
    from hyperseti.test_data import voyager_h5

    files = []
    for ii in range(6):
        p = tmp_path / f's{ii}.h5'
        os.symlink(voyager_h5, p)
        files.append(str(p))
    events_csv = tmp_path / 'events.csv'
    events = run(files + ['--cadence', 'ABACAD', '--max-dd', '1', '--threshold', '30',
                          '-o', str(tmp_path / 'cad.hitdb'), '--events-out', str(events_csv), '-q'])
    assert len(events) == 0
    assert events_csv.exists()


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_block_sk_zero_level_and_find_et_custom_log(tmp_path):
    import h5py
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.pipeline import find_et
    from hyperseti.processing.preprocess import block_sk
    from hyperseti.utils.gpu import cp

    data = np.ones((8, 1, 128), dtype="float32")
    da = from_metadata(cp.asarray(data, dtype="float32"), {
        "frequency_start": 1000.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": 1.0 * u.s,
        "frequency_step": 1.0 * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    })
    da.attrs["preprocess"] = {
        "level": cp.zeros((1, 128), dtype=cp.float32),
        "scale": cp.ones((1, 128), dtype=cp.float32),
    }
    blk = block_sk(da, n_chan_subband=64, n_dilate=0)
    assert np.all(np.isfinite(blk["blk_sk"]))

    h5_path = tmp_path / "empty_obs.h5"
    rng = np.random.default_rng(9)
    raw = rng.normal(100.0, 2.0, (8, 1, 256)).astype("float32")
    with h5py.File(h5_path, "w") as h5:
        dset = h5.create_dataset("data", data=raw)
        dset.attrs["source_name"] = "EMPTY"
        dset.attrs["tstart"] = 60000.0
        dset.attrs["tsamp"] = 18.0
        dset.attrs["fch1"] = 1420.0
        dset.attrs["foff"] = -2.79e-6
        dset.attrs["telescope_id"] = 6

    log_path = tmp_path / "custom.log"
    cfg = {
        "preprocess": {
            "preflag": {"enabled": True, "edges": {"n_chan": 4}},
            "normalize": {"enabled": True},
        },
        "dedoppler": {"kernel": "dedoppler", "max_dd": 0.5, "apply_smearing_corr": True,
                      "boxcar_search": {"enabled": False}},
        "hitsearch": {
            "threshold": 500.0,
            "min_fdistance": 16,
            "iterative_blanking": {"enabled": False},
        },
        "screening": {"enabled": True, "rules": "gbt_seticore2", "drop": False},
    }
    with find_et(str(h5_path), cfg, gulp_size=256, log_output=str(log_path)) as hb:
        assert len(hb) == 0
        assert "screen_pass" in hb.hit_table.columns
        assert "screen_flags" in hb.hit_table.columns
    assert log_path.exists()


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_blank_hits_uses_merged_peaks():
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.pipeline import GulpPipeline
    from hyperseti.utils.gpu import cp

    rng = np.random.default_rng(42)
    data = rng.normal(100.0, 1.0, (16, 1, 1024)).astype("float32")
    data[:, 0, 512] += 200.0
    data[:, 0, 620] += 40.0
    da = from_metadata(cp.asarray(data, dtype="float32"), {
        "frequency_start": 1000.0 * u.MHz,
        "time_start": Time("2025-01-01T00:00:00"),
        "time_step": 1.0 * u.s,
        "frequency_step": 1.0 * u.Hz,
        "dims": ("time", "beam_id", "frequency"),
    })
    cfg = {
        "preprocess": {
            "preflag": {"enabled": False},
            "dc_spike": {"enabled": False},
            "flagging": {"enabled": False},
            "normalize": {"enabled": True, "bandpass": {"enabled": False}},
        },
        "dedoppler": {"kernel": "dedoppler", "max_dd": 0.5, "apply_smearing_corr": False,
                      "boxcar_search": {"enabled": True, "n_trials": 9}},
        "hitsearch": {
            "threshold": 10.0,
            "min_fdistance": 200,
            "iterative_blanking": {"enabled": True, "max_iter": 3, "padding": 4},
            "merge_duplicates": True,
        },
    }
    hits = GulpPipeline(da, cfg).run()
    chans = set(int(c) for c in hits["channel_idx"])
    assert 512 in chans
    assert 620 in chans


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_smear_mean_rank_avoids_max_dd_bias_on_wide_signal():
    from hyperseti.pipeline import GulpPipeline
    from hyperseti.utils.gpu import cp

    rng = np.random.default_rng(17)
    n_t, n_f = 16, 8192
    raw = (100.0 + rng.normal(0.0, 5.0, (n_t, 1, n_f))).astype(np.float32)
    raw[:, 0, 4000:4040] += 80.0
    scales = {
        'time': TimeScale('time', 59000.0, 18.253611, n_t, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', 1500.0, -2.7939677e-6, n_f, units='MHz'),
    }
    da = DataArray(cp.asarray(raw), ('time', 'beam_id', 'frequency'), scales, {'name': 'synth'}, units='counts')
    cfg = {
        'dedoppler': {'max_dd': 4.0, 'min_dd': 'auto', 'apply_smearing_corr': True, 'kernel': 'dedoppler',
                      'boxcar_search': {'enabled': False}},
        'hitsearch': {'threshold': 10.0,
                      'iterative_blanking': {'enabled': False}},
    }
    hits = GulpPipeline(da, cfg).run()
    assert len(hits) >= 1
    top = hits.sort_values('snr', ascending=False).iloc[0]
    assert abs(float(top['drift_rate'])) < 0.2


@pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')
def test_max_flag_frac_skips_dedoppler_and_hitsearch(monkeypatch):
    from hyperseti.pipeline import GulpPipeline
    from hyperseti.utils.gpu import cp

    rng = np.random.default_rng(21)
    n_t, n_f = 16, 2048
    raw = (100.0 + rng.normal(0.0, 5.0, (n_t, 1, n_f))).astype(np.float32)
    raw[0, 0, :1500] += 1e5
    scales = {
        'time': TimeScale('time', 59000.0, 18.253611, n_t, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', 1500.0, -2.7939677e-6, n_f, units='MHz'),
    }
    da = DataArray(cp.asarray(raw), ('time', 'beam_id', 'frequency'), scales, {'name': 'synth'}, units='counts')
    cfg = {
        'preprocess': {'flagging': {'enabled': True, 'method': 'sk', 'max_flag_frac': 0.6}},
        'dedoppler': {'max_dd': 2.0, 'kernel': 'dedoppler'},
        'hitsearch': {'threshold': 10.0, 'iterative_blanking': {'enabled': False}},
    }
    gp = GulpPipeline(da, cfg)

    def _boom(*args, **kwargs):
        raise AssertionError("dedoppler/hitsearch should be skipped when flagged fraction > max_flag_frac")

    monkeypatch.setattr(gp, 'dedoppler', _boom)
    monkeypatch.setattr(gp, 'hitsearch', _boom)
    hits = gp.run()
    assert len(hits) == 0
    assert gp.data_array.attrs['preprocess']['flagged_fraction'] > 0.6


def test_infer_nfpc():
    from hyperseti.observation.coarse_channel import infer_nfpc
    from hyperseti.observation.telescopes import telescope_id

    assert infer_nfpc(1048576 * 4, 2.79, 18.25) == (1048576, 'HSR-Rev2A')
    assert infer_nfpc(1033216, -2.84, 17.98)[0] == 1033216
    assert infer_nfpc(1000, 2.79, 18.25) == (None, 'unknown')
    assert infer_nfpc(1000, 2.79, 18.25, nfpc=100) == (100, 'header')
    assert telescope_id('GBT') == 6 and telescope_id('Green Bank') == 6 and telescope_id(4) == 4
    with pytest.raises(ValueError):
        telescope_id('nonexistent')
