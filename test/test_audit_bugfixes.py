"""Regression tests for bugs found during the hyperseti codebase audit."""
from __future__ import annotations

import asyncio
import struct

import h5py
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

from hyperseti.cadence.cluster import (_labels_from_tree, fast_group_off_tracks, find_frequency_combs,
                                       prefilter_candidates)
from hyperseti.processing.classification import identify_rfi_sources, load_catalog
from hyperseti.config import merge_config
from hyperseti.core.data_array import from_metadata
from hyperseti.cli.findET import format_hit_summary
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.viz import HitBrowser
from hyperseti.io.hit_db import HitDatabase
from hyperseti.io.stamps import _write_hit_table
from hyperseti.processing.preprocess import normalize_cutout
from hyperseti.pipeline import Gulp, resolve_runtime_config
from hyperseti.pipeline.gulps import _owned
from hyperseti.viz import plot_hit_summary
from hyperseti.thirdparty.sigproc import calc_n_ints_in_file, read_next_header_keyword, to_sigproc_keyword

matplotlib.use('Agg')


def _make_da(n_time=8, n_beam=1, n_chan=512, foff=-2.7939677238464355):
    data = np.ones((n_time, n_beam, n_chan), dtype='float32')
    return from_metadata(data, {
        'dims': ('time', 'beam_id', 'frequency'),
        'time_start': Time(59046.0, format='mjd'),
        'time_step': 18.253611008 * u.s,
        'beam_id_start': 0,
        'beam_id_step': 1,
        'frequency_start': 1420.0 * u.MHz,
        'frequency_step': foff * u.Hz,
    })


# ------------------------------------------------------------------ pipeline.py
def test_owned_respects_channel_offset_for_sliced_data_array():
    gulp = Gulp(start=0, stop=256, own_lo=-np.inf, own_hi=200.0)
    # Parent offset 1000: local channel 150 has parent channel_idx 1150
    hits = pd.DataFrame({'channel_idx': [1150, 1220], 'drift_rate': [0.0, 0.0]})
    keep = _owned(hits, gulp, n_time=16, tsamp=18.25, foff_hz=-2.79, channel_offset=1000)
    assert keep.tolist() == [True, False]


def test_min_fdistance_auto_uses_min_dd_for_asymmetric_negative_range():
    da = _make_da(n_time=16, n_chan=512)
    cfg = merge_config({'dedoppler': {'min_dd': -10.0, 'max_dd': 0.0}})
    resolved = resolve_runtime_config(cfg, da, gulp_size=512, n_overlap=0)
    assert resolved['hitsearch']['min_fdistance'] > 0


# ------------------------------------------------------------------ normalize.py
def test_normalize_cutout_moving_bandpass_crossing_gulp_boundary():
    da = _make_da(n_time=8, n_beam=1, n_chan=512)
    hit = pd.Series({
        'beam_idx': 0,
        'bandpass': 'moving_average',
        'bandpass_window': 16,
        'gulp_size': 200,
        'b0_bp_centre': 0.0,
        'b0_bp_spread': 1.0,
    })
    # Cutout starts before gulp_start (gulp_chan0 = -20 -> gulp_start = 100, chan0 = 80 < g_lo=100)
    cutout_l = np.ones((8, 1, 60), dtype='float32')
    out_l, _, method_l = normalize_cutout(cutout_l, hit, chan0=80, chanX=140, gulp_chan0=-20, full_data_array=da)
    assert method_l == 'gulp' and out_l.shape == (8, 1, 60)

    # Cutout extends past gulp_end (gulp_start = 100, g_hi = 300, chanX = 330 > g_hi)
    cutout_r = np.ones((8, 1, 60), dtype='float32')
    out_r, _, method_r = normalize_cutout(cutout_r, hit, chan0=270, chanX=330, gulp_chan0=170, full_data_array=da)
    assert method_r == 'gulp' and out_r.shape == (8, 1, 60)


# ------------------------------------------------------------------ io/stamps.py & io/hit_db.py
def test_write_hit_table_handles_nullable_boolean(tmp_path):
    df = pd.DataFrame({
        'snr': [15.0, 20.0],
        'screen_pass': pd.Series([True, pd.NA], dtype='boolean'),
        'flag_ok': pd.Series([True, False], dtype='boolean'),
    })
    with h5py.File(tmp_path / 'stamps.h5', 'w') as h5:
        _write_hit_table(h5.create_group('hits'), df)
        assert np.isnan(h5['hits']['screen_pass'][1])
        assert h5['hits']['flag_ok'].dtype == np.bool_


@pytest.mark.parametrize('fmt', ['parquet', 'hdf5'])
def test_hit_db_to_dataframe_preserves_rows_when_columns_missing(tmp_path, fmt):
    path = tmp_path / ('test.h5' if fmt == 'hdf5' else 'test.hitdb')
    df1 = pd.DataFrame({'snr': [10.0, 20.0], 'f_start': [1420.1, 1420.2], 'hit_sk': [1.0, 1.1]})
    df2 = pd.DataFrame({'snr': [30.0, 40.0, 50.0], 'f_start': [1420.3, 1420.4, 1420.5]})
    with HitDatabase(str(path), mode='w', format=fmt) as db:
        db.add_obs('obs1', df1)
        db.add_obs('obs2', df2)
    with HitDatabase(str(path), mode='r') as db:
        out = db.to_dataframe(columns=['hit_sk'])
    assert len(out) == 5
    assert list(out['obs_id'].value_counts().sort_index()) == [2, 3]
    assert out.loc[out['obs_id'] == 'obs2', 'hit_sk'].isna().all()


def test_hdf5_hit_db_nullable_non_schema_column_and_legacy_nested_obs(tmp_path):
    # Non-schema nullable boolean column
    path = tmp_path / 'nullable.h5'
    df = pd.DataFrame({
        'snr': [10.0, 20.0],
        'custom_bool': pd.Series([True, pd.NA], dtype='boolean'),
    })
    with HitDatabase(str(path), mode='w', format='hdf5') as db:
        db.add_obs('obs1', df)
    with HitDatabase(str(path), mode='r') as db:
        got = db.get_obs('obs1')
    assert len(got) == 2

    # Legacy HDF5 without CLASS attribute and with nested '/' obs_id group
    legacy = tmp_path / 'legacy.h5'
    with h5py.File(legacy, 'w') as h5:
        grp = h5.create_group('dir/obs1')
        grp.create_dataset('snr', data=np.array([12.0, 15.0], dtype='float32'))
    with HitDatabase(str(legacy), mode='r') as db:
        assert db.list_obs() == ['dir/obs1']
        assert len(db.get_obs('dir/obs1')) == 2


# ------------------------------------------------------------------ classify.py
def test_classify_csv_subcarrier_pipe_and_null_telescope(tmp_path):
    csv_path = tmp_path / 'cat.csv'
    csv_path.write_text(
        'name,category,f_min_mhz,f_max_mhz,subcarrier_hz\n'
        'TestSat,satellite,1419.0,1421.0,22500|45000\n'
    )
    loaded = load_catalog(str(csv_path))
    assert loaded[0]['sources'][0]['subcarrier_hz'] == [22500.0, 45000.0]

    # Source with telescope: None inside a telescope-scoped catalog must stay scoped to catalog telescope
    hits = pd.DataFrame({
        'f_start': [1420.0, 1420.0001],
        'drift_rate': [0.0, 0.0],
        'snr': [20.0, 20.0],
        'telescope_id': [4, 4],     # Parkes (not GBT=6)
    })
    cat = {
        'name': 'gbt_only',
        'telescope': 'GBT',
        'sources': [{'name': 'LocalRFI', 'category': 'local', 'f_min_mhz': 1419.0,
                     'f_max_mhz': 1421.0, 'telescope': None}],
    }
    res = identify_rfi_sources(hits, catalogs=cat)
    assert (res['rfi_source'] == '').all()


# ------------------------------------------------------------------ cadence_cluster.py
def test_cadence_cluster_zero_birth_and_nonfinite_guards():
    # _labels_from_tree with infinite linkage distance (birth lambda == 0.0) must not raise ZeroDivisionError
    from sklearn.cluster._hdbscan._tree import HIERARCHY_dtype
    slt = np.array([
        (0, 1, 0.1, 2),
        (2, 3, 0.1, 2),
        (4, 5, np.inf, 4),
    ], dtype=HIERARCHY_dtype)
    labels = _labels_from_tree(slt, min_cluster_size=2, epsilon=0.5)
    assert len(labels) == 4

    # Non-finite values in t_mid / f_mid / drift_rate must not crash helpers
    f_mid = np.array([0.0, 100.0, 200.0, np.nan])
    t_mid = np.array([0.0, 300.0, 600.0, np.nan])
    drift = np.array([0.1, 0.1, 0.1, 0.1])
    combs = find_frequency_combs(f_mid, t_mid, drift, np.zeros(4, dtype=bool))
    assert len(combs['comb_id']) == 4

    pre = prefilter_candidates(
        f_mid, t_mid, drift, np.array([0, 1, 2, 0]), np.array([True, True, True, False]),
        freq_tol_hz=10.0, drift_tol=0.05, req_on=2,
    )
    assert len(pre['hdbscan_mask']) == 4

    kept_idx, tids = fast_group_off_tracks(
        np.array([0, 3]), f_mid, t_mid, drift, freq_tol_hz=10.0, drift_tol=0.05,
    )
    assert list(kept_idx) == [0] and len(tids) == 1


# ------------------------------------------------------------------ findET, HitBrowser, plotting, sigproc
def test_findet_summary_nullable_screen_pass():
    hits = pd.DataFrame({
        'f_start': [1420.1, 1420.2, 1420.3],
        'drift_rate': [0.1, 0.2, 0.3],
        'snr': [30.0, 20.0, 15.0],
        'screen_pass': pd.Series([True, False, pd.NA], dtype='boolean'),
    })
    txt = format_hit_summary(hits)
    assert '1 / 3 passed' in txt
    assert '-' in txt


def test_hit_browser_out_of_band_window_and_view_hits_no_fig_leak():
    da = _make_da(n_time=8, n_beam=1, n_chan=128)
    hits = pd.DataFrame({
        'f_start': [1420.0], 'drift_rate': [0.0], 'snr': [20.0],
        'channel_idx': [500], 'gulp_channel_idx': [500], 'beam_idx': [0],
    })
    hb = HitBrowser(da, hits)
    c0, cX, _, _ = hb._hit_channel_window(hits.iloc[0], padding=16)
    assert 0 <= c0 < cX <= 128

    before = set(plt.get_fignums())
    with pytest.raises(IndexError):
        hb.view_hits(indices=[0, 999])
    assert set(plt.get_fignums()) == before


def test_plot_hit_summary_without_snr_column():
    hits = pd.DataFrame({'f_start': [1420.1, 1420.2], 'drift_rate': [0.1, -0.2]})
    fig, _ = plot_hit_summary(hits)
    plt.close(fig)


def test_sigproc_1bit_and_truncated_string(tmp_path):
    fil = tmp_path / 'onebit.fil'
    hdr = (
        to_sigproc_keyword('HEADER_START')
        + to_sigproc_keyword('nchans', 16)
        + to_sigproc_keyword('nifs', 1)
        + to_sigproc_keyword('nbits', 1)
        + to_sigproc_keyword('HEADER_END')
    )
    # 16 channels * 1 bit = 2 bytes per integration; 10 bytes -> 5 integrations
    fil.write_bytes(hdr + b'\x00' * 10)
    assert calc_n_ints_in_file(str(fil)) == 5

    # Truncated string raises EOFError
    trunc = tmp_path / 'trunc.fil'
    trunc.write_bytes(to_sigproc_keyword('source_name') + struct.pack('<I', 20) + b'short')
    with open(trunc, 'rb') as fh:
        with pytest.raises(EOFError):
            read_next_header_keyword(fh)


# ------------------------------------------------------------------ mcp_server.py
def test_mcp_server_fixes(tmp_path, monkeypatch):
    pytest.importorskip('mcp')
    from hyperseti import mcp_server

    monkeypatch.setenv('HYPERSETI_MCP_ROOTS', str(tmp_path))

    # _summarize_hits handles nullable boolean and NaN without crashing or counting NaN as pass
    df = pd.DataFrame({
        'snr': [10.0, 20.0, 30.0],
        'screen_pass': pd.Series([True, False, pd.NA], dtype='boolean'),
    })
    summ = mcp_server._summarize_hits(df)
    assert summ['screen_pass'] == {'pass': 1, 'fail': 1}

    df_nan = pd.DataFrame({'snr': [10.0, 20.0], 'screen_pass': [True, np.nan]})
    assert mcp_server._summarize_hits(df_nan)['screen_pass'] == {'pass': 1, 'fail': 0}

    # _save_hit_table drops hit_index from CSV, and _with_hit_index resets stale hit_index
    csv_out = tmp_path / 'saved.csv'
    df_with_idx = pd.DataFrame({'hit_index': [5, 9], 'snr': [20.0, 10.0], 'f_start': [1420.1, 1420.2]})
    mcp_server._save_hit_table(df_with_idx, str(csv_out), overwrite=True)
    reloaded = pd.read_csv(csv_out)
    assert 'hit_index' not in reloaded.columns
    reindexed = mcp_server._with_hit_index(df_with_idx)
    assert reindexed['hit_index'].tolist() == [0, 1]

    # plot_spectrum rejects inverted/out-of-band one-sided frequency range
    fil = tmp_path / 'spec.fil'
    hdr = (
        to_sigproc_keyword('HEADER_START')
        + to_sigproc_keyword('nchans', 64)
        + to_sigproc_keyword('nifs', 1)
        + to_sigproc_keyword('nbits', 32)
        + to_sigproc_keyword('fch1', 1420.0)
        + to_sigproc_keyword('foff', -0.01)
        + to_sigproc_keyword('tstart', 59046.0)
        + to_sigproc_keyword('tsamp', 1.0)
        + to_sigproc_keyword('HEADER_END')
    )
    fil.write_bytes(hdr + np.ones((4, 1, 64), dtype='<f4').tobytes())
    with pytest.raises(ValueError, match='outside the band'):
        asyncio.run(mcp_server.plot_spectrum(str(fil), f_min_mhz=1500.0))

    # hyperseti_status handles CUDARuntimeError gracefully
    if HAS_CUPY:
        import cupy as cp
        monkeypatch.setattr(cp.cuda.runtime, 'getDeviceCount',
                            lambda: (_ for _ in ()).throw(cp.cuda.runtime.CUDARuntimeError(100)))
        st = mcp_server.hyperseti_status()
        assert st['gpu_search_available'] is False and st['gpus'] == []
