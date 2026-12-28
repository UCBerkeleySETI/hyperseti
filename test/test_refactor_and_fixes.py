"""Regression tests for refactoring, architectural cleanups, and bug fixes."""
from __future__ import annotations

import importlib
from pathlib import Path

import logbook
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from astropy import units as u

from hyperseti.cadence import CadenceResult, Scan, check_cadence
from hyperseti.cadence_cluster import cluster_tracks_hdbscan, find_frequency_combs
from hyperseti.config import CONFIG_PRESETS, default_config, load_config, merge_config
from hyperseti.core.data_array import DataArray, from_metadata
from hyperseti.core.dimension_scale import ArrayBasedDimensionScale, DimensionScale, TimeScale
from hyperseti.hit_browser import HitBrowser
from hyperseti.utils.log import get_logger, set_log_level
from hyperseti.plotting import plot_cadence_diagnostics, plot_event, plot_screening_summary, plot_spectrum
from hyperseti.observation.telescopes import _extract_tel_ids
from hyperseti.processing.screening import load_rules, multibeam_coincidence, screen_hits


def _make_waterfall(n_time=8, n_beam=1, n_chan=256, fch1=1420.0, foff=-0.001, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(100.0, 5.0, size=(n_time, n_beam, n_chan)).astype('float32')
    scales = {
        'time': TimeScale('time', 60000.0, 10.0, n_time, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, n_beam, units=''),
        'frequency': DimensionScale('frequency', fch1, foff, n_chan, units='MHz'),
    }
    return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'source': 'TEST'}, units='counts')


# ---------------------------------------------------------------------------
# Phase 1: config, io/__init__ submodule shadowing, log
# ---------------------------------------------------------------------------

def test_config_overrides_and_yaml_validation(tmp_path):
    # n_blank <= 1 disables default iterative_blanking
    cfg = default_config('standard', n_blank=1)
    assert cfg['hitsearch']['iterative_blanking']['enabled'] is False
    assert cfg['hitsearch']['iterative_blanking']['max_iter'] == 1

    # merge_config reconciles explicit n_blank=1 without blank_hits
    with pytest.warns(DeprecationWarning):
        merged = merge_config({'pipeline': {'n_blank': 1}})
    assert merged['hitsearch']['iterative_blanking']['enabled'] is False

    # poly_fit > 0 switches bandpass to 'poly'
    cfg_poly = default_config('standard', poly_fit=3)
    assert cfg_poly['preprocess']['normalize']['bandpass']['method'] == 'poly'
    assert cfg_poly['preprocess']['normalize']['bandpass']['poly']['order'] == 3

    # list/tuple screening override
    cfg_scr = default_config('standard', screening=['gbt_seticore2', 'multibeam'])
    assert cfg_scr['screening'] == {
        'enabled': True, 'rules': ['gbt_seticore2', 'multibeam'], 'drop': False, 'reject_nan': True,
    }

    # load_config empty YAML -> {}, non-dict -> ValueError
    empty_yml = tmp_path / 'empty.yaml'
    empty_yml.write_text('')
    assert load_config(empty_yml) == {}

    list_yml = tmp_path / 'list.yaml'
    list_yml.write_text('- a\n- b\n')
    with pytest.raises(ValueError):
        load_config(list_yml)

    # Compatibility shim re-exports the same objects
    from hyperseti.io import load_config as io_load_config_fn
    load_config_mod = importlib.import_module('hyperseti.io.load_config')
    assert load_config_mod.load_config is load_config
    assert load_config_mod.CONFIG_PRESETS is CONFIG_PRESETS
    assert callable(io_load_config_fn)


def test_io_submodule_shadowing_prevented():
    import hyperseti.io as hio
    importlib.import_module('hyperseti.io.load_data')
    importlib.import_module('hyperseti.io.load_config')
    assert callable(hio.load_data)
    assert callable(hio.load_config)


def test_log_level_case_insensitive_and_lazy_propagation():
    try:
        set_log_level('warning')
        lazy_log = get_logger('hyperseti._test_lazy_propagation')
        assert lazy_log.level == logbook.WARNING
        with pytest.raises(ValueError):
            set_log_level('NOT_A_VALID_LEVEL')
    finally:
        set_log_level('info')


# ---------------------------------------------------------------------------
# Phase 2: DataArray & DimensionScale
# ---------------------------------------------------------------------------

def test_data_array_metadata_roundtrip_and_sel_freq():
    ds = _make_waterfall(n_time=6, n_chan=128, fch1=1420.0, foff=-0.001)
    sliced = ds.sel({'frequency': slice(20, 60)})
    rebuilt = from_metadata(sliced.data, sliced.metadata)
    assert rebuilt.units == sliced.units
    assert rebuilt.slice_info == sliced.slice_info
    assert rebuilt.parent_shape == sliced.parent_shape
    assert np.isclose(rebuilt.time.time_start.mjd, sliced.time.time_start.mjd)

    # sel_freq order-independent with descending foff
    f_lo, f_hi = 1419.90, 1419.95
    s1 = ds.sel_freq(f_lo, f_hi)
    s2 = ds.sel_freq(f_hi, f_lo)
    assert s1.shape == s2.shape
    assert np.array_equal(s1.data, s2.data)


def test_dimension_scale_unit_adoption_and_guards():
    scale = DimensionScale('freq', 100.0 * u.MHz, -0.001 * u.MHz, 16, units=None)
    assert scale.units == u.MHz

    zero_step = DimensionScale('bad', 0.0, 0.0, 8, units='Hz')
    with pytest.raises(ValueError):
        zero_step.index(0.0)

    empty_arr = ArrayBasedDimensionScale('empty', np.array([], dtype='float64'), 'Hz')
    assert len(empty_arr) == 0
    with pytest.raises(ValueError):
        _ = empty_arr.start


# ---------------------------------------------------------------------------
# Phase 4: screening, cadence_cluster, cadence
# ---------------------------------------------------------------------------

def test_screening_pathlike_negative_beams_and_warnings(tmp_path):
    yml = tmp_path / 'rules.yaml'
    yml.write_text("name: custom\ndefaults:\n  hit_sk_limit: 10.0\n  bogus_key: 1\n")
    rules = load_rules(Path(yml))
    assert rules['name'] == 'custom'

    # _extract_tel_ids finds first valid ID past leading NaN/None
    df_tel = pd.DataFrame({'telescope_id': [None, np.nan, 'GBT', 'Parkes']})
    _, valid, first_tid = _extract_tel_ids(df_tel, None, len(df_tel))
    assert first_tid == 6
    assert bool(valid[2]) and not bool(valid[0])

    # multibeam_coincidence with negative beam_idx and NaN f_start
    df_mb = pd.DataFrame({
        'f_start': [1420.0, 1420.0, np.nan],
        'drift_rate': [0.1, 0.1, 0.1],
        'snr': [30.0, 15.0, 20.0],
        'beam_idx': [-1, 0, 1],
    })
    n_beams, contrast = multibeam_coincidence(df_mb, freq_tol_hz=100.0, drift_tol=0.1)
    assert list(n_beams) == [2, 2, 1]
    assert np.isclose(contrast[0], 2.0)
    assert np.isclose(contrast[1], 0.5)
    assert np.isinf(contrast[2])

    # Unknown rule key logs a warning
    df_hits = pd.DataFrame({'f_start': [1420.0], 'drift_rate': [0.5], 'snr': [25.0], 'hit_sk': [1.0]})
    with logbook.TestHandler() as handler:
        screen_hits(df_hits, rules)
        assert any('bogus_key' in rec.message for rec in handler.records)


def test_cadence_cluster_nonfinite_and_comb_max_gap():
    # Non-finite kinematics do not crash HDBSCAN and become noise (-1)
    f_mid = np.array([0.0, 1.0, 2.0, np.nan, np.inf])
    t_mid = np.array([0.0, 100.0, 200.0, 300.0, 400.0])
    drift = np.array([0.1, 0.1, 0.1, 0.1, np.nan])
    cid, tid = cluster_tracks_hdbscan(f_mid, t_mid, drift, freq_tol_hz=10.0, drift_tol=0.05)
    assert cid[3] == -1 and cid[4] == -1
    assert len(np.unique(tid)) == len(set(tid))

    # Post-claim comb splitting respects max_gap
    freqs = np.array([-400.0, -200.0, 0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 800.0])
    t_zero = np.zeros_like(freqs)
    d_zero = np.zeros_like(freqs)
    has_off = np.zeros(len(freqs), dtype=bool)
    res = find_frequency_combs(
        freqs, t_zero, d_zero, has_off,
        min_spacing_hz=50.0, max_spacing_hz=300.0,
        tol_hz=5.0, drift_tol=0.1, min_size=3, max_gap=1,
    )
    for comb in res['combs']:
        mem_f = np.sort(freqs[comb['member_indices']])
        diffs = np.diff(mem_f)
        assert np.all(diffs <= comb['spacing_hz'] * 1.1 + 5.0)


def test_cadence_scan_resolve_path_and_result_helpers(tmp_path):
    moved = tmp_path / 'obs.h5'
    moved.write_bytes(b'dummy')
    s = Scan(hits=None, tstart=60000.0, tsamp=10.0, n_time=8, fch1=1420.0, foff=-0.001,
             n_chan=64, is_on=True, source='', filename='/nonexistent/dir/obs.h5')
    assert s.resolve_path(tmp_path) == str(moved)

    # check_cadence ignores empty source strings
    s2 = Scan(hits=None, tstart=60000.01, tsamp=10.0, n_time=8, fch1=1420.0, foff=-0.001,
              n_chan=64, is_on=False, source='', filename='off.h5')
    with logbook.TestHandler() as handler:
        check_cadence([s, s2])
        assert not any('source name' in rec.message for rec in handler.records)

    # CadenceResult.plot_hits handles ax + figsize + color + alpha without TypeError
    s_on = Scan(
        hits=pd.DataFrame({'f_start': [1420.0], 'drift_rate': [0.5], 'snr': [30.0]}),
        tstart=60000.0, tsamp=10.0, n_time=8, fch1=1420.0, foff=-0.001, n_chan=64, is_on=True,
    )
    res = CadenceResult(events=pd.DataFrame(), scans=[s_on, s2], method='seticore')
    fig, ax = plt.subplots()
    try:
        fig2, ax2 = res.plot_hits(ax=ax, figsize=(8, 3), color='navy', alpha=0.5)
        assert fig2 is fig and ax2 is ax
    finally:
        plt.close(fig)

    # CadenceResult.to_db handles scans with hits=None
    db_path = tmp_path / 'cadence.hitdb'
    res.to_db(db_path, mode='w')
    assert db_path.exists()


# ---------------------------------------------------------------------------
# Phase 5: plotting & HitBrowser
# ---------------------------------------------------------------------------

def test_hit_browser_extract_hit_preprocess_and_sliced_window():
    ds = _make_waterfall(n_time=8, n_beam=1, n_chan=300, fch1=1420.0, foff=-0.001)
    # Create a sliced DataArray starting at global channel 50
    ds_slice = ds.sel({'frequency': slice(50, 250)})
    hits = pd.DataFrame({
        'f_start': [float(ds.frequency[150])],
        'drift_rate': [0.0],
        'snr': [25.0],
        'channel_idx': [150],
        'gulp_channel_idx': [100],
        'gulp_size': [200],
        'beam_idx': [0],
        'n_poly': [0],
        'b0_gulp_mean': [100.0],
        'b0_gulp_std': [5.0],
    })
    hb = HitBrowser(ds_slice, hits, _owns_data=False)
    cut = hb.extract_hit(0, padding=20, apply_preprocessing=True)
    assert cut.units == 'S/N'
    assert 'preprocess' in cut.attrs
    assert 'level' in cut.attrs['preprocess'] and 'scale' in cut.attrs['preprocess']
    # Centered on global channel 150 -> local 100 in ds_slice -> [80, 121) -> 41 channels
    assert cut.shape == (8, 1, 41)

    # DDSK view works cleanly using attrs['preprocess']
    fig, ax = hb.view_hit(0, padding=20, plot='ddsk')
    plt.close(fig)


def test_plotting_edge_cases():
    # Empty screening & cadence diagnostics preserve suptitle
    empty_scr = pd.DataFrame(columns=['f_start', 'drift_rate', 'screen_pass', 'screen_flags'])
    fig, _ = plot_screening_summary(empty_scr, title='Empty Screen')
    assert fig._suptitle is not None and fig._suptitle.get_text() == 'Empty Screen'
    plt.close(fig)

    fig, _ = plot_cadence_diagnostics(pd.DataFrame(), title='Empty Cadence')
    assert fig._suptitle is not None and fig._suptitle.get_text() == 'Empty Cadence'
    plt.close(fig)

    # Missing required columns raises ValueError
    with pytest.raises(ValueError):
        plot_cadence_diagnostics(pd.DataFrame({'f_start': [1420.0], 'drift_rate': [0.1]}))

    # plot_event with multi-beam + share_clim + apply_transform
    ds0 = _make_waterfall(n_time=8, n_beam=2, n_chan=128, seed=1)
    ds1 = _make_waterfall(n_time=8, n_beam=2, n_chan=128, seed=2)
    s0 = Scan.from_data_array(pd.DataFrame({'f_start': [1419.95], 'drift_rate': [0.0], 'snr': [30.0], 'beam_idx': [1]}), ds0, True)
    s1 = Scan.from_data_array(pd.DataFrame(columns=['f_start', 'drift_rate', 'snr', 'beam_idx']), ds1, False)
    ev = pd.DataFrame({'event_id': [0], 'scan_idx': [0], 'f_start': [1419.95], 'drift_rate': [0.0], 'snr': [30.0], 'beam_idx': [1]})
    fig, axes = plot_event(ev, [s0, s1], data_arrays=[ds0, ds1], padding=16, share_clim=True,
                           apply_transform=lambda x: x, overlay_all_hits=True)
    assert len(axes) == 2
    plt.close(fig)

    # plot_spectrum supports figsize
    fig, ax = plot_spectrum(ds0, figsize=(6, 3))
    plt.close(fig)
