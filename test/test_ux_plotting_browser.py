"""Tests for UX improvements, search presets, HitBrowser upgrades, CadenceResult, and new plots."""
import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import importlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import hyperseti
from hyperseti.cadence import CadenceResult, Scan
from hyperseti.findET import cmd_tool as findet_cmd
from hyperseti.utils.gpu import HAS_CUPY
from hyperseti.hit_browser import HitBrowser
from hyperseti.io.hit_db import HitDatabase
from hyperseti.io.load_config import CONFIG_PRESETS, default_config, resolve_config
from hyperseti.plotting import (plot_cadence_diagnostics, plot_hit_summary, plot_hits, plot_screening_summary,
                                plot_waterfall_and_dedopp)

from .test_stage2_cpu import _make_hits_df, _make_synthetic_h5


@pytest.fixture(autouse=True)
def _close_figs():
    plt.close('all')
    yield
    plt.close('all')


def test_default_and_resolve_config(tmp_path):
    for name in CONFIG_PRESETS:
        cfg = default_config(name)
        assert isinstance(cfg, dict)
        assert 'preprocess' in cfg and 'dedoppler' in cfg and 'hitsearch' in cfg

    cfg = default_config('wideband', max_dd=4.5, threshold=12.0, n_blank=2, screening='gbt_seticore2')
    assert cfg['dedoppler']['max_dd'] == 4.5
    assert cfg['hitsearch']['threshold'] == 12.0
    assert cfg['hitsearch']['iterative_blanking']['enabled'] is True
    assert cfg['hitsearch']['iterative_blanking']['max_iter'] == 2
    assert cfg['hitsearch']['boxcar_search'] == {'enabled': True, 'n_trials': 10}
    assert cfg['screening'] == {
        'enabled': True, 'rules': 'gbt_seticore2', 'drop': False, 'reject_nan': True,
    }

    yaml_path = tmp_path / "custom.yaml"
    yaml_path.write_text("dedoppler:\n  max_dd: 3.0\n")
    resolved = resolve_config(str(yaml_path), threshold=18.0)
    assert resolved['dedoppler']['max_dd'] == 3.0
    assert resolved['hitsearch']['threshold'] == 18.0
    assert resolve_config(None)['dedoppler']['max_dd'] == 10.0

    with pytest.raises(ValueError, match="Unknown preset"):
        default_config("nonexistent")
    with pytest.raises(ValueError, match="Unknown config override"):
        default_config("standard", bogus_key=1)
    with pytest.raises(FileNotFoundError):
        resolve_config(str(tmp_path / "missing.yaml"))


def test_data_array_sel_freq(tmp_path):
    # Negative foff (GBT convention)
    h5_neg = tmp_path / "neg.h5"
    _make_synthetic_h5(h5_neg, n_time=8, n_beam=2, n_chan=512, fch1=1420.0, foff=-1e-6)
    with hyperseti.load_data(h5_neg) as ds:
        cut = ds.sel_freq(1419.999900, 1419.999950, space='cpu')
        f_vals = np.asarray(cut.frequency)
        assert cut.shape[2] > 0
        assert f_vals.max() >= 1419.999949 and f_vals.min() <= 1419.999901
        with pytest.raises(ValueError, match="outside DataArray band"):
            ds.sel_freq(1500.0, 1501.0)

    # Positive foff
    h5_pos = tmp_path / "pos.h5"
    _make_synthetic_h5(h5_pos, n_time=8, n_beam=2, n_chan=512, fch1=1420.0, foff=1e-6)
    with hyperseti.load_data(h5_pos) as ds:
        cut = ds.sel_freq(1420.000100, 1420.000150, space='cpu')
        f_vals = np.asarray(cut.frequency)
        assert f_vals.min() <= 1420.000100 and f_vals.max() >= 1420.000150


def test_hit_browser_ux_upgrades(tmp_path):
    h5_path = tmp_path / "browser_ux.h5"
    _make_synthetic_h5(h5_path)
    hits = _make_hits_df()

    with hyperseti.load_data(h5_path) as ds:
        hb = HitBrowser(ds, hits, config=default_config('gbt'))
        assert len(hb) == 3
        assert isinstance(hb[0], pd.Series)
        sliced = hb[:2]
        assert isinstance(sliced, HitBrowser) and len(sliced) == 2
        assert len(hb.tail(2)) == 2

        summ = hb.summary()
        assert summ['n_hits'].iloc[0] == 3
        assert 'screen_pass' in summ.columns

        # Derived browser close() must NOT close parent DataArray handle
        filtered = hb.filter(abs_max_drift=10.0, max_hit_sk=5.0, min_boxcar=1, max_boxcar=2)
        assert len(filtered) == 2
        filtered.close()
        assert ds.fh.id.valid  # parent HDF5 still open

        # Fluent screen()
        screened = hb.screen('gbt_seticore2', telescope='GBT')
        assert 'screen_pass' in screened.hit_table.columns

        # view_hit default returns (fig, ax) and supports triple + overlay_nearby
        fig, (ax1, ax2, ax3) = hb.view_hit(0, padding=32, plot='triple', overlay_nearby=True)
        assert ax1 is not None and ax2 is not None and ax3 is not None
        assert '#0' in ax1.get_title()

        # plot_summary on HitBrowser
        fig_s, axes_s = hb.plot_summary()
        assert axes_s.shape == (2, 2)


def test_new_plotting_diagnostics_and_single_hit_log_color(tmp_path):
    hits = _make_hits_df()

    # Regression: 1-hit table with log_color=True must not crash LogNorm
    fig, ax = plot_hits(hits.iloc[:1], log_color=True)
    assert len(ax.collections) == 1

    # plot_hit_summary (full, 1-hit, and empty)
    fig, axes = plot_hit_summary(hits, title="Test Dashboard")
    assert axes.shape == (2, 2)
    fig1, axes1 = plot_hit_summary(hits.iloc[:1])
    assert axes1.shape == (2, 2)
    fig0, axes0 = plot_hit_summary(hits.iloc[0:0])
    assert axes0.shape == (2, 2)

    # plot_screening_summary
    fig_sc, (ax_bar, ax_scatter) = plot_screening_summary(hits, title="Screening")
    assert len(ax_bar.patches) > 0 and len(ax_scatter.collections) >= 1

    # plot_cadence_diagnostics
    labeled = pd.DataFrame({
        'f_start': [1420.1, 1420.2, 1420.3, 1420.4],
        'drift_rate': [-0.3, 0.0, 0.2, -0.3],
        'snr': [50.0, 30.0, 25.0, 48.0],
        'ddsk': [0.4, 0.02, 5.0, 0.5],
        'is_event': [True, False, False, True],
        'is_rfi': [False, True, True, False],
        'rfi_reason': ['', 'zero_drift', 'comb_rfi', ''],
    })
    fig_cd, (ax_fd, ax_prop) = plot_cadence_diagnostics(labeled, title="Cadence Diag")
    assert len(ax_fd.collections) >= 2 and len(ax_prop.collections) >= 2

    # plot_waterfall_and_dedopp
    h5_path = tmp_path / "wf_dd.h5"
    _make_synthetic_h5(h5_path)
    with hyperseti.load_data(h5_path) as ds:
        hb = HitBrowser(ds, hits)
        wf, dd, ddsk = hb._dedoppler_stamp(hits.iloc[0], padding=32, kernel='ddsk')
        fig_wd, axes_wd = plot_waterfall_and_dedopp(wf, dd, ddsk=ddsk, hits=hits.iloc[:1])
        assert len(axes_wd) == 3

        # plot_event with normalize=True + share_clim=True + overlay_all_hits=True + fbin=2
        scans = [
            Scan.from_data_array(hits.iloc[:1].copy(), ds, is_on=True),
            Scan.from_data_array(hits.iloc[1:2].copy(), ds, is_on=False),
        ]
        events = hits.iloc[:1].assign(event_id=0, scan_idx=0)
        fig_ev, axes_ev = hyperseti.plot_event(
            events, scans, event_id=0, padding=32, data_arrays=[ds, ds],
            normalize=True, share_clim=True, overlay_all_hits=True, fbin=2,
        )
        assert len(axes_ev) == 2


def test_cadence_result_wrapper(tmp_path):
    hits_on = _make_hits_df().iloc[:1].copy()
    hits_off = _make_hits_df().iloc[0:0].copy()
    s0 = Scan(hits=hits_on, tstart=60000.0, tsamp=10.0, n_time=16, fch1=1420.0, foff=-1e-6, n_chan=512, is_on=True, source="A", filename="a0.h5")
    s1 = Scan(hits=hits_off, tstart=60000.003, tsamp=10.0, n_time=16, fch1=1420.0, foff=-1e-6, n_chan=512, is_on=False, source="B", filename="b0.h5")
    s2 = Scan(hits=hits_on.assign(f_start=hits_on['f_start'] + hits_on['drift_rate'] * (0.006 * 86400.0) / 1e6),
              tstart=60000.006, tsamp=10.0, n_time=16, fch1=1420.0, foff=-1e-6, n_chan=512, is_on=True, source="A", filename="a1.h5")

    res = CadenceResult(events=pd.DataFrame(), scans=[s0, s1, s2], pattern="ABA")
    ev = res.find_events(method='seticore', drift_tol=0.05)
    assert len(res) == 1 and len(ev) == 2
    ev_unpacked, scans_unpacked = res
    assert len(scans_unpacked) == 3 and len(ev_unpacked) == 2
    assert list(res.summary()['role']) == ['ON', 'OFF', 'ON']
    assert "CadenceResult" in res._repr_html_()

    labeled = res.label_hits(drift_tol=0.05, ddsk_tol=None)
    assert 'is_event' in labeled.columns

    fig_h, _ = res.plot_hits()
    assert fig_h is not None

    db_path = tmp_path / "cad.hitdb"
    res.to_db(db_path, mode='w', overwrite=True)
    with HitDatabase(db_path, mode='r') as db:
        assert len(db.list_obs()) == 3


def test_lazy_test_data_and_cadence_locator():
    td = importlib.import_module("hyperseti.test_data")
    assert Path(td.voyager_h5).exists()
    # Clean __getattr__ error for unknown attribute
    with pytest.raises(AttributeError):
        _ = td.nonexistent_attr_xyz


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
