"""CPU-only tests for HitBrowser extraction, filtering, plotting, and exports."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import hyperseti
from hyperseti.config import default_config
from hyperseti.core.data_array import DataArray
from hyperseti.core.dimension_scale import DimensionScale, TimeScale
from hyperseti.io.hit_db import HitDatabase
from hyperseti.viz import HitBrowser

from ._helpers import _make_hits_df, _make_synthetic_h5


@pytest.fixture(autouse=True)
def _close_figs():
    plt.close('all')
    yield
    plt.close('all')


def _darr(n_time=16, n_chan=256, f_start=1.42e9, f_step=-1.0, f_units='Hz', tsamp=10.0):
    """Small (time, beam, frequency) DataArray of ones."""
    data = np.ones((n_time, 1, n_chan), dtype='float32')
    scales = {
        'time': TimeScale('time', 60000.0, tsamp, n_time, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 0, 1, units=''),
        'frequency': DimensionScale('frequency', f_start, f_step, n_chan, units=f_units),
    }
    return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {}, 'counts')


def test_hit_browser_extraction_plotting_filtering_and_exports(tmp_path):
    h5_path = tmp_path / "browser.h5"
    _make_synthetic_h5(h5_path)
    hits = _make_hits_df()

    with hyperseti.load_data(h5_path) as ds:
        hb = HitBrowser(ds, hits, config={"dedoppler": {"max_dd": 4.0}})
        assert len(hb) == 3
        assert "SYNTH_SRC" in repr(hb)
        assert "HitBrowser" in hb._repr_html_()

        # Chained filter / query / sort
        filtered = hb.filter(screen_pass=True, min_snr=25.0).sort_values("snr", ascending=True)
        assert len(filtered) == 2
        assert filtered.hit_table.iloc[0]["snr"] == 30.0
        q_hb = hb.query("beam_idx == 1")
        assert len(q_hb) == 1

        # extract_hit: edge clamping (channel 10 with padding=64 -> [0, 75)), mean == 0.0, beam 1 preprocessing
        edge_cut = hb.extract_hit(1, padding=64, space="cpu")
        assert edge_cut.shape[2] == 10 + 64 + 1
        b1_cut = hb.extract_hit(hb.hit_table.iloc[2], padding=32, space="cpu")
        assert b1_cut.shape[1] == 2

        # Rich hit_summary with decoded screen_flags
        summ = hb.hit_summary(2)
        assert "blk_sk" in summ["screen_flags"].iloc[0]
        assert "hit_sk" in summ["screen_flags"].iloc[0]

        # view_hit on negative foff zero-drift hit (must have >= 32 drift rows, not 1!)
        fig, ax = hb.view_hit(1, padding=32, plot="dedoppler", show_summary=False, overlay_hit=True)
        assert len(ax.images[0].get_array()) >= 32
        plt.close(fig)

        # view_hit in dual and ddsk modes on CPU without CuPy
        fig_d, (ax1, ax2) = hb.view_hit(0, padding=32, plot="dual", show_summary=False,
                                        overlay_hit=True, xaxis="frequency")
        assert len(ax1.lines) == 1 and len(ax2.collections) == 1
        plt.close(fig_d)

        fig_sk, ax_sk = hb.view_hit(0, padding=32, plot="ddsk", show_summary=False)
        assert ax_sk is not None
        plt.close(fig_sk)

        # Contact-sheet view_hits
        fig_grid, axes_grid = hb.view_hits(ncols=2, max_hits=3, padding=32)
        assert axes_grid.shape == (2, 2)
        assert not axes_grid[1, 1].get_visible()
        plt.close(fig_grid)

        # Exports: to_db (append mode), to_csv, to_dat
        db_out = tmp_path / "exports.hitdb"
        hb.to_db(db_out, "run1")
        hb.to_db(db_out, "run2")
        with HitDatabase(db_out, mode="r") as db:
            assert db.list_obs() == ["run1", "run2"]
            assert db.get_obs_config("run1")["dedoppler"]["max_dd"] == 4.0

        csv_out = tmp_path / "hits.csv"
        dat_out = tmp_path / "hits.dat"
        hb.to_csv(csv_out)
        hb.to_dat(dat_out)
        assert csv_out.exists()
        assert "max_drift_rate:   4.000000" in dat_out.read_text()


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


def test_nearby_hits_with_hz_frequency_axis():
    darr = _darr(f_start=1.42e9, f_step=-1.0, f_units='Hz')
    f0_mhz = 1420.0
    hits = pd.DataFrame({
        'f_start': [f0_mhz - 10e-6, f0_mhz - 20e-6, f0_mhz - 1.0],
        'drift_rate': [0.0, 0.0, 0.0],
        'channel_idx': [10, 20, 0],
        'snr': [30.0, 20.0, 10.0],
    })
    hb = HitBrowser(darr, hits, _owns_data=False)
    nearby = hb._nearby_hits(darr, hits.iloc[0])
    # The second hit lies inside the window; the first is the primary; the third is 1 MHz away
    assert list(nearby.index) == [1]


_HB_FCH1, _HB_FOFF, _HB_TSAMP = 1000.0, -2.0e-6, 10.0


def _hb_make_data(n_time=16, n_chan=1024, **attrs) -> DataArray:
    data = np.random.default_rng(0).gamma(20, 5, (n_time, 1, n_chan)).astype('float32')
    scales = {
        'time': TimeScale('time', 59000.0, _HB_TSAMP, n_time, time_format='mjd'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', _HB_FCH1, _HB_FOFF, n_chan, units='MHz'),
    }
    return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'source': 'src', **attrs}, units='counts')


def _hb_make_hits(channels=(700,), drift_rate=0.0, **columns) -> pd.DataFrame:
    chan = np.asarray(channels)
    return pd.DataFrame({
        'snr': 20.0, 'f_start': _HB_FCH1 + chan * _HB_FOFF, 'drift_rate': drift_rate,
        'channel_idx': chan, 'gulp_channel_idx': chan, 'beam_idx': 0, **columns,
    })


def test_missing_screen_pass_is_not_a_pass():
    from hyperseti.viz import plot_hit_summary, plot_screening_summary

    hits = _hb_make_hits((100, 200, 300), hit_sk=1.0, screen_flags=[0, 1, np.nan],
                         screen_pass=pd.Series([True, False, np.nan], dtype=object))
    hb = HitBrowser(_hb_make_data(), hits)
    assert hb.filter(screen_pass=True).hit_table['channel_idx'].tolist() == [100]
    assert hb.filter(screen_pass=False).hit_table['channel_idx'].tolist() == [200]
    assert hb.summary()['screen_pass'][0] == '1/3'
    assert 'screen_pass 1/3' in hb._repr_html_()
    _, (ax_bar, _) = plot_screening_summary(hits)
    assert '(1/3 pass)' in ax_bar.get_title()
    _, axes = plot_hit_summary(hits)
    assert [len(c.get_offsets()) for c in axes[1, 1].collections] == [2, 1]


def test_filter_cuts():
    hits = _hb_make_hits((1, 2, 3, 4), snr=[10.0, 20.0, np.nan, 40.0], drift_rate=[-2.0, -0.5, 0.0, 1.0])
    hb = HitBrowser(_hb_make_data(), hits)

    def kept(**cuts):
        return hb.filter(**cuts).hit_table['channel_idx'].tolist()

    assert kept(min_snr=20) == [2, 4]
    assert kept(max_snr=20) == [1, 2]
    assert kept(abs_min_drift=1) == [1, 4]
    assert kept(abs_max_drift=0.5, min_drift=-0.5) == [2, 3]
    assert kept(max_hit_sk=1.0) == [1, 2, 3, 4]
    assert kept(beam_idx=1) == []


@pytest.mark.parametrize('sign', [1, -1])
def test_extract_hit_covers_whole_drift_path(sign):
    drift_rate = sign * 10 * _HB_FOFF * 1e6 / (15 * _HB_TSAMP)
    hb = HitBrowser(_hb_make_data(), _hb_make_hits(drift_rate=drift_rate))
    window = hb.extract_hit(0, padding=0, apply_preprocessing=False).slice_info[2]
    assert (window.start, window.stop) == ((700, 711) if sign > 0 else (690, 701))


def test_normalize_cutout_moving_bandpass_crossing_gulp_boundary():
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata
    from hyperseti.processing.preprocess import normalize_cutout

    da = from_metadata(np.ones((8, 1, 512), dtype='float32'), {
        'dims': ('time', 'beam_id', 'frequency'),
        'time_start': Time(59046.0, format='mjd'),
        'time_step': 18.253611008 * u.s,
        'beam_id_start': 0,
        'beam_id_step': 1,
        'frequency_start': 1420.0 * u.MHz,
        'frequency_step': -2.7939677238464355 * u.Hz,
    })
    hit = pd.Series({
        'beam_idx': 0,
        'bandpass': 'moving_average',
        'bandpass_window': 16,
        'gulp_size': 200,
        'b0_bp_centre': 0.0,
        'b0_bp_spread': 1.0,
    })
    cutout_l = np.ones((8, 1, 60), dtype='float32')
    out_l, _, method_l = normalize_cutout(cutout_l, hit, chan0=80, chanX=140, gulp_chan0=-20, full_data_array=da)
    assert method_l == 'gulp' and out_l.shape == (8, 1, 60)

    cutout_r = np.ones((8, 1, 60), dtype='float32')
    out_r, _, method_r = normalize_cutout(cutout_r, hit, chan0=270, chanX=330, gulp_chan0=170, full_data_array=da)
    assert method_r == 'gulp' and out_r.shape == (8, 1, 60)


def test_hit_browser_out_of_band_window_and_view_hits_no_fig_leak():
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata

    da = from_metadata(np.ones((8, 1, 128), dtype='float32'), {
        'dims': ('time', 'beam_id', 'frequency'),
        'time_start': Time(59046.0, format='mjd'),
        'time_step': 18.253611008 * u.s,
        'beam_id_start': 0,
        'beam_id_step': 1,
        'frequency_start': 1420.0 * u.MHz,
        'frequency_step': -2.7939677238464355 * u.Hz,
    })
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


def test_hit_browser_extract_hit_preprocess_and_sliced_window():
    rng = np.random.default_rng(0)
    data = rng.normal(100.0, 5.0, size=(8, 1, 300)).astype('float32')
    scales = {
        'time': TimeScale('time', 60000.0, 10.0, 8, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', 1420.0, -0.001, 300, units='MHz'),
    }
    ds = DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'source': 'TEST'}, units='counts')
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
    assert cut.shape == (8, 1, 41)

    fig, ax = hb.view_hit(0, padding=20, plot='ddsk')
    plt.close(fig)


def test_bug07_hit_browser_extract_hit_edges_multibeam_and_ma():
    from astropy import units as u
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata

    def _mk(data):
        da = from_metadata(np.asarray(data, dtype='float32'), {
            'frequency_start': 1000.0 * u.MHz,
            'time_start': Time('2025-01-01T00:00:00'),
            'time_step': 18.0 * u.s,
            'frequency_step': 2.79 * u.Hz,
            'dims': ('time', 'beam_id', 'frequency'),
        })
        da.attrs.update({'name': 'test', 'source': 'SYNTH'})
        return da

    T, F = 8, 512
    rng = np.random.default_rng(10)
    raw = np.empty((T, 2, F), dtype='float32')
    raw[:, 0, :] = 100.0 + rng.normal(0.0, 1.0, (T, F))
    raw[:, 1, :] = 5000.0 + rng.normal(0.0, 10.0, (T, F))
    da = _mk(raw)
    hits = pd.DataFrame({
        'f_start': [float(da.frequency[2])],
        'drift_rate': [0.0],
        'snr': [25.0],
        'channel_idx': [2],
        'gulp_channel_idx': [2],
        'beam_idx': [0],
        'gulp_size': [256],
        'n_poly': [1],
        'b0_gulp_mean': [0.0],
        'b0_gulp_std': [1.0],
        'b0_gulp_poly_c0': [0.0],
        'b0_gulp_poly_c1': [100.0],
        'b1_gulp_mean': [0.0],
        'b1_gulp_std': [10.0],
        'b1_gulp_poly_c0': [0.0],
        'b1_gulp_poly_c1': [5000.0],
    })
    hb = HitBrowser(da, hits)
    cut = hb.extract_hit(0, padding=32, space='cpu')
    assert abs(float(cut.data[:, 0, :].mean())) < 0.5
    assert abs(float(cut.data[:, 1, :].mean())) < 0.5
    assert 0.5 < float(cut.data[:, 1, :].std()) < 1.5

    slope = (1000.0 + 4000.0 * np.linspace(0.0, 1.0, 512)).astype('float32')
    ma_raw = (slope[None, None, :] + rng.normal(0.0, 5.0, (T, 1, 512))).astype('float32')
    ma_raw[:, 0, 20] += 80.0
    da_ma = _mk(ma_raw)
    hits_ma = pd.DataFrame({
        'f_start': [float(da_ma.frequency[20])],
        'drift_rate': [0.0],
        'snr': [30.0],
        'channel_idx': [20],
        'gulp_channel_idx': [20],
        'beam_idx': [0],
        'bandpass': ['moving_average'],
    })
    hb_ma = HitBrowser(da_ma, hits_ma, config={'preprocess': {'bandpass': 'moving_average', 'bandpass_window': 64}})
    cut_ma = hb_ma.extract_hit(0, padding=32, space='cpu')
    bg = np.delete(cut_ma.data[:, 0, :], 20, axis=1)
    assert abs(float(bg.mean())) < 0.4
