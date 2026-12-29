"""CPU-only tests for hyperseti.viz: coordinate alignment, overlays, binning and new plots."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import hyperseti
from hyperseti.cadence import Scan
from hyperseti.core.data_array import DataArray
from hyperseti.core.dimension_scale import ArrayBasedDimensionScale, DimensionScale, TimeScale
from hyperseti.viz import HitBrowser
from hyperseti.viz.plotting import AUTO_FBIN_MAX_COLUMNS
from hyperseti.viz import PlotAxes, imshow_dedopp, imshow_waterfall, overlay_hits, plot_event, plot_hits, plot_spectrum

from ._helpers import _make_hits_df, _make_synthetic_h5

FCH1, FOFF, TSAMP = 1420.0, -1e-6, 10.0


@pytest.fixture(autouse=True)
def _close_figures():
    plt.close('all')   # imshow_* without ax= draws on the current axes, so start clean
    yield
    plt.close('all')


def _waterfall(n_time=16, n_chan=512, c0=0, data=None):
    """In-memory waterfall DataArray, optionally a slice starting at global channel c0."""
    if data is None:
        data = np.zeros((n_time, 1, n_chan), dtype='float32')
    scales = {
        'time': TimeScale('time', 60000.0, TSAMP, n_time, time_format='mjd', time_delta_format='sec'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1),
        'frequency': DimensionScale('frequency', FCH1 + c0 * FOFF, FOFF, n_chan, 'MHz'),
    }
    slice_info = (slice(None), slice(None), slice(c0, c0 + n_chan)) if c0 else None
    return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'source': 'T'}, units='counts',
                     slice_info=slice_info, parent_shape=(n_time, 1, c0 + n_chan) if c0 else None)


def _dedopp(drift_rates, n_chan=64):
    drift_rates = np.asarray(drift_rates, dtype='float64')
    return DataArray(
        np.zeros((len(drift_rates), 1, n_chan), dtype='float32'),
        ('drift_rate', 'beam_id', 'frequency'),
        {
            'drift_rate': ArrayBasedDimensionScale('drift_rate', drift_rates, 'Hz/s'),
            'beam_id': DimensionScale('beam_id', 0, 1, 1),
            'frequency': DimensionScale('frequency', FCH1, FOFF, n_chan, 'MHz'),
        },
        {'source': 'DD'},
    )


def _pixel_index(ax, x, y):
    """Return (row, col) of the image pixel containing plot point (x, y)."""
    im = ax.images[0]
    x0, x1, y0, y1 = im.get_extent()
    n_rows, n_cols = im.get_array().shape
    col = int(np.floor((x - x0) / (x1 - x0) * n_cols))
    row = int(np.floor((y - y1) / (y0 - y1) * n_rows))
    return row, col


@pytest.mark.parametrize('xaxis', ['channel', 'channel_offset', 'frequency', 'frequency_mhz'])
def test_hit_lands_in_its_own_pixel(xaxis):
    """A hit at channel N must be drawn at the centre of image column N (no half-pixel offset)."""
    c0, n_chan, chan = 1000, 64, 1020
    darr = _waterfall(n_chan=n_chan, c0=c0)
    fig, ax = imshow_waterfall(darr, xaxis=xaxis, yaxis='timestep')
    hit = pd.DataFrame({'channel_idx': [chan], 'f_start': [FCH1 + chan * FOFF], 'drift_rate': [0.0]})
    overlay_hits(hit, ax=ax)

    x_marker = ax.collections[0].get_offsets()[0][0]
    x0, x1 = ax.images[0].get_extent()[:2]
    col_width = (x1 - x0) / n_chan
    col = (x_marker - x0) / col_width
    assert np.isclose(col, chan - c0 + 0.5), f"{xaxis}: marker at column {col}"


def test_driftrate_rows_centred_and_driftidx_overlay_uses_plot_grid():
    dr = np.linspace(-1.0, 1.0, 21)
    darr = _dedopp(dr)
    fig, ax = imshow_dedopp(darr, xaxis='channel', yaxis='driftrate')
    # Row k is centred on dr[k]
    assert _pixel_index(ax, 10, dr[3])[0] == 3
    assert np.isclose(ax.images[0].get_extent()[3], dr[0] - 0.05)

    # driftidx: a hit's drift_rate is mapped onto *this* plot's drift grid, not the
    # driftrate_idx column (which indexes the pipeline's dedoppler, not a stamp's)
    fig, ax = imshow_dedopp(darr, xaxis='channel', yaxis='driftidx')
    hit = pd.DataFrame({'channel_idx': [10], 'f_start': [FCH1 + 10 * FOFF],
                        'drift_rate': [dr[15]], 'driftrate_idx': [999]})
    overlay_hits(hit, ax=ax)
    assert np.isclose(ax.collections[0].get_offsets()[0][1], 15.0)


def test_overlay_keeps_limits_and_batches_lines():
    darr = _waterfall(n_chan=128)
    fig, ax = imshow_waterfall(darr, xaxis='channel', yaxis='time_elapsed')
    lims = (ax.get_xlim(), ax.get_ylim())
    hits = pd.DataFrame({
        'channel_idx': np.arange(0, 5000, 10),     # most far outside the plotted 128 channels
        'f_start': FCH1 + np.arange(0, 5000, 10) * FOFF,
        'drift_rate': np.full(500, 0.01),
        'snr': np.linspace(10, 100, 500),
    })
    overlay_hits(hits, ax=ax)
    assert (ax.get_xlim(), ax.get_ylim()) == lims
    assert len(ax.lines) == 1   # all 500 drift paths in one artist

    overlay_hits(hits.iloc[:3], ax=ax, color_by='snr', annotate=True)
    assert len(ax.texts) == 3


def test_waterfall_drift_path_follows_signal():
    """Drift path drawn by overlay_hits must follow an injected drifting tone."""
    n_time, n_chan, chan0, drift_chans_per_step = 16, 128, 40, 2
    data = np.zeros((n_time, 1, n_chan), dtype='float32')
    for t in range(n_time):
        data[t, 0, chan0 + drift_chans_per_step * t] = 1.0
    darr = _waterfall(n_time=n_time, n_chan=n_chan, data=data)
    drift_rate = drift_chans_per_step * FOFF * 1e6 / TSAMP

    for xaxis, yaxis in (('channel', 'timestep'), ('frequency', 'time_elapsed'), ('frequency_mhz', 'timestep')):
        fig, ax = imshow_waterfall(darr, xaxis=xaxis, yaxis=yaxis)
        overlay_hits(pd.DataFrame({'channel_idx': [chan0], 'f_start': [FCH1 + chan0 * FOFF],
                                   'drift_rate': [drift_rate]}), ax=ax)
        xs, ys = ax.lines[0].get_data()
        # Line runs from t=0 (top) to end of observation; sample it at the centre of each row
        for t in range(n_time):
            y_t = ys[0] + (ys[1] - ys[0]) * (t + 0.5) / n_time
            x_t = xs[0] + (xs[1] - xs[0]) * (t + 0.5) / n_time
            row, col = _pixel_index(ax, x_t, y_t)
            assert (row, col) == (t, chan0 + drift_chans_per_step * t), (xaxis, yaxis, t)
        plt.close(fig)


def test_fbin_max_keeps_narrowband_signal_and_auto():
    n_chan = 3 * AUTO_FBIN_MAX_COLUMNS + 5
    data = np.zeros((4, 1, n_chan), dtype='float32')
    data[:, 0, 1001] = 100.0
    darr = _waterfall(n_time=4, n_chan=n_chan, data=data)

    fig, ax = imshow_waterfall(darr, xaxis='channel', fbin='auto')
    img = ax.images[0].get_array()
    assert img.shape[1] <= AUTO_FBIN_MAX_COLUMNS
    fbin = ax._hyperseti_plot_meta.fbin
    assert fbin == 4
    assert img.max() == 100.0 and np.argmax(img[0]) == 1001 // fbin
    assert tuple(ax.images[0].get_extent()[:2]) == (-0.5, (n_chan // fbin) * fbin - 0.5)

    fig, ax = imshow_waterfall(darr, xaxis='channel', fbin=8, fbin_func='mean', ax=plt.figure().gca())
    assert np.isclose(ax.images[0].get_array().max(), 100.0 / 8)
    with pytest.raises(ValueError):
        imshow_waterfall(darr, fbin=0)
    with pytest.raises(ValueError):
        imshow_waterfall(darr, fbin=2, fbin_func='median')


def test_clear_errors_for_wrong_axes_and_beam():
    with pytest.raises(ValueError, match="waterfall"):
        imshow_dedopp(_dedopp(np.linspace(-1, 1, 5)), yaxis='time_elapsed')
    with pytest.raises(ValueError, match="dedoppler"):
        imshow_waterfall(_waterfall(), yaxis='driftrate')
    with pytest.raises(IndexError, match="beam_id"):
        imshow_waterfall(_waterfall(), beam_id=3)
    # Overlaying in a mode that needs plot metadata onto plain axes
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="needs axes drawn by"):
        overlay_hits(_make_hits_df(), ax=ax, xaxis='frequency', yaxis='driftrate')
    # ...but plain MHz / drift-rate axes work
    overlay_hits(_make_hits_df(), ax=ax, xaxis='frequency_mhz', yaxis='driftrate')
    assert len(ax.collections) == 1


def test_show_spectrum_transform_and_title():
    data = np.random.default_rng(1).normal(10, 1, (8, 1, 64)).astype('float32')
    darr = _waterfall(n_time=8, n_chan=64, data=data)
    fig, ax = imshow_waterfall(darr, show_spectrum=True, title='stamp', transform=np.sqrt,
                               colorbar_label='power')
    sp_ax = ax._hyperseti_spectrum_ax
    fig.canvas.draw()
    # Spectrum panel sits directly above the image and has exactly its width
    assert np.allclose(sp_ax.get_position().x0, ax.get_position().x0)
    assert np.allclose(sp_ax.get_position().width, ax.get_position().width)
    assert sp_ax.get_title() == 'stamp'
    assert np.allclose(sp_ax.lines[0].get_ydata(), np.sqrt(data[:, 0]).mean(axis=0), rtol=1e-5)
    # Legacy apply_transform= keyword
    fig, ax = imshow_waterfall(darr, apply_transform=np.sqrt, show_colorbar=False)
    assert np.allclose(ax.images[0].get_array(), np.sqrt(data[:, 0]))


def test_plot_spectrum_and_overlay():
    data = np.ones((8, 1, 64), dtype='float32')
    data[:, 0, 20] = 5.0
    darr = _waterfall(n_time=8, n_chan=64, data=data)
    fig, ax = plot_spectrum(darr, xaxis='frequency_mhz', reduce='max')
    x, y = ax.lines[0].get_data()
    assert np.isclose(x[np.argmax(y)], FCH1 + 20 * FOFF)
    overlay_hits(pd.DataFrame({'f_start': [FCH1 + 20 * FOFF], 'drift_rate': [0.0]}), ax=ax, annotate=True)
    assert len(ax.collections) == 1 and len(ax.texts) == 1
    with pytest.raises(ValueError):
        plot_spectrum(darr, reduce='median')


def test_plot_hits():
    hits = _make_hits_df()
    fig, ax = plot_hits(hits, size_by='snr')
    assert len(ax.collections) == 1 and len(fig.axes) == 2   # scatter + colorbar
    fig, ax = plot_hits(hits.iloc[0:0])
    assert ax.texts[0].get_text() == "No hits"


def test_plot_meta_legacy_dict_access():
    fig, ax = imshow_waterfall(_waterfall(c0=100, n_chan=50), xaxis='frequency')
    meta = ax._hyperseti_plot_meta
    assert isinstance(meta, PlotAxes)
    assert meta['c0'] == 100 and meta['n_chan'] == 50 and meta['f_ref_mhz'] == meta.f_ref_mhz


def _cadence(tmp_path, fch1s=(1420.0, 1420.0, 1420.0, 1420.0)):
    arrays, scans = [], []
    t0 = 60000.0
    for idx, (is_on, fch1) in enumerate(zip((True, False, True, False), fch1s)):
        p = tmp_path / f"scan_{idx}.h5"
        _make_synthetic_h5(p, tstart=t0 + idx * (200.0 / 86400.0), fch1=fch1,
                           source="TARGET" if is_on else "OFF")
        ds = hyperseti.load_data(p)
        arrays.append(ds)
        hits = _make_hits_df().iloc[:1].copy() if is_on else _make_hits_df().iloc[0:0].copy()
        scans.append(Scan.from_data_array(hits, ds, is_on=is_on))
    events = pd.concat([
        scans[0].hits.assign(event_id=0, scan_idx=0),
        scans[2].hits.assign(event_id=0, scan_idx=2),
    ], ignore_index=True)
    return arrays, scans, events


def test_plot_event_shared_frequency_reference_and_clim(tmp_path):
    # Scan 1 has a different fch1, so per-panel band centres differ
    arrays, scans, events = _cadence(tmp_path, fch1s=(1420.0, 1420.0 + 7e-6, 1420.0, 1420.0))
    try:
        fig, axes = plot_event(events, scans, event_id=0, padding=32, data_arrays=arrays)
        refs = {ax._hyperseti_plot_meta.f_ref_mhz for ax in axes}
        assert refs == {float(events.iloc[0]['f_start'])}
        assert "Event 0" in fig._suptitle.get_text()
        # Matched ON hit starts at x=0 Hz offset
        assert np.isclose(axes[0].collections[0].get_offsets()[0][0], 0.0)

        fig, axes = plot_event(events, scans, event_id=0, padding=32, data_arrays=arrays, share_clim=True)
        clims = {ax.images[0].get_clim() for ax in axes}
        assert len(clims) == 1
        assert len(fig.axes) == len(axes) + 1   # one shared colorbar

        with pytest.raises(ValueError, match="data_arrays"):
            plot_event(events, scans, data_arrays=arrays[:2])
    finally:
        for ds in arrays:
            ds.close()


def test_plot_event_window_outside_band(tmp_path):
    # Scan 3 is tuned 1 MHz away: event window is outside its band
    arrays, scans, events = _cadence(tmp_path, fch1s=(1420.0, 1420.0, 1420.0, 1421.0))
    try:
        fig, axes = plot_event(events, scans, event_id=0, padding=32, data_arrays=arrays)
        assert len(axes[3].images) == 0
        assert "outside" in axes[3].texts[0].get_text()
    finally:
        for ds in arrays:
            ds.close()


def test_view_hit_dual_panels_share_channels(tmp_path):
    h5_path = tmp_path / "browser.h5"
    _make_synthetic_h5(h5_path)
    with hyperseti.load_data(h5_path) as ds:
        hb = HitBrowser(ds, _make_hits_df())
        fig, (ax1, ax2) = hb.view_hit(0, padding=32, plot='dual', show_summary=False)
        assert np.allclose(ax1.get_xlim(), ax2.get_xlim())
        assert ax1.images[0].get_array().shape[1] == ax2.images[0].get_array().shape[1]
        # Crop matches extract_hit(hit, padding)
        assert ax1.images[0].get_array().shape[1] == hb.extract_hit(0, padding=32).shape[2]

        with pytest.raises(ValueError, match="ax="):
            hb.view_hit(0, plot='dual', ax=ax1, show_summary=False)
        with pytest.raises(ValueError):
            hb.view_hit(0, plot='bogus')

        fig, axes = hb.view_hits(plot='dual', ncols=2, padding=16)
        assert axes.shape == (2, 4)
        assert not axes[1, 2].get_visible() and not axes[1, 3].get_visible()
        assert "#0" in axes[0, 0].get_title()

        fig, ax = hb.plot_hits()
        assert ax.get_title(loc='left') == 'SYNTH_SRC'


def test_overlay_show_extent():
    hit = pd.DataFrame({'channel_idx': [30], 'f_start': [FCH1 + 30 * FOFF], 'drift_rate': [0.0],
                        'extent_lower': [-4], 'extent_upper': [6]})
    fig, ax = imshow_dedopp(_dedopp(np.linspace(-1, 1, 5)), xaxis='channel')
    overlay_hits(hit, ax=ax, show_extent=True)
    xs = ax.lines[0].get_xdata()
    assert (xs[0], xs[1]) == (26.0, 36.0)

    fig, ax = imshow_waterfall(_waterfall(n_chan=64), xaxis='frequency_mhz', yaxis='time_elapsed')
    overlay_hits(hit, ax=ax, show_extent=True)
    band = ax.collections[-1].get_paths()[0].vertices
    assert np.isclose(band[:, 0].max() - band[:, 0].min(), 10 * abs(FOFF))


def test_plotting_extents_pcolormesh_and_overlays(tmp_path):
    from hyperseti.viz.plotting import _get_extent

    h5_path = tmp_path / "plot_obs.h5"
    _make_synthetic_h5(h5_path, foff=-1.5e-6)  # -1.5 Hz channels
    hits = _make_hits_df(foff=-1.5e-6)

    with hyperseti.load_data(h5_path) as ds:
        # Sub-2 Hz channel spacing must not collapse via integer floor division
        cut = ds.sel({"frequency": slice(100, 101)})
        ex_x0, ex_x1, ex_y0, ex_y1 = _get_extent(cut, "frequency", "timestep")
        assert np.isclose(abs(ex_x1 - ex_x0), 1.5)
        assert (ex_y0, ex_y1) == (16.0, 0.0)

        ex_c = _get_extent(cut, "channel", "time_elapsed")
        # Pixels are centred on their channel: channel 100 spans [99.5, 100.5)
        assert ex_c == (99.5, 100.5, 160.0, 0.0)

        ex_mhz = _get_extent(ds, "frequency_mhz", "timestep")
        assert np.isclose(ex_mhz[0], 1420.0)

        with pytest.raises(ValueError):
            _get_extent(ds, "bad_x", "timestep")
        with pytest.raises(ValueError):
            _get_extent(ds, "channel", "bad_y")

        # Waterfall with ax=, percentile=, log=True, and drift-path overlay
        fig, ax = plt.subplots()
        ret_fig, ret_ax = imshow_waterfall(
            ds, xaxis="frequency", yaxis="time_elapsed",
            ax=ax, percentile=(1, 99), log=True,
        )
        assert ret_fig is fig and ret_ax is ax
        overlay_hits(hits.iloc[0], ax=ax)
        assert len(ax.lines) == 1
        assert len(ax.collections) == 1
        plt.close(fig)

    # Stepped dedoppler array should trigger pcolormesh rendering cleanly
    dr_stepped = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
    dd_arr = DataArray(
        np.ones((len(dr_stepped), 1, 64), dtype="float32"),
        ("drift_rate", "beam_id", "frequency"),
        {
            "drift_rate": ArrayBasedDimensionScale("drift_rate", dr_stepped, "Hz/s"),
            "beam_id": DimensionScale("beam_id", 0, 1, 1),
            "frequency": DimensionScale("frequency", 1420.0, -1e-6, 64, "MHz"),
        },
        {"source": "STEPPED"},
    )
    fig, ax = plt.subplots()
    imshow_dedopp(dd_arr, xaxis="frequency_mhz", yaxis="driftrate", ax=ax)
    assert len(ax.collections) == 1  # QuadMesh from pcolormesh
    overlay_hits(hits.iloc[:1], ax=ax)
    assert len(ax.collections) == 2
    plt.close(fig)

    # Legacy pyplot colorbar workflow: imshow_dedopp(..., show_colorbar=False); plt.colorbar()
    fig_cb = plt.figure()
    plt.clf()
    imshow_dedopp(dd_arr, xaxis="channel", yaxis="driftrate", show_colorbar=False)
    cb = plt.colorbar()
    assert cb is not None
    plt.close(fig_cb)


def test_plot_event_cadence(tmp_path):
    arrays = []
    scans = []
    t0 = 60000.0
    for idx, is_on in enumerate((True, False, True, False)):
        p = tmp_path / f"scan_{idx}.h5"
        _make_synthetic_h5(p, tstart=t0 + idx * (200.0 / 86400.0), source="TARGET" if is_on else "OFF")
        ds = hyperseti.load_data(p)
        arrays.append(ds)
        hits = _make_hits_df().iloc[:1].copy() if is_on else _make_hits_df().iloc[0:0].copy()
        scans.append(Scan.from_data_array(hits, ds, is_on=is_on))

    events = pd.concat([
        scans[0].hits.assign(event_id=0, scan_idx=0, filename=scans[0].filename),
        scans[2].hits.assign(event_id=0, scan_idx=2, filename=scans[2].filename),
    ], ignore_index=True)

    try:
        fig, axes = plot_event(events, scans, event_id=0, padding=32, data_arrays=arrays)
        assert len(axes) == 4
        assert "ON [0]" in axes[0].get_title(loc="left")
        assert "OFF [1]" in axes[1].get_title(loc="left")
        plt.close(fig)

        # Also test loading via data_dir when data_arrays is not supplied
        fig2, axes2 = plot_event(events, scans, event_id=0, padding=32, data_dir=tmp_path)
        assert len(axes2) == 4
        plt.close(fig2)
    finally:
        for ds in arrays:
            ds.close()


def test_new_plotting_diagnostics_and_single_hit_log_color(tmp_path):
    from hyperseti.viz import (plot_cadence_diagnostics, plot_hit_summary, plot_screening_summary,
                               plot_waterfall_and_dedopp)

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


def test_waterfall_overlay_passes_through_pixel_centres():
    n_time, step = 8, 40
    fch1, foff, tsamp = 1000.0, -2.0e-6, 10.0
    data = np.random.default_rng(0).gamma(20, 5, (n_time, 1, 1024)).astype('float32')
    scales = {
        'time': TimeScale('time', 59000.0, tsamp, n_time, time_format='mjd'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', fch1, foff, 1024, units='MHz'),
    }
    ds = DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'source': 'src'}, units='counts')
    hits = pd.DataFrame({
        'snr': [20.0], 'f_start': [fch1 + 300 * foff], 'drift_rate': [step * foff * 1e6 / tsamp],
        'channel_idx': [300], 'gulp_channel_idx': [300], 'beam_idx': [0],
        'extent_lower': [-2], 'extent_upper': [2],
    })
    _, ax = imshow_waterfall(ds, xaxis='channel', yaxis='timestep')
    overlay_hits(hits, ax=ax, show_extent=True)
    x, y = ax.lines[0].get_data()
    rows = np.arange(n_time)
    np.testing.assert_allclose(np.interp(rows + 0.5, y[:2], x[:2]), 300 + step * rows)
    corners = ax.collections[-1].get_paths()[0].vertices[:4, 0]
    np.testing.assert_allclose(corners, [x[0] - 2, x[0] + 2, x[1] + 2, x[1] - 2])


def test_no_figure_left_open_on_bad_arguments():
    from hyperseti.viz import plot_cadence_diagnostics

    hits = pd.DataFrame({'snr': [20.0], 'f_start': [1000.0], 'drift_rate': [0.0],
                         'channel_idx': [10], 'gulp_channel_idx': [10], 'beam_idx': [0]})
    with pytest.raises(ValueError, match='missing required columns'):
        plot_cadence_diagnostics(hits)
    with pytest.raises(ValueError, match='plot arg'):
        HitBrowser(_waterfall(n_chan=64), hits).view_hits(plot='bad')
    assert plt.get_fignums() == []


def test_plot_hit_summary_without_snr_column():
    from hyperseti.viz import plot_hit_summary

    hits = pd.DataFrame({'f_start': [1420.1, 1420.2], 'drift_rate': [0.1, -0.2]})
    fig, _ = plot_hit_summary(hits)
    plt.close(fig)


def test_plotting_edge_cases():
    from hyperseti.viz import plot_cadence_diagnostics, plot_screening_summary

    def _wf(n_time=8, n_beam=1, n_chan=128, seed=0):
        rng = np.random.default_rng(seed)
        data = rng.normal(100.0, 5.0, size=(n_time, n_beam, n_chan)).astype('float32')
        scales = {
            'time': TimeScale('time', 60000.0, 10.0, n_time, time_format='mjd', time_delta_format='sec'),
            'beam_id': DimensionScale('beam_id', 0, 1, n_beam, units=''),
            'frequency': DimensionScale('frequency', 1420.0, -0.001, n_chan, units='MHz'),
        }
        return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'source': 'TEST'}, units='counts')

    empty_scr = pd.DataFrame(columns=['f_start', 'drift_rate', 'screen_pass', 'screen_flags'])
    fig, _ = plot_screening_summary(empty_scr, title='Empty Screen')
    assert fig._suptitle is not None and fig._suptitle.get_text() == 'Empty Screen'
    plt.close(fig)

    fig, _ = plot_cadence_diagnostics(pd.DataFrame(), title='Empty Cadence')
    assert fig._suptitle is not None and fig._suptitle.get_text() == 'Empty Cadence'
    plt.close(fig)

    with pytest.raises(ValueError):
        plot_cadence_diagnostics(pd.DataFrame({'f_start': [1420.0], 'drift_rate': [0.1]}))

    ds0 = _wf(n_time=8, n_beam=2, n_chan=128, seed=1)
    ds1 = _wf(n_time=8, n_beam=2, n_chan=128, seed=2)
    s0 = Scan.from_data_array(pd.DataFrame({'f_start': [1419.95], 'drift_rate': [0.0], 'snr': [30.0], 'beam_idx': [1]}), ds0, True)
    s1 = Scan.from_data_array(pd.DataFrame(columns=['f_start', 'drift_rate', 'snr', 'beam_idx']), ds1, False)
    ev = pd.DataFrame({'event_id': [0], 'scan_idx': [0], 'f_start': [1419.95], 'drift_rate': [0.0], 'snr': [30.0], 'beam_idx': [1]})
    fig, axes = plot_event(ev, [s0, s1], data_arrays=[ds0, ds1], padding=16, share_clim=True,
                           apply_transform=lambda x: x, overlay_all_hits=True)
    assert len(axes) == 2
    plt.close(fig)

    fig, ax = plot_spectrum(ds0, figsize=(6, 3))
    plt.close(fig)
