"""2D spectral/dedoppler plots, 1D spectra, hit overlays, and cadence event waterfalls."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..core.data_array import DataArray
from ..utils.lazy import pyplot as plt   # imported on first use
from ..utils.stats import MAD_TO_STD
from ._axes import (DRIFT_YAXES, TIME_YAXES, VALID_XAXES, VALID_YAXES, _finish_figure, _get_ax, _has_extent,
                    _hit_column, _hit_extent_x, _hit_x, _is_uniform, _note, _plot_axes, _prepare_image,
                    _raw_plot_axes, _resolve_fbin)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..cadence import Scan


def _imshow(data_array: DataArray, xaxis: str, yaxis: str, *,
            show_labels: bool = True, show_colorbar: bool = True,
            beam_id: int = 0, ax=None, figsize=None, percentile=None, log: bool = False,
            transform=None, fbin=None, fbin_func: str = 'max', f_ref: float = None,
            show_spectrum: bool = False, colorbar_label: str = None, title: str = None,
            **kwargs):
    """Generalised 2D spectral/dedoppler plotting function.

    Args:
        data_array (DataArray): DataArray to plot, with dims (time | drift_rate, beam_id, frequency).
        xaxis (str): 'channel', 'channel_offset', 'frequency' (Hz offset from f_ref), or 'frequency_mhz'.
        yaxis (str): 'driftrate', 'driftidx' (dedoppler), or 'timestep', 'time_elapsed' (waterfall).
        show_labels (bool): Show labels on axes.
        show_colorbar (bool): Show colorbar.
        beam_id (int): Which beam to plot.
        ax (matplotlib.axes.Axes): Target axes (defaults to current axes).
        figsize (tuple): Optional figure size when creating a new figure (``ax=None``).
        percentile (tuple): Optional (p_lo, p_hi) percentiles for vmin/vmax clipping.
        log (bool): Apply safe log10 intensity scaling before plotting.
        transform (callable): Optional function applied to the 2D data before plotting
            (takes precedence over log). `apply_transform=` is accepted as an alias.
        fbin (int or 'auto'): Combine this many adjacent channels into one pixel. 'auto'
            picks the smallest factor giving at most AUTO_FBIN_MAX_COLUMNS pixels.
        fbin_func (str): How to combine binned channels: 'max' (default; keeps narrowband
            signals visible), 'mean', 'min' or 'sum'.
        f_ref (float): Reference frequency in MHz for xaxis='frequency' (default: band centre).
        show_spectrum (bool): Add a panel above the image showing the mean over rows
            (time-integrated spectrum for waterfalls; mean over drift rates for dedoppler).
        colorbar_label (str): Colorbar label (default: data units, if known).
        title (str): Optional axes title.
        ``**kwargs``: Passed to imshow (or pcolormesh), e.g. cmap, vmin, vmax.

    Returns:
        (fig, ax): Matplotlib figure and axes.
    """
    if 'apply_transform' in kwargs:
        transform = kwargs.pop('apply_transform')
    pa = _plot_axes(data_array, xaxis, yaxis, fbin=fbin, f_ref=f_ref)
    if ax is None and figsize is not None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig, ax = _get_ax(ax)

    data = _prepare_image(data_array, beam_id, pa.fbin, fbin_func, transform, log)

    if percentile is not None:
        p_lo, p_hi = np.nanpercentile(data, percentile)
        kwargs.setdefault('vmin', float(p_lo))
        kwargs.setdefault('vmax', float(p_hi))

    extent = pa.extent
    if yaxis == 'driftrate' and not _is_uniform(pa.drift_rates):
        # Stepped drift plan: rows are not evenly spaced, so imshow would misplace them
        aspect = kwargs.pop('aspect', None)
        mesh_kwargs = {k: v for k, v in kwargs.items() if k not in ('interpolation', 'origin')}
        im = ax.pcolormesh(pa.x_edges, pa.y_edges, data, shading='flat', **mesh_kwargs)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        if aspect is not None:
            ax.set_aspect(aspect)
    else:
        kwargs.setdefault('aspect', 'auto')
        kwargs.setdefault('interpolation', 'nearest')
        im = ax.imshow(data, extent=extent, **kwargs)

    # Register image with pyplot so legacy plt.colorbar() / plt.clim() calls work
    if plt.get_fignums() and fig is plt.gcf() and ax is fig.gca():
        plt.sci(im)

    ax._hyperseti_plot_meta = pa

    if show_spectrum or show_colorbar:
        _attach_side_panels(ax, im, data, pa, show_spectrum, show_colorbar,
                            colorbar_label if colorbar_label is not None else data_array.units,
                            show_labels)

    if show_labels:
        ax.set_xlabel(pa.xlabel)
        ax.set_ylabel(pa.ylabel)
    if title is not None:
        (ax._hyperseti_spectrum_ax if show_spectrum else ax).set_title(title)

    return fig, ax


def _attach_side_panels(ax, im, data, pa, show_spectrum, show_colorbar, cbar_label, show_labels):
    """Attach a colorbar (right) and/or a row-integrated spectrum (top) to an image axes."""
    if not show_spectrum:
        cb = ax.figure.colorbar(im, ax=ax)
        if cbar_label:
            cb.set_label(str(cbar_label))
        return

    # Spectrum and colorbar both come from an axes divider, so the spectrum
    # stays exactly as wide as the image even with a colorbar attached
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax)
    sp_ax = divider.append_axes('top', size='30%', pad=0.05, sharex=ax)
    x_centres = 0.5 * (pa.x_edges[:-1] + pa.x_edges[1:])
    with np.errstate(all='ignore'):
        spec = np.nanmean(data, axis=0)
    sp_ax.plot(x_centres, spec, color='k', lw=0.8, drawstyle='steps-mid')
    sp_ax.tick_params(labelbottom=False)
    sp_ax.margins(x=0)
    if show_labels:
        sp_ax.set_ylabel("Mean")
    ax._hyperseti_spectrum_ax = sp_ax

    if show_colorbar:
        cax = divider.append_axes('right', size='3%', pad=0.08)
        cb = ax.figure.colorbar(im, cax=cax)
        if cbar_label:
            cb.set_label(str(cbar_label))


def imshow_dedopp(data_array: DataArray, xaxis: str = 'channel', yaxis: str = 'driftrate',
                  **kwargs) -> tuple[Figure, Axes]:
    """Plot a dedoppler DataArray (drift rate vs frequency).

    Uses imshow, or pcolormesh when the drift plan is not evenly spaced. See `_imshow` for
    keyword arguments (ax, beam_id, percentile, log, fbin, f_ref, show_spectrum, ...).

    Args:
        data_array (DataArray): Dedoppler array (drift_rate, beam_id, frequency).
        xaxis (str): 'channel', 'channel_offset', 'frequency' (Hz offset from f_ref), or
            'frequency_mhz'.
        yaxis (str): 'driftrate' (Hz/s) or 'driftidx' (drift trial index).
        ``**kwargs``: Passed to `_imshow`.

    Returns:
        (fig, ax): Matplotlib figure and axes.
    """
    return _imshow(data_array, xaxis, yaxis, **kwargs)


def imshow_waterfall(data_array: DataArray, xaxis: str = 'channel', yaxis: str = 'timestep',
                     **kwargs) -> tuple[Figure, Axes]:
    """Plot a waterfall DataArray (time vs frequency).

    See `_imshow` for keyword arguments (ax, beam_id, percentile, log, fbin, f_ref,
    show_spectrum, ...).

    Args:
        data_array (DataArray): Waterfall array (time, beam_id, frequency).
        xaxis (str): 'channel', 'channel_offset', 'frequency' (Hz offset from f_ref), or
            'frequency_mhz'.
        yaxis (str): 'timestep' or 'time_elapsed' (s).
        ``**kwargs``: Passed to `_imshow`.

    Returns:
        (fig, ax): Matplotlib figure and axes.
    """
    return _imshow(data_array, xaxis, yaxis, **kwargs)


def plot_spectrum(data_array: DataArray, xaxis: str = 'channel', beam_id: int = 0,
                  reduce: str = 'mean', ax: Axes | None = None, fbin: int | str | None = None,
                  fbin_func: str = 'max', f_ref: float | None = None, log: bool = False,
                  show_labels: bool = True, figsize: tuple[float, float] | None = None,
                  **kwargs) -> tuple[Figure, Axes]:
    """Plot a 1D spectrum: a waterfall or dedoppler DataArray reduced over its first axis.

    Args:
        data_array (DataArray): Waterfall (time, beam, frequency) or dedoppler array.
        xaxis (str): x-axis mode, as for imshow_waterfall.
        beam_id (int): Beam to plot.
        reduce (str): 'mean' (time-integrated spectrum), 'max' (e.g. peak S/N over drift
            rates for a dedoppler array), 'sum' or 'std'.
        ax (Axes): Target axes (default: current axes).
        fbin, fbin_func, f_ref: As for imshow_waterfall.
        log (bool): Plot the y-axis on a log scale.
        show_labels (bool): Label the axes.
        figsize (tuple): Optional figure size when creating a new figure (``ax=None``).
        ``**kwargs``: Passed to ax.plot.

    Returns:
        (fig, ax): Matplotlib figure and axes. hits can be added with overlay_hits(), which
        draws vertical lines at hit frequencies.
    """
    if 'time' in data_array.dims:
        yaxis = 'timestep'
    elif 'drift_rate' in data_array.dims:
        yaxis = 'driftidx'
    else:
        raise ValueError(f"plot_spectrum expects a 'time' or 'drift_rate' dimension, got dims={data_array.dims}")
    pa = _plot_axes(data_array, xaxis, yaxis, fbin=fbin, f_ref=f_ref)
    pa.yaxis = 'spectrum'
    if ax is None and figsize is not None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig, ax = _get_ax(ax)

    reducers = {'mean': np.nanmean, 'max': np.nanmax, 'sum': np.nansum, 'std': np.nanstd}
    if reduce not in reducers:
        raise ValueError(f"reduce must be one of {tuple(reducers)}, got '{reduce}'")
    data = _prepare_image(data_array, beam_id, pa.fbin, fbin_func, None, False)
    with np.errstate(all='ignore'):
        spec = reducers[reduce](data, axis=0)

    x_centres = 0.5 * (pa.x_edges[:-1] + pa.x_edges[1:])
    kwargs.setdefault('lw', 0.8)
    kwargs.setdefault('drawstyle', 'steps-mid')
    ax.plot(x_centres, spec, **kwargs)
    ax.set_xlim(pa.x_edges[0], pa.x_edges[-1])
    if log:
        ax.set_yscale('log')
    ax._hyperseti_plot_meta = pa
    if show_labels:
        ax.set_xlabel(pa.xlabel)
        units = f" ({data_array.units})" if data_array.units else ""
        ax.set_ylabel(f"{reduce.capitalize()} over {data_array.dims[0].replace('_', ' ')}{units}")
    return fig, ax


def overlay_hits(hits: pd.DataFrame | pd.Series | None, xaxis: str | None = None,
                 yaxis: str | None = None, marker: str = 'x', c: str = 'red', ax: Axes | None = None,
                 linestyle: str = '--', linewidth: float = 1.5,
                 alpha: float = 0.85, color_by: str | None = None, cmap: str = 'plasma',
                 annotate: bool = False, keep_limits: bool = True, show_extent: bool = False,
                 **kwargs) -> Axes:
    """Overlay hits on a dedoppler, waterfall or spectrum plot.

    On a dedoppler plot (yaxis 'driftrate' or 'driftidx') each hit is a marker at its
    (frequency, drift rate). On a waterfall ('timestep' or 'time_elapsed') each hit is its
    drift path across the plotted observation, with a marker at its frequency in the first
    time step. On a plot_spectrum plot each hit is a vertical line.

    Args:
        hits (pd.DataFrame or pd.Series): Hits, with f_start, drift_rate and (optionally)
            channel_idx columns. A Series is treated as one hit.
        xaxis, yaxis (str): Plot axis modes. Default: those of the plot on ax.
        marker (str): Marker style for dedoppler plots and drift-path start points.
        c (str): Colour (ignored when color_by is given).
        ax (Axes): Target axes (default: current axes).
        linestyle, linewidth (str, float): Drift-path line style.
        alpha (float): Opacity.
        color_by (str): Hit table column to colour hits by, e.g. 'snr'.
        cmap (str): Colormap for color_by.
        annotate (bool): Label each hit with its hit table index.
        keep_limits (bool): Keep the axes limits of the existing plot, so hits outside the
            plotted range do not zoom the plot out.
        show_extent (bool): Also draw each hit's signal extent (extent_lower / extent_upper
            channels): a bar on dedoppler plots, a shaded band along the drift path on
            waterfalls. Useful for wide (large boxcar) hits.
        ``**kwargs``: Passed to scatter (dedoppler) or plot (waterfall).

    Returns:
        Axes: The axes drawn on.

    Raises:
        ValueError: If an axis mode is unknown, or a waterfall overlay has no
            observation length.
    """
    ax = plt.gca() if ax is None else ax
    if hits is None or len(hits) == 0:
        return ax
    if isinstance(hits, pd.Series):
        hits = hits.to_frame().T.infer_objects()

    pa = getattr(ax, '_hyperseti_plot_meta', None)
    if isinstance(pa, dict):   # Meta written by an older hyperseti
        pa = None
    xaxis = xaxis or (pa.xaxis if pa is not None else 'channel')
    yaxis = yaxis or (pa.yaxis if pa is not None else 'driftrate')
    if xaxis not in VALID_XAXES:
        raise ValueError(f"Unknown xaxis '{xaxis}': expected one of {VALID_XAXES}")
    if yaxis not in VALID_YAXES + ('spectrum',):
        raise ValueError(f"Unknown yaxis '{yaxis}': expected one of {VALID_YAXES}")
    if pa is None:
        pa = _raw_plot_axes(hits, xaxis, yaxis)

    limits = (ax.get_xlim(), ax.get_ylim()) if (keep_limits and ax.has_data()) else None

    colors = c
    norm = None
    if color_by is not None:
        from matplotlib.colors import Normalize
        values = _hit_column(hits, color_by)
        finite_v = values[np.isfinite(values)]
        if finite_v.size == 0:
            vmin, vmax = 0.0, 1.0
        else:
            vmin, vmax = float(np.min(finite_v)), float(np.max(finite_v))
            if vmin == vmax:
                vmin, vmax = vmin - 0.5, vmax + 0.5
        norm = Normalize(vmin, vmax)
        colors = plt.get_cmap(cmap)(norm(values))

    x0 = _hit_x(hits, pa, xaxis)      # at the centre of the first time step

    if yaxis in DRIFT_YAXES:
        if yaxis == 'driftidx' and pa.drift_rates is None:
            y = _hit_column(hits, 'driftrate_idx')
        else:
            y = pa.drift_to_y(_hit_column(hits, 'drift_rate'), yaxis)
        ax.scatter(x=x0, y=y, marker=marker, c=colors, alpha=alpha, **kwargs)
        label_xy = (x0, y)
        if show_extent and _has_extent(hits):
            xl, xu = _hit_extent_x(hits, pa, xaxis, 0.0)
            n = len(hits)
            ax.plot(np.column_stack([xl, xu, np.full(n, np.nan)]).ravel(),
                    np.column_stack([y, y, np.full(n, np.nan)]).ravel(),
                    color=c if color_by is None else 'k', lw=1.0, alpha=alpha * 0.8,
                    solid_capstyle='butt')

    elif yaxis in TIME_YAXES:
        if pa.duration is not None:
            duration = pa.duration
        elif 'duration' in hits.columns:
            duration = float(hits['duration'].iloc[0])
        else:
            raise ValueError("overlay_hits: cannot draw drift paths without the observation length")
        # f_start applies to the centre of the first row, half a time step below the top edge
        t_top = -0.5 * (pa.tsamp or 0.0)
        t_bottom = duration + t_top
        x_top, x_bottom = _hit_x(hits, pa, xaxis, t_top), _hit_x(hits, pa, xaxis, t_bottom)
        y0, y1 = pa.time_to_y(0.0, yaxis), pa.time_to_y(duration, yaxis)
        y_marker = np.full(len(hits), pa.time_to_y(-t_top, yaxis))

        if color_by is None:
            # One Line2D for all hits (NaN-separated segments) keeps large overlays fast
            n = len(hits)
            xs = np.column_stack([x_top, x_bottom, np.full(n, np.nan)]).ravel()
            ys = np.tile([y0, y1, np.nan], n)
            ax.plot(xs, ys, linestyle=linestyle, color=c, linewidth=linewidth, alpha=alpha, **kwargs)
        else:
            from matplotlib.collections import LineCollection
            segs = np.stack([np.column_stack([x_top, np.full(len(hits), y0)]),
                             np.column_stack([x_bottom, np.full(len(hits), y1)])], axis=1)
            ax.add_collection(LineCollection(segs, colors=colors, linestyles=linestyle,
                                             linewidths=linewidth, alpha=alpha, **kwargs))
        ax.scatter(x=x0, y=y_marker, marker=marker, c=colors, alpha=alpha, clip_on=False)
        label_xy = (x0, y_marker)
        if show_extent and _has_extent(hits):
            from matplotlib.collections import PolyCollection
            xl0, xu0 = _hit_extent_x(hits, pa, xaxis, t_top)
            xl1, xu1 = _hit_extent_x(hits, pa, xaxis, t_bottom)
            polys = [[(a, y0), (b, y0), (d, y1), (e, y1)] for a, b, d, e in zip(xl0, xu0, xu1, xl1)]
            ax.add_collection(PolyCollection(polys, facecolors=colors if color_by else c,
                                             edgecolors='none', alpha=0.2))

    else:  # spectrum
        ax.vlines(x0, 0, 1, transform=ax.get_xaxis_transform(), colors=colors,
                  linestyles=linestyle, linewidths=linewidth, alpha=alpha, **kwargs)
        label_xy = (x0, np.full(len(hits), 0.97))

    if annotate:
        for label, xi, yi in zip(hits.index, *label_xy):
            if yaxis == 'spectrum':
                ax.annotate(str(label), (xi, yi), xycoords=ax.get_xaxis_transform(),
                            fontsize=8, color='k', ha='left', va='top')
            else:
                ax.annotate(str(label), (xi, yi), xytext=(3, 3), textcoords='offset points',
                            fontsize=8, color=c if color_by is None else 'k')

    if limits is not None:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
    return ax


def _event_window(ev: pd.DataFrame, scans: list, padding: int):
    """Return (f_ref, drift, t0_mjd, f_lo, f_hi): reference hit and frequency window for an event."""
    ref_row = ev.iloc[0]
    ref_scan_idx = int(ref_row['scan_idx']) if 'scan_idx' in ev.columns else 0
    ref_scan = scans[ref_scan_idx]
    f0_ref = float(ref_row['f_start'])
    drift_ref = float(ref_row['drift_rate'])
    t0_ref = ref_scan.tstart

    # Frequency bounds spanning the drift path across all scans in the cadence
    f_vals = []
    for scan in scans:
        dt_start = (scan.tstart - t0_ref) * 86400.0
        f_vals.append(f0_ref + drift_ref * dt_start / 1e6)
        f_vals.append(f0_ref + drift_ref * (dt_start + scan.duration) / 1e6)
    pad_mhz = padding * abs(ref_scan.foff)
    return f0_ref, drift_ref, t0_ref, min(f_vals) - pad_mhz, max(f_vals) + pad_mhz


def _normalize_cutout_snr(cutout: DataArray, beam_id: int) -> DataArray:
    """Normalize a 2D/3D waterfall cutout robustly to per-sample S/N units (median / MAD)."""
    arr = np.asarray(cutout.data, dtype='float32').copy()
    sub = arr[:, beam_id, :] if arr.ndim == 3 else arr
    finite = sub[np.isfinite(sub)]
    if finite.size == 0:
        return cutout
    med = float(np.median(finite))
    mad = MAD_TO_STD * float(np.median(np.abs(finite - med)))
    spread = mad if mad > 0 else float(np.std(finite))
    if spread > 0:
        sub = (sub - med) / spread
        if arr.ndim == 3:
            arr[:, beam_id, :] = sub
        else:
            arr = sub
        cutout.data = arr
        cutout.units = 'S/N'
    return cutout


def _read_event_cutout(scan: Scan, f_lo: float, f_hi: float, data_dir: str | os.PathLike | None,
                       data_array: DataArray | None) -> DataArray | None:
    """Read a scan's channels between f_lo and f_hi (MHz) into memory; None if outside its band."""
    i_a = int(round((f_lo - scan.fch1) / scan.foff))
    i_b = int(round((f_hi - scan.fch1) / scan.foff))
    chan_lo = max(0, min(i_a, i_b))
    chan_hi = min(scan.n_chan, max(i_a, i_b) + 1)
    if chan_hi <= chan_lo:
        return None

    from ..io.load_data import load_data
    ds = data_array if data_array is not None else load_data(scan.resolve_path(data_dir))
    try:
        cutout = ds.sel({'frequency': slice(chan_lo, chan_hi)}, space='cpu')
        cutout.data = np.array(cutout.data)   # Own the data, so the file can be closed
    finally:
        if data_array is None:
            ds.close()
    return cutout


def _shared_clim(cutouts: list[DataArray | None], beam_ids: list[int], percentile: tuple[float, float],
                 plot_kwargs: dict) -> tuple[float, float] | None:
    """Colour limits (vmin, vmax) from the percentiles of all cutouts together, as plotted."""
    transform = plot_kwargs.get('transform', plot_kwargs.get('apply_transform'))
    images = [
        _prepare_image(
            cutout, beam_id, _resolve_fbin(plot_kwargs.get('fbin'), cutout.shape[-1]),
            plot_kwargs.get('fbin_func', 'max'), transform, plot_kwargs.get('log', False),
        ).ravel()
        for cutout, beam_id in zip(cutouts, beam_ids) if cutout is not None
    ]
    if not images:
        return None
    lo, hi = np.nanpercentile(np.concatenate(images), percentile)
    return float(lo), float(hi)


def _event_panel_title(idx: int, scan: Scan, matched_hit: pd.Series | None, t0_mjd: float) -> str:
    """Title of one plot_event panel: ON/OFF, source, time since the first scan, matched hit."""
    title = f"{'ON' if scan.is_on else 'OFF'} [{idx}] {scan.source} (+{(scan.tstart - t0_mjd) * 86400.0:.0f} s)"
    if matched_hit is not None and 'snr' in matched_hit.index and 'drift_rate' in matched_hit.index:
        title += f" | SNR={float(matched_hit['snr']):.1f}, dr={float(matched_hit['drift_rate']):.3f} Hz/s"
    return title


def plot_event(events: pd.DataFrame, scans: list[Scan], event_id: int = 0,
               padding: int = 128, data_arrays: list[DataArray] | None = None,
               data_dir: str | os.PathLike | None = None, xaxis: str = 'frequency',
               yaxis: str = 'time_elapsed', overlay_hit: bool = True,
               overlay_all_hits: bool = False, normalize: bool = True,
               percentile: tuple[float, float] | None = (1, 99.5),
               figsize: tuple[float, float] | None = None, share_clim: bool = False,
               title: str | None = None, **kwargs) -> tuple[Figure, np.ndarray]:
    """Plot stacked ON/OFF cadence waterfalls for a candidate event.

    Every panel shows the same frequency window (wide enough to cover the event's drift
    across the whole cadence), so the panels share an x-axis. With xaxis='frequency' the
    x-axis is the offset from the event's start frequency in the reference scan.

    Args:
        events (pd.DataFrame): Event table returned by find_events / find_et_cadence.
        scans (list of Scan): Cadence scans in time order.
        event_id (int): Event ID to plot (ignored if 'event_id' not in events.columns).
        padding (int): Extra frequency channels on either side of the drift span.
        data_arrays (list of DataArray): Optional preloaded DataArrays aligned with scans.
        data_dir (str or Path): Optional directory to look up scan filenames when moved.
        xaxis (str): Waterfall x-axis mode (default 'frequency').
        yaxis (str): Waterfall y-axis mode (default 'time_elapsed').
        overlay_hit (bool): Overlay matched hits (red) and the event's extrapolated
            drift path in scans without a matched hit (white dotted).
        overlay_all_hits (bool): Also overlay all other scan hits falling in the window.
        normalize (bool): Robustly normalize each scan cutout to S/N units (median/MAD)
            so scans with different raw power levels compare cleanly under ``share_clim``.
        percentile (tuple): Optional (p_lo, p_hi) contrast percentile clipping.
        figsize (tuple): Figure size (defaults to ``(9, max(3.0, 1.9 * n_scans))``).
        share_clim (bool): Use one colour scale (set from all panels) and one colorbar,
            so brightness can be compared between scans.
        title (str): Optional figure title (default: event ID, frequency and drift rate).
        ``**kwargs``: Passed to imshow_waterfall (e.g. cmap, log, fbin).

    Returns:
        (fig, axes): Matplotlib figure and array of axes.

    Raises:
        ValueError: If scans or events are empty, data_arrays does not match scans, or
            event_id is not found.
    """
    if len(scans) == 0:
        raise ValueError("plot_event: scans list is empty")
    if events is None or len(events) == 0:
        raise ValueError("plot_event: events table is empty")
    if data_arrays is not None and len(data_arrays) != len(scans):
        raise ValueError(f"plot_event: got {len(data_arrays)} data_arrays for {len(scans)} scans")

    if 'event_id' in events.columns:
        ev = events[events['event_id'] == event_id]
        if len(ev) == 0:
            raise ValueError(f"plot_event: event_id={event_id} not found in events")
    else:
        ev = events

    f0_ref, drift_ref, t0_ref, f_win_lo, f_win_hi = _event_window(ev, scans, padding)

    matched_by_scan = {}
    if 'scan_idx' in ev.columns:
        for _, r in ev.sort_values('snr' if 'snr' in ev.columns else 'f_start').iterrows():
            matched_by_scan[int(r['scan_idx'])] = r  # highest S/N hit per scan wins

    n_scans = len(scans)
    if figsize is None:
        figsize = (9, max(3.0, 1.9 * n_scans))
    fig, axes = plt.subplots(n_scans, 1, figsize=figsize, sharex=True, squeeze=False)
    axes = axes[:, 0]

    default_beam = int(ev.iloc[0]['beam_idx']) if ('beam_idx' in ev.columns and pd.notna(ev.iloc[0]['beam_idx'])) else 0
    beam_ids = [
        int(matched_by_scan[i]['beam_idx'])
        if (i in matched_by_scan and 'beam_idx' in matched_by_scan[i].index and pd.notna(matched_by_scan[i]['beam_idx']))
        else default_beam
        for i in range(n_scans)
    ]

    # Read all cutouts first, so share_clim can set one colour scale before drawing
    cutouts = []
    for idx, scan in enumerate(scans):
        cutout = _read_event_cutout(scan, f_win_lo, f_win_hi, data_dir,
                                    data_array=None if data_arrays is None else data_arrays[idx])
        if cutout is not None:
            if idx not in matched_by_scan and cutout.data.ndim == 3 and beam_ids[idx] >= cutout.shape[1]:
                beam_ids[idx] = 0
            if normalize:
                cutout = _normalize_cutout_snr(cutout, beam_ids[idx])
        cutouts.append(cutout)

    show_colorbar = kwargs.pop('show_colorbar', True)
    if share_clim and percentile is not None:
        clim = _shared_clim(cutouts, beam_ids, percentile, kwargs)
        if clim is not None:
            kwargs.setdefault('vmin', clim[0])
            kwargs.setdefault('vmax', clim[1])
        percentile = None

    im = None
    t_cadence0 = scans[0].tstart
    for idx, (scan, cutout) in enumerate(zip(scans, cutouts)):
        ax = axes[idx]
        ax.set_title(_event_panel_title(idx, scan, matched_by_scan.get(idx), t_cadence0),
                     loc='left', fontsize=9.5)
        if cutout is None:
            _note(ax, "Event frequency outside this scan's band")
            continue

        imshow_waterfall(
            cutout, xaxis=xaxis, yaxis=yaxis, ax=ax, beam_id=beam_ids[idx],
            percentile=percentile, f_ref=f0_ref, show_labels=True,
            show_colorbar=show_colorbar and not share_clim, **kwargs,
        )
        im = ax.images[-1] if ax.images else (ax.collections[-1] if ax.collections else im)
        if idx != n_scans - 1:
            ax.set_xlabel("")

        if overlay_all_hits and scan.hits is not None and len(scan.hits):
            in_win = scan.hits[(scan.hits['f_start'] >= f_win_lo) & (scan.hits['f_start'] <= f_win_hi)]
            if 'beam_idx' in in_win.columns:
                in_win = in_win[in_win['beam_idx'] == beam_ids[idx]]
            if len(in_win):
                overlay_hits(in_win, ax=ax, c='cyan', marker='o', linestyle=':', alpha=0.55)

        if overlay_hit:
            if idx in matched_by_scan:
                overlay_hits(matched_by_scan[idx], ax=ax, c='red', linestyle='--', alpha=0.9)
            else:
                dt_s = (scan.tstart - t0_ref) * 86400.0
                f_s = f0_ref + drift_ref * dt_s / 1e6
                extrap = pd.DataFrame({
                    'f_start': [f_s],
                    'drift_rate': [drift_ref],
                    'channel_idx': [(f_s - scan.fch1) / scan.foff],
                })
                overlay_hits(extrap, ax=ax, c='white', linestyle=':', alpha=0.65)

    if title is None:
        title = f"Event {event_id}: {f0_ref:.6f} MHz, {drift_ref:.4f} Hz/s"
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if share_clim and show_colorbar and im is not None:
        fig.colorbar(im, ax=list(axes), shrink=0.9, pad=0.02, aspect=50,
                     label='S/N' if normalize else '')
    return fig, axes


def plot_waterfall_and_dedopp(waterfall: DataArray, dedopp: DataArray, ddsk: DataArray | None = None,
                              hits: pd.DataFrame | pd.Series | None = None, beam_id: int = 0,
                              xaxis: str = 'frequency', yaxis: str = 'time_elapsed',
                              overlay_hit: bool = True, figsize: tuple[float, float] | None = None,
                              title: str | None = None, **kwargs) -> tuple[Figure, tuple[Axes, ...]]:
    """Plot aligned waterfall and dedoppler (and optional DDSK) panels side by side.

    Args:
        waterfall (DataArray): Waterfall DataArray ``(time, beam_id, frequency)``.
        dedopp (DataArray): Dedoppler DataArray ``(drift_rate, beam_id, frequency)``.
        ddsk (DataArray, optional): Dedoppler SK DataArray ``(drift_rate, beam_id, frequency)``.
        hits (pd.DataFrame or pd.Series, optional): Hits to overlay on each panel.
        beam_id (int): Beam index to plot.
        xaxis (str): Shared x-axis mode (default ``'frequency'``).
        yaxis (str): Waterfall y-axis mode (default ``'time_elapsed'``).
        overlay_hit (bool): Overlay ``hits`` when provided.
        figsize (tuple, optional): Figure size.
        title (str, optional): Figure suptitle.
        ``**kwargs``: Passed to ``imshow_waterfall`` and ``imshow_dedopp``.

    Returns:
        (fig, axes): Matplotlib figure and tuple of axes.
    """
    n_panels = 3 if ddsk is not None else 2
    if figsize is None:
        figsize = (5.4 * n_panels, 4.0)
    fig, axes = plt.subplots(1, n_panels, figsize=figsize)

    wf_kw = dict(kwargs)
    dd_kw = dict(kwargs)
    wf_kw.setdefault('beam_id', beam_id)
    dd_kw.setdefault('beam_id', beam_id)
    if xaxis == 'frequency' and 'f_ref' not in kwargs:
        f_ref = _plot_axes(waterfall, xaxis, yaxis, fbin=wf_kw.get('fbin')).f_ref_mhz
        wf_kw['f_ref'] = f_ref
        dd_kw['f_ref'] = f_ref

    imshow_waterfall(waterfall, xaxis=xaxis, yaxis=yaxis, ax=axes[0], title='Waterfall', **wf_kw)
    imshow_dedopp(dedopp, xaxis=xaxis, yaxis='driftrate', ax=axes[1], title='Dedoppler S/N', **dd_kw)
    if ddsk is not None:
        imshow_dedopp(ddsk, xaxis=xaxis, yaxis='driftrate', ax=axes[2], title='Dedoppler SK', **dd_kw)

    if overlay_hit and hits is not None and len(hits):
        for ax in axes:
            overlay_hits(hits, ax=ax, show_extent=True)

    _finish_figure(fig, title)
    return fig, tuple(axes)
