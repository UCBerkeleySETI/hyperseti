import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .data_array import DataArray
from .gpu import to_numpy

VALID_XAXES = ('channel', 'channel_offset', 'frequency', 'frequency_mhz')
VALID_YAXES = ('driftrate', 'driftidx', 'timestep', 'time_elapsed')


def _channel_origin(data_array: DataArray) -> int:
    """Return global start channel index of data_array (0 if unsliced)."""
    if data_array.slice_info is not None and data_array.slice_info[-1].start is not None:
        return int(data_array.slice_info[-1].start)
    return 0


def _compute_edges(centers: np.ndarray) -> np.ndarray:
    """Compute N+1 bin edges from N monotonic 1D pixel centers."""
    centers = np.asarray(centers, dtype='float64')
    n = len(centers)
    if n == 0:
        raise ValueError("Cannot compute edges for empty axis")
    if n == 1:
        return np.array([centers[0] - 0.5, centers[0] + 0.5], dtype='float64')
    mids = 0.5 * (centers[:-1] + centers[1:])
    first = centers[0] - (mids[0] - centers[0])
    last = centers[-1] + (centers[-1] - mids[-1])
    return np.concatenate(([first], mids, [last]))


def _axis_info(data_array: DataArray, xaxis: str, yaxis: str) -> tuple:
    """Compute (extent, xlabel, ylabel, meta_dict) for imshow / pcolormesh."""
    if xaxis not in VALID_XAXES:
        raise ValueError(f"Unknown xaxis '{xaxis}': expected one of {VALID_XAXES}")
    if yaxis not in VALID_YAXES:
        raise ValueError(f"Unknown yaxis '{yaxis}': expected one of {VALID_YAXES}")

    n_rows, _, n_chan = data_array.shape
    c0 = _channel_origin(data_array)

    f_start_mhz = float(data_array.frequency.start.to('MHz').value)
    f_step_mhz = float(data_array.frequency.step.to('MHz').value)
    f_end_mhz = f_start_mhz + f_step_mhz * n_chan
    f_mid_mhz = 0.5 * (f_start_mhz + f_end_mhz)

    if xaxis == 'channel':
        ex_x0, ex_x1 = float(c0), float(c0 + n_chan)
        xlabel = "Channel index"
    elif xaxis == 'channel_offset':
        ex_x0, ex_x1 = -n_chan / 2.0, n_chan / 2.0
        xlabel = "Channel offset"
    elif xaxis == 'frequency':
        ex_x0 = (f_start_mhz - f_mid_mhz) * 1e6
        ex_x1 = (f_end_mhz - f_mid_mhz) * 1e6
        xlabel = f"Frequency offset from {f_mid_mhz:.6f} MHz (Hz)"
    elif xaxis == 'frequency_mhz':
        ex_x0, ex_x1 = f_start_mhz, f_end_mhz
        xlabel = "Frequency (MHz)"

    tsamp = None
    duration = None
    if yaxis == 'driftrate':
        dr = np.asarray(data_array.drift_rate, dtype='float64')
        ex_y0, ex_y1 = float(dr[-1]), float(dr[0])
        ylabel = "Drift rate (Hz/s)"
    elif yaxis == 'driftidx':
        ex_y0, ex_y1 = float(n_rows), 0.0
        ylabel = "Drift rate index"
    elif yaxis == 'timestep':
        tsamp = float(data_array.time.step.to('s').value) if 'time' in data_array.dims else None
        duration = tsamp * n_rows if tsamp is not None else None
        ex_y0, ex_y1 = float(n_rows), 0.0
        ylabel = "Time step"
    elif yaxis == 'time_elapsed':
        tsamp = float(data_array.time.step.to('s').value)
        duration = tsamp * n_rows
        ex_y0, ex_y1 = duration, 0.0
        ylabel = "Elapsed time (s)"

    meta = {
        'xaxis': xaxis,
        'yaxis': yaxis,
        'f_mid_mhz': f_mid_mhz,
        'f_start_mhz': f_start_mhz,
        'f_step_mhz': f_step_mhz,
        'c0': c0,
        'n_chan': n_chan,
        'n_rows': n_rows,
        'tsamp': tsamp,
        'duration': duration,
    }
    return (ex_x0, ex_x1, ex_y0, ex_y1), xlabel, ylabel, meta


def _get_extent(data_array: DataArray, xaxis: str, yaxis: str) -> tuple:
    """Generate extents (x0, x1, y0, y1) for imshow axis."""
    extent, _, _, _ = _axis_info(data_array, xaxis, yaxis)
    return extent


def _imshow(data_array: DataArray, xaxis: str, yaxis: str,
            show_labels: bool = True, show_colorbar: bool = True,
            beam_id: int = 0, ax=None, percentile=None, log: bool = False,
            *args, **kwargs):
    """Generalised 2D spectral/dedoppler plotting function.

    Args:
        data_array (DataArray): DataArray to plot.
        xaxis (str): 'channel', 'channel_offset', 'frequency', or 'frequency_mhz'.
        yaxis (str): 'driftrate', 'driftidx', 'timestep', or 'time_elapsed'.
        show_labels (bool): Show labels on axes.
        show_colorbar (bool): Show colorbar.
        beam_id (int): Which beam to plot.
        ax (matplotlib.axes.Axes): Target axes (defaults to current axes).
        percentile (tuple): Optional (p_lo, p_hi) percentiles for vmin/vmax clipping.
        log (bool): Apply safe log10 intensity scaling before plotting.
        apply_transform (callable): Optional ufunc/callable applied to data before plotting.

    Returns:
        (fig, ax): Matplotlib figure and axes.
    """
    extent, xlabel, ylabel, meta = _axis_info(data_array, xaxis, yaxis)
    ax = plt.gca() if ax is None else ax
    fig = ax.figure

    data = to_numpy(data_array.data[:, beam_id])
    if data.ndim == 1:
        data = data[None, :]
    elif data.ndim > 2:
        data = data.reshape(data.shape[0], data.shape[-1])

    if 'apply_transform' in kwargs:
        transform = kwargs.pop('apply_transform')
        data = transform(data)
    elif log:
        dmin = float(np.nanmin(data))
        if dmin <= 0:
            data = np.log10(data - dmin + 1.0)
        else:
            data = np.log10(data)

    if percentile is not None:
        p_lo, p_hi = np.nanpercentile(data, percentile)
        kwargs.setdefault('vmin', float(p_lo))
        kwargs.setdefault('vmax', float(p_hi))

    use_pcolormesh = False
    if yaxis == 'driftrate':
        dr = np.asarray(data_array.drift_rate, dtype='float64')
        if len(dr) > 2:
            diffs = np.diff(dr)
            if not np.allclose(diffs, diffs[0], rtol=1e-3, atol=1e-9):
                use_pcolormesh = True

    if use_pcolormesh:
        x_edges = np.linspace(extent[0], extent[1], data.shape[1] + 1)
        y_edges = _compute_edges(dr)
        pcolor_kwargs = {k: v for k, v in kwargs.items()
                         if k not in ('aspect', 'interpolation', 'origin')}
        im = ax.pcolormesh(x_edges, y_edges, data, shading='flat', *args, **pcolor_kwargs)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(y_edges[-1], y_edges[0])
    else:
        kwargs.setdefault('aspect', 'auto')
        im = ax.imshow(data, extent=extent, *args, **kwargs)

    if plt.get_fignums() and ax is plt.gca():
        plt.sci(im)

    ax._hyperseti_plot_meta = meta

    if show_colorbar:
        fig.colorbar(im, ax=ax)

    if show_labels:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    return fig, ax


def imshow_dedopp(data_array: DataArray, xaxis: str = 'channel', yaxis: str = 'driftrate',
                  *args, **kwargs):
    """Plot dedoppler DataArray using imshow (or pcolormesh for stepped drift plans)."""
    return _imshow(data_array, xaxis, yaxis, *args, **kwargs)


def imshow_waterfall(data_array: DataArray, xaxis: str = 'channel', yaxis: str = 'timestep',
                     *args, **kwargs):
    """Plot waterfall (time vs frequency) DataArray."""
    return _imshow(data_array, xaxis, yaxis, *args, **kwargs)


def overlay_hits(hits, xaxis: str = None, yaxis: str = None,
                 marker: str = 'x', c: str = 'red', ax=None,
                 linestyle: str = '--', linewidth: float = 1.5,
                 alpha: float = 0.85, **kwargs):
    """Overlay hits on a dedoppler or waterfall plot.

    In dedoppler space ('driftrate', 'driftidx'), draws scatter markers at each hit's
    (frequency/channel, drift rate). In waterfall space ('timestep', 'time_elapsed'),
    draws each hit's drift trajectory from t=0 to t=duration.
    """
    ax = plt.gca() if ax is None else ax
    if isinstance(hits, pd.Series):
        hits = hits.to_frame().T
    if hits is None or len(hits) == 0:
        return ax

    meta = getattr(ax, '_hyperseti_plot_meta', None)
    if xaxis is None:
        xaxis = meta['xaxis'] if meta is not None else 'channel'
    if yaxis is None:
        yaxis = meta['yaxis'] if meta is not None else 'driftrate'

    if xaxis == 'channel':
        x0 = hits['channel_idx'].to_numpy(dtype='float64')
    elif xaxis == 'channel_offset':
        ch = hits['channel_idx'].to_numpy(dtype='float64')
        if meta is not None:
            x0 = ch - (meta['c0'] + meta['n_chan'] / 2.0)
        else:
            x0 = ch
    elif xaxis == 'frequency':
        f0 = hits['f_start'].to_numpy(dtype='float64')
        x0 = (f0 - meta['f_mid_mhz']) * 1e6 if meta is not None else f0
    elif xaxis == 'frequency_mhz':
        x0 = hits['f_start'].to_numpy(dtype='float64')
    else:
        raise ValueError(f"Unknown xaxis '{xaxis}': expected one of {VALID_XAXES}")

    if yaxis in ('driftrate', 'driftidx'):
        y = hits['drift_rate'].to_numpy(dtype='float64') if yaxis == 'driftrate' else \
            hits['driftrate_idx'].to_numpy(dtype='float64')
        ax.scatter(x=x0, y=y, marker=marker, c=c, alpha=alpha, **kwargs)
    elif yaxis in ('timestep', 'time_elapsed'):
        if meta is None or meta['duration'] is None:
            if 'duration' in hits.columns:
                duration = hits['duration'].to_numpy(dtype='float64')
            else:
                duration = np.zeros(len(hits), dtype='float64')
        else:
            duration = np.full(len(hits), meta['duration'], dtype='float64')

        y0 = 0.0
        if yaxis == 'timestep':
            y1 = float(meta['n_rows']) if meta is not None else 1.0
        else:
            y1 = duration

        f_start = hits['f_start'].to_numpy(dtype='float64')
        drift = hits['drift_rate'].to_numpy(dtype='float64')
        f_end = hits['f_end'].to_numpy(dtype='float64') if 'f_end' in hits.columns else \
            f_start + drift * duration / 1e6

        if xaxis in ('channel', 'channel_offset'):
            if meta is not None and meta['f_step_mhz'] != 0:
                x1 = x0 + (f_end - f_start) / meta['f_step_mhz']
            else:
                x1 = x0
        elif xaxis == 'frequency':
            x1 = (f_end - meta['f_mid_mhz']) * 1e6 if meta is not None else f_end
        else:  # frequency_mhz
            x1 = f_end

        for ii in range(len(hits)):
            yi1 = float(y1[ii]) if np.ndim(y1) > 0 else float(y1)
            ax.plot([x0[ii], x1[ii]], [y0, yi1], linestyle=linestyle, color=c,
                    linewidth=linewidth, alpha=alpha, **kwargs)
        ax.scatter(x=x0, y=np.full(len(hits), y0), marker=marker, c=c, alpha=alpha)
    else:
        raise ValueError(f"Unknown yaxis '{yaxis}': expected one of {VALID_YAXES}")

    return ax


def plot_event(events: pd.DataFrame, scans: list, event_id: int = 0,
               padding: int = 128, data_arrays: list = None,
               data_dir=None, xaxis: str = 'frequency',
               yaxis: str = 'time_elapsed', overlay_hit: bool = True,
               percentile=(1, 99.5), figsize=None, **kwargs):
    """Plot stacked ON/OFF cadence waterfalls for a candidate event.

    Args:
        events (pd.DataFrame): Event table returned by find_events / find_et_cadence.
        scans (list of Scan): Cadence scans in time order.
        event_id (int): Event ID to plot (ignored if 'event_id' not in events.columns).
        padding (int): Extra frequency channels on either side of the drift span.
        data_arrays (list of DataArray): Optional preloaded DataArrays aligned with scans.
        data_dir (str or Path): Optional directory to look up scan filenames when moved.
        xaxis (str): Waterfall x-axis mode (default 'frequency').
        yaxis (str): Waterfall y-axis mode (default 'time_elapsed').
        overlay_hit (bool): Overlay matched ON hit drift lines and extrapolated OFF path.
        percentile (tuple): Optional (p_lo, p_hi) contrast percentile clipping.
        figsize (tuple): Figure size (defaults to (9, 2.4 * n_scans)).

    Returns:
        (fig, axes): Matplotlib figure and array of axes.
    """
    from .io.load_data import load_data

    if len(scans) == 0:
        raise ValueError("plot_event: scans list is empty")
    if events is None or len(events) == 0:
        raise ValueError("plot_event: events table is empty")

    if 'event_id' in events.columns:
        ev = events[events['event_id'] == event_id]
        if len(ev) == 0:
            raise ValueError(f"plot_event: event_id={event_id} not found in events")
    else:
        ev = events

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
        dt_end = dt_start + scan.duration
        f_vals.append(f0_ref + drift_ref * dt_start / 1e6)
        f_vals.append(f0_ref + drift_ref * dt_end / 1e6)
    pad_mhz = padding * abs(ref_scan.foff)
    f_win_lo = min(f_vals) - pad_mhz
    f_win_hi = max(f_vals) + pad_mhz

    n_scans = len(scans)
    if figsize is None:
        figsize = (9, max(3.0, 2.4 * n_scans))
    fig, axes = plt.subplots(n_scans, 1, figsize=figsize, sharex=(xaxis in ('frequency', 'frequency_mhz')))
    if n_scans == 1:
        axes = np.array([axes])

    matched_by_scan = {}
    if 'scan_idx' in ev.columns:
        for _, r in ev.iterrows():
            matched_by_scan[int(r['scan_idx'])] = r

    for idx, scan in enumerate(scans):
        ax = axes[idx]
        owned = False
        ds = None
        try:
            if data_arrays is not None:
                ds = data_arrays[idx]
            else:
                path = scan.filename
                if data_dir is not None:
                    candidate = os.path.join(os.fspath(data_dir), os.path.basename(path))
                    if os.path.exists(candidate):
                        path = candidate
                ds = load_data(path)
                owned = True

            i_a = int(round((f_win_lo - scan.fch1) / scan.foff))
            i_b = int(round((f_win_hi - scan.fch1) / scan.foff))
            chan_lo = max(0, min(i_a, i_b))
            chan_hi = min(scan.n_chan, max(i_a, i_b))
            if chan_hi <= chan_lo:
                chan_lo, chan_hi = 0, min(scan.n_chan, max(1, 2 * padding))

            cutout = ds.sel({'frequency': slice(chan_lo, chan_hi)})
            beam_id = int(matched_by_scan[idx].get('beam_idx', 0)) if idx in matched_by_scan else 0
            imshow_waterfall(
                cutout, xaxis=xaxis, yaxis=yaxis, ax=ax,
                beam_id=beam_id, percentile=percentile,
                show_labels=(idx == n_scans - 1), **kwargs,
            )
            if idx != n_scans - 1:
                ax.set_ylabel("Elapsed time (s)" if yaxis == 'time_elapsed' else "Time step")

            tag = 'ON' if scan.is_on else 'OFF'
            ax.set_title(f"{tag} [{idx}] {scan.source}".strip(), loc='left', fontsize=10)

            if overlay_hit:
                if idx in matched_by_scan:
                    overlay_hits(matched_by_scan[idx], ax=ax, c='red', linestyle='--', alpha=0.9)
                else:
                    dt_s = (scan.tstart - t0_ref) * 86400.0
                    f_s = f0_ref + drift_ref * dt_s / 1e6
                    f_e = f0_ref + drift_ref * (dt_s + scan.duration) / 1e6
                    ch_s = int(round((f_s - scan.fch1) / scan.foff))
                    extrap = pd.Series({
                        'f_start': f_s,
                        'f_end': f_e,
                        'drift_rate': drift_ref,
                        'channel_idx': ch_s,
                        'duration': scan.duration,
                    })
                    overlay_hits(extrap, ax=ax, c='white', linestyle=':', alpha=0.65)
        finally:
            if owned and ds is not None:
                ds.close()

    fig.tight_layout()
    return fig, axes
