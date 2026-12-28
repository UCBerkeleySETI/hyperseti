"""Plotting utilities for hyperseti DataArrays and hit tables.

All 2D plots (waterfalls and dedoppler spectra) share one coordinate model, `PlotAxes`,
which maps channel indexes, frequencies, drift rates and times onto plot coordinates.
Every axes drawn by `imshow_waterfall`, `imshow_dedopp` or `plot_spectrum` carries its
`PlotAxes` (as `ax._hyperseti_plot_meta`), so `overlay_hits` can place hits on it in
any axis mode without being told how the image was drawn.

Pixel convention: image pixels are centred on their channel / frequency / drift-rate
value (so a hit at channel N sits in the middle of pixel N). Time rows span
[t, t + tsamp), so a waterfall's time axis runs from 0 at the top edge to the
observation length at the bottom edge.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from ..utils.lazy import pyplot as plt   # imported on first use

from ..core.data_array import DataArray
from ..observation.coarse_channel import gulp_channel_offset
from ..utils.gpu import to_numpy
from ..utils.log import get_logger
from ..utils.stats import MAD_TO_STD

logger = get_logger('hyperseti.plotting')

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..cadence import Scan

VALID_XAXES = ('channel', 'channel_offset', 'frequency', 'frequency_mhz')
VALID_YAXES = ('driftrate', 'driftidx', 'timestep', 'time_elapsed')
TIME_YAXES = ('timestep', 'time_elapsed')
DRIFT_YAXES = ('driftrate', 'driftidx')

# Target maximum image width for fbin='auto' (channels are max-pooled down to this)
AUTO_FBIN_MAX_COLUMNS = 4096

_XLABELS = {
    'channel': "Channel index",
    'channel_offset': "Channel offset",
    'frequency_mhz': "Frequency (MHz)",
}
_YLABELS = {
    'driftrate': "Drift rate (Hz/s)",
    'driftidx': "Drift rate index",
    'timestep': "Time step",
    'time_elapsed': "Elapsed time (s)",
}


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


def _is_uniform(values: np.ndarray) -> bool:
    """True if a 1D array is evenly spaced (to 0.1%)."""
    if len(values) <= 2:
        return True
    diffs = np.diff(values)
    return bool(np.allclose(diffs, diffs[0], rtol=1e-3, atol=1e-9))


@dataclass
class PlotAxes:
    """Coordinate model for one hyperseti plot: converts data coordinates to plot x/y.

    Frequencies are in MHz and times in seconds. Channel indexes are global: they count
    from channel 0 of the file the DataArray was sliced from, as `channel_idx` in hit
    tables does.
    """
    xaxis: str
    yaxis: str
    c0: int                      # Global channel index of first data column
    n_chan: int                  # Number of data channels plotted (after trimming to fbin)
    f_start_mhz: float           # Frequency of channel c0 (MHz)
    f_step_mhz: float            # Channel width (MHz, may be negative)
    f_ref_mhz: float             # Reference frequency for xaxis='frequency'
    n_rows: int
    fbin: int = 1
    tsamp: float | None = None          # Time step (s), waterfalls only
    duration: float | None = None       # Observation length (s), waterfalls only
    drift_rates: np.ndarray | None = field(default=None, repr=False)  # Hz/s, dedoppler only

    # Legacy dict-style access (code written against the old meta dict keeps working)
    def __getitem__(self, key: str):
        """Return attribute ``key`` (``'f_mid_mhz'`` maps to ``f_ref_mhz``)."""
        if key == 'f_mid_mhz':
            return self.f_ref_mhz
        return getattr(self, key)

    @property
    def c_ref(self) -> int:
        """Channel that xaxis='channel_offset' counts from (centre channel of the plot)."""
        return self.c0 + self.n_chan // 2

    def freq_to_chan(self, f_mhz: float | np.ndarray) -> np.ndarray:
        """Convert frequency (MHz) to a global, fractional channel index.

        Args:
            f_mhz (float or np.ndarray): Frequency in MHz.

        Returns:
            np.ndarray: Channel index (float64).
        """
        return self.c0 + (np.asarray(f_mhz, dtype='float64') - self.f_start_mhz) / self.f_step_mhz

    def chan_to_freq(self, chan: float | np.ndarray) -> np.ndarray:
        """Convert a global (possibly fractional) channel index to frequency (MHz).

        Args:
            chan (float or np.ndarray): Global channel index.

        Returns:
            np.ndarray: Frequency in MHz (float64).
        """
        return self.f_start_mhz + (np.asarray(chan, dtype='float64') - self.c0) * self.f_step_mhz

    def chan_to_x(self, chan: float | np.ndarray, xaxis: str | None = None) -> np.ndarray:
        """Convert (global, possibly fractional) channel index to plot x.

        Args:
            chan (float or np.ndarray): Global channel index.
            xaxis (str): x-axis mode (one of VALID_XAXES). ``None`` means ``self.xaxis``.

        Returns:
            np.ndarray: Plot x: channel, channel offset from ``c_ref``, frequency offset
            from ``f_ref_mhz`` in Hz, or frequency in MHz.

        Raises:
            ValueError: If ``xaxis`` is unknown.
        """
        xaxis = xaxis or self.xaxis
        chan = np.asarray(chan, dtype='float64')
        if xaxis == 'channel':
            return chan
        if xaxis == 'channel_offset':
            return chan - self.c_ref
        if xaxis == 'frequency':
            return (self.chan_to_freq(chan) - self.f_ref_mhz) * 1e6
        if xaxis == 'frequency_mhz':
            return self.chan_to_freq(chan)
        raise ValueError(f"Unknown xaxis '{xaxis}': expected one of {VALID_XAXES}")

    def freq_to_x(self, f_mhz: float | np.ndarray, xaxis: str | None = None) -> np.ndarray:
        """Convert frequency (MHz) to plot x.

        Args:
            f_mhz (float or np.ndarray): Frequency in MHz.
            xaxis (str): x-axis mode (one of VALID_XAXES). ``None`` means ``self.xaxis``.

        Returns:
            np.ndarray: Plot x, as for ``chan_to_x``.
        """
        xaxis = xaxis or self.xaxis
        if xaxis == 'frequency':
            return (np.asarray(f_mhz, dtype='float64') - self.f_ref_mhz) * 1e6
        if xaxis == 'frequency_mhz':
            return np.asarray(f_mhz, dtype='float64')
        return self.chan_to_x(self.freq_to_chan(f_mhz), xaxis)

    def drift_to_y(self, drift_rate: float | np.ndarray, yaxis: str | None = None) -> np.ndarray:
        """Convert drift rate (Hz/s) to plot y on a dedoppler plot.

        Args:
            drift_rate (float or np.ndarray): Drift rate in Hz/s.
            yaxis (str): 'driftrate' or 'driftidx'. ``None`` means ``self.yaxis``.

        Returns:
            np.ndarray: Plot y: the drift rate, or the (interpolated, fractional) drift
            trial index.

        Raises:
            ValueError: If ``yaxis`` is not a dedoppler axis, or is 'driftidx' and the
                plot has no drift rates.
        """
        yaxis = yaxis or self.yaxis
        drift_rate = np.asarray(drift_rate, dtype='float64')
        if yaxis == 'driftrate':
            return drift_rate
        if yaxis == 'driftidx':
            if self.drift_rates is None:
                raise ValueError("yaxis='driftidx' overlay needs a dedoppler plot")
            dr = np.asarray(self.drift_rates, dtype='float64')
            idx = np.arange(len(dr), dtype='float64')
            # np.interp needs increasing sample points
            if len(dr) > 1 and dr[0] > dr[-1]:
                dr, idx = dr[::-1], idx[::-1]
            return np.interp(drift_rate, dr, idx)
        raise ValueError(f"drift_to_y: yaxis '{yaxis}' is not a dedoppler axis")

    def time_to_y(self, t_s: float | np.ndarray, yaxis: str | None = None) -> np.ndarray:
        """Convert elapsed time (s) to plot y on a waterfall plot.

        Args:
            t_s (float or np.ndarray): Elapsed time in s.
            yaxis (str): 'time_elapsed' or 'timestep'. ``None`` means ``self.yaxis``.

        Returns:
            np.ndarray: Plot y: time in s, or (fractional) time step.

        Raises:
            ValueError: If ``yaxis`` is not a waterfall axis, or is 'timestep' and the
                plot has no time step.
        """
        yaxis = yaxis or self.yaxis
        t_s = np.asarray(t_s, dtype='float64')
        if yaxis == 'time_elapsed':
            return t_s
        if yaxis == 'timestep':
            if not self.tsamp:
                raise ValueError("yaxis='timestep' overlay needs the time step of the plot")
            return t_s / self.tsamp
        raise ValueError(f"time_to_y: yaxis '{yaxis}' is not a waterfall axis")

    @property
    def x_edges(self) -> np.ndarray:
        """Pixel edges along x (n_chan / fbin + 1 values)."""
        n_bins = self.n_chan // self.fbin
        chan_edges = self.c0 - 0.5 + self.fbin * np.arange(n_bins + 1, dtype='float64')
        return self.chan_to_x(chan_edges)

    @property
    def y_edges(self) -> np.ndarray:
        """Pixel edges along y, top row first."""
        if self.yaxis == 'driftrate':
            return _compute_edges(self.drift_rates)
        if self.yaxis == 'driftidx':
            return np.arange(self.n_rows + 1, dtype='float64') - 0.5
        if self.yaxis == 'timestep':
            return np.arange(self.n_rows + 1, dtype='float64')
        return np.arange(self.n_rows + 1, dtype='float64') * self.tsamp

    @property
    def extent(self) -> tuple:
        """(left, right, bottom, top) for imshow."""
        xe, ye = self.x_edges, self.y_edges
        return float(xe[0]), float(xe[-1]), float(ye[-1]), float(ye[0])

    @property
    def xlabel(self) -> str:
        """Axis label for the x-axis mode."""
        if self.xaxis == 'frequency':
            return f"Frequency offset from {self.f_ref_mhz:.6f} MHz (Hz)"
        return _XLABELS[self.xaxis]

    @property
    def ylabel(self) -> str:
        """Axis label for the y-axis mode (empty for spectrum plots)."""
        return _YLABELS.get(self.yaxis, "")


def _resolve_fbin(fbin, n_chan: int) -> int:
    """Turn fbin (None, int or 'auto') into a positive integer bin factor."""
    if fbin is None:
        return 1
    if fbin == 'auto':
        return max(1, int(np.ceil(n_chan / AUTO_FBIN_MAX_COLUMNS)))
    fbin = int(fbin)
    if fbin < 1:
        raise ValueError(f"fbin must be >= 1 or 'auto', got {fbin}")
    return fbin


def _plot_axes(data_array: DataArray, xaxis: str, yaxis: str, fbin=None,
               f_ref: float = None) -> PlotAxes:
    """Build the PlotAxes for a DataArray, checking the requested axes make sense."""
    if xaxis not in VALID_XAXES:
        raise ValueError(f"Unknown xaxis '{xaxis}': expected one of {VALID_XAXES}")
    if yaxis not in VALID_YAXES:
        raise ValueError(f"Unknown yaxis '{yaxis}': expected one of {VALID_YAXES}")
    if data_array.dims[-1] != 'frequency':
        raise ValueError(f"Expected 'frequency' as last dimension, got dims={data_array.dims}")
    if yaxis in TIME_YAXES and 'time' not in data_array.dims:
        raise ValueError(f"yaxis='{yaxis}' needs a waterfall (time) DataArray, got dims={data_array.dims}. "
                         f"Use one of {DRIFT_YAXES} for dedoppler data.")
    if yaxis in DRIFT_YAXES and 'drift_rate' not in data_array.dims:
        raise ValueError(f"yaxis='{yaxis}' needs a dedoppler DataArray, got dims={data_array.dims}. "
                         f"Use one of {TIME_YAXES} for waterfall data.")

    n_rows, n_chan = data_array.shape[0], data_array.shape[-1]
    fbin = _resolve_fbin(fbin, n_chan)
    n_chan = (n_chan // fbin) * fbin
    if n_chan == 0:
        raise ValueError(f"fbin={fbin} is larger than the number of channels ({data_array.shape[-1]})")

    f_start = float(data_array.frequency.start.to('MHz').value)
    f_step = float(data_array.frequency.step.to('MHz').value)
    if f_ref is None:
        f_ref = f_start + f_step * (n_chan - 1) / 2.0   # centre of the plotted band

    tsamp = duration = drift_rates = None
    if 'time' in data_array.dims:
        tsamp = float(data_array.time.step.to('s').value)
        duration = tsamp * n_rows
    if 'drift_rate' in data_array.dims:
        drift_rates = np.asarray(data_array.drift_rate, dtype='float64')

    return PlotAxes(
        xaxis=xaxis, yaxis=yaxis, c0=gulp_channel_offset(data_array), n_chan=n_chan,
        f_start_mhz=f_start, f_step_mhz=f_step, f_ref_mhz=float(f_ref), n_rows=n_rows,
        fbin=fbin, tsamp=tsamp, duration=duration, drift_rates=drift_rates,
    )


def _get_extent(data_array: DataArray, xaxis: str, yaxis: str) -> tuple:
    """Generate extents (x0, x1, y0, y1) for imshow axis."""
    return _plot_axes(data_array, xaxis, yaxis).extent


def _bin_channels(data: np.ndarray, fbin: int, func: str) -> np.ndarray:
    """Reduce the last axis of data by fbin (trailing channels that do not fill a bin are dropped)."""
    if fbin == 1:
        return data
    n = (data.shape[-1] // fbin) * fbin
    blocks = data[..., :n].reshape(*data.shape[:-1], n // fbin, fbin)
    reducers = {'max': np.nanmax, 'mean': np.nanmean, 'min': np.nanmin, 'sum': np.nansum}
    if func not in reducers:
        raise ValueError(f"fbin_func must be one of {tuple(reducers)}, got '{func}'")
    return reducers[func](blocks, axis=-1)


def _safe_log10(data: np.ndarray) -> np.ndarray:
    """log10 that copes with zero / negative values (e.g. normalized data)."""
    data = np.asarray(data, dtype='float64')
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return data
    dmin = float(finite.min())
    if dmin <= 0:
        return np.log10(data - dmin + 1.0)
    return np.log10(data)


def _get_beam_data(data_array: DataArray, beam_id: int) -> np.ndarray:
    """Read a 2D (rows, channels) NumPy array for one beam."""
    n_beams = data_array.shape[1] if data_array.data.ndim == 3 else 1
    if data_array.data.ndim == 3 and not (-n_beams <= beam_id < n_beams):
        raise IndexError(f"beam_id={beam_id} out of range: data has {n_beams} beam(s)")
    data = to_numpy(data_array.data[:, beam_id]) if data_array.data.ndim == 3 \
        else to_numpy(data_array.data)
    if data.ndim == 1:
        data = data[None, :]
    elif data.ndim > 2:
        data = data.reshape(data.shape[0], data.shape[-1])
    return data


def _prepare_image(data_array, beam_id, fbin, fbin_func, transform, log):
    """Read, bin and transform image data. Returns a float array."""
    data = _get_beam_data(data_array, beam_id)
    data = _bin_channels(data, fbin, fbin_func)
    if transform is not None:
        data = transform(data)
    elif log:
        data = _safe_log10(data)
    return data


def _get_ax(ax=None):
    """Return (fig, ax): ax as given, else the current pyplot axes."""
    ax = plt.gca() if ax is None else ax
    return ax.figure, ax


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


def bool_column(hits: pd.DataFrame, col: str) -> np.ndarray:
    """Return a hit table column as a bool array; missing values are False.

    Args:
        hits (pd.DataFrame): Hit table.
        col (str): Column name, e.g. 'screen_pass'.

    Returns:
        np.ndarray: Boolean array, one value per hit.
    """
    return hits[col].eq(True).fillna(False).to_numpy(dtype=bool)


def _note(ax: Axes, text: str) -> None:
    """Write a message in the middle of an axes, e.g. when there is nothing to plot."""
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha='center', va='center')


def _finish_figure(fig: Figure, title: str | None, fontsize: float = 11, top: float = 0.94) -> None:
    """Lay out a figure, leaving room above ``top`` for a figure title if there is one."""
    if title:
        fig.suptitle(title, fontsize=fontsize)
        fig.tight_layout(rect=[0, 0, 1, top])
    else:
        fig.tight_layout()


def _hit_column(hits: pd.DataFrame, col: str) -> np.ndarray:
    """Return a hit table column as a float64 array."""
    return hits[col].to_numpy(dtype='float64')


def _hit_x(hits: pd.DataFrame, pa: PlotAxes, xaxis: str, dt_s=0.0) -> np.ndarray:
    """Plot x of each hit's drift path, dt_s seconds after the centre of the first time step."""
    drift = _hit_column(hits, 'drift_rate') if 'drift_rate' in hits.columns else np.zeros(len(hits))
    if xaxis in ('channel', 'channel_offset') and 'channel_idx' in hits.columns:
        df_hz = pa.f_step_mhz * 1e6
        chan = _hit_column(hits, 'channel_idx') + drift * dt_s / df_hz
        return pa.chan_to_x(chan, xaxis)
    f = _hit_column(hits, 'f_start') + drift * dt_s / 1e6
    return pa.freq_to_x(f, xaxis)


def _has_extent(hits: pd.DataFrame) -> bool:
    """True if the hit table has extent_lower and extent_upper columns."""
    return 'extent_lower' in hits.columns and 'extent_upper' in hits.columns


def _hit_extent_x(hits: pd.DataFrame, pa: PlotAxes, xaxis: str, dt_s: float) -> tuple:
    """Plot x of each hit's lower and upper signal extent, with dt_s as for `_hit_x`."""
    ex_l = np.nan_to_num(_hit_column(hits, 'extent_lower'))
    ex_u = np.nan_to_num(_hit_column(hits, 'extent_upper'))
    if xaxis in ('channel', 'channel_offset') and 'channel_idx' not in hits.columns:
        # Frequency-only hits: convert extent channels to a frequency offset
        x = _hit_x(hits, pa, 'frequency_mhz', dt_s)
        return (pa.freq_to_x(x + ex_l * pa.f_step_mhz, xaxis), pa.freq_to_x(x + ex_u * pa.f_step_mhz, xaxis))
    x = _hit_x(hits, pa, xaxis, dt_s)
    if xaxis in ('channel', 'channel_offset'):
        return x + ex_l, x + ex_u
    step = pa.f_step_mhz * (1e6 if xaxis == 'frequency' else 1.0)
    return x + ex_l * step, x + ex_u * step


def _raw_plot_axes(hits: pd.DataFrame, xaxis: str, yaxis: str) -> PlotAxes:
    """Fallback coordinate model for overlaying onto axes not drawn by hyperseti."""
    if xaxis in ('channel_offset', 'frequency') or yaxis == 'timestep' or \
            (xaxis == 'channel' and yaxis in TIME_YAXES):
        raise ValueError(
            f"overlay_hits: xaxis='{xaxis}', yaxis='{yaxis}' needs axes drawn by imshow_waterfall / "
            f"imshow_dedopp (which records the reference channel, frequency and time step). "
            f"Use xaxis='frequency_mhz' (or 'channel' on dedoppler axes) to overlay onto other axes."
        )
    duration = float(hits['duration'].iloc[0]) if (
        'duration' in hits.columns and len(hits) and pd.notna(hits['duration'].iloc[0])
    ) else None
    return PlotAxes(xaxis=xaxis, yaxis=yaxis, c0=0, n_chan=0, f_start_mhz=0.0, f_step_mhz=1.0,
                    f_ref_mhz=0.0, n_rows=0, duration=duration)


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


def plot_hits(hits: pd.DataFrame, x: str = 'f_start', y: str = 'drift_rate',
              color_by: str | None = 'snr', ax: Axes | None = None, log_color: bool = True,
              cmap: str = 'viridis', size_by: str | None = None, show_colorbar: bool = True,
              **kwargs) -> tuple[Figure, Axes]:
    """Scatter plot of a hit table (by default frequency vs drift rate coloured by S/N).

    A quick overview of a whole observation, where a full-band image would be too large.

    Args:
        hits (pd.DataFrame): Hit table.
        x, y (str): Columns for x and y.
        color_by (str): Column to colour points by (None for a single colour).
        ax (Axes): Target axes (default: current axes).
        log_color (bool): Use a log colour scale (needs positive values).
        cmap (str): Colormap.
        size_by (str): Optional column to scale marker area by.
        show_colorbar (bool): Add a colorbar for color_by.
        ``**kwargs``: Passed to ax.scatter.

    Returns:
        (fig, ax): Matplotlib figure and axes.
    """
    fig, ax = _get_ax(ax)
    if hits is None or len(hits) == 0:
        _note(ax, "No hits")
        return fig, ax

    kwargs.setdefault('s', 12)
    if size_by is not None:
        v = _hit_column(hits, size_by)
        fin = v[np.isfinite(v)]
        if fin.size > 0:
            span = np.ptp(fin) or 1.0
            v_norm = np.where(np.isfinite(v), (v - np.min(fin)) / span, 0.0)
            kwargs['s'] = 8 + 60 * v_norm
    if color_by is not None:
        from matplotlib.colors import LogNorm
        c = _hit_column(hits, color_by)
        fin_c = c[np.isfinite(c)]
        if log_color and fin_c.size > 0 and np.min(fin_c) > 0:
            c_min, c_max = float(np.min(fin_c)), float(np.max(fin_c))
            if c_min == c_max:
                c_min, c_max = c_min * 0.5, c_max * 2.0
            kwargs.setdefault('norm', LogNorm(c_min, c_max))
        sc = ax.scatter(_hit_column(hits, x), _hit_column(hits, y), c=c, cmap=cmap, **kwargs)
        if show_colorbar:
            fig.colorbar(sc, ax=ax, label=color_by)
    else:
        ax.scatter(_hit_column(hits, x), _hit_column(hits, y), **kwargs)

    labels = {'f_start': "Frequency (MHz)", 'drift_rate': "Drift rate (Hz/s)", 'snr': "S/N"}
    ax.set_xlabel(labels.get(x, x))
    ax.set_ylabel(labels.get(y, y))
    if x == 'f_start':
        ax.ticklabel_format(axis='x', useOffset=False, style='plain')
    return fig, ax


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


def _finite_column(hits: pd.DataFrame, col: str) -> np.ndarray:
    """Finite values of a hit table column."""
    values = _hit_column(hits, col)
    return values[np.isfinite(values)]


def _histogram(ax: Axes, values: np.ndarray, color: str) -> None:
    """Histogram with a bin count that grows with the number of values."""
    n_bins = min(40, max(5, int(np.sqrt(values.size)) + 2))
    ax.hist(values, bins=n_bins, color=color, edgecolor='white', alpha=0.85)


def _plot_snr_histogram(ax: Axes, hits: pd.DataFrame) -> None:
    """S/N distribution (log count) with the median marked."""
    if 'snr' in hits.columns:
        snr = _finite_column(hits, 'snr')
        if snr.size > 0:
            _histogram(ax, snr, 'steelblue')
            ax.set_yscale('log')
            med_snr = float(np.median(snr))
            ax.axvline(med_snr, color='darkorange', ls='--', lw=1.2, label=f"median={med_snr:.1f}")
            ax.legend(fontsize=8)
    else:
        _note(ax, "Missing snr column")
    ax.set_xlabel("S/N")
    ax.set_ylabel("Count")
    ax.set_title("S/N distribution", fontsize=10)


def _plot_drift_histogram(ax: Axes, hits: pd.DataFrame) -> None:
    """Drift rate distribution with a line at zero drift."""
    if 'drift_rate' in hits.columns:
        drift = _finite_column(hits, 'drift_rate')
        if drift.size > 0:
            _histogram(ax, drift, 'teal')
            ax.axvline(0.0, color='crimson', ls=':', lw=1.2, label="0 Hz/s")
            ax.legend(fontsize=8)
    else:
        _note(ax, "Missing drift_rate column")
    ax.set_xlabel("Drift rate (Hz/s)")
    ax.set_ylabel("Count")
    ax.set_title("Drift rate distribution", fontsize=10)


def _plot_sk_or_boxcar(ax: Axes, hits: pd.DataFrame) -> None:
    """Spectral kurtosis (hit_sk, else ddsk) vs S/N, or boxcar_size vs S/N without SK columns."""
    y_col = next((col for col in ('hit_sk', 'ddsk', 'boxcar_size') if col in hits.columns), None)
    if y_col is None or 'snr' not in hits.columns:
        _note(ax, "No SK / boxcar columns")
        return

    snr, y = _hit_column(hits, 'snr'), _hit_column(hits, y_col)
    ok = np.isfinite(snr) & np.isfinite(y) & (snr > 0)
    ax.set_xlabel("S/N")
    ax.set_ylabel(y_col)
    if y_col == 'boxcar_size':
        ok &= y > 0
        ax.set_title("Boxcar width vs S/N", fontsize=10)
    else:
        ax.axhline(1.0, color='gray', ls='--', lw=1.0, alpha=0.7)
        ax.set_title(f"{y_col} vs S/N", fontsize=10)
    if not ok.any():
        return

    if y_col != 'boxcar_size' and 'screen_pass' in hits.columns:
        passed = bool_column(hits, 'screen_pass')
        for sel, size, color, alpha, label in ((ok & ~passed, 18, 'crimson', 0.7, 'Screened out'),
                                               (ok & passed, 22, 'seagreen', 0.85, 'Pass')):
            if sel.any():
                ax.scatter(snr[sel], y[sel], s=size, c=color, alpha=alpha, label=label)
        ax.legend(fontsize=8)
    else:
        ax.scatter(snr[ok], y[ok], s=18, c='slateblue', alpha=0.8)
    ax.set_xscale('log')
    if np.min(y[ok]) > 0:
        ax.set_yscale('log')


def plot_hit_summary(hits: pd.DataFrame | None, figsize: tuple[float, float] = (12, 8),
                     title: str | None = None) -> tuple[Figure, np.ndarray]:
    """Plot a 2x2 diagnostic summary dashboard for a hit table.

    Panels:
      - Top-left: Frequency vs drift rate scatter colored by S/N.
      - Top-right: S/N distribution (log count) with a median marker.
      - Bottom-left: Drift rate distribution with zero-drift reference line.
      - Bottom-right: Spectral kurtosis (``hit_sk`` or ``ddsk``) vs S/N
        (or ``boxcar_size`` vs S/N if SK columns are absent).

    Args:
        hits (pd.DataFrame): Hit table returned by ``find_et`` or ``HitBrowser``.
        figsize (tuple): Figure size.
        title (str, optional): Figure suptitle.

    Returns:
        (fig, axes): Matplotlib figure and 2x2 axes array.
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    if hits is None or len(hits) == 0:
        for ax in axes.ravel():
            _note(ax, "No hits")
    else:
        if 'f_start' in hits.columns and 'drift_rate' in hits.columns:
            has_snr = 'snr' in hits.columns
            plot_hits(hits, ax=axes[0, 0], color_by='snr' if has_snr else None, log_color=has_snr)
        else:
            _note(axes[0, 0], "Missing f_start / drift_rate")
        axes[0, 0].set_title("Hits in (frequency, drift rate)", fontsize=10)
        _plot_snr_histogram(axes[0, 1], hits)
        _plot_drift_histogram(axes[1, 0], hits)
        _plot_sk_or_boxcar(axes[1, 1], hits)
    _finish_figure(fig, title, fontsize=12, top=0.96)
    return fig, axes


def plot_screening_summary(hits: pd.DataFrame, figsize: tuple[float, float] = (11, 4.2),
                           title: str | None = None) -> tuple[Figure, tuple[Axes, Axes]]:
    """Visualize ``screen_hits()`` pass/fail breakdown and failed check counts.

    Args:
        hits (pd.DataFrame): Screened hit table with ``screen_pass`` and ``screen_flags``.
        figsize (tuple): Figure size.
        title (str, optional): Figure suptitle.

    Returns:
        (fig, axes): Matplotlib figure and tuple ``(ax_bars, ax_scatter)``.

    Raises:
        ValueError: If the ``screen_pass`` or ``screen_flags`` column is missing.
    """
    from ..processing.screening import SCREEN_FLAGS

    if 'screen_pass' not in hits.columns or 'screen_flags' not in hits.columns:
        raise ValueError("plot_screening_summary requires 'screen_pass' and 'screen_flags' columns (run screen_hits first)")

    fig, (ax_bar, ax_sc) = plt.subplots(1, 2, figsize=figsize)
    if len(hits) == 0:
        _note(ax_bar, "No hits")
        _note(ax_sc, "No hits")
        _finish_figure(fig, title)
        return fig, (ax_bar, ax_sc)

    flags = hits['screen_flags'].fillna(0).to_numpy(dtype='int64')
    sp = bool_column(hits, 'screen_pass')
    names = ['PASSED'] + list(SCREEN_FLAGS.keys())
    counts = [int(sp.sum())] + [int(((flags & bit) != 0).sum()) for bit in SCREEN_FLAGS.values()]
    colors = ['seagreen'] + ['indianred'] * len(SCREEN_FLAGS)

    y_pos = np.arange(len(names))
    ax_bar.barh(y_pos, counts, color=colors, alpha=0.88)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(names)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Hit count")
    ax_bar.set_title(f"Screening breakdown ({int(sp.sum())}/{len(hits)} pass)", fontsize=10)
    for yi, cnt in enumerate(counts):
        ax_bar.text(cnt, yi, f" {cnt}", va='center', fontsize=8.5)
    ax_bar.margins(x=0.18)

    if (~sp).any():
        ax_sc.scatter(hits.loc[~sp, 'f_start'], hits.loc[~sp, 'drift_rate'],
                      s=18, c='crimson', alpha=0.65, label=f"Rejected ({int((~sp).sum())})")
    if sp.any():
        ax_sc.scatter(hits.loc[sp, 'f_start'], hits.loc[sp, 'drift_rate'],
                      s=28, c='seagreen', marker='*', alpha=0.9, label=f"Passed ({int(sp.sum())})")
    ax_sc.set_xlabel("Frequency (MHz)")
    ax_sc.set_ylabel("Drift rate (Hz/s)")
    ax_sc.ticklabel_format(axis='x', useOffset=False, style='plain')
    ax_sc.legend(fontsize=8.5)
    ax_sc.set_title("Screened hits in (frequency, drift rate)", fontsize=10)

    _finish_figure(fig, title)
    return fig, (ax_bar, ax_sc)


def plot_cadence_diagnostics(labeled_hits: pd.DataFrame | None, figsize: tuple[float, float] = (12, 4.8),
                             title: str | None = None) -> tuple[Figure, tuple[Axes, Axes]]:
    """Visualize ``HDBSCANEventSearch.label_hits()`` RFI classification and events.

    Left panel shows ``(f_start, drift_rate)`` colored by event vs RFI reason.
    Right panel shows ``(drift_rate, log1p(SK))`` property space (or ``S/N`` if no SK column).

    Args:
        labeled_hits (pd.DataFrame): DataFrame returned by ``HDBSCANEventSearch.label_hits()``.
        figsize (tuple): Figure size.
        title (str, optional): Figure suptitle.

    Returns:
        (fig, axes): Matplotlib figure and tuple ``(ax_fd, ax_prop)``.
    """
    is_empty = labeled_hits is None or len(labeled_hits) == 0
    if not is_empty:
        required = {'is_event', 'is_rfi', 'rfi_reason', 'f_start', 'drift_rate'}
        missing = required - set(labeled_hits.columns)
        if missing:
            raise ValueError(f"plot_cadence_diagnostics missing required columns {sorted(missing)}")

    fig, (ax_fd, ax_prop) = plt.subplots(1, 2, figsize=figsize)
    if is_empty:
        _note(ax_fd, "No hits")
        _note(ax_prop, "No hits")
        _finish_figure(fig, title)
        return fig, (ax_fd, ax_prop)

    df = labeled_hits
    categories = np.where(bool_column(df, 'is_event'), 'event',
                          np.where(bool_column(df, 'is_rfi'),
                                   df['rfi_reason'].astype(str).to_numpy(), 'unmatched_on'))
    styles = [
        ('off_scan', 'lightgray', 'o', 12, 0.5),
        ('zero_drift', 'tab:brown', 's', 16, 0.6),
        ('off_match', 'tab:orange', 'x', 22, 0.75),
        ('comb_rfi', 'tab:purple', '^', 28, 0.85),
        ('property_rfi', 'crimson', 'D', 24, 0.85),
        ('too_many_on_hits', 'tab:pink', 'v', 20, 0.7),
        ('unmatched_on', 'steelblue', '.', 16, 0.65),
        ('event', 'limegreen', '*', 90, 0.95),
    ]

    sk_col = 'ddsk' if 'ddsk' in df.columns else ('hit_sk' if 'hit_sk' in df.columns else None)
    if sk_col is not None:
        y_prop = np.log1p(np.maximum(pd.to_numeric(df[sk_col], errors='coerce').to_numpy(dtype='float64'), 0.0))
        y_prop_label = f"log1p({sk_col})"
    else:
        y_prop = df['snr'].to_numpy(dtype='float64')
        y_prop_label = "S/N"

    for cat, color, marker, size, alpha in styles:
        m = categories == cat
        if not m.any():
            continue
        label = f"{cat} ({int(m.sum())})"
        ax_fd.scatter(df.loc[m, 'f_start'], df.loc[m, 'drift_rate'],
                      c=color, marker=marker, s=size, alpha=alpha, label=label)
        fin = m & np.isfinite(y_prop)
        if fin.any():
            ax_prop.scatter(df.loc[fin, 'drift_rate'], y_prop[fin],
                            c=color, marker=marker, s=size, alpha=alpha, label=label)

    ax_fd.set_xlabel("Frequency (MHz)")
    ax_fd.set_ylabel("Drift rate (Hz/s)")
    ax_fd.ticklabel_format(axis='x', useOffset=False, style='plain')
    ax_fd.set_title("Cadence hits in (frequency, drift rate)", fontsize=10)
    ax_fd.legend(fontsize=8, loc='best')

    ax_prop.set_xlabel("Drift rate (Hz/s)")
    ax_prop.set_ylabel(y_prop_label)
    ax_prop.set_title(f"Signal property space ({y_prop_label} vs drift)", fontsize=10)
    ax_prop.legend(fontsize=8, loc='best')

    _finish_figure(fig, title)
    return fig, (ax_fd, ax_prop)
