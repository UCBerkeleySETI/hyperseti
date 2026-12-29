"""Shared coordinate model (PlotAxes) and figure/table helpers for hyperseti plotting."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..core.data_array import DataArray
from ..observation.coarse_channel import gulp_channel_offset
from ..utils.gpu import to_numpy
from ..utils.lazy import pyplot as plt   # imported on first use

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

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

    def __getitem__(self, key: str):
        """Return attribute ``key``."""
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
               f_ref: float | None = None) -> PlotAxes:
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


def _finite_column(hits: pd.DataFrame, col: str) -> np.ndarray:
    """Finite values of a hit table column."""
    values = _hit_column(hits, col)
    return values[np.isfinite(values)]


def _histogram(ax: Axes, values: np.ndarray, color: str) -> None:
    """Histogram with a bin count that grows with the number of values."""
    n_bins = min(40, max(5, int(np.sqrt(values.size)) + 2))
    ax.hist(values, bins=n_bins, color=color, edgecolor='white', alpha=0.85)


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
