"""Hit-table, screening, and cadence diagnostic summary plots."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..utils.lazy import pyplot as plt   # imported on first use
from ..utils.stats import resolve_sk_column
from ._axes import _finish_figure, _finite_column, _get_ax, _histogram, _hit_column, _note, bool_column

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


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
    y_col = resolve_sk_column(hits) or ('boxcar_size' if 'boxcar_size' in hits.columns else None)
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

    sk_col = resolve_sk_column(df)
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
