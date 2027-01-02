"""The result of a cadence search: events, scans, plots and saving."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Sequence

import numpy as np
import pandas as pd

from .base import EventSearch
from .data_check import search_events
from .hdbscan import HDBSCANEventSearch
from .scan import Scan, check_cadence

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..viz import HitBrowser


class CadenceResult:
    """Result container returned by ``find_et_cadence()``.

    Supports tuple unpacking ``events, scans = find_et_cadence(...)`` for full
    backward compatibility, while also providing convenient inspection, re-analysis,
    plotting, and database export methods.
    """

    def __init__(self, events: pd.DataFrame, scans: list[Scan],
                 pattern: str | Sequence[bool] = 'ABACAD',
                 method: str | EventSearch = 'seticore', config: dict | None = None,
                 rejected_events: pd.DataFrame | None = None) -> None:
        """Hold a cadence search result.

        Args:
            events (pd.DataFrame): events table from find_events.
            scans (list of Scan): scans in time order.
            pattern (str or sequence of bool): cadence pattern used.
            method (str or EventSearch): event search method used.
            config (dict): pipeline config the scans were searched with (stored with
                the hit tables by to_db, and passed to HitBrowser by browse_scan).
            rejected_events (pd.DataFrame): events that the data check rejected, with the
                columns check_events adds.
        """
        self.events = events
        self.scans = scans
        self.pattern = pattern
        self.method = method
        self.config = config
        self.rejected_events = pd.DataFrame() if rejected_events is None else rejected_events

    def __iter__(self):
        """Yield events then scans, so ``events, scans = result`` works."""
        yield self.events
        yield self.scans

    def __len__(self) -> int:
        """Number of distinct events (rows if there is no event_id column)."""
        if self.events is None or len(self.events) == 0:
            return 0
        if 'event_id' in self.events.columns:
            return int(self.events['event_id'].nunique())
        return len(self.events)

    def __repr__(self) -> str:
        return f"<CadenceResult: {len(self.scans)} scans, {len(self)} event(s) ({self.method})>"

    def _repr_html_(self) -> str:
        import html
        header = (
            f"<div><strong>CadenceResult</strong>: {len(self.scans)} scans | "
            f"<strong>{len(self)}</strong> event(s) (<code>{html.escape(str(self.method))}</code>)</div>"
        )
        return header + self.summary()._repr_html_()

    def summary(self) -> pd.DataFrame:
        """Return a per-scan summary DataFrame (role, source, elapsed time, hit count, max S/N)."""
        if not self.scans:
            return pd.DataFrame(columns=['scan_idx', 'role', 'source', 't_rel_s', 'n_hits', 'max_snr', 'filename'])
        t0 = self.scans[0].tstart
        rows = []
        for idx, s in enumerate(self.scans):
            n_hits = len(s.hits) if s.hits is not None else 0
            max_snr = float(s.hits['snr'].max()) if (n_hits > 0 and 'snr' in s.hits.columns) else np.nan
            rows.append({
                'scan_idx': idx,
                'role': 'ON' if s.is_on else 'OFF',
                'source': s.source,
                't_rel_s': round((s.tstart - t0) * 86400.0, 1),
                'n_hits': n_hits,
                'max_snr': max_snr,
                'filename': os.path.basename(s.filename) if s.filename else '',
            })
        return pd.DataFrame(rows)

    def find_events(self, method: str | EventSearch = 'seticore', data_check: bool | dict | None = None,
                    data_dir: str | os.PathLike | None = None, **kwargs) -> pd.DataFrame:
        """Re-run event search on the already-extracted scans (CPU-only).

        Replaces ``self.events``, ``self.rejected_events`` and ``self.method``.

        Args:
            method (str or EventSearch): event search method (see find_events).
            data_check (bool, dict or None): measure each event in the OFF scans' data, and
                reject it if it is there too (see check_events). None: on for 'track' only.
            data_dir (str or PathLike): directory to look for the data files in, if they have
                moved (used by the data check).
            **kwargs: constructor arguments for the method.

        Returns:
            pd.DataFrame: the new events table.
        """
        self.events, self.rejected_events = search_events(self.scans, method=method, method_kwargs=kwargs,
                                                          data_check=data_check, data_dir=data_dir)
        self.method = method
        return self.events

    def label_hits(self, **kwargs) -> pd.DataFrame:
        """Run ``HDBSCANEventSearch(**kwargs).label_hits(self.scans)`` (CPU-only).

        Args:
            **kwargs: HDBSCANEventSearch constructor arguments.

        Returns:
            pd.DataFrame: per-hit labels (see HDBSCANEventSearch.label_hits).
        """
        check_cadence(self.scans)
        return HDBSCANEventSearch(**kwargs).label_hits(self.scans)

    def view_event(self, event_id: int = 0, **kwargs) -> tuple[Figure, np.ndarray]:
        """Plot stacked ON/OFF waterfalls for ``event_id`` via ``plot_event``.

        Args:
            event_id (int): event to plot.
            **kwargs: passed to hyperseti.viz.plot_event (e.g. padding, data_dir).

        Returns:
            (Figure, np.ndarray): figure and array of axes, one per scan.
        """
        from ..viz import plot_event
        return plot_event(self.events, self.scans, event_id=event_id, **kwargs)

    def plot_hits(self, **kwargs) -> tuple[Figure, Axes]:
        """Scatter plot of all hits across all scans colored by ON/OFF role.

        Args:
            **kwargs: ``ax`` (axes to draw on), ``figsize`` (for a new figure; default
                (9, 4)); the rest are passed to hyperseti.viz.plot_hits.

        Returns:
            (Figure, Axes): the figure and axes.
        """
        import matplotlib.pyplot as plt
        from ..viz import plot_hits
        ax = kwargs.pop('ax', None)
        figsize = kwargs.pop('figsize', (9, 4))
        parts = []
        for idx, s in enumerate(self.scans):
            if s.hits is not None and len(s.hits):
                h = s.hits.copy()
                h['scan_idx'] = idx
                h['role'] = 'ON' if s.is_on else 'OFF'
                parts.append(h)
        fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=figsize)
        if not parts:
            ax.text(0.5, 0.5, "No hits in cadence", transform=ax.transAxes, ha='center', va='center')
            return fig, ax
        all_hits = pd.concat(parts, ignore_index=True)
        on_df = all_hits[all_hits['role'] == 'ON']
        off_df = all_hits[all_hits['role'] == 'OFF']
        color_by = kwargs.pop('color_by', None)
        off_kw = {'color': 'tab:gray', 'alpha': 0.6, **kwargs, 'color_by': color_by, 'label': 'OFF'}
        on_kw = {'color': 'tab:red', 'alpha': 0.85, **kwargs, 'color_by': color_by, 'label': 'ON'}
        if color_by is not None:
            off_kw.pop('color', None)
            on_kw.pop('color', None)
        if len(off_df):
            plot_hits(off_df, ax=ax, **off_kw)
        if len(on_df):
            plot_hits(on_df, ax=ax, **on_kw)
        ax.legend(loc='best')
        ax.set_title(f"Cadence hits ({len(on_df)} ON, {len(off_df)} OFF)")
        return fig, ax

    def browse_scan(self, scan_idx: int, data_dir: str | os.PathLike | None = None) -> HitBrowser:
        """Open a ``HitBrowser`` for scan ``scan_idx``.

        Args:
            scan_idx (int): index of the scan in ``self.scans``.
            data_dir (str or PathLike): directory to look for the scan's file in if it
                has moved (by basename). None: use the stored filename.

        Returns:
            HitBrowser: browser over the scan's data and a copy of its hit table.
        """
        from ..viz import HitBrowser
        from ..io.load_data import load_data
        scan = self.scans[int(scan_idx)]
        ds = load_data(scan.resolve_path(data_dir))
        hits_df = scan.hits.copy() if scan.hits is not None else pd.DataFrame()
        return HitBrowser(ds, hits_df, config=self.config)

    def to_db(self, filename: str | os.PathLike, mode: str = 'a', overwrite: bool = False) -> None:
        """Persist all scans' hit tables into a ``HitDatabase``.

        Each scan is stored as one observation named by its file basename (or
        ``scan_NN`` if it has no filename), with ``self.config``.

        Args:
            filename (str or PathLike): hit database path (.hitdb).
            mode (str): HitDatabase open mode, e.g. 'a' (append) or 'w' (overwrite file).
            overwrite (bool): replace observations already in the database.

        Raises:
            ValueError: If two scans have the same file basename.
        """
        from ..io.hit_db import HitDatabase
        from ..processing.output.observations import check_unique_names, obs_id
        check_unique_names([s.filename for s in self.scans if s.filename], obs_id, 'observation')
        with HitDatabase(filename, mode=mode) as db:
            for idx, s in enumerate(self.scans):
                obs_id = os.path.basename(s.filename) if s.filename else f"scan_{idx:02d}"
                hits_df = s.hits if s.hits is not None else pd.DataFrame()
                db.add_obs(
                    obs_id, hits_df,
                    input_filename=s.filename or None,
                    config=self.config,
                    overwrite=overwrite,
                )
