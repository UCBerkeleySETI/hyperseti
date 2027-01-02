"""MCP tools for generating diagnostic plots (postage stamps, spectra, events, summaries)."""
from __future__ import annotations

from typing import Any, Literal

from mcp.server.mcpserver import Image

from .helpers import _finalize_figure, _load_hits, _resolve_data_path, _run_plot, _to_float
from .security import _check_flat_output, _check_path, _is_existing_hit_database
from .server import _WRITES, _tool


@_tool(annotations=_WRITES)
async def plot_hit(hits_path: str, data_path: str | None = None, hit_index: int | None = None,
                   f_start_mhz: float | None = None, obs_id: str | None = None,
                   plot: Literal['waterfall', 'dedoppler', 'ddsk', 'dual', 'triple'] = 'dual',
                   padding: int = 128, dpi: int = 100, save_path: str | None = None,
                   overwrite: bool = False) -> Image | dict[str, Any]:
    """Plot a postage stamp of one hit as a PNG image (works without a GPU).

    Target a hit by ``hit_index`` (default 0) or by nearest frequency ``f_start_mhz``.
    If ``data_path`` is omitted and ``hits_path`` is a hit database, resolves the stored
    input file path automatically. If ``save_path`` is given, writes the PNG to disk and
    returns its path, byte size, and plotted hit metadata instead of base64 image tokens.

    Args:
        hits_path: Hit table (.csv or hit database).
        data_path: The .h5 or .fil file the hits were found in (optional for hit databases
            that record input_filepath).
        hit_index: The hit's hit_index (row in the stored table, as read_hits reports it).
        f_start_mhz: Optional frequency (MHz) to pick the nearest hit instead of hit_index.
        obs_id: Observation in a hit database.
        plot: 'waterfall', 'dedoppler', 'ddsk', 'dual' (waterfall + dedoppler) or 'triple'.
        padding: Channels shown on each side of the hit.
        dpi: PNG resolution (lower dpi reduces image payload size; default 100).
        save_path: Optional PNG path on disk (avoids returning base64 image tokens).
        overwrite: Replace an existing save_path.
    """
    from hyperseti.io import load_data
    from hyperseti.viz import HitBrowser

    hits = _load_hits(hits_path, obs_id)
    if len(hits) == 0:
        raise IndexError("Cannot plot: the hit table is empty (0 hits)")
    if f_start_mhz is not None:
        idx = int((hits['f_start'] - f_start_mhz).abs().idxmin())
    else:
        idx = 0 if hit_index is None else hit_index
    if not 0 <= idx < len(hits):
        raise IndexError(f"hit_index {idx} is out of range: the table has {len(hits)} hits")
    data = _resolve_data_path(hits_path, data_path, obs_id)
    obs_cfg = None
    hp = _check_path(hits_path)
    if _is_existing_hit_database(hp):
        from hyperseti.io import HitDatabase
        with HitDatabase(str(hp), mode='r') as db:
            obs_list = db.list_obs()
            oid = obs_id if obs_id is not None else (obs_list[0] if len(obs_list) == 1 else None)
            if oid is not None and oid in obs_list:
                obs_cfg = db.get_obs_config(oid)
    if save_path is not None:
        _check_flat_output(save_path, overwrite)

    def _plot() -> Image | dict[str, Any]:
        from matplotlib import rcParams
        figsize = rcParams['figure.figsize'] if plot in ('waterfall', 'dedoppler', 'ddsk') else None
        with HitBrowser(load_data(data), hits, config=obs_cfg) as hb:
            fig, _ = hb.view_hit(idx, padding=padding, plot=plot, overlay_hit=True, figsize=figsize)
            out = _finalize_figure(fig, dpi=dpi, save_path=save_path, overwrite=overwrite)
            if isinstance(out, dict):
                row = hits.iloc[idx]
                out['hit_index'] = int(idx)
                if 'f_start' in hits.columns:
                    out['f_start'] = float(row['f_start'])
            return out

    return await _run_plot(_plot)


@_tool(annotations=_WRITES)
async def plot_spectrum(data_path: str, f_min_mhz: float | None = None,
                        f_max_mhz: float | None = None,
                        reduce: Literal['mean', 'max', 'std'] = 'mean',
                        beam_id: int = 0, log: bool = False,
                        hits_path: str | None = None, obs_id: str | None = None,
                        dpi: int = 100, save_path: str | None = None,
                        overwrite: bool = False) -> Image | dict[str, Any]:
    """Plot a 1D bandpass / time-reduced spectrum of a .h5 or .fil file (works without a GPU).

    Useful for inspecting bandpass shape, coarse-channel rolloff, DC spikes, and RFI bands
    before running a search, or overlaying hits on a frequency sub-band.

    Args:
        data_path: Path to the .h5 or .fil spectrometer file.
        f_min_mhz: Optional lower frequency bound (MHz) to slice before plotting.
        f_max_mhz: Optional upper frequency bound (MHz) to slice before plotting.
        reduce: Time reduction: 'mean' (default), 'max', or 'std'.
        beam_id: Beam index to plot (default 0).
        log: Use a log y-axis scale.
        hits_path: Optional hit table (.csv or hit database) to overlay as vertical lines.
        obs_id: Observation in a hit database (when hits_path is a multi-obs database).
        dpi: PNG resolution (default 100).
        save_path: Optional PNG path on disk (avoids returning base64 image tokens).
        overwrite: Replace an existing save_path.
    """
    from matplotlib import rcParams

    from hyperseti.io import load_data
    from hyperseti.viz import overlay_hits, plot_spectrum as _plot_spectrum

    data = _check_path(data_path)
    hits = _load_hits(hits_path, obs_id) if hits_path is not None else None
    if save_path is not None:
        _check_flat_output(save_path, overwrite)

    def _render() -> Image | dict[str, Any]:
        ds = load_data(data)
        try:
            if f_min_mhz is not None or f_max_mhz is not None:
                f = ds.scales['frequency']
                fch1, foff = _to_float(f.val_start), _to_float(f.val_step)
                n_chan = int(ds.data.shape[ds.dims.index('frequency')])
                f_edges = sorted([fch1, fch1 + foff * (n_chan - 1)])
                lo = f_edges[0] if f_min_mhz is None else f_min_mhz
                hi = f_edges[1] if f_max_mhz is None else f_max_mhz
                if lo > hi:
                    raise ValueError(
                        f"Frequency range [{lo}, {hi}] MHz is invalid or outside the band "
                        f"[{f_edges[0]:.4f}, {f_edges[1]:.4f}] MHz"
                    )
                sub = ds.sel_freq(lo, hi, space='cpu')
            else:
                sub = ds
            fig, ax = _plot_spectrum(sub, xaxis='frequency', beam_id=beam_id,
                                     reduce=reduce, fbin='auto', log=log,
                                     figsize=rcParams['figure.figsize'])   # always a new figure
            if hits is not None and len(hits):
                f = sub.scales['frequency']
                fch1, foff = _to_float(f.val_start), _to_float(f.val_step)
                n_chan = int(sub.shape[sub.dims.index('frequency')])
                lo_f, hi_f = sorted([fch1, fch1 + foff * max(n_chan - 1, 0)])
                in_band = hits[(hits['f_start'] >= lo_f) & (hits['f_start'] <= hi_f)]
                if len(in_band):
                    overlay_hits(in_band, ax=ax)
            return _finalize_figure(fig, dpi=dpi, save_path=save_path, overwrite=overwrite)
        finally:
            ds.close()

    return await _run_plot(_render)


@_tool(annotations=_WRITES)
async def plot_event(events_path: str, data_paths: list[str], pattern: str = 'ABACAD',
                     event_id: int = 0, padding: int = 128, dpi: int = 100,
                     save_path: str | None = None, overwrite: bool = False) -> Image | dict[str, Any]:
    """Plot a stacked ON/OFF cadence waterfall for one candidate event (works without a GPU).

    Args:
        events_path: Path to an events .csv file (written by search_cadence or find_cadence_events).
        data_paths: The cadence .h5 or .fil files in observing order.
        pattern: Cadence pattern, one letter per file; files with the first letter are ON scans.
        event_id: Event ID to plot (default 0).
        padding: Channels shown on each side of the event.
        dpi: PNG resolution (default 100).
        save_path: Optional PNG path on disk (avoids returning base64 image tokens).
        overwrite: Replace an existing save_path.
    """
    import pandas as pd

    from hyperseti.cadence import Scan, parse_cadence
    from hyperseti.io import load_data
    from hyperseti.viz import plot_event as _plot_event

    ev_path = _check_path(events_path)
    files = [_check_path(p) for p in data_paths]
    on_flags = parse_cadence(pattern, len(files))
    if save_path is not None:
        _check_flat_output(save_path, overwrite)

    def _render() -> Image | dict[str, Any]:
        events = pd.read_csv(ev_path)
        if len(events) == 0:
            raise ValueError(f"{ev_path} contains 0 events")
        if event_id not in set(events['event_id']):
            avail = sorted(int(x) for x in events['event_id'].unique())
            raise IndexError(f"event_id {event_id} not found; available: {avail}")
        scans: list[Scan] = []
        for fpath, is_on in zip(files, on_flags):
            ds = load_data(fpath)
            try:
                scans.append(Scan.from_data_array(pd.DataFrame(), ds, is_on=is_on))
            finally:
                ds.close()
        fig, _ = _plot_event(events, scans, event_id=event_id, padding=padding)
        return _finalize_figure(fig, dpi=dpi, save_path=save_path, overwrite=overwrite)

    return await _run_plot(_render)


@_tool(annotations=_WRITES)
async def plot_summary(hits_path: str, kind: Literal['hits', 'screening'] = 'hits',
                       obs_id: str | None = None, dpi: int = 100,
                       save_path: str | None = None, overwrite: bool = False) -> Image | dict[str, Any]:
    """Plot a summary diagnostic figure for a hit table (works without a GPU).

    Args:
        hits_path: Hit table (.csv or hit database).
        kind: 'hits' (S/N, drift-rate, frequency distributions) or 'screening' (pass/fail by rule).
        obs_id: Observation in a hit database.
        dpi: PNG resolution (default 100).
        save_path: Optional PNG path on disk.
        overwrite: Replace an existing save_path.
    """
    from hyperseti.viz import plot_hit_summary, plot_screening_summary

    hits = _load_hits(hits_path, obs_id)
    if len(hits) == 0:
        raise ValueError("Cannot plot summary: the hit table is empty (0 hits)")
    if save_path is not None:
        _check_flat_output(save_path, overwrite)

    def _render() -> Image | dict[str, Any]:
        if kind == 'screening':
            if 'screen_flags' not in hits.columns:
                raise ValueError("Hit table has no 'screen_flags' column; run screen_hits first")
            fig, _ = plot_screening_summary(hits)
        else:
            fig, _ = plot_hit_summary(hits)
        return _finalize_figure(fig, dpi=dpi, save_path=save_path, overwrite=overwrite)

    return await _run_plot(_render)
