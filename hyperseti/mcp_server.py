""" MCP server that exposes hyperseti to AI agents

Run it with ``hyperseti-mcp`` (stdio, for agents that launch it as a subprocess) or
``hyperseti-mcp --transport streamable-http --port 8765``. It needs the ``mcp`` extra
(``pip install "hyperseti[mcp]"``); the search tools also need CuPy.

The tools take file paths on the machine the server runs on. Set ``HYPERSETI_MCP_ROOTS``
to a list of directories separated by ``os.pathsep`` (``:`` on Linux) to restrict which
files the server may read and write; without it, any path the user can access is allowed.

Example client configuration (Claude Code ``.mcp.json``)::

    {"mcpServers": {"hyperseti": {"command": "hyperseti-mcp",
                                  "env": {"HYPERSETI_MCP_ROOTS": "/data/seti"}}}}
"""
from __future__ import annotations

import argparse
import functools
import inspect
import io
import json
import os
import sys
import threading
import time
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

# Plots are rendered to PNG in a server process with no display
os.environ.setdefault('MPLBACKEND', 'Agg')

import anyio
import yaml
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.types import ToolAnnotations

import hyperseti
from hyperseti.log import get_logger

if TYPE_CHECKING:
    import pandas as pd

logger = get_logger('hyperseti.mcp_server')

# Columns returned by default when a tool lists hits (those missing from a table are skipped)
DEFAULT_HIT_COLUMNS = ['hit_index', 'f_start', 'drift_rate', 'snr', 'boxcar_size', 'channel_idx',
                       'beam_idx', 'ddsk', 'hit_sk', 'coarse_channel', 't_start',
                       'screen_pass', 'screen_flags']

# One search at a time: a search can fill the GPU, and two at once would run out of memory
_gpu_lock = threading.Lock()

INSTRUCTIONS = """\
hyperseti searches radio spectrometer data (.h5 or .fil filterbank files) for narrowband
signals drifting in frequency (SETI technosignature searches), and analyses the hits.

Suggested order: hyperseti_status (is a GPU available?), inspect_file (what is in the
data?), get_config (check the search settings), run_search (GPU; writes hits to a file),
then read_hits, screen_hits and plot_hit to look at the results. search_cadence runs an
ON/OFF cadence search over several files. Only run_search and search_cadence need a GPU.

hit_index is a hit's row in the stored table (sorted by descending snr); pass it to
plot_hit. S/N values are hyperseti's own and are not comparable with turboSETI or seticore.
Common options have flat overrides (max_dd, threshold, ...); set_values reaches any option
by dotted key, e.g. {"preprocess.flagging.sk.n_sigma_upper": 8}. Values derived from the data
are 'auto'. A hit database (.hitdb) is a directory of Parquet files, one per observation.
The resource hyperseti://config/schema documents every config option, and
hyperseti://hit-table/columns every hit-table column.
"""

mcp = MCPServer(
    name='hyperseti',
    title='hyperseti narrowband SETI search',
    instructions=INSTRUCTIONS,
    version=hyperseti.__version__,
    website_url='https://hyperseti.readthedocs.io',
)

# Errors caused by the arguments or the machine (bad path, invalid config, bad query, no GPU,
# out of GPU memory). The SDK shows the client only a generic message for other exceptions,
# so these are re-raised as ToolError to let the agent read what went wrong and retry.
_ANTICIPATED = (ValueError, KeyError, IndexError, OSError, RuntimeError, ImportError,
                MemoryError, SyntaxError, NameError)


def _tool(**kwargs: Any):
    """Register a tool, reporting anticipated errors to the client as ToolError."""
    def decorator(fn):
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def wrapper(*args, **kw):
                try:
                    return await fn(*args, **kw)
                except _ANTICIPATED as err:
                    raise ToolError(f"{type(err).__name__}: {err}") from err
        else:
            @functools.wraps(fn)
            def wrapper(*args, **kw):
                try:
                    return fn(*args, **kw)
                except _ANTICIPATED as err:
                    raise ToolError(f"{type(err).__name__}: {err}") from err
        mcp.tool(**kwargs)(wrapper)
        return fn
    return decorator


_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True,
                             open_world_hint=False)
_WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False,
                          open_world_hint=False)


# ---------------------------------------------------------------- helpers

def _route_logs_to_stderr() -> None:
    """Send hyperseti's log output to stderr instead of stdout.

    hyperseti logs to stdout by default, which is the protocol channel of the stdio
    transport. The MCP SDK also diverts file descriptor 1 while it serves stdio; this
    keeps the logs readable on the other transports too.
    """
    import logbook
    from hyperseti import log
    try:
        log.log_to_screen.pop_application()
    except AssertionError:   # another handler was pushed on top; leave the stack alone
        pass
    handler = logbook.StreamHandler(sys.stderr, bubble=False)
    handler.format_string = log.log_to_screen.format_string
    handler.push_application()


def _allowed_roots() -> list[Path]:
    """Directories named in HYPERSETI_MCP_ROOTS (empty list means no restriction)."""
    raw = os.environ.get('HYPERSETI_MCP_ROOTS', '')
    return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]


def _check_path(path: str, must_exist: bool = True) -> Path:
    """Resolve ``path`` and check it against HYPERSETI_MCP_ROOTS.

    Raises:
        PermissionError: If the path is outside every allowed root.
        FileNotFoundError: If ``must_exist`` and the path does not exist.
    """
    p = Path(path).expanduser().resolve()
    roots = _allowed_roots()
    if roots and not any(p.is_relative_to(r) for r in roots):
        raise PermissionError(f"{p} is outside the directories allowed by HYPERSETI_MCP_ROOTS: "
                              f"{[str(r) for r in roots]}")
    if must_exist and not p.exists():
        raise FileNotFoundError(f"{p} does not exist")
    return p


def _is_hit_database(path: Path) -> bool:
    """True for names that find_et writes as a hit database (anything not csv/dat/hits/stamps)."""
    name = path.name.lower()
    return not name.endswith(('.csv', '.dat', '.hits', '.stamps', '.stamps.h5'))


def _is_existing_hit_database(path: Path) -> bool:
    """True if ``path`` already holds a hit database: a Parquet directory or an HDF5 file."""
    from hyperseti.io.hit_db import is_parquet_hit_database
    if path.is_dir():
        return is_parquet_hit_database(path)
    import h5py
    return path.is_file() and h5py.is_hdf5(path)


def _check_output(path: str, overwrite: bool) -> Path:
    """Resolve an output path; refuse to replace an existing flat file unless ``overwrite``.

    Hit databases are opened in append mode (one observation per obs_id), so an existing
    hit database is allowed; replacing an observation in it is controlled separately. Any
    other existing file or directory at a hit database path is refused.
    """
    p = _check_path(path, must_exist=False)
    if p.exists() and _is_hit_database(p):
        if not _is_existing_hit_database(p):
            raise FileExistsError(f"{p} exists and is not a hyperseti hit database; choose another output_path")
    elif p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists; pass overwrite=true to replace it")
    if not p.parent.is_dir():
        raise FileNotFoundError(f"Output directory {p.parent} does not exist")
    return p


def _records(df: pd.DataFrame, columns: list[str] | None = None, limit: int = 20) -> list[dict]:
    """Convert the first ``limit`` rows of a DataFrame to JSON-safe dicts (NaN becomes null)."""
    cols = [c for c in (columns or DEFAULT_HIT_COLUMNS) if c in df.columns]
    if not cols:
        cols = list(df.columns)
    return json.loads(df[cols].head(max(limit, 0)).to_json(orient='records', double_precision=10))


def _with_hit_index(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``hit_index``, the row position in the stored table, before any sort or filter."""
    df = df.reset_index(drop=True)
    if 'hit_index' not in df.columns:
        df.insert(0, 'hit_index', range(len(df)))
    return df


def _load_hits(hits_path: str, obs_id: str | None) -> pd.DataFrame:
    from hyperseti.convert import load_hit_table
    return _with_hit_index(load_hit_table(_check_path(hits_path), obs_id=obs_id))


def _to_float(x: Any) -> float:
    return float(getattr(x, 'value', x))


def _changed(cfg: dict, base: dict) -> dict:
    """Nested dict of the entries in ``cfg`` that differ from ``base``."""
    out = {}
    for key, val in cfg.items():
        ref = base.get(key) if isinstance(base, dict) else None
        if isinstance(val, dict) and isinstance(ref, dict):
            sub = _changed(val, ref)
            if sub:
                out[key] = sub
        elif val != ref:
            out[key] = val
    return out


def _require_gpu() -> None:
    if not hyperseti.HAS_CUPY:
        raise RuntimeError("This tool needs an NVIDIA GPU and CuPy, which this server does not have. "
                           "Install a CuPy extra, e.g. pip install 'hyperseti[cuda12]'. "
                           "Hit tables, screening and plots still work without a GPU.")


def _pipeline_config(preset: str, config_path: str | None) -> str:
    return str(_check_path(config_path)) if config_path else preset


# ---------------------------------------------------------------- tools

@_tool(annotations=_READ_ONLY)
def hyperseti_status() -> dict[str, Any]:
    """Report the hyperseti version, whether a GPU search is possible, the GPUs and their
    free memory, the config presets, and the directories this server may access."""
    from hyperseti.config import CONFIG_PRESETS
    gpus = []
    if hyperseti.HAS_CUPY:
        import cupy as cp
        for i in range(cp.cuda.runtime.getDeviceCount()):
            name = cp.cuda.runtime.getDeviceProperties(i)['name']
            with cp.cuda.Device(i):
                free, total = cp.cuda.Device(i).mem_info
            gpus.append({'gpu_id': i, 'name': name.decode() if isinstance(name, bytes) else name,
                         'free_mb': free // 2**20, 'total_mb': total // 2**20})
    roots = _allowed_roots()
    return {
        'version': hyperseti.__version__,
        'gpu_search_available': bool(hyperseti.HAS_CUPY and gpus),
        'gpus': gpus,
        'presets': sorted(CONFIG_PRESETS),
        'allowed_roots': [str(r) for r in roots] or 'unrestricted',
    }


@_tool(annotations=_READ_ONLY)
def inspect_file(path: str) -> dict[str, Any]:
    """Read the header of a .h5 or .fil spectrometer file without loading the spectra.

    Returns the array shape, frequency range and channel width, time resolution, number of
    coarse channels, source name, and the drift-rate resolution of a search.

    Args:
        path: Path to the data file.
    """
    from hyperseti.io import load_data
    p = _check_path(path)
    ds = load_data(p)
    try:
        f, t = ds.scales['frequency'], ds.scales['time']
        n_time, n_beam, n_chan = (int(n) for n in ds.data.shape)
        fch1, foff = _to_float(f.val_start), _to_float(f.val_step)
        tsamp = float(t.time_delta.to_value('s'))
        f_edges = sorted([fch1, fch1 + foff * (n_chan - 1)])
        nfpc = ds.attrs.get('nfpc')
        info = {
            'path': str(p),
            'source': ds.attrs.get('source', ''),
            'dims': list(ds.dims),
            'n_time': n_time, 'n_beam': n_beam, 'n_chan': n_chan,
            'fch1_mhz': fch1,
            'channel_width_hz': foff * 1e6,
            'f_min_mhz': f_edges[0], 'f_max_mhz': f_edges[1],
            'tsamp_s': tsamp,
            'tstart_mjd': float(t.time_start.mjd),
            'duration_s': tsamp * n_time,
            # Smallest drift step of the dedoppler: one channel over the observation
            'drift_resolution_hz_s': abs(foff) * 1e6 / (tsamp * max(n_time - 1, 1)),
            'nfpc': nfpc,
            'n_coarse_channels': (n_chan // nfpc) if nfpc else None,
            'telescope_id': ds.attrs.get('telescope_id'),
        }
        if 'sky_coord' in ds.attrs:
            info['sky_coord'] = ds.attrs['sky_coord'].to_string('hmsdms')
        return info
    finally:
        ds.close()


@_tool(annotations=_READ_ONLY)
def get_config(preset: str = 'standard', config_path: str | None = None,
               overrides: dict[str, Any] | None = None, set_values: dict[str, Any] | None = None,
               changed_only: bool = True) -> dict[str, Any]:
    """Build and validate a search config from a preset or YAML file plus overrides.

    Use this before run_search to check settings. Presets: standard, cadence, gbt, wideband.

    Args:
        preset: Preset name (ignored when config_path is given).
        config_path: Optional YAML config file.
        overrides: Flat overrides, e.g. {"max_dd": 4.0, "threshold": 15, "n_boxcar": 4}.
        set_values: Any option by dotted key, applied after overrides, e.g.
            {"dedoppler.plan": "optimal", "preprocess.flagging.sk.n_sigma_upper": 8}.
        changed_only: Return only the settings that differ from the 'standard' defaults.

    Returns:
        valid (bool), errors (str, when invalid), config_yaml (the resolved config) and
        warnings (settings that would have no effect).
    """
    from hyperseti.config import DEFAULT_CONFIG, config_warnings, resolve_config
    try:
        cfg = resolve_config(_pipeline_config(preset, config_path), set_values=set_values,
                             **(overrides or {}))
    except ValueError as err:
        return {'valid': False, 'errors': str(err)}
    shown = _changed(cfg, DEFAULT_CONFIG) if changed_only else cfg
    return {'valid': True, 'config_yaml': yaml.safe_dump(shown, sort_keys=False) if shown else '{}\n',
            'warnings': config_warnings(cfg)}


@_tool(annotations=_WRITES)
async def run_search(path: str, preset: str = 'standard', config_path: str | None = None,
                     overrides: dict[str, Any] | None = None, set_values: dict[str, Any] | None = None,
                     output_path: str | None = None, obs_id: str | None = None,
                     overwrite: bool = False, max_hits: int = 20, gpu_id: int = 0) -> dict[str, Any]:
    """Search one data file for drifting narrowband signals (needs a GPU).

    Searches can take from seconds to many minutes, depending on file size and max_dd.

    Args:
        path: .h5 or .fil data file.
        preset: Config preset: standard, cadence, gbt or wideband.
        config_path: Optional YAML config (replaces the preset).
        overrides: Flat config overrides, e.g. {"max_dd": 4.0, "threshold": 15}.
        set_values: Any config option by dotted key, e.g. {"dedoppler.plan": "optimal"}.
        output_path: Where to save the hits. The extension picks the format: .csv, .dat,
            .hits, .stamps.h5, or anything else (e.g. .hitdb) for a hit database that can
            hold several observations: a directory of Parquet files (an HDF5 file for
            .h5 / .hdf5 names, or when appending to an existing HDF5 database). None
            saves nothing.
        obs_id: Observation name inside a hit database (default: the data file name).
        overwrite: Replace an existing output file, or an existing obs_id in a hit database.
        max_hits: Number of top hits (by S/N) to return.
        gpu_id: GPU to use.

    Returns:
        summary, n_hits, the top hits, output_path and elapsed_s.
    """
    _require_gpu()
    data = _check_path(path)
    out = _check_output(output_path, overwrite) if output_path else None
    pipeline_config = _pipeline_config(preset, config_path)

    def _search() -> dict[str, Any]:
        t0 = time.perf_counter()
        with _gpu_lock, hyperseti.find_et(str(data), pipeline_config,
                                          filename_out=str(out) if out else None,
                                          obs_id=obs_id, overwrite_obs=overwrite,
                                          gpu_id=gpu_id, verbose=False, set_values=set_values,
                                          **(overrides or {})) as hb:
            hits = _with_hit_index(hb.hit_table)
            return {
                'summary': json.loads(hb.summary().to_json(orient='records'))[0],
                'n_hits': len(hits),
                'hits': _records(hits, limit=max_hits),
                'output_path': str(out) if out else None,
                'elapsed_s': round(time.perf_counter() - t0, 2),
            }

    return await anyio.to_thread.run_sync(_search)


@_tool(annotations=_READ_ONLY)
def read_hits(hits_path: str, obs_id: str | None = None, query: str | None = None,
              sort_by: str = 'snr', ascending: bool = False, limit: int = 20,
              columns: list[str] | None = None) -> dict[str, Any]:
    """Read hits from a .csv hit table or a hit database (a .hitdb directory, or an HDF5 file).

    Args:
        hits_path: Hit table: a .csv file or a hit database.
        obs_id: Observation in a hit database (needed when it holds more than one).
        query: Optional pandas query, e.g. "snr > 30 and abs(drift_rate) > 0.05".
        sort_by: Column to sort by.
        ascending: Sort order.
        limit: Maximum number of rows to return.
        columns: Columns to return (default: the main ones; all names are listed in
            columns_available).
    """
    hits = _load_hits(hits_path, obs_id)
    selected = hits.query(query) if query else hits
    if sort_by:
        selected = selected.sort_values(sort_by, ascending=ascending)
    return {
        'n_total': len(hits),
        'n_selected': len(selected),
        'columns_available': list(hits.columns),
        'hits': _records(selected, columns, limit),
    }


@_tool(annotations=_READ_ONLY)
def list_observations(db_path: str) -> dict[str, Any]:
    """List the observations in a hit database, with hit counts, max S/N and frequency range.

    Also reports the storage format: 'parquet' (a directory) or 'hdf5' (one file)."""
    from hyperseti.io import HitDatabase
    with HitDatabase(str(_check_path(db_path)), mode='r') as db:
        summary = db.summary()
        fmt = db.format
    return {'format': fmt, 'observations': json.loads(summary.to_json(orient='records', double_precision=10))}


@_tool(name='screen_hits', annotations=_READ_ONLY)
def screen_hits_tool(hits_path: str, rules: str = 'gbt_seticore2', telescope: str | None = None,
                     obs_id: str | None = None, limit: int = 20) -> dict[str, Any]:
    """Apply RFI screening rules to a hit table and report what passes (does not change the file).

    Args:
        hits_path: Hit table (.csv or hit database).
        rules: Bundled rule set ('gbt_seticore2', 'multibeam') or a YAML rules file.
        telescope: Telescope name or sigproc id; default is the telescope_id column.
        obs_id: Observation in a hit database.
        limit: Number of passing hits to return.

    Returns:
        n_hits, n_pass, the number of hits failing each rule, and the top passing hits.
    """
    from hyperseti.screening import SCREEN_FLAGS, screen_hits
    hits = _load_hits(hits_path, obs_id)
    rule_arg = str(_check_path(rules)) if rules.endswith(('.yaml', '.yml')) else rules
    screened = screen_hits(hits, rule_arg, telescope=telescope)
    flags = screened['screen_flags'].astype(int)
    passing = screened[screened['screen_pass']].sort_values('snr', ascending=False)
    return {
        'n_hits': len(screened),
        'n_pass': len(passing),
        'n_failing_by_rule': {name: int(((flags & bit) > 0).sum()) for name, bit in SCREEN_FLAGS.items()},
        'passing_hits': _records(passing, limit=limit),
    }


@_tool(annotations=_READ_ONLY)
async def plot_hit(data_path: str, hits_path: str, hit_index: int = 0, obs_id: str | None = None,
                   plot: Literal['waterfall', 'dedoppler', 'ddsk', 'dual', 'triple'] = 'dual',
                   padding: int = 128) -> Image:
    """Plot a postage stamp of one hit as a PNG image (works without a GPU).

    Args:
        data_path: The .h5 or .fil file the hits were found in.
        hits_path: Hit table (.csv or hit database).
        hit_index: The hit's hit_index (row in the stored table, as read_hits reports it).
        obs_id: Observation in a hit database.
        plot: 'waterfall', 'dedoppler', 'ddsk', 'dual' (waterfall + dedoppler) or 'triple'.
        padding: Channels shown on each side of the hit.
    """
    from hyperseti.hit_browser import HitBrowser
    from hyperseti.io import load_data
    from matplotlib import pyplot as plt

    hits = _load_hits(hits_path, obs_id)
    if not 0 <= hit_index < len(hits):
        raise IndexError(f"hit_index {hit_index} is out of range: the table has {len(hits)} hits")
    data = _check_path(data_path)

    def _plot() -> bytes:
        with HitBrowser(load_data(data), hits) as hb:
            fig, _ = hb.view_hit(hit_index, padding=padding, plot=plot, overlay_hit=True)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            plt.close(fig)
            return buf.getvalue()

    return Image(data=await anyio.to_thread.run_sync(_plot), format='png')


@_tool(annotations=_WRITES)
def convert_hits(hits_path: str, data_path: str, to: Literal['dat', 'hits', 'stamps'],
                 output_path: str | None = None, obs_id: str | None = None,
                 overwrite: bool = False) -> dict[str, Any]:
    """Convert a hit table to turboSETI .dat, seticore .hits or hyperseti stamps (.stamps.h5).

    Args:
        hits_path: Hit table (.csv or hit database).
        data_path: The .h5 or .fil file the hits were found in.
        to: Output format.
        output_path: Output file; default is the data file name with the new extension,
            next to the data file.
        obs_id: Observation in a hit database.
        overwrite: Replace an existing output file.
    """
    from hyperseti.convert import convert
    data = _check_path(data_path)
    if output_path is None:
        stem = data.name.rsplit('.', 1)[0]
        output_path = str(data.parent / (stem + {'dat': '.dat', 'hits': '.hits', 'stamps': '.stamps.h5'}[to]))
    out = _check_output(output_path, overwrite)
    if out.exists() and overwrite:
        out.unlink()
    written = convert(str(_check_path(hits_path)), str(data), to, output=str(out), obs_id=obs_id)
    return {'output_path': written}


@_tool(annotations=_WRITES)
async def search_cadence(paths: list[str], preset: str = 'cadence', pattern: str = 'ABACAD',
                         method: Literal['seticore', 'hdbscan'] = 'seticore',
                         overrides: dict[str, Any] | None = None, set_values: dict[str, Any] | None = None,
                         db_out: str | None = None, max_events: int = 20, gpu_id: int = 0) -> dict[str, Any]:
    """Search an ON/OFF cadence of files and find events seen in ON scans only (needs a GPU).

    Args:
        paths: Data files in observing order.
        preset: Config preset; 'cadence' or 'gbt' (adds Green Bank RFI screening).
        pattern: Cadence pattern, one letter per file; 'A' marks ON scans.
        method: Event search: 'seticore' (per-hit ON/OFF windows) or 'hdbscan' (clustering).
        overrides: Flat config overrides, e.g. {"max_dd": 4.0}.
        set_values: Any config option by dotted key, e.g. {"hitsearch.threshold": 15}.
        db_out: Optional hit database (e.g. cadence.hitdb) to save every scan's hits to.
        max_events: Number of event rows to return.
        gpu_id: GPU to use.

    Returns:
        A per-scan summary, n_events and the event rows (one row per event and ON scan).
    """
    _require_gpu()
    files = [str(_check_path(p)) for p in paths]
    out = str(_check_output(db_out, overwrite=False)) if db_out else None

    def _search() -> dict[str, Any]:
        t0 = time.perf_counter()
        with _gpu_lock:
            res = hyperseti.find_et_cadence(files, preset, pattern=pattern, method=method,
                                            db_out=out, gpu_id=gpu_id, verbose=False,
                                            set_values=set_values, **(overrides or {}))
        events, _ = res
        n_events = int(events['event_id'].nunique()) if len(events) else 0
        return {
            'scans': json.loads(res.summary().to_json(orient='records', double_precision=10)),
            'n_events': n_events,
            'events': _records(events, ['event_id', 'scan_idx', 'filename', *DEFAULT_HIT_COLUMNS[1:]],
                               max_events),
            'db_out': out,
            'elapsed_s': round(time.perf_counter() - t0, 2),
        }

    return await anyio.to_thread.run_sync(_search)


# ---------------------------------------------------------------- resources

@mcp.resource('hyperseti://config/schema', mime_type='application/yaml',
              description='Every pipeline config option with its type, default and meaning')
def config_schema() -> str:
    return resources.files('hyperseti').joinpath('config_schema.yml').read_text()


@mcp.resource('hyperseti://config/preset/{name}', mime_type='application/yaml',
              description='Full config of a preset: standard, cadence, gbt or wideband')
def config_preset(name: str) -> str:
    from hyperseti.config import CONFIG_PRESETS
    if name not in CONFIG_PRESETS:
        raise ResourceNotFoundError(f"Unknown preset {name!r}; choose from {sorted(CONFIG_PRESETS)}")
    return yaml.safe_dump(CONFIG_PRESETS[name], sort_keys=False)


@mcp.resource('hyperseti://hit-table/columns', mime_type='application/yaml',
              description='Hit table columns, with units and meaning')
def hit_table_columns() -> str:
    return resources.files('hyperseti').joinpath('io', 'hit_db_schema.yml').read_text()


# ---------------------------------------------------------------- entry point

def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (``hyperseti-mcp``)."""
    parser = argparse.ArgumentParser(prog='hyperseti-mcp', description=__doc__.splitlines()[1])
    parser.add_argument('--transport', choices=['stdio', 'streamable-http'], default='stdio',
                        help='stdio (default) for agents that launch the server; '
                             'streamable-http to serve on a port')
    parser.add_argument('--host', default='127.0.0.1', help='Host for streamable-http')
    parser.add_argument('--port', type=int, default=8765, help='Port for streamable-http')
    args = parser.parse_args(argv)

    _route_logs_to_stderr()
    if args.transport == 'stdio':
        mcp.run('stdio')
    else:
        mcp.run('streamable-http', host=args.host, port=args.port)


if __name__ == '__main__':
    main()
