"""MCP server that exposes hyperseti to AI agents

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
import ast
import contextlib
import functools
import inspect
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

# Plots are rendered to PNG in a server process with no display.
os.environ.setdefault('MPLBACKEND', 'Agg')


def _ensure_writable_caches() -> None:
    """Redirect CuPy / Matplotlib caches to temp if $HOME is read-only (e.g. sandboxes)."""
    home = Path.home()
    if not os.access(home, os.W_OK):
        uid = getattr(os, 'getuid', lambda: 0)()
        base = Path(tempfile.gettempdir()) / f'hyperseti-mcp-{uid}'
        os.environ.setdefault('CUPY_CACHE_DIR', str(base / 'cupy'))
        os.environ.setdefault('MPLCONFIGDIR', str(base / 'matplotlib'))


_ensure_writable_caches()

import anyio  # noqa: E402
import yaml  # noqa: E402
from mcp.server.mcpserver import Context, Image, MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

import hyperseti  # noqa: E402
from hyperseti.utils.log import get_logger  # noqa: E402

if TYPE_CHECKING:
    import pandas as pd

logger = get_logger('hyperseti.mcp_server')

# A quoted string, or a backticked column name (group 1), in a hit query
_BACKTICK_OR_STRING = re.compile(r'"(?:\\.|[^"\\])*"' r"|'(?:\\.|[^'\\])*'" r'|`([^`]*)`')

# Columns returned by default when a tool lists hits (those missing from a table are skipped)
DEFAULT_HIT_COLUMNS = ['hit_index', 'f_start', 'f_corrected', 'drift_rate', 'snr', 'boxcar_size',
                       'channel_idx', 'beam_idx', 'ddsk', 'hit_sk', 'coarse_channel', 't_start',
                       'comb_n_teeth', 'comb_spacing_hz', 'component_id', 'signal_class',
                       'rfi_source', 'rfi_category', 'screen_pass', 'screen_flags']

# One search at a time: a search can fill the GPU, and two at once would run out of memory
_gpu_lock = threading.Lock()

# One plot at a time: tools run in worker threads, and pyplot's state is shared by all of them
_plot_lock = threading.Lock()

# Functions allowed in hit queries (the elementwise ones that pandas implements itself)
QUERY_FUNCTIONS = frozenset({'abs', 'sqrt', 'exp', 'log', 'log10', 'log1p', 'expm1', 'floor', 'ceil',
                             'sin', 'cos', 'tan', 'arcsin', 'arccos', 'arctan', 'arctan2',
                             'sinh', 'cosh', 'tanh'})

# Syntax allowed in hit queries: column names, literals, comparisons, arithmetic, boolean logic
_QUERY_NODES = (ast.Expression, ast.Name, ast.Load, ast.Constant, ast.List, ast.Tuple, ast.Call,
                ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Invert, ast.USub, ast.UAdd,
                ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
                ast.BitAnd, ast.BitOr, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
                ast.GtE, ast.In, ast.NotIn)

# Largest power of a constant in a hit query (Python integers have no size limit)
MAX_QUERY_EXPONENT = 32

INSTRUCTIONS = """\
hyperseti searches radio spectrometer data (.h5 or .fil filterbank files) for narrowband
signals drifting in frequency (SETI technosignature searches), and analyses the hits.

Suggested order:
1. hyperseti_status (is a GPU available? what presets/rules/catalogs/flagging/roots exist?)
2. list_files (discover .h5/.fil data files and .hitdb databases), inspect_file (read header),
   and plot_spectrum (inspect bandpass and RFI environment)
3. get_config / explain_config (check pipeline flow or look up search settings without loading the full schema)
4. run_search, run_batch_search, or search_cadence (GPU; writes hits to a file or .hitdb;
   comb-aware blanking and Stage 2 morphology/RFI classification are enabled by default)
5. list_observations, inspect_observation, read_hits, query_database, classify_hits, screen_hits,
   find_cadence_events (CPU), plot_hit, plot_event, plot_summary, convert_hits.

Only run_search, run_batch_search, and search_cadence need a GPU.
hit_index is a hit's row in the stored table (sorted by descending snr); pass it to plot_hit.
S/N values are hyperseti's own and are not comparable with turboSETI or seticore.
Common options have flat overrides (max_dd, threshold, ...); set_values reaches any option
by dotted key, e.g. {"preprocess.flagging.sk.n_sigma_upper": 8}. Values derived from the data
are 'auto'. A hit database (.hitdb) is a directory of Parquet files, one per observation.
Resources: hyperseti://config/schema, hyperseti://config/preset/{name},
hyperseti://hit-table/columns, hyperseti://screening/rules, hyperseti://screening/rules/{name},
hyperseti://preflag/files, hyperseti://preflag/files/{name},
hyperseti://catalogs, hyperseti://catalogs/{name}.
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
                MemoryError, SyntaxError, NameError, TypeError, yaml.YAMLError)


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
# For every tool that can write a file, since each can also replace one (overwrite=true)
_WRITES = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False,
                          open_world_hint=False)


# ---------------------------------------------------------------- helpers

def _route_logs_to_stderr() -> None:
    """Send hyperseti's log output to stderr instead of stdout.

    hyperseti logs to stdout by default, which is the protocol channel of the stdio
    transport. The MCP SDK also diverts file descriptor 1 while it serves stdio; this
    keeps the logs readable on the other transports too.
    """
    import logbook
    from hyperseti.utils import log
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


def _in_allowed_roots(resolved: Path) -> bool:
    """True if ``resolved`` (a path with symlinks already resolved) may be accessed."""
    roots = _allowed_roots()
    return not roots or any(resolved.is_relative_to(r) for r in roots)


def _check_path(path: str, must_exist: bool = True) -> Path:
    """Resolve ``path`` and check it against HYPERSETI_MCP_ROOTS.

    Raises:
        PermissionError: If the path is outside every allowed root.
        FileNotFoundError: If ``must_exist`` and the path does not exist.
    """
    p = Path(path).expanduser().resolve()
    if not _in_allowed_roots(p):
        roots = _allowed_roots()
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
    """True if ``path`` already holds a hit database: a Parquet directory or an HDF5 hitdb."""
    from hyperseti.io.hit_db import DB_CLASS, is_parquet_hit_database
    if path.is_dir():
        return is_parquet_hit_database(path)
    import h5py
    if not (path.is_file() and h5py.is_hdf5(path)):
        return False
    try:
        with h5py.File(path, 'r') as h5:
            cls = h5.attrs.get('CLASS')
            if isinstance(cls, bytes):
                cls = cls.decode(errors='ignore')
            return cls == DB_CLASS
    except OSError:
        return False


def _check_parent(p: Path) -> None:
    if not p.parent.is_dir():
        raise FileNotFoundError(f"Output directory {p.parent} does not exist")


def _check_hitdb_output(path: str) -> Path:
    """Resolve a hit database output path.

    An existing hit database is allowed, because observations are appended to it (replacing
    one of them is controlled separately). Anything else at that path is refused, and so are
    the names of flat hit files (such as ``.csv``).
    """
    p = _check_path(path, must_exist=False)
    if not _is_hit_database(p):
        raise ValueError(f"{p} is not a hit database name; use e.g. {p.stem}.hitdb")
    if p.exists() and not _is_existing_hit_database(p):
        raise FileExistsError(f"{p} exists and is not a hyperseti hit database; choose another output path")
    _check_parent(p)
    return p


def _check_flat_output(path: str, overwrite: bool) -> Path:
    """Resolve a flat file output path (e.g. PNG or CSV); refuse to overwrite unless allowed.

    Directories and hit databases are never replaced by a flat file.
    """
    p = _check_path(path, must_exist=False)
    if p.is_dir() or (p.exists() and _is_existing_hit_database(p)):
        raise FileExistsError(f"{p} is a directory or hit database; choose another output path")
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists; pass overwrite=true to replace it")
    _check_parent(p)
    return p


def _check_output(path: str, overwrite: bool) -> Path:
    """Resolve a hit table output path: a hit database or a flat file, by its name."""
    if _is_hit_database(_check_path(path, must_exist=False)):
        return _check_hitdb_output(path)
    return _check_flat_output(path, overwrite)


def _refuse_existing_obs(db_path: Path, obs_ids: list[str]) -> None:
    """Raise FileExistsError if the hit database already holds any of ``obs_ids``."""
    if not db_path.exists():
        return
    from hyperseti.io import HitDatabase
    with HitDatabase(str(db_path), mode='r') as db:
        clash = sorted(set(obs_ids) & set(db.list_obs()))
    if clash:
        raise FileExistsError(f"{db_path} already holds {clash}; pass overwrite=true to replace")


def _check_scan_db(db_path: Path, files: list[str], overwrite: bool) -> None:
    """Check that several files can be stored in one hit database, each under its file name."""
    names = [os.path.basename(f) for f in files]
    repeated = sorted(name for name, n in Counter(names).items() if n > 1)
    if repeated:
        raise ValueError(f"Observations are named by file name, but several files are called {repeated}; "
                         "rename them or use separate hit databases")
    if not overwrite:
        _refuse_existing_obs(db_path, names)


def _json_number(x: Any, digits: int) -> float | None:
    """Round ``x``; None if it is not finite, since JSON has no NaN or infinity."""
    x = float(x)
    return round(x, digits) if math.isfinite(x) else None


def _records(df: pd.DataFrame, columns: list[str] | None = None, limit: int = 20,
             offset: int = 0) -> list[dict]:
    """Convert a slice of a DataFrame to JSON-safe dicts (NaN becomes null)."""
    if columns is not None:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise ValueError(f"Unknown column(s): {missing}. Available: {list(df.columns)}")
        cols = list(columns)
    else:
        cols = [c for c in DEFAULT_HIT_COLUMNS if c in df.columns]
        if not cols:
            cols = list(df.columns)
    start = max(offset, 0)
    end = start + max(limit, 0)
    return json.loads(df[cols].iloc[start:end].to_json(orient='records', double_precision=10))


def _page(df: pd.DataFrame, columns: list[str] | None, limit: int, offset: int) -> dict[str, Any]:
    """One page of hits, with the offset, limit and whether more rows follow."""
    start, lim = max(offset, 0), max(limit, 0)
    rows = _records(df, columns, limit=lim, offset=start)
    return {'offset': start, 'limit': lim, 'has_more': (start + len(rows)) < len(df), 'hits': rows}


def _check_arithmetic(node: ast.BinOp) -> None:
    """Refuse arithmetic on constants that could take unbounded time or memory.

    Python evaluates constants with unlimited precision, so ``9**9**9`` or ``'a' * 10**12``
    would hang the server or fill its memory.

    Raises:
        ValueError: If the operation repeats text or a list, or raises to a large or nested power.
    """
    for operand in (node.left, node.right):
        if (isinstance(operand, (ast.List, ast.Tuple))
                or (isinstance(operand, ast.Constant) and isinstance(operand.value, (str, bytes)))):
            raise ValueError("Arithmetic in a query only works on numbers and columns")
    has_column = any(isinstance(n, ast.Name) for n in ast.walk(node))
    if isinstance(node.op, ast.Pow) and not has_column:
        exponent = node.right.operand if isinstance(node.right, ast.UnaryOp) else node.right
        if not (isinstance(exponent, ast.Constant) and isinstance(exponent.value, (int, float))
                and exponent.value <= MAX_QUERY_EXPONENT):
            raise ValueError(f"A power of a constant in a query must be a number up to {MAX_QUERY_EXPONENT}")
        if any(isinstance(n, ast.Pow) for n in ast.walk(node.left)):
            raise ValueError("A power of a power is not allowed in a query")


def _check_query(expr: str) -> None:
    """Check that a hit query only compares and combines columns.

    ``DataFrame.eval`` can reach Python objects through ``@name`` and attribute access, which
    would let a query run arbitrary code. Only the syntax in ``_QUERY_NODES`` and calls to
    ``QUERY_FUNCTIONS`` are accepted.

    Raises:
        ValueError: If the expression is not valid or uses anything else.
    """
    # pandas evaluates each line separately, so more than one could hide code in a string
    if len(expr.splitlines()) != 1:
        raise ValueError("query must be a single, non-empty line")
    try:
        tree = ast.parse(expr, mode='eval')
    except SyntaxError as err:
        raise ValueError(f"Invalid query {expr!r}: {err.msg} ('@' variables are not supported)") from err
    for node in ast.walk(tree):
        if not isinstance(node, _QUERY_NODES):
            raise ValueError(f"{type(node).__name__} is not allowed in a query; use column names, "
                             f"comparisons, arithmetic, and/or/not/in, and {sorted(QUERY_FUNCTIONS)}")
        if isinstance(node, ast.Call) and (node.keywords or not isinstance(node.func, ast.Name)
                                           or node.func.id not in QUERY_FUNCTIONS):
            raise ValueError(f"Only these functions are allowed in a query: {sorted(QUERY_FUNCTIONS)}")
        if isinstance(node, ast.Name) and node.id.startswith('__'):
            raise ValueError(f"Name {node.id!r} is not allowed in a query")
        if isinstance(node, ast.BinOp):
            _check_arithmetic(node)


def _query_hits(df: pd.DataFrame, expr: str) -> pd.DataFrame:
    """Rows of ``df`` that satisfy a pandas-style query, evaluated without access to Python objects.

    Args:
        df (pd.DataFrame): Hit table.
        expr (str): Condition on the columns, e.g. ``"snr > 30 and abs(drift_rate) > 0.05"``.
            Backticks quote column names that are not identifiers.

    Raises:
        ValueError: If the query is not allowed or is not a condition.
    """
    # Give backticked columns plain names, so that pandas parses exactly the text checked here
    renamed: dict[str, str] = {}

    def _plain_name(match: re.Match) -> str:
        name = match.group(1)
        if name is None:             # a quoted string: leave it alone
            return match.group(0)
        if name not in df.columns:
            raise ValueError(f"Unknown column {name!r} in query. Available: {list(df.columns)}")
        return renamed.setdefault(name, f'quoted_column_{len(renamed)}_')

    plain = _BACKTICK_OR_STRING.sub(_plain_name, expr.strip())
    _check_query(plain)
    if len(df) == 0:
        return df
    import pandas as pd
    mask = df.rename(columns=renamed).eval(plain, local_dict={}, global_dict={})
    if not (isinstance(mask, pd.Series) and pd.api.types.is_bool_dtype(mask)):
        raise ValueError(f"query must be a condition on the columns, such as 'snr > 30'; got {expr!r}")
    return df[mask]


def _with_hit_index(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``hit_index``, the row position in the stored table, before any sort or filter."""
    df = df.reset_index(drop=True)
    if 'hit_index' in df.columns:
        df['hit_index'] = range(len(df))
    else:
        df.insert(0, 'hit_index', range(len(df)))
    return df


def _load_hits(hits_path: str, obs_id: str | None) -> pd.DataFrame:
    from hyperseti.cli.convert import load_hit_table
    p = _check_path(hits_path)
    try:
        df = load_hit_table(p, obs_id=obs_id)
    except ValueError as err:
        msg = str(err).replace('--obs-id', 'obs_id')
        raise ValueError(msg) from err
    return _with_hit_index(df)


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


def _check_named_file(value: str, bundled: list[str], must_exist: bool = True,
                      bundled_dir: str | None = None) -> str:
    """Check an option that is either the name of a bundled file or a path.

    Args:
        value (str): Bundled name (with or without ``.yaml``) or a path.
        bundled (list of str): Names of the bundled files, without extension.
        must_exist (bool): Raise if a path does not exist.
        bundled_dir (str or None): Directory holding the bundled YAML files; if a local
            file with the same name exists in CWD, returns the bundled path directly so
            a CWD file outside HYPERSETI_MCP_ROOTS cannot shadow the bundled file.

    Returns:
        str: ``value`` (or the bundled file path if shadowed in CWD) for a bundled name,
            else the resolved path.

    Raises:
        PermissionError: If the path is outside HYPERSETI_MCP_ROOTS.
    """
    stem = value.removesuffix('.yaml')
    if stem in bundled:
        if bundled_dir is not None and os.path.exists(value):
            return os.path.join(bundled_dir, f'{stem}.yaml')
        return value
    if os.path.basename(value) == value and not os.path.lexists(value):
        return value      # a misspelt name: the loader's error lists the bundled ones
    return str(_check_path(value, must_exist=must_exist))


def _resolve_search_config(preset: str, config_path: str | None, overrides: dict[str, Any] | None,
                           set_values: dict[str, Any] | None) -> dict:
    """Resolve a tool's config arguments to one config, checking every file path in it.

    Raises:
        ValueError: If the preset, an override or the resulting config is invalid.
        PermissionError: If the config, or a file it names, is outside HYPERSETI_MCP_ROOTS.
    """
    from hyperseti.processing.classification import CATALOGS_DIR
    from hyperseti.config import CONFIG_PRESETS, resolve_config
    from hyperseti.processing.preprocess import FLAGS_DIR
    from hyperseti.processing.screening import RULES_DIR
    if config_path:
        source = str(_check_path(config_path))
    elif preset in CONFIG_PRESETS:
        source = preset
    else:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(CONFIG_PRESETS)}")
    overrides = overrides or {}
    not_options = sorted({'config', 'preset', 'set_values'} & set(overrides))
    if not_options:       # parameters of resolve_config, not config overrides
        raise ValueError(f"{not_options} cannot be given in overrides; pass them as tool arguments")
    cfg = resolve_config(source, set_values=set_values, **overrides)

    file_options = [
        (cfg['preprocess']['preflag'], 'file', _bundled_flags(), FLAGS_DIR),
        (cfg['screening'], 'rules', _bundled_rules(), RULES_DIR),
        (cfg['classification'], 'catalogs', _bundled_catalogs(), CATALOGS_DIR),
    ]
    for section, key, bundled, bdir in file_options:
        value = section.get(key)
        if isinstance(value, str):
            section[key] = _check_named_file(value, bundled, must_exist=False, bundled_dir=bdir)
        elif isinstance(value, (list, tuple)):
            resolved = [
                _check_named_file(item, bundled, must_exist=False, bundled_dir=bdir)
                if isinstance(item, str) else item
                for item in value
            ]
            section[key] = type(value)(resolved)
    return cfg


@contextlib.contextmanager
def _gpu_session(gpu_id: int | str):
    """Hold the GPU for one search, and return CuPy's cached memory to the device afterwards."""
    from hyperseti.utils.gpu import as_gpu_list, require_cupy
    cp = require_cupy("_gpu_session")
    gpu = as_gpu_list(gpu_id)[0]       # with several GPUs, the searches run in worker processes
    with _gpu_lock:
        try:
            yield
        finally:
            with contextlib.suppress(cp.cuda.runtime.CUDARuntimeError), cp.cuda.Device(gpu):
                cp.get_default_memory_pool().free_all_blocks()


def _telescope_name(tel_id: Any) -> str | None:
    """Reverse lookup of a sigproc telescope_id to a human-readable name."""
    from hyperseti.observation.telescopes import TELESCOPE_IDS
    if tel_id is None:
        return None
    try:
        tid = int(tel_id)
    except (TypeError, ValueError):
        return None
    for name, val in TELESCOPE_IDS.items():
        if val == tid:
            return name.upper() if len(name) <= 4 else name.title()
    return None


def _bundled_rules() -> list[str]:
    from hyperseti.processing.screening import RULES_DIR
    return sorted(f[:-5] for f in os.listdir(RULES_DIR) if f.endswith('.yaml'))


def _bundled_flags() -> list[str]:
    from hyperseti.processing.preprocess import bundled_flag_files
    return sorted(bundled_flag_files())


def _bundled_catalogs() -> list[str]:
    from hyperseti.processing.classification import CATALOGS_DIR
    return sorted(f[:-5] for f in os.listdir(CATALOGS_DIR) if f.endswith('.yaml'))


def _resolve_catalog_arg(catalogs: str | list[str] | None) -> str | list[str] | None:
    """Validate any file-path entries in ``catalogs`` against HYPERSETI_MCP_ROOTS."""
    if catalogs is None:
        return None
    from hyperseti.processing.classification import CATALOGS_DIR
    bundled = _bundled_catalogs()
    if isinstance(catalogs, str):
        return _check_named_file(catalogs, bundled, bundled_dir=CATALOGS_DIR)
    return [_check_named_file(item, bundled, bundled_dir=CATALOGS_DIR) for item in catalogs]


def _resolve_data_path(hits_path: str, data_path: str | None, obs_id: str | None) -> Path:
    """Resolve ``data_path``, falling back to stored ``input_filepath`` in a hit database."""
    if data_path is not None:
        return _check_path(data_path)
    hp = _check_path(hits_path)
    if not _is_existing_hit_database(hp):
        raise ValueError("data_path is required when hits_path is not a hit database")
    from hyperseti.io import HitDatabase
    with HitDatabase(str(hp), mode='r') as db:
        obs_list = db.list_obs()
        if obs_id is None:
            if len(obs_list) == 1:
                oid = obs_list[0]
            else:
                raise ValueError(
                    f"obs_id is required to resolve data_path from {hp} "
                    f"(observations: {obs_list})"
                )
        else:
            if obs_id not in obs_list:
                raise KeyError(f"Observation {obs_id!r} not in {hp}. Available: {obs_list}")
            oid = obs_id
        md = db.get_obs_metadata(oid)
    in_dir = md.get('input_filepath')
    in_name = md.get('input_filename')
    if in_dir and in_name:
        return _check_path(os.path.join(str(in_dir), str(in_name)))
    raise FileNotFoundError(
        f"Observation {oid!r} in {hp} does not record input_filepath/input_filename; "
        "pass data_path explicitly"
    )


def _save_hit_table(df: pd.DataFrame, output_path: str, overwrite: bool,
                    source_hits_path: str | None = None, obs_id: str | None = None) -> str:
    """Save an annotated hit DataFrame to a .csv file or a hit database (.hitdb / .h5)."""
    if _is_hit_database(_check_path(output_path, must_exist=False)):
        out = _check_hitdb_output(output_path)
        from hyperseti.io import HitDatabase
        cfg = None
        in_file = None
        target_obs = obs_id
        if source_hits_path is not None:
            src_p = _check_path(source_hits_path)
            if _is_existing_hit_database(src_p):
                with HitDatabase(str(src_p), mode='r') as src_db:
                    obs_list = src_db.list_obs()
                    oid = obs_id if obs_id is not None else (obs_list[0] if len(obs_list) == 1 else None)
                    if oid is not None and oid in obs_list:
                        target_obs = oid
                        cfg = src_db.get_obs_config(oid)
                        md = src_db.get_obs_metadata(oid)
                        if md.get('input_filepath') and md.get('input_filename'):
                            in_file = os.path.join(str(md['input_filepath']), str(md['input_filename']))
                        elif md.get('input_filename'):
                            in_file = str(md['input_filename'])
            elif target_obs is None:
                target_obs = src_p.stem
        if not target_obs:
            target_obs = out.stem
        save_df = df.drop(columns=['hit_index'], errors='ignore')
        with HitDatabase(str(out), mode='a') as db:
            db.add_obs(target_obs, save_df, config=cfg, input_filename=in_file, overwrite=overwrite)
        return str(out)

    out = _check_flat_output(output_path, overwrite)
    if out.suffix.lower() != '.csv':
        raise ValueError(f"Annotated hits can be saved as .csv or a hit database (.hitdb), not {out.name}; "
                         "use convert_hits for .dat, .hits and stamps files")
    df.drop(columns=['hit_index'], errors='ignore').to_csv(out, index=False)
    return str(out)


def _counts(values: pd.Series, limit: int | None = None) -> dict[str, int]:
    """Number of rows per value, most common first (the first ``limit`` values)."""
    counts = values.value_counts()
    return {str(k): int(v) for k, v in (counts if limit is None else counts.head(limit)).items()}


def _not_blank(values: pd.Series) -> pd.Series:
    """Entries of a string column that are neither missing nor empty."""
    text = values.fillna('').astype(str)
    return text[text != '']


def _summarize_hits(df: pd.DataFrame) -> dict[str, Any]:
    """Compute compact aggregate statistics for a hit DataFrame."""
    n = len(df)
    if n == 0:
        return {'n_hits': 0}
    out: dict[str, Any] = {'n_hits': n}
    for col, key in [('snr', 'snr'), ('drift_rate', 'drift_rate_hz_s'), ('f_start', 'f_start_mhz')]:
        if col in df.columns:
            s = df[col].dropna()
            if len(s):
                out[key] = {
                    'min': _json_number(s.min(), 6),
                    'median': _json_number(s.median(), 6),
                    'p95': _json_number(s.quantile(0.95), 6),
                    'max': _json_number(s.max(), 6),
                }
    if 'drift_rate' in df.columns:
        out['zero_drift_hits'] = int((df['drift_rate'].abs() < 1e-6).sum())
    if 'comb_n_teeth' in df.columns:
        teeth = df['comb_n_teeth'].fillna(1).astype(int)
        comb_mask = teeth > 1
        if comb_mask.any():
            out['combs'] = {
                'n_combs': int(comb_mask.sum()),
                'total_teeth': int(teeth[comb_mask].sum()),
            }
    if 'component_id' in df.columns:
        out['n_components'] = int(df['component_id'].nunique())
    if 'signal_class' in df.columns:
        out['signal_classes'] = _counts(df['signal_class'].astype(str))
    for col, key, limit in [('rfi_source', 'rfi_sources', 10), ('rfi_category', 'rfi_categories', None)]:
        if col in df.columns:
            counts = _counts(_not_blank(df[col]), limit)
            if counts:
                out[key] = counts
    if 'screen_pass' in df.columns:
        out['screen_pass'] = {
            'pass': int(df['screen_pass'].eq(True).fillna(False).sum()),
            'fail': int(df['screen_pass'].eq(False).fillna(False).sum()),
        }
    if 'coarse_channel' in df.columns:
        out['top_coarse_channels'] = _counts(df['coarse_channel'], 10)
    if 'obs_id' in df.columns:
        out['hits_by_obs'] = _counts(df['obs_id'])
    return out


def _annotate_screen_flags(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach human-readable ``screen_flag_names`` alongside integer ``screen_flags``."""
    from hyperseti.processing.screening import describe_flags
    for rec in records:
        if 'screen_flags' in rec and rec['screen_flags'] is not None:
            rec['screen_flag_names'] = describe_flags(int(rec['screen_flags']))
    return records


def _classify_path(p: Path) -> str | None:
    """Return a short category for SETI-relevant files/directories, or None to ignore."""
    if p.is_dir():
        return 'hitdb' if _is_existing_hit_database(p) else None
    name = p.name.lower()
    if name.endswith('.stamps.h5'):
        return 'stamps'
    if name.endswith(('.h5', '.hdf5')):
        return 'hitdb' if _is_existing_hit_database(p) else 'data'
    if name.endswith('.fil'):
        return 'data'
    if name.endswith(('.csv', '.dat', '.hits')):
        return 'hits'
    if name.endswith(('.yaml', '.yml')):
        return 'config'
    return None


def _dir_size_bytes(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())


async def _report_progress(ctx: Context | None, progress: float, total: float | None = None,
                           message: str | None = None) -> None:
    if ctx is not None:
        try:
            await ctx.report_progress(progress, total, message)
        except Exception:
            pass


def _finalize_figure(fig: Any, dpi: int, save_path: str | None, overwrite: bool) -> Image | dict[str, Any]:
    """Render a matplotlib figure to PNG bytes (or save to disk) and close it."""
    from matplotlib import pyplot as plt
    try:
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
        data = buf.getvalue()
    finally:
        plt.close(fig)

    if save_path is not None:
        out = _check_flat_output(save_path, overwrite)
        out.write_bytes(data)
        return {'saved_path': str(out), 'bytes': len(data), 'dpi': dpi}
    return Image(data=data, format='png')


async def _run_plot(render: Callable[[], Image | dict[str, Any]]) -> Image | dict[str, Any]:
    """Run a plotting function in a worker thread, with pyplot to itself.

    Figures the function leaves open (when it raises) are closed.
    """
    def _locked() -> Image | dict[str, Any]:
        from matplotlib import pyplot as plt
        with _plot_lock:
            before = set(plt.get_fignums())
            try:
                return render()
            finally:
                for num in set(plt.get_fignums()) - before:
                    plt.close(num)

    return await anyio.to_thread.run_sync(_locked)


def _event_result(events: pd.DataFrame, max_events: int, events_out: Path | None) -> dict[str, Any]:
    """Save a cadence events table (if asked to) and return its size and first rows."""
    if events_out is not None:
        events.to_csv(events_out, index=False)
    cols = [c for c in ['event_id', 'scan_idx', 'filename', *DEFAULT_HIT_COLUMNS[1:]] if c in events.columns]
    return {
        'n_events': int(events['event_id'].nunique()) if len(events) else 0,
        'events': _records(events, cols, limit=max_events) if len(events) else [],
        'events_out': str(events_out) if events_out else None,
    }


# ---------------------------------------------------------------- tools

@_tool(annotations=_READ_ONLY)
def hyperseti_status() -> dict[str, Any]:
    """Report the hyperseti version, whether a GPU search is possible, the GPUs and their
    free memory, config presets, bundled screening rules, preflag files, carrier catalogs,
    signal classes, flagging methods, rest frames, and the directories this server may access."""
    from hyperseti.observation.barycentric import REST_FRAMES
    from hyperseti.processing.classification import SIGNAL_CLASSES
    from hyperseti.config import CONFIG_PRESETS
    from hyperseti.processing.preprocess import FLAGGING_METHODS
    from hyperseti.utils.gpu import cp
    gpus = []
    if hyperseti.HAS_CUPY and cp is not None:
        try:
            for i in range(cp.cuda.runtime.getDeviceCount()):
                name = cp.cuda.runtime.getDeviceProperties(i)['name']
                with cp.cuda.Device(i):
                    free, total = cp.cuda.Device(i).mem_info
                gpus.append({'gpu_id': i, 'name': name.decode() if isinstance(name, bytes) else name,
                             'free_mb': free // 2**20, 'total_mb': total // 2**20})
        except cp.cuda.runtime.CUDARuntimeError:
            gpus = []
    roots = _allowed_roots()
    return {
        'version': hyperseti.__version__,
        'gpu_search_available': bool(hyperseti.HAS_CUPY and gpus),
        'gpus': gpus,
        'presets': sorted(CONFIG_PRESETS),
        'screening_rules': _bundled_rules(),
        'preflag_files': _bundled_flags(),
        'carrier_catalogs': _bundled_catalogs(),
        'signal_classes': list(SIGNAL_CLASSES),
        'flagging_methods': sorted(FLAGGING_METHODS),
        'rest_frames': sorted(REST_FRAMES),
        'allowed_roots': [str(r) for r in roots] or 'unrestricted',
    }


@_tool(annotations=_READ_ONLY)
def list_files(directory: str | None = None, pattern: str = '*', recursive: bool = False,
               limit: int = 100) -> dict[str, Any]:
    """List spectrometer data files (.h5, .fil), hit databases (.hitdb), hit tables (.csv, .dat,
    .hits, .stamps.h5) and YAML configs in a directory or across HYPERSETI_MCP_ROOTS.

    Args:
        directory: Directory to scan. When omitted, scans every directory in HYPERSETI_MCP_ROOTS
            (or the current working directory if unrestricted).
        pattern: Glob pattern applied to names (default '*').
        recursive: Recurse into subdirectories (does not descend into .hitdb directories).
        limit: Maximum number of entries to return.

    Returns:
        searched, n_total, files, and unreadable (directories that are missing or not readable).
        Symbolic links that lead outside HYPERSETI_MCP_ROOTS are left out.
    """
    if directory is not None:
        dirs = [_check_path(directory)]
        if not dirs[0].is_dir():
            raise ValueError(f"{dirs[0]} is not a directory")
    else:
        roots = _allowed_roots()
        dirs = roots if roots else [Path.cwd().resolve()]

    entries: list[dict[str, Any]] = []
    total_found = 0
    unreadable: list[str] = []
    visited: set[Path] = set()       # resolved, so that symlink loops end

    def _scan(folder: Path) -> None:
        nonlocal total_found
        resolved = folder.resolve()
        if resolved in visited:
            return
        visited.add(resolved)
        try:
            children = sorted(folder.iterdir(), key=lambda x: x.name)
        except OSError:
            unreadable.append(str(folder))
            return
        for child in children:
            try:
                if child.is_symlink() and not _in_allowed_roots(child.resolve()):
                    continue
                kind = _classify_path(child)
                if kind is None:
                    if recursive and child.is_dir() and not child.name.startswith('.'):
                        _scan(child)
                    continue
                if not child.match(pattern):
                    continue
                size_mb = round(_dir_size_bytes(child) / 2**20, 2)
            except (OSError, RuntimeError):      # removed meanwhile, no permission, or a link to itself
                continue
            total_found += 1
            if len(entries) < max(limit, 0):
                entries.append({'path': str(child), 'name': child.name, 'kind': kind, 'size_mb': size_mb})

    for d in dirs:
        _scan(d)

    return {
        'searched': [str(d) for d in dirs],
        'n_total': total_found,
        'files': entries,
        'unreadable': unreadable,
    }


@_tool(annotations=_READ_ONLY)
def inspect_file(path: str, max_dd: float = 10.0) -> dict[str, Any]:
    """Read the header of a .h5 or .fil spectrometer file without loading the spectra.

    Returns array shape, frequency range, channel width, time resolution, inferred coarse
    channels, telescope name, file size, drift-rate resolution, and a GPU memory estimate
    for planning gulp_size.

    Args:
        path: Path to the data file.
        max_dd: Reference max drift rate (Hz/s) used for the GPU memory estimate (default 10.0).
    """
    from hyperseti.observation.coarse_channel import infer_nfpc
    from hyperseti.io import load_data
    from hyperseti.utils.drift import calc_delta_dd
    p = _check_path(path)
    ds = load_data(p)
    try:
        f, t = ds.scales['frequency'], ds.scales['time']
        n_time, n_beam, n_chan = (int(n) for n in ds.data.shape)
        fch1, foff = _to_float(f.val_start), _to_float(f.val_step)
        tsamp = float(t.time_delta.to_value('s'))
        f_edges = sorted([fch1, fch1 + foff * (n_chan - 1)])
        foff_hz = foff * 1e6
        nfpc, nfpc_source = infer_nfpc(n_chan, foff_hz, tsamp, nfpc=ds.attrs.get('nfpc'))
        _, delta_dd = calc_delta_dd(ds)
        drift_res = abs(float(delta_dd))
        tel_id = ds.attrs.get('telescope_id')

        # Estimate dedoppler plane size (N_drift * gulp_size * 4 bytes) for planning gulp_size
        n_drift = max(1, int(2 * abs(max_dd) / drift_res) + 1)
        # The gulp size find_et starts from when pipeline.gulp_size is 'auto'
        default_gulp = min(nfpc // 4 if nfpc and nfpc >= 4 else 2**18, 2**18, n_chan)
        dedopp_mb = round((n_drift * default_gulp * 4) / 2**20, 1)

        info: dict[str, Any] = {
            'path': str(p),
            'file_size_mb': round(p.stat().st_size / 2**20, 2),
            'source': ds.attrs.get('source', ''),
            'dims': list(ds.dims),
            'n_time': n_time, 'n_beam': n_beam, 'n_chan': n_chan,
            'fch1_mhz': fch1,
            'channel_width_hz': foff_hz,
            'f_min_mhz': f_edges[0], 'f_max_mhz': f_edges[1],
            'tsamp_s': tsamp,
            'tstart_mjd': float(t.time_start.mjd),
            'duration_s': tsamp * n_time,
            # Smallest drift step of the dedoppler: one channel over the observation
            'drift_resolution_hz_s': drift_res,
            'nfpc': nfpc,
            'nfpc_source': nfpc_source,
            'n_coarse_channels': (n_chan // nfpc) if nfpc else None,
            'telescope_id': tel_id,
            'telescope_name': _telescope_name(tel_id),
            'n_drift_trials_est': n_drift,
            'recommended_gulp_size': default_gulp,
            'dedoppler_mem_estimate_mb': dedopp_mb,
        }
        if 'sky_coord' in ds.attrs:
            info['sky_coord'] = ds.attrs['sky_coord'].to_string('hmsdms')
        return info
    finally:
        ds.close()


@_tool(annotations=_READ_ONLY)
def get_config(preset: str = 'standard', config_path: str | None = None,
               overrides: dict[str, Any] | None = None, set_values: dict[str, Any] | None = None,
               changed_only: bool = True, template: bool = False) -> dict[str, Any]:
    """Build and validate a search config from a preset or YAML file plus overrides.

    Use this before run_search to check settings. Presets: standard, cadence, gbt, wideband.

    Args:
        preset: Preset name (ignored when config_path is given).
        config_path: Optional YAML config file.
        overrides: Flat overrides, e.g. {"max_dd": 4.0, "threshold": 15, "n_boxcar": 4}.
        set_values: Any option by dotted key, applied after overrides, e.g.
            {"dedoppler.plan": "optimal", "preprocess.flagging.sk.n_sigma_upper": 8}.
        changed_only: Return only the settings that differ from the 'standard' defaults
            (ignored when template=True).
        template: Return a commented starter YAML config covering all options.

    Returns:
        valid (bool), errors (str, when invalid), flow (active pipeline stages),
        config_yaml (the resolved config) and warnings (settings that would have no effect).
    """
    from hyperseti.cli.check_config import flow_summary, render_template
    from hyperseti.config import DEFAULT_CONFIG, config_warnings
    try:
        cfg = _resolve_search_config(preset, config_path, overrides, set_values)
    except (ValueError, FileNotFoundError, yaml.YAMLError) as err:
        return {'valid': False, 'errors': str(err)}
    if template:
        cfg_yaml = render_template(cfg, source=config_path or preset)
    else:
        shown = _changed(cfg, DEFAULT_CONFIG) if changed_only else cfg
        cfg_yaml = yaml.safe_dump(shown, sort_keys=False) if shown else '{}\n'
    return {'valid': True, 'flow': flow_summary(cfg), 'config_yaml': cfg_yaml,
            'warnings': config_warnings(cfg)}


@_tool(annotations=_READ_ONLY)
def explain_config(key: str, preset: str = 'standard') -> dict[str, Any]:
    """Explain one config option or section by dotted key without loading the full 19 KB schema.

    Examples: "dedoppler.plan", "preprocess.flagging", "hitsearch.threshold", "screening".

    Args:
        key: Dotted config key or section name.
        preset: Preset whose current value to show (default 'standard').
    """
    from hyperseti.cli.check_config import Style, explain
    from hyperseti.config import CONFIG_PRESETS, field_types, is_schema_node, node_children, resolve_config, schema_node

    if preset not in CONFIG_PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(CONFIG_PRESETS)}")
    cfg = resolve_config(preset)
    spec = schema_node(key)
    rendered = explain(key, cfg, Style(enabled=False))

    out: dict[str, Any] = {
        'key': key,
        'description': spec.get('description', ''),
        'is_section': is_schema_node(spec),
        'text': rendered,
    }
    if is_schema_node(spec):
        out['children'] = sorted(node_children(spec))
        if spec.get('methods'):
            out['methods'] = sorted(spec['methods'])
    else:
        out['types'] = list(field_types(spec))
        out['default'] = spec.get('default')
        if 'allowed' in spec:
            out['allowed'] = spec['allowed']
    return out


@_tool(annotations=_WRITES)
async def run_search(path: str, preset: str = 'standard', config_path: str | None = None,
                     overrides: dict[str, Any] | None = None, set_values: dict[str, Any] | None = None,
                     output_path: str | None = None, obs_id: str | None = None,
                     overwrite: bool = False, max_hits: int = 20, gpu_id: int = 0,
                     ctx: Context | None = None) -> dict[str, Any]:
    """Search one data file for drifting narrowband signals (needs a GPU).

    Searches can take from seconds to many minutes, depending on file size and max_dd.

    Args:
        path: .h5 or .fil data file.
        preset: Config preset: standard, cadence, gbt or wideband.
        config_path: Optional YAML config (replaces the preset).
        overrides: Flat config overrides, e.g. {"max_dd": 4.0, "threshold": 15} (config
            options only; other search arguments are tool arguments).
        set_values: Any config option by dotted key, e.g. {"dedoppler.plan": "optimal"}.
        output_path: Where to save the hits. The extension picks the format: .csv, .dat,
            .hits, .stamps.h5, or anything else (e.g. .hitdb) for a hit database that can
            hold several observations: a directory of Parquet files (an HDF5 file for
            .h5 / .hdf5 names, or when appending to an existing HDF5 database). None
            saves nothing.
        obs_id: Observation name inside a hit database (default: the data file name).
        overwrite: Replace an existing output file (or stamps file, if output.stamps is
            enabled), or an existing obs_id in a hit database.
        max_hits: Number of top hits (by S/N) to return.
        gpu_id: GPU to use.

    Returns:
        summary, n_hits, the top hits, output_path and elapsed_s.
    """
    _require_gpu()
    data = _check_path(path)
    config = _resolve_search_config(preset, config_path, overrides, set_values)
    out = _check_output(output_path, overwrite) if output_path else None
    if out is not None:
        from hyperseti.processing.output import stamps_filename
        if _is_hit_database(out) and not overwrite:
            _refuse_existing_obs(out, [obs_id or data.name])
        writes_stamps = config['output']['stamps'].get('enabled') and not out.name.lower().endswith(('.stamps', '.stamps.h5'))
        if writes_stamps:
            _check_flat_output(stamps_filename(out), overwrite)

    await _report_progress(ctx, 0, 1, f"Starting search on {data.name}")

    def _search() -> dict[str, Any]:
        t0 = time.perf_counter()
        with _gpu_session(gpu_id), hyperseti.find_et(str(data), config,
                                                     filename_out=str(out) if out else None,
                                                     obs_id=obs_id, overwrite_obs=overwrite,
                                                     gpu_id=gpu_id, verbose=False) as hb:
            hits = _with_hit_index(hb.hit_table)
            return {
                'summary': json.loads(hb.summary().to_json(orient='records'))[0],
                'n_hits': len(hits),
                'hits': _records(hits, limit=max_hits),
                'output_path': str(out) if out else None,
                'elapsed_s': round(time.perf_counter() - t0, 2),
            }

    result = await anyio.to_thread.run_sync(_search)
    await _report_progress(ctx, 1, 1, f"Finished {data.name}: {result['n_hits']} hits in {result['elapsed_s']}s")
    return result


@_tool(annotations=_WRITES)
async def run_batch_search(paths: list[str], preset: str = 'standard',
                           config_path: str | None = None,
                           overrides: dict[str, Any] | None = None,
                           set_values: dict[str, Any] | None = None,
                           output_path: str | None = None, overwrite: bool = False,
                           gpu_id: int | str = 0, on_error: Literal['raise', 'skip'] = 'skip',
                           ctx: Context | None = None) -> dict[str, Any]:
    """Search multiple spectrometer files in one call and collect hits into a hit database (needs a GPU).

    Supports multi-GPU execution when gpu_id is a comma-separated string like "0,1".

    Args:
        paths: List of .h5 or .fil data files.
        preset: Config preset: standard, cadence, gbt or wideband.
        config_path: Optional YAML config (replaces the preset).
        overrides: Flat config overrides, e.g. {"max_dd": 4.0, "threshold": 15} (config
            options only; other search arguments are tool arguments).
        set_values: Any config option by dotted key.
        output_path: Hit database path (e.g. survey.hitdb) to append each file's hits to, one
            observation per file, named by file name (so file names must differ).
        overwrite: Replace observations already present in output_path.
        gpu_id: GPU index (e.g. 0) or comma-separated list (e.g. "0,1").
        on_error: 'skip' (default) logs and reports failed files; 'raise' stops on first error.

    Returns:
        Per-file summary rows, counts of succeeded/failed files, output_path, and elapsed_s.
    """
    _require_gpu()
    if not paths:
        raise ValueError("paths must contain at least one file")
    files = [str(_check_path(p)) for p in paths]
    config = _resolve_search_config(preset, config_path, overrides, set_values)
    out = _check_hitdb_output(output_path) if output_path else None
    if out is not None:
        _check_scan_db(out, files, overwrite)

    total = len(files)
    await _report_progress(ctx, 0, total, f"Starting batch search of {total} files")

    def _batch() -> dict[str, Any]:
        from hyperseti.io.hit_db import HitDatabase
        from hyperseti.pipeline import iter_find_et

        t0 = time.perf_counter()
        rows: list[dict[str, Any]] = []
        done = 0
        with _gpu_session(gpu_id):
            db = HitDatabase(str(out), mode='a') if out is not None else None
            try:
                for res in iter_find_et(files, config, gpu_id=gpu_id, on_error=on_error, verbose=False):
                    fn = res['filename']
                    obs_id = os.path.basename(fn)
                    hits = res['hits']
                    if hits is not None and db is not None:
                        db.add_obs(obs_id, hits, config=res.get('config'),
                                   input_filename=fn, overwrite=overwrite)
                    rows.append({
                        'filename': fn,
                        'obs_id': obs_id,
                        'n_hits': int(len(hits)) if hits is not None else None,
                        'max_snr': _json_number(hits['snr'].max(), 4) if hits is not None and len(hits) else None,
                        'elapsed_s': _json_number(res['elapsed'], 2),
                        'gpu': res['gpu'],
                        'error': res['error'],
                    })
                    done += 1
                    if ctx is not None:
                        try:
                            anyio.from_thread.run(
                                ctx.report_progress, done, total,
                                f"Searched {done}/{total}: {obs_id}",
                            )
                        except Exception:
                            pass
            finally:
                if db is not None:
                    db.close()

        n_failed = sum(1 for r in rows if r['error'] is not None)
        return {
            'n_files': total,
            'n_succeeded': total - n_failed,
            'n_failed': n_failed,
            'files': rows,
            'output_path': str(out) if out else None,
            'elapsed_s': round(time.perf_counter() - t0, 2),
        }

    return await anyio.to_thread.run_sync(_batch)


@_tool(annotations=_READ_ONLY)
def read_hits(hits_path: str, obs_id: str | None = None, query: str | None = None,
              sort_by: str = 'snr', ascending: bool = False, offset: int = 0, limit: int = 20,
              columns: list[str] | None = None, summary_only: bool = False) -> dict[str, Any]:
    """Read, filter, paginate, or summarize hits from a .csv hit table or a hit database.

    Args:
        hits_path: Hit table: a .csv file or a hit database (.hitdb directory or HDF5 file).
        obs_id: Observation in a hit database (needed when it holds more than one).
        query: Optional condition in pandas query syntax, e.g. "snr > 30 and abs(drift_rate) > 0.05".
            Columns, literals, comparisons, arithmetic, and/or/not/in and functions such as
            abs() are supported; @variables, attributes and methods are not.
        sort_by: Column to sort by (pass '' to keep stored order).
        ascending: Sort order.
        offset: Row offset for pagination (default 0).
        limit: Maximum number of rows to return (default 20).
        columns: Columns to return (default: the main ones; unknown names raise ValueError).
        summary_only: When true, return aggregate statistics instead of individual hit rows.
    """
    hits = _load_hits(hits_path, obs_id)
    selected = _query_hits(hits, query) if query else hits
    if sort_by:
        selected = selected.sort_values(sort_by, ascending=ascending)

    out: dict[str, Any] = {
        'n_total': len(hits),
        'n_selected': len(selected),
    }
    if columns is None:
        out['columns_available'] = list(hits.columns)
    if summary_only:
        out['summary'] = _summarize_hits(selected)
        return out

    out.update(_page(selected, columns, limit, offset))
    return out


@_tool(annotations=_READ_ONLY)
def query_database(db_path: str, query: str | None = None, obs_ids: list[str] | None = None,
                   sort_by: str = 'snr', ascending: bool = False, offset: int = 0, limit: int = 20,
                   columns: list[str] | None = None, summary_only: bool = False) -> dict[str, Any]:
    """Query hits across multiple (or all) observations in a hit database.

    Args:
        db_path: Path to a hit database (.hitdb Parquet directory or HDF5 file).
        query: Optional condition, as for read_hits, e.g. "snr > 25 and abs(drift_rate) > 0.05".
        obs_ids: Optional subset of observation IDs to query (default: all observations).
        sort_by: Column to sort results by (default 'snr').
        ascending: Sort order.
        offset: Row offset for pagination.
        limit: Maximum number of rows to return.
        columns: Columns to return (default: obs_id plus the main hit columns).
        summary_only: Return aggregate statistics (including per-observation counts) instead of rows.
    """
    from hyperseti.io import HitDatabase
    p = _check_path(db_path)
    with HitDatabase(str(p), mode='r') as db:
        df = db.to_dataframe(obs_ids=obs_ids)
    if query:
        df = _query_hits(df, query)

    if sort_by and len(df):
        df = df.sort_values(sort_by, ascending=ascending)

    out: dict[str, Any] = {'n_selected': len(df)}
    if columns is None:
        out['columns_available'] = list(df.columns)
    if summary_only:
        out['summary'] = _summarize_hits(df)
        return out

    default_cols = ['obs_id', *[c for c in DEFAULT_HIT_COLUMNS if c != 'hit_index']]
    use_cols = columns if columns is not None else [c for c in default_cols if c in df.columns]
    out.update(_page(df, use_cols, limit, offset))
    return out


@_tool(annotations=_READ_ONLY)
def list_observations(db_path: str) -> dict[str, Any]:
    """List the observations in a hit database, with hit counts, max S/N and frequency range.

    Also reports the storage format: 'parquet' (a directory) or 'hdf5' (one file)."""
    from hyperseti.io import HitDatabase
    with HitDatabase(str(_check_path(db_path)), mode='r') as db:
        summary = db.summary()
        fmt = db.format
    return {'format': fmt, 'observations': json.loads(summary.to_json(orient='records', double_precision=10))}


@_tool(annotations=_READ_ONLY)
def inspect_observation(db_path: str, obs_id: str) -> dict[str, Any]:
    """Inspect the stored pipeline config and provenance metadata of one observation in a hit database.

    Args:
        db_path: Path to a hit database (.hitdb directory or HDF5 file).
        obs_id: Observation ID inside the database.
    """
    from hyperseti.io import HitDatabase
    with HitDatabase(str(_check_path(db_path)), mode='r') as db:
        if obs_id not in db.list_obs():
            raise KeyError(f"Observation {obs_id!r} not in {db_path}. Available: {db.list_obs()}")
        cfg = db.get_obs_config(obs_id)
        meta = db.get_obs_metadata(obs_id)
        n_hits = len(db.get_obs(obs_id))
        fmt = db.format
    return {
        'obs_id': obs_id,
        'format': fmt,
        'n_hits': n_hits,
        'metadata': meta,
        'config_yaml': yaml.safe_dump(cfg, sort_keys=False) if cfg else None,
    }


@_tool(annotations=_WRITES)
def manage_database(db_path: str, action: Literal['remove_obs', 'convert'],
                    obs_id: str | None = None, output_path: str | None = None,
                    format: Literal['parquet', 'hdf5'] = 'parquet',
                    overwrite: bool = False) -> dict[str, Any]:
    """Manage a hit database: remove an observation or convert between Parquet and HDF5 layouts.

    Args:
        db_path: Path to the source hit database.
        action: 'remove_obs' deletes obs_id from db_path; 'convert' copies db_path to output_path
            in the chosen format.
        obs_id: Observation ID to remove (required for action='remove_obs').
        output_path: Destination path (required for action='convert').
        format: Target format for action='convert': 'parquet' (default) or 'hdf5'.
        overwrite: Allow replacing existing observations in output_path when converting.
    """
    from hyperseti.io.hit_db import HitDatabase, convert_hit_database
    src = _check_path(db_path)
    if action == 'remove_obs':
        if not obs_id:
            raise ValueError("obs_id is required for action='remove_obs'")
        with HitDatabase(str(src), mode='a') as db:
            if obs_id not in db.list_obs():
                raise KeyError(f"Observation {obs_id!r} not in {src}. Available: {db.list_obs()}")
            db.remove_obs(obs_id)
            remaining = db.list_obs()
        return {'action': 'remove_obs', 'removed': obs_id, 'remaining_observations': remaining}

    if not output_path:
        raise ValueError("output_path is required for action='convert'")
    dst = _check_hitdb_output(output_path)
    n_obs = convert_hit_database(str(src), str(dst), format=format, overwrite_obs=overwrite)
    return {'action': 'convert', 'source': str(src), 'output_path': str(dst),
            'format': format, 'n_observations': n_obs}


@_tool(name='screen_hits', annotations=_WRITES)
def screen_hits_tool(hits_path: str, rules: str = 'gbt_seticore2', telescope: str | None = None,
                     obs_id: str | None = None, limit: int = 20, offset: int = 0,
                     include_failing: bool = False, output_path: str | None = None,
                     overwrite: bool = False) -> dict[str, Any]:
    """Apply RFI screening rules to a hit table and report what passes.

    Adds human-readable ``screen_flag_names`` on returned hits and optionally saves the
    screened table to a .csv file or hit database (.hitdb).

    Args:
        hits_path: Hit table (.csv or hit database).
        rules: Bundled rule set ('gbt_seticore2', 'multibeam') or a YAML rules file.
        telescope: Telescope name or sigproc id; default is the telescope_id column.
        obs_id: Observation in a hit database.
        limit: Number of passing (or failing) hits to return.
        offset: Row offset for pagination.
        include_failing: Also return the top failing hits with their decoded flag names.
        output_path: Optional .csv or .hitdb path to save the full screened hit table (with
            screen_pass and screen_flags columns).
        overwrite: Replace an existing output_path or observation in a hit database.

    Returns:
        n_hits, n_pass, n_failing_by_rule, passing_hits (and optionally failing_hits, output_path).
    """
    from hyperseti.processing.screening import RULES_DIR, SCREEN_FLAGS, screen_hits
    hits = _load_hits(hits_path, obs_id)
    rule_arg = _check_named_file(rules, _bundled_rules(), bundled_dir=RULES_DIR)
    screened = screen_hits(hits, rule_arg, telescope=telescope)
    flags = screened['screen_flags'].astype(int)
    passing = screened[screened['screen_pass']].sort_values('snr', ascending=False)

    saved_path = None
    if output_path is not None:
        saved_path = _save_hit_table(screened, output_path, overwrite,
                                     source_hits_path=hits_path, obs_id=obs_id)

    res: dict[str, Any] = {
        'n_hits': len(screened),
        'n_pass': len(passing),
        'n_failing_by_rule': {name: int(((flags & bit) > 0).sum()) for name, bit in SCREEN_FLAGS.items()},
        'passing_hits': _annotate_screen_flags(_records(passing, limit=limit, offset=offset)),
    }
    if include_failing:
        failing = screened[~screened['screen_pass']].sort_values('snr', ascending=False)
        res['failing_hits'] = _annotate_screen_flags(_records(failing, limit=limit, offset=offset))
    if saved_path is not None:
        res['output_path'] = saved_path
    return res


@_tool(name='classify_hits', annotations=_WRITES)
def classify_hits_tool(hits_path: str, catalogs: str | list[str] | None = 'satellites',
                       telescope: str | None = None, obs_id: str | None = None,
                       drift_tol: float = 0.05, comb_gap_mhz: float = 1.0,
                       sparse_gap_khz: float = 50.0, spacing_tol_hz: float = 15.0,
                       limit: int = 20, offset: int = 0, output_path: str | None = None,
                       overwrite: bool = False) -> dict[str, Any]:
    """Run Stage 2 component grouping, Stokes-I morphology classification, and RFI source ID (CPU only).

    Non-destructively annotates a hit table with component_id, signal_class, rfi_source,
    rfi_category, and rfi_source_confidence. Use this to re-classify existing hit tables or
    match against additional catalogs (e.g. ['satellites', 'spacecraft'] or a custom YAML/CSV).

    Args:
        hits_path: Hit table (.csv or hit database).
        catalogs: Bundled catalog name ('satellites', 'spacecraft'), YAML/CSV path, list of
            these, or None to skip RFI source matching.
        telescope: Telescope name or sigproc id; default is the telescope_id column.
        obs_id: Observation in a hit database.
        drift_tol: Base drift-rate tolerance (Hz/s) for component grouping.
        comb_gap_mhz: Max frequency gap (MHz) for cross-gulp comb stitching.
        sparse_gap_khz: Max separation (kHz) for sparse same-drift multi-tone groups.
        spacing_tol_hz: Comb-spacing tolerance (Hz) for cross-gulp comb stitching.
        limit: Number of top hits (by descending S/N) to return.
        offset: Row offset for pagination.
        output_path: Optional .csv or .hitdb path to save the classified hit table.
        overwrite: Replace an existing output_path or observation in a hit database.

    Returns:
        n_hits, n_components, signal_classes, rfi_sources, rfi_categories, paginated hits,
        and output_path when saved.
    """
    from hyperseti.processing.classification import classify_hits
    hits = _load_hits(hits_path, obs_id)
    cat_arg = _resolve_catalog_arg(catalogs)
    classified = classify_hits(
        hits,
        catalogs=cat_arg,
        telescope=telescope,
        drift_tol=drift_tol,
        comb_gap_mhz=comb_gap_mhz,
        sparse_gap_khz=sparse_gap_khz,
        spacing_tol_hz=spacing_tol_hz,
    )
    ordered = classified.sort_values('snr', ascending=False) if 'snr' in classified.columns else classified

    saved_path = None
    if output_path is not None:
        saved_path = _save_hit_table(classified, output_path, overwrite,
                                     source_hits_path=hits_path, obs_id=obs_id)

    res: dict[str, Any] = {
        'n_hits': len(classified),
        'n_components': int(classified['component_id'].nunique()) if len(classified) else 0,
        'signal_classes': _counts(classified['signal_class'].astype(str)),
        'rfi_sources': _counts(_not_blank(classified['rfi_source'])),
        'rfi_categories': _counts(_not_blank(classified['rfi_category'])),
        **_page(ordered, None, limit, offset),
    }
    if saved_path is not None:
        res['output_path'] = saved_path
    return res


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
    from hyperseti.viz import HitBrowser
    from hyperseti.io import load_data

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
    from hyperseti.io import load_data
    from matplotlib import rcParams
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


@_tool(annotations=_WRITES)
def convert_hits(hits_path: str, to: Literal['dat', 'hits', 'stamps'],
                 data_path: str | None = None, output_path: str | None = None,
                 obs_id: str | None = None, overwrite: bool = False) -> dict[str, Any]:
    """Convert a hit table to turboSETI .dat, seticore .hits or hyperseti stamps (.stamps.h5).

    If ``data_path`` is omitted and ``hits_path`` is a hit database, resolves the stored
    input file path automatically.

    Args:
        hits_path: Hit table (.csv or hit database).
        to: Output format.
        data_path: The .h5 or .fil file the hits were found in (optional for hit databases
            that record input_filepath).
        output_path: Output file; default is the data file name with the new extension,
            next to the data file.
        obs_id: Observation in a hit database.
        overwrite: Replace an existing output file.
    """
    from hyperseti.cli.convert import convert
    data = _resolve_data_path(hits_path, data_path, obs_id)
    hits_file = _check_path(hits_path)
    if output_path is None:
        stem = data.name.rsplit('.', 1)[0]
        output_path = str(data.parent / (stem + {'dat': '.dat', 'hits': '.hits', 'stamps': '.stamps.h5'}[to]))
    out = _check_flat_output(output_path, overwrite)
    if out in (data, hits_file):
        raise ValueError(f"output_path {out} is an input file; choose another name")
    # Write to a temporary name, so a failed conversion leaves an existing output intact
    tmp = out.with_name(f'.{out.name}.{uuid.uuid4().hex}.tmp')
    try:
        convert(str(hits_file), str(data), to, output=str(tmp), obs_id=obs_id)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return {'output_path': str(out)}


@_tool(annotations=_WRITES)
async def find_cadence_events(data_paths: list[str], db_path: str | None = None,
                              obs_ids: list[str] | None = None,
                              hits_paths: list[str] | None = None,
                              pattern: str = 'ABACAD',
                              method: Literal['seticore', 'hdbscan'] = 'seticore',
                              method_kwargs: dict[str, Any] | None = None,
                              events_out: str | None = None, overwrite: bool = False,
                              max_events: int = 20) -> dict[str, Any]:
    """Run ON/OFF cadence event search on existing hit tables or a hit database (CPU only, no GPU).

    Use this to compare cadence methods ('seticore' vs 'hdbscan') or tune method_kwargs
    without re-running the GPU dedoppler search.

    Args:
        data_paths: Spectrometer .h5 or .fil files in observing order (headers only are read).
        db_path: Hit database holding the scans' hit tables (mutually exclusive with hits_paths).
        obs_ids: Observation IDs in db_path matching data_paths (default: basenames of data_paths).
        hits_paths: Per-scan .csv hit tables matching data_paths (mutually exclusive with db_path).
        pattern: Cadence pattern, one letter per file; files with the first letter are ON scans.
        method: Event search: 'seticore' or 'hdbscan'.
        method_kwargs: Optional keyword arguments for the chosen event search class.
        events_out: Optional .csv path to save all found events (useful for plot_event).
        overwrite: Replace an existing events_out file.
        max_events: Maximum number of event rows to return.

    Returns:
        n_events, event rows, per-scan hit counts, and events_out.
    """
    from hyperseti.cadence import Scan, find_events, parse_cadence
    from hyperseti.io import HitDatabase, load_data

    if (db_path is None) == (hits_paths is None):
        raise ValueError("Provide exactly one of db_path or hits_paths")
    files = [_check_path(p) for p in data_paths]
    on_flags = parse_cadence(pattern, len(files))
    if hits_paths is not None and len(hits_paths) != len(files):
        raise ValueError(f"hits_paths has {len(hits_paths)} entries for {len(files)} data_paths")
    if obs_ids is not None and len(obs_ids) != len(files):
        raise ValueError(f"obs_ids has {len(obs_ids)} entries for {len(files)} data_paths")

    db_p = _check_path(db_path) if db_path else None
    hp_list = [_check_path(h) for h in hits_paths] if hits_paths else None
    ev_out = _check_flat_output(events_out, overwrite) if events_out else None

    def _run() -> dict[str, Any]:
        scans: list[Scan] = []
        scan_rows: list[dict[str, Any]] = []
        if db_p is not None:
            with HitDatabase(str(db_p), mode='r') as db:
                ids = obs_ids or [f.name for f in files]
                tables = [db.get_obs(oid) for oid in ids]
        else:
            tables = [_load_hits(str(h), obs_id=None) for h in hp_list]

        for idx, (fpath, is_on, table) in enumerate(zip(files, on_flags, tables)):
            ds = load_data(fpath)
            try:
                scans.append(Scan.from_data_array(table, ds, is_on=is_on))
            finally:
                ds.close()
            scan_rows.append({
                'scan_idx': idx,
                'role': 'ON' if is_on else 'OFF',
                'filename': fpath.name,
                'n_hits': len(table),
            })

        events = find_events(scans, method=method, **(method_kwargs or {}))
        return {'method': method, 'scans': scan_rows, **_event_result(events, max_events, ev_out)}

    return await anyio.to_thread.run_sync(_run)


@_tool(annotations=_WRITES)
async def search_cadence(paths: list[str], preset: str = 'cadence', config_path: str | None = None,
                         pattern: str = 'ABACAD',
                         method: Literal['seticore', 'hdbscan'] = 'seticore',
                         method_kwargs: dict[str, Any] | None = None,
                         off_threshold: float | None = None,
                         overrides: dict[str, Any] | None = None, set_values: dict[str, Any] | None = None,
                         db_out: str | None = None, events_out: str | None = None,
                         overwrite: bool = False, max_events: int = 20, gpu_id: int = 0,
                         ctx: Context | None = None) -> dict[str, Any]:
    """Search an ON/OFF cadence of files and find events seen in ON scans only (needs a GPU).

    Args:
        paths: Data files in observing order.
        preset: Config preset; 'cadence' or 'gbt' (adds Green Bank RFI screening).
        config_path: Optional YAML config (replaces the preset).
        pattern: Cadence pattern, one letter per file; files with the first letter are ON scans.
        method: Event search: 'seticore' (per-hit ON/OFF windows) or 'hdbscan' (clustering).
        method_kwargs: Optional keyword arguments for the chosen event search class.
        off_threshold: Optional lower S/N threshold for OFF scans to veto weak RFI.
        overrides: Flat config overrides, e.g. {"max_dd": 4.0}.
        set_values: Any config option by dotted key, e.g. {"hitsearch.threshold": 15}.
        db_out: Optional hit database (e.g. cadence.hitdb) to add every scan's hits to.
        events_out: Optional .csv path to save all found events (can be passed to plot_event).
        overwrite: Replace existing observations in db_out or an existing events_out file.
        max_events: Number of event rows to return.
        gpu_id: GPU to use.

    Returns:
        A per-scan summary, n_events, the event rows, db_out, events_out, and elapsed_s.
    """
    _require_gpu()
    files = [str(_check_path(p)) for p in paths]
    config = _resolve_search_config(preset, config_path, overrides, set_values)
    out = _check_hitdb_output(db_out) if db_out else None
    if out is not None:
        _check_scan_db(out, files, overwrite)
    ev_out = _check_flat_output(events_out, overwrite=overwrite) if events_out else None

    await _report_progress(ctx, 0, len(files), f"Starting {pattern} cadence search ({len(files)} scans)")

    def _search() -> dict[str, Any]:
        t0 = time.perf_counter()
        with _gpu_session(gpu_id):
            res = hyperseti.find_et_cadence(files, config, pattern=pattern, method=method,
                                            method_kwargs=method_kwargs,
                                            off_threshold=off_threshold,
                                            db_out=str(out) if out else None, overwrite_obs=overwrite,
                                            gpu_id=gpu_id, verbose=False)
        return {
            'scans': json.loads(res.summary().to_json(orient='records', double_precision=10)),
            **_event_result(res.events, max_events, ev_out),
            'db_out': str(out) if out else None,
            'elapsed_s': round(time.perf_counter() - t0, 2),
        }

    result = await anyio.to_thread.run_sync(_search)
    await _report_progress(ctx, len(files), len(files),
                           f"Cadence done: {result['n_events']} events in {result['elapsed_s']}s")
    return result


# ---------------------------------------------------------------- resources

@mcp.resource('hyperseti://config/schema', mime_type='application/yaml',
              description='Every pipeline config option with its type, default and meaning')
def config_schema() -> str:
    return resources.files('hyperseti').joinpath('config', 'config_schema.yml').read_text()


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


@mcp.resource('hyperseti://screening/rules', mime_type='application/yaml',
              description='List of bundled RFI screening rule sets')
def screening_rules_list() -> str:
    return yaml.safe_dump({'bundled_rules': _bundled_rules()}, sort_keys=False)


@mcp.resource('hyperseti://screening/rules/{name}', mime_type='application/yaml',
              description='Full YAML definition of a bundled screening rule set')
def screening_rule_detail(name: str) -> str:
    from hyperseti.processing.screening import RULES_DIR
    avail = _bundled_rules()
    if name not in avail:
        raise ResourceNotFoundError(f"Unknown rule set {name!r}; choose from {avail}")
    return (Path(RULES_DIR) / f'{name}.yaml').read_text()


@mcp.resource('hyperseti://preflag/files', mime_type='application/yaml',
              description='List of bundled preflag frequency-mask files')
def preflag_files_list() -> str:
    return yaml.safe_dump({'bundled_preflag_files': _bundled_flags()}, sort_keys=False)


@mcp.resource('hyperseti://preflag/files/{name}', mime_type='application/yaml',
              description='Full YAML definition of a bundled preflag file')
def preflag_file_detail(name: str) -> str:
    from hyperseti.processing.preprocess import FLAGS_DIR
    avail = _bundled_flags()
    if name not in avail:
        raise ResourceNotFoundError(f"Unknown preflag file {name!r}; choose from {avail}")
    return (Path(FLAGS_DIR) / f'{name}.yaml').read_text()


@mcp.resource('hyperseti://catalogs', mime_type='application/yaml',
              description='List of bundled known-carrier RFI/spacecraft catalogs and morphology signal classes')
def catalogs_list() -> str:
    from hyperseti.processing.classification import SIGNAL_CLASSES
    return yaml.safe_dump({
        'bundled_catalogs': _bundled_catalogs(),
        'signal_classes': list(SIGNAL_CLASSES),
    }, sort_keys=False)


@mcp.resource('hyperseti://catalogs/{name}', mime_type='application/yaml',
              description='Full YAML definition of a bundled known-carrier catalog')
def catalog_detail(name: str) -> str:
    from hyperseti.processing.classification import CATALOGS_DIR
    avail = _bundled_catalogs()
    if name not in avail:
        raise ResourceNotFoundError(f"Unknown catalog {name!r}; choose from {avail}")
    return (Path(CATALOGS_DIR) / f'{name}.yaml').read_text()


# ---------------------------------------------------------------- prompts

@mcp.prompt(name='search_single_file',
            description='Guided workflow to inspect, search, classify, screen, and plot hits in one file')
def prompt_search_single_file(path: str, max_dd: float = 4.0, threshold: float = 20.0) -> str:
    return (
        f"Search the radio spectrometer file {path} for narrowband drifting signals:\n"
        f"1. Call hyperseti_status to verify GPU availability and free memory.\n"
        f"2. Call inspect_file on {path} (with max_dd={max_dd}) to check shape, channel width, "
        f"telescope, coarse channels, and GPU memory estimate (optionally call plot_spectrum to inspect bandpass/RFI).\n"
        f"3. Call get_config (preset='gbt' for Green Bank, otherwise 'standard') with "
        f"overrides={{'max_dd': {max_dd}, 'threshold': {threshold}}} to validate settings and review the pipeline flow.\n"
        f"4. Call run_search and save results to a .hitdb database (comb blanking and Stage 2 "
        f"morphology/RFI classification run by default).\n"
        f"5. Summarize the hits with read_hits(summary_only=True) to review signal_classes and rfi_sources, "
        f"optionally run classify_hits(catalogs=['satellites', 'spacecraft']) or screen_hits, "
        f"and inspect the highest-S/N passing hit with plot_hit."
    )


@mcp.prompt(name='search_cadence',
            description='Guided ON/OFF cadence workflow (ABACAD) with event plotting')
def prompt_search_cadence(directory: str, pattern: str = 'ABACAD') -> str:
    return (
        f"Run an ON/OFF ({pattern}) cadence SETI search on the files in {directory}:\n"
        f"1. Call hyperseti_status and list_files(directory={directory!r}) to locate the cadence scans.\n"
        f"2. Call inspect_file on the first scan to verify observing parameters and telescope.\n"
        f"3. Order the scans by observing time and call search_cadence with preset='gbt' (for GBT) "
        f"or 'cadence', saving both db_out and events_out.\n"
        f"4. If events are found, call plot_event for the top candidate(s). "
        f"To compare seticore vs hdbscan or tune tolerances without re-running GPU search, "
        f"call find_cadence_events on db_out."
    )


@mcp.prompt(name='triage_hits',
            description='CPU-only workflow to classify, filter, screen, and visually inspect existing hits')
def prompt_triage_hits(hits_path: str, data_path: str | None = None) -> str:
    data_note = f" (from {data_path})" if data_path else ""
    return (
        f"Triage existing hits in {hits_path}{data_note} without using a GPU:\n"
        f"1. If {hits_path} is a hit database, call list_observations first.\n"
        f"2. Call read_hits(summary_only=True) to understand the hit count, S/N, drift, comb, "
        f"and signal_class / rfi_source distributions.\n"
        f"3. Call classify_hits (e.g. catalogs=['satellites', 'spacecraft']) if morphology or RFI "
        f"source ID columns are missing or you want to test additional catalogs.\n"
        f"4. Call screen_hits with include_failing=True to see which RFI rules reject hits.\n"
        f"5. Use read_hits with query/offset/limit to inspect top non-zero-drift candidates, "
        f"and plot_hit (or plot_summary / plot_spectrum) to visually verify the strongest candidates."
    )


# ---------------------------------------------------------------- entry point

def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (``hyperseti-mcp``)."""
    parser = argparse.ArgumentParser(prog='hyperseti-mcp', description=__doc__.splitlines()[0].strip())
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
