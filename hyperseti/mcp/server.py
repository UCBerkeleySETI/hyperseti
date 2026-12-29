"""MCP server instance, tool decorator, cache setup, and CLI entry point."""
from __future__ import annotations

import argparse
import functools
import inspect
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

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

import yaml  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402

import hyperseti  # noqa: E402
from hyperseti.utils.log import get_logger  # noqa: E402

logger = get_logger('hyperseti.mcp_server')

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


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (``hyperseti-mcp``)."""
    # Ensure all tools, resources and prompts are registered before running the server
    from . import resources, tools_analysis, tools_db, tools_search, tools_viz  # noqa: F401

    parser = argparse.ArgumentParser(
        prog='hyperseti-mcp',
        description='MCP server that exposes hyperseti to AI agents',
    )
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
