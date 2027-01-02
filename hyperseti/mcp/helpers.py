"""Shared helpers for MCP tools: config resolution, GPU/plot locks, and hit serialization."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import anyio
from mcp.server.mcpserver import Context, Image

import hyperseti

from .security import (_check_flat_output, _check_hitdb_output, _check_named_file, _check_path,
                       _is_existing_hit_database, _is_hit_database)

if TYPE_CHECKING:
    import pandas as pd

# Columns returned by default when a tool lists hits (those missing from a table are skipped)
DEFAULT_HIT_COLUMNS = ['hit_index', 'f_start', 'f_corrected', 'drift_rate', 'snr', 'boxcar_size',
                       'channel_idx', 'beam_idx', 'ddsk', 'hit_sk', 'coarse_channel', 't_start',
                       'comb_n_teeth', 'comb_spacing_hz', 'component_id', 'signal_class',
                       'rfi_source', 'rfi_category', 'screen_pass', 'screen_flags']

# One search at a time: a search can fill the GPU, and two at once would run out of memory
_gpu_lock = threading.Lock()

# One plot at a time: tools run in worker threads, and pyplot's state is shared by all of them
_plot_lock = threading.Lock()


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


def _bundled_rules() -> list[str]:
    from hyperseti.processing.screening import RULES_DIR
    return sorted(f[:-5] for f in os.listdir(RULES_DIR) if f.endswith('.yaml'))


def _bundled_flags() -> list[str]:
    from hyperseti.processing.preprocess import bundled_flag_files
    return sorted(bundled_flag_files())


def _bundled_catalogs() -> list[str]:
    from hyperseti.processing.classification import CATALOGS_DIR
    return sorted(f[:-5] for f in os.listdir(CATALOGS_DIR) if f.endswith('.yaml'))


def _resolve_search_config(preset: str, config_path: str | None, overrides: dict[str, Any] | None,
                           set_values: dict[str, Any] | None) -> dict:
    """Resolve a tool's config arguments to one config, checking every file path in it.

    Raises:
        ValueError: If the preset, an override or the resulting config is invalid.
        PermissionError: If the config, or a file it names, is outside HYPERSETI_MCP_ROOTS.
    """
    from hyperseti.config import CONFIG_PRESETS, resolve_config
    from hyperseti.processing.classification import CATALOGS_DIR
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


def _event_result(events: pd.DataFrame, max_events: int, events_out: Path | None,
                  rejected: pd.DataFrame) -> dict[str, Any]:
    """Save a cadence events table (if asked to) and return its size, first rows and number rejected by the data check."""
    if events_out is not None:
        events.to_csv(events_out, index=False)
    cols = [c for c in ['event_id', 'scan_idx', 'filename', *DEFAULT_HIT_COLUMNS[1:]] if c in events.columns]
    return {
        'n_events': int(events['event_id'].nunique()) if len(events) else 0,
        'events': _records(events, cols, limit=max_events) if len(events) else [],
        'events_out': str(events_out) if events_out else None,
        'n_rejected_by_data_check': int(rejected['event_id'].nunique()) if len(rejected) else 0,
    }
