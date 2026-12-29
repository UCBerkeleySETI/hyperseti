"""MCP tools for reading, querying, managing, and converting hit tables and databases."""
from __future__ import annotations

import json
import os
import uuid
from typing import Any, Literal

import yaml

from .helpers import DEFAULT_HIT_COLUMNS, _load_hits, _page, _resolve_data_path, _summarize_hits
from .security import _check_flat_output, _check_hitdb_output, _check_path, _query_hits
from .server import _READ_ONLY, _WRITES, _tool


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
