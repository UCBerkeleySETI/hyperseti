"""MCP tools for status, file inspection, config resolution, and GPU/cadence searches."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Literal

import anyio
import yaml
from mcp.server.mcpserver import Context

import hyperseti

from .helpers import (_bundled_catalogs, _bundled_flags, _bundled_rules, _changed, _event_result,
                      _gpu_session, _json_number, _load_hits, _records, _report_progress, _require_gpu,
                      _resolve_search_config, _telescope_name, _to_float, _with_hit_index)
from .security import (_allowed_roots, _check_flat_output, _check_hitdb_output, _check_output,
                       _check_path, _check_scan_db, _classify_path, _dir_size_bytes, _in_allowed_roots,
                       _is_hit_database, _refuse_existing_obs)
from .server import _READ_ONLY, _WRITES, _tool


@_tool(annotations=_READ_ONLY)
def hyperseti_status() -> dict[str, Any]:
    """Report the hyperseti version, whether a GPU search is possible, the GPUs and their
    free memory, config presets, bundled screening rules, preflag files, carrier catalogs,
    signal classes, flagging methods, rest frames, and the directories this server may access."""
    from hyperseti.config import CONFIG_PRESETS
    from hyperseti.observation.barycentric import REST_FRAMES
    from hyperseti.processing.classification import SIGNAL_CLASSES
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
    from hyperseti.io import load_data
    from hyperseti.observation.coarse_channel import infer_nfpc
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


@_tool(annotations=_WRITES)
async def find_cadence_events(data_paths: list[str], db_path: str | None = None,
                              obs_ids: list[str] | None = None,
                              hits_paths: list[str] | None = None,
                              pattern: str = 'ABACAD',
                              method: Literal['seticore', 'hdbscan', 'track'] = 'seticore',
                              method_kwargs: dict[str, Any] | None = None,
                              data_check: bool | None = None,
                              events_out: str | None = None, overwrite: bool = False,
                              max_events: int = 20) -> dict[str, Any]:
    """Run ON/OFF cadence event search on existing hit tables or a hit database (CPU only, no GPU).

    Use this to compare cadence methods ('seticore', 'hdbscan', 'track') or tune method_kwargs
    without re-running the GPU dedoppler search.

    Args:
        data_paths: Spectrometer .h5 or .fil files in observing order (only headers are
            read, unless the data check is on).
        db_path: Hit database holding the scans' hit tables (mutually exclusive with hits_paths).
        obs_ids: Observation IDs in db_path matching data_paths (default: basenames of data_paths).
        hits_paths: Per-scan .csv hit tables matching data_paths (mutually exclusive with db_path).
        pattern: Cadence pattern, one letter per file; files with the first letter are ON scans.
        method: Event search: 'seticore', 'hdbscan' or 'track'.
        method_kwargs: Optional keyword arguments for the chosen event search class.
        data_check: Measure each event in the OFF scans' data and reject it if it is there too
            (default: on for 'track' only).
        events_out: Optional .csv path to save all found events (useful for plot_event).
        overwrite: Replace an existing events_out file.
        max_events: Maximum number of event rows to return.

    Returns:
        n_events, event rows, per-scan hit counts, n_rejected_by_data_check, and events_out.
    """
    from hyperseti.cadence import Scan, parse_cadence, search_events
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

        events, rejected = search_events(scans, method=method, method_kwargs=method_kwargs, data_check=data_check)
        return {'method': method, 'scans': scan_rows, **_event_result(events, max_events, ev_out, rejected)}

    return await anyio.to_thread.run_sync(_run)


@_tool(annotations=_WRITES)
async def search_cadence(paths: list[str], preset: str = 'cadence', config_path: str | None = None,
                         pattern: str = 'ABACAD',
                         method: Literal['seticore', 'hdbscan', 'track'] = 'seticore',
                         method_kwargs: dict[str, Any] | None = None,
                         data_check: bool | None = None,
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
        method: Event search: 'seticore' (per-hit ON/OFF windows), 'hdbscan' (clustering) or 'track'
            (matching on frequency, drift and kurtosis; best in heavy interference).
        method_kwargs: Optional keyword arguments for the chosen event search class.
        data_check: Measure each event in the OFF scans' data and reject it if it is there too
            (default: on for 'track' only).
        off_threshold: Optional lower S/N threshold for OFF scans to veto weak RFI.
        overrides: Flat config overrides, e.g. {"max_dd": 4.0}.
        set_values: Any config option by dotted key, e.g. {"hitsearch.threshold": 15}.
        db_out: Optional hit database (e.g. cadence.hitdb) to add every scan's hits to.
        events_out: Optional .csv path to save all found events (can be passed to plot_event).
        overwrite: Replace existing observations in db_out or an existing events_out file.
        max_events: Number of event rows to return.
        gpu_id: GPU to use.

    Returns:
        A per-scan summary, n_events, the event rows, n_rejected_by_data_check, db_out, events_out, and elapsed_s.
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
                                            method_kwargs=method_kwargs, data_check=data_check,
                                            off_threshold=off_threshold,
                                            db_out=str(out) if out else None, overwrite_obs=overwrite,
                                            gpu_id=gpu_id, verbose=False)
        return {
            'scans': json.loads(res.summary().to_json(orient='records', double_precision=10)),
            **_event_result(res.events, max_events, ev_out, res.rejected_events),
            'db_out': str(out) if out else None,
            'elapsed_s': round(time.perf_counter() - t0, 2),
        }

    result = await anyio.to_thread.run_sync(_search)
    await _report_progress(ctx, len(files), len(files),
                           f"Cadence done: {result['n_events']} events in {result['elapsed_s']}s")
    return result
