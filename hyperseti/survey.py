""" Multi-file searches: surveys and cadences

find_et_batch() searches many files and collects the hits in one hit database. With
several GPUs, files are shared between one worker process per GPU, each searching whole
files; with one GPU the files run in this process, so start-up costs are paid once.

run_cadence() searches the scans of an ON-OFF cadence the same way, then runs a cadence
event search (hyperseti.cadence) on the hit tables.
"""
from __future__ import annotations

import os
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .config import merge_config
from .io.load_config import resolve_config
from .log import get_logger

logger = get_logger('hyperseti.survey')

if TYPE_CHECKING:
    from .cadence import Scan

_WORKER_GPU = None


def _init_worker(gpu_queue, log_level) -> None:
    """Process-pool initializer: claim one GPU for the lifetime of this worker."""
    global _WORKER_GPU
    _WORKER_GPU = gpu_queue.get()
    from .pipeline import proglog
    proglog.level = log_level


def _search_file(filename: str, config: dict, gpu_id: int, find_et_kwargs: dict,
                 per_file_out: str = None) -> dict:
    """Search one file; return its hit table and run metadata (runs in a worker or in-process)."""
    from .pipeline import find_et
    t0 = time.perf_counter()
    gpu = _WORKER_GPU if _WORKER_GPU is not None else gpu_id
    hb = find_et(filename, config, gpu_id=gpu, filename_out=per_file_out, **find_et_kwargs)
    try:
        hits = hb.hit_table
    finally:
        hb.close()
    return {'filename': os.fspath(filename), 'hits': hits, 'elapsed': time.perf_counter() - t0, 'gpu': gpu}


def _per_file_output(filename: str, out_dir: str, filetype: str) -> str:
    """Per-input output path <out_dir>/<stem>.<filetype>, or None if either is None."""
    if out_dir is None or filetype is None:
        return None
    stem = os.path.splitext(os.path.basename(os.fspath(filename)))[0]
    return os.path.join(out_dir, f"{stem}.{filetype}")


def _as_gpu_list(gpu_id) -> list:
    """Normalise a GPU spec to a list of ints (pipeline.as_gpu_list, imported lazily)."""
    from .pipeline import as_gpu_list
    return as_gpu_list(gpu_id)


def iter_find_et(filenames: list[str | os.PathLike], pipeline_config: dict | str | None = None,
                 gpu_id: int | str | list[int] = 0, out_dir: str | None = None,
                 per_file_type: str | None = None, on_error: str = 'raise',
                 **find_et_kwargs) -> Iterator[dict]:
    """Search files, yielding one result dict per file as each finishes.

    Each dict holds 'filename', 'hits' (DataFrame), 'elapsed' (s), 'gpu', and 'error'
    (None, or the exception text when on_error='skip').

    With one GPU (or one file) the files are searched in this process, in order. With
    several GPUs, one spawned worker process per GPU searches whole files, and results
    are yielded in the order they finish.

    Args:
        filenames (list of str or PathLike): input files.
        pipeline_config (dict, str or None): search options: a dict, preset name or YAML
            path (missing keys take the defaults; None is the standard preset).
        gpu_id (int, list or str): GPU(s), e.g. 0, [0, 1] or '0,1'.
        out_dir (str): directory for per-file outputs (created if needed). None writes none.
        per_file_type (str): type of the per-file outputs ('csv', 'dat' or 'hits'); None
            writes none.
        on_error (str): 'raise' (default) re-raises a failed search; 'skip' logs it and
            yields a dict with ``hits=None``.
        **find_et_kwargs: passed to find_et (gulp_size, n_overlap, prefetch, ...).

    Returns:
        Iterator[dict]: one result dict per file.

    Raises:
        ValueError: If on_error is not 'raise' or 'skip'.
    """
    if on_error not in ('raise', 'skip'):
        raise ValueError("on_error must be 'raise' or 'skip'")
    config = resolve_config(pipeline_config)   # dict, preset name, YAML path or None
    gpus = _as_gpu_list(gpu_id)
    filenames = [os.fspath(f) for f in filenames]
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)

    def _failed(fn, err):
        """Re-raise err, or (on_error='skip') log it and return a failed-file result."""
        if on_error == 'raise':
            raise err
        logger.error(f"iter_find_et: {fn} failed: {err}")
        return {'filename': fn, 'hits': None, 'elapsed': np.nan, 'gpu': None, 'error': repr(err)}

    if len(gpus) == 1 or len(filenames) == 1:
        for fn in filenames:
            try:
                res = _search_file(fn, config, gpus[0], find_et_kwargs,
                                   _per_file_output(fn, out_dir, per_file_type))
                res['error'] = None
            except Exception as err:   # noqa: BLE001 (reported or re-raised by _failed)
                res = _failed(fn, err)
            yield res
        return

    import multiprocessing
    from .pipeline import proglog
    ctx = multiprocessing.get_context('spawn')
    gpu_queue = ctx.Queue()
    for g in gpus:
        gpu_queue.put(g)
    with ProcessPoolExecutor(max_workers=len(gpus), mp_context=ctx, initializer=_init_worker,
                             initargs=(gpu_queue, proglog.level)) as pool:
        futures = {
            pool.submit(_search_file, fn, config, None, find_et_kwargs,
                        _per_file_output(fn, out_dir, per_file_type)): fn
            for fn in filenames
        }
        for fut in as_completed(futures):
            fn = futures[fut]
            try:
                res = fut.result()
                res['error'] = None
            except Exception as err:   # noqa: BLE001
                res = _failed(fn, err)
            yield res


def find_et_batch(filenames: list[str | os.PathLike], pipeline_config: dict | str | None = None,
                  filename_out: str | None = None, gpu_id: int | str | list[int] = 0,
                  out_dir: str | None = None, per_file_type: str | None = None,
                  overwrite_obs: bool = True, on_error: str = 'raise', **find_et_kwargs) -> pd.DataFrame:
    """Search many files and gather their hits.

    Args:
        filenames (list of str or PathLike): input files.
        pipeline_config (dict, str or None): search options: a dict, preset name or YAML path
            (missing keys take the defaults; None is the standard preset).
        filename_out (str): hit database to append each file's hits to (one observation
            per file, named by file basename). Written by this process only, as each file
            finishes, so a crash keeps the files already done.
        gpu_id (int, list or str): GPU(s), e.g. 0, [0, 1] or '0,1'; one worker process
            per GPU when several.
        out_dir (str): directory to also write one file per input to (None: none).
        per_file_type (str): type of the per-input files: 'csv', 'dat' or 'hits' (None: none).
        overwrite_obs (bool): replace an observation already in filename_out.
        on_error (str): 'raise' (default) or 'skip' failed files (logged, listed in the summary).
        **find_et_kwargs: passed to find_et (gulp_size, n_overlap, prefetch, ...).

    Returns:
        pd.DataFrame: one row per file, in input order: filename, obs_id, n_hits, max_snr,
        elapsed, gpu, error.

    Raises:
        FileExistsError: If overwrite_obs is False and filename_out already holds an
            observation with the same obs_id.
        ValueError: If on_error is not 'raise' or 'skip'.
    """
    from .io.hit_db import HitDatabase
    config = resolve_config(pipeline_config)
    rows = []
    for res in iter_find_et(filenames, config, gpu_id=gpu_id, out_dir=out_dir,
                            per_file_type=per_file_type, on_error=on_error, **find_et_kwargs):
        obs_id = os.path.basename(res['filename'])
        hits = res['hits']
        if filename_out is not None and hits is not None:
            with HitDatabase(filename_out, mode='a') as db:
                if obs_id in db.list_obs() and not overwrite_obs:
                    raise FileExistsError(f"{filename_out} already holds observation '{obs_id}'")
                db.add_obs(obs_id, hits, input_filename=res['filename'], config=config, overwrite=overwrite_obs)
        rows.append({
            'filename': res['filename'], 'obs_id': obs_id,
            'n_hits': len(hits) if hits is not None else np.nan,
            'max_snr': float(hits['snr'].max()) if hits is not None and len(hits) else np.nan,
            'elapsed': res['elapsed'], 'gpu': res['gpu'], 'error': res['error'],
        })
        logger.info(f"find_et_batch: {obs_id}: {rows[-1]['n_hits']} hits in {res['elapsed']:.1f} s")
    order = {os.fspath(f): i for i, f in enumerate(filenames)}
    summary = pd.DataFrame(rows)
    if len(summary):
        summary = summary.sort_values('filename', key=lambda s: s.map(order)).reset_index(drop=True)
    return summary


def run_cadence(filenames: list[str | os.PathLike], pipeline_config: dict | str | None = None,
                pattern: str | list = 'ABACAD', method: str = 'seticore',
                method_kwargs: dict | None = None, off_threshold: float | None = None,
                gpu_id: int | str | list[int] = 0, filename_out: str | None = None,
                events_out: str | None = None,
                **find_et_kwargs) -> tuple[pd.DataFrame, list[Scan]]:
    """Search every scan of a cadence (in parallel across GPUs), then find events.

    Args:
        filenames (list of str or PathLike): scans in time order.
        pipeline_config (dict, str or None): search options for every scan: a dict, preset
            name or YAML path (missing keys take the defaults; None is the cadence preset).
        pattern (str or list): cadence pattern, e.g. 'ABACAD' (ON = first letter).
        method (str): event search method ('seticore' or 'hdbscan').
        method_kwargs (dict): options for the event search method.
        off_threshold (float): hitsearch threshold for OFF scans (default: same as ON).
        gpu_id (int, list or str): GPU(s), as find_et_batch.
        filename_out (str): optional hit database for all scans' hits (one observation per
            scan, named by file basename; existing entries are replaced).
        events_out (str): optional CSV file for the events table.
        **find_et_kwargs: passed to find_et.

    Returns:
        (pd.DataFrame, list of hyperseti.cadence.Scan): events table and the scans.
    """
    from .cadence import Scan, find_events, parse_cadence
    from .io import load_data
    from .io.hit_db import HitDatabase

    filenames = [os.fspath(f) for f in filenames]
    on_flags = parse_cadence(pattern, len(filenames))
    config = resolve_config(pipeline_config, preset='cadence')
    off_config = merge_config(config)
    if off_threshold is not None:
        off_config['hitsearch']['threshold'] = off_threshold

    on_files = [f for f, on in zip(filenames, on_flags) if on]
    off_files = [f for f, on in zip(filenames, on_flags) if not on]
    hits = {}
    for files, cfg in ((on_files, config), (off_files, off_config)):
        if not files:
            continue
        for res in iter_find_et(files, cfg, gpu_id=gpu_id, **find_et_kwargs):
            hits[res['filename']] = res['hits']
            if filename_out is not None:
                with HitDatabase(filename_out, mode='a') as db:
                    db.add_obs(os.path.basename(res['filename']), res['hits'],
                               input_filename=res['filename'], config=cfg, overwrite=True)

    scans = []
    for fn, is_on in zip(filenames, on_flags):
        ds = load_data(fn)
        try:
            scans.append(Scan.from_data_array(hits[fn], ds, is_on))
        finally:
            ds.close()
    events = find_events(scans, method=method, **(method_kwargs or {}))
    if events_out is not None:
        events.to_csv(events_out, index=False)
    return events, scans
