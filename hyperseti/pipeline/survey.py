"""Searches of many files

find_et_batch() searches many files and collects the hits in one hit database. With
several GPUs, files are shared between one worker process per GPU, each searching whole
files; with one GPU the files run in this process, so start-up costs are paid once.
"""
from __future__ import annotations

import os
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from ..config import check_config_files, resolve_config
from ..config.overrides import _split_config_overrides
from ..processing.output.observations import _check_existing_obs, _check_unique_names, _obs_id, _store_hits
from ..utils.gpu import as_gpu_list
from ..utils.log import get_logger, set_pipeline_log_level

logger = get_logger('hyperseti.survey')
proglog = get_logger('find_et')

_WORKER_GPU = None


def _init_worker(gpu_queue, log_level) -> None:
    """Process-pool initializer: claim one GPU for the lifetime of this worker."""
    global _WORKER_GPU
    _WORKER_GPU = gpu_queue.get()
    set_pipeline_log_level(log_level)


def _search_file(filename: str, config: dict, gpu_id: int | None, find_et_kwargs: dict,
                 per_file_out: str | None = None) -> dict:
    """Search one file; return its hit table and run metadata (runs in a worker or in-process)."""
    from .search import find_et
    t0 = time.perf_counter()
    gpu = _WORKER_GPU if _WORKER_GPU is not None else gpu_id
    hb = find_et(filename, config, gpu_id=gpu, filename_out=per_file_out, **find_et_kwargs)
    try:
        hits = hb.hit_table
        resolved_cfg = hb.config
    finally:
        hb.close()
    return {
        'filename': os.fspath(filename), 'hits': hits, 'config': resolved_cfg,
        'elapsed': time.perf_counter() - t0, 'gpu': gpu,
    }


def _per_file_output(filename: str, out_dir: str | None, filetype: str | None) -> str | None:
    """Per-input output path <out_dir>/<stem>.<filetype>, or None if either is None."""
    if out_dir is None or filetype is None:
        return None
    stem = os.path.splitext(os.path.basename(os.fspath(filename)))[0]
    return os.path.join(out_dir, f"{stem}.{filetype}")


def iter_find_et(filenames: list[str | os.PathLike], pipeline_config: dict | str | None = None,
                 gpu_id: int | str | list[int] = 0, out_dir: str | None = None,
                 per_file_type: str | None = None, on_error: str = 'raise',
                 per_file_configs: list[dict] | None = None,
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
        per_file_configs (list of dict, optional): Optional resolved config per file in
            ``filenames`` (overrides ``pipeline_config`` per input).
        **find_et_kwargs: passed to find_et (gulp_size, n_overlap, prefetch, ...).

    Returns:
        Iterator[dict]: one result dict per file.

    Raises:
        ValueError: If on_error is not 'raise' or 'skip', or ``per_file_configs`` length
            differs from ``filenames``, or two inputs have the same per-file output name.
    """
    if on_error not in ('raise', 'skip'):
        raise ValueError("on_error must be 'raise' or 'skip'")
    filenames = [os.fspath(f) for f in filenames]
    if not filenames:
        return
    if per_file_configs is not None and len(per_file_configs) != len(filenames):
        raise ValueError("per_file_configs must match filenames in length")
    default_cfg = resolve_config(pipeline_config) if per_file_configs is None else None
    _check_unique_names(filenames, lambda fn: _per_file_output(fn, out_dir, per_file_type), 'output file')
    configs = per_file_configs if per_file_configs is not None else [default_cfg] * len(filenames)
    gpus = as_gpu_list(gpu_id)
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)

    def _failed(fn, err):
        """Re-raise err, or (on_error='skip') log it and return a failed-file result."""
        if on_error == 'raise':
            raise err
        logger.error(f"iter_find_et: {fn} failed: {err}")
        return {'filename': fn, 'hits': None, 'elapsed': np.nan, 'gpu': None, 'error': repr(err)}

    if len(gpus) <= 1 or len(filenames) <= 1:
        for fn, cfg in zip(filenames, configs):
            try:
                res = _search_file(fn, cfg, gpus[0], find_et_kwargs,
                                   _per_file_output(fn, out_dir, per_file_type))
                res['error'] = None
            except Exception as err:   # noqa: BLE001 (reported or re-raised by _failed)
                res = _failed(fn, err)
            yield res
        return

    import multiprocessing
    worker_gpus = gpus[:len(filenames)]
    ctx = multiprocessing.get_context('spawn')
    gpu_queue = ctx.Queue()
    for g in worker_gpus:
        gpu_queue.put(g)
    with ProcessPoolExecutor(max_workers=len(worker_gpus), mp_context=ctx, initializer=_init_worker,
                             initargs=(gpu_queue, proglog.level)) as pool:
        futures = {
            pool.submit(_search_file, fn, cfg, None, find_et_kwargs,
                        _per_file_output(fn, out_dir, per_file_type)): fn
            for fn, cfg in zip(filenames, configs)
        }
        try:
            for fut in as_completed(futures):
                fn = futures[fut]
                try:
                    res = fut.result()
                    res['error'] = None
                except Exception as err:   # noqa: BLE001
                    res = _failed(fn, err)
                yield res
        except BaseException:      # a failed search, or the caller stopped iterating
            pool.shutdown(wait=False, cancel_futures=True)      # drop the files not started yet
            raise

_SUMMARY_COLUMNS = ['filename', 'obs_id', 'n_hits', 'max_snr', 'elapsed', 'gpu', 'error']


def find_et_batch(filenames: list[str | os.PathLike], pipeline_config: dict | str | None = None,
                  filename_out: str | None = None, gpu_id: int | str | list[int] = 0,
                  out_dir: str | None = None, per_file_type: str | None = None,
                  overwrite_obs: bool | None = None, on_error: str = 'raise', **find_et_kwargs) -> pd.DataFrame:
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
        overwrite_obs (bool): replace an observation already in filename_out. None means
            ``output.hit_database.overwrite_obs`` of the config (default True).
        on_error (str): 'raise' (default) or 'skip' failed files (logged, listed in the summary).
        **find_et_kwargs: passed to find_et (gulp_size, n_overlap, prefetch, ...).

    Returns:
        pd.DataFrame: one row per file, in input order: filename, obs_id, n_hits, max_snr,
        elapsed, gpu, error.

    Raises:
        FileExistsError: If overwrite_obs is False and filename_out already holds an
            observation with the same obs_id.
        ValueError: If on_error is not 'raise' or 'skip', two inputs have the same basename
            (with filename_out) or the same per-file output, or the config is invalid.
    """
    if on_error not in ('raise', 'skip'):
        raise ValueError("on_error must be 'raise' or 'skip'")
    overrides, find_et_kwargs = _split_config_overrides(find_et_kwargs)
    set_values = find_et_kwargs.pop('set_values', None)
    config = resolve_config(pipeline_config, set_values=set_values, **overrides)
    check_config_files(config)
    if filename_out is not None:
        _check_unique_names(filenames, _obs_id, 'observation')
    if overwrite_obs is None:
        overwrite_obs = bool(config['output']['hit_database']['overwrite_obs'])
    _check_existing_obs(filename_out, filenames, overwrite_obs)
    rows = []
    for res in iter_find_et(filenames, config, gpu_id=gpu_id, out_dir=out_dir,
                            per_file_type=per_file_type, on_error=on_error, **find_et_kwargs):
        obs_id = _obs_id(res['filename'])
        hits = res['hits']
        if filename_out is not None and hits is not None:
            _store_hits(filename_out, res, overwrite_obs)
        rows.append({
            'filename': res['filename'], 'obs_id': obs_id,
            'n_hits': len(hits) if hits is not None else np.nan,
            'max_snr': float(hits['snr'].max()) if hits is not None and len(hits) else np.nan,
            'elapsed': res['elapsed'], 'gpu': res['gpu'], 'error': res['error'],
        })
        logger.info(f"find_et_batch: {obs_id}: {rows[-1]['n_hits']} hits in {res['elapsed']:.1f} s")
    order = {os.fspath(f): i for i, f in enumerate(filenames)}
    summary = pd.DataFrame(rows, columns=_SUMMARY_COLUMNS)
    if len(summary):
        summary = summary.sort_values('filename', key=lambda s: s.map(order)).reset_index(drop=True)
    return summary
