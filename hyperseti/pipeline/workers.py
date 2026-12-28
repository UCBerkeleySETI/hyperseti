"""Running the gulps of a search, on one GPU or several."""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

from ..config import is_auto, merge_config, none_if_auto
from ..core.data_array import DataArray
from ..io.load_data import load_data
from ..observation.coarse_channel import get_nfpc, gulp_channel_offset
from ..processing.hitsearch import create_empty_hits_table
from ..utils.gpu import cp, is_cupy_array, require_cupy
from ..utils.log import get_logger, get_stage_logger, set_pipeline_log_level
from ..utils.timing import attach_gpu_device
from .gulp_pipeline import GulpPipeline, _has_ddsk, create_kernel_managers
from .gulps import Gulp, _annotate_gulp_hits, _owned, _read_gulp

proglog = get_logger('find_et')
log_pipeline = get_stage_logger('find_et', 'pipeline')


def search_gulps(ds: DataArray, gulps: list[Gulp], config: dict, gpu_id: int = 0, prefetch: bool = True,
                 gulp_offset: int = 0, n_gulps_total: int | None = None) -> list[pd.DataFrame]:
    """Run GulpPipeline over a list of gulps on one GPU, returning a list of hit DataFrames.

    With prefetch=True (and file- or host-memory-backed data), the next gulp is read from
    disk in a background thread while the GPU searches the current one. Hits owned by a
    neighbouring gulp (see ``plan_gulps``) are dropped, and the rest get per-gulp
    normalisation columns.

    Args:
        ds (DataArray): Full observation, shape (time, beam_id, frequency).
        gulps (list[Gulp]): Gulps to search, from ``plan_gulps``.
        config (dict): Pipeline config.
        gpu_id (int): GPU to run on.
        prefetch (bool): Read the next gulp in a background thread.
        gulp_offset (int): Index of the first gulp in the full plan, used for the
            ``gulp_idx`` column and progress logs.
        n_gulps_total (int): Number of gulps in the full plan, for progress logs.
            ``None`` means ``len(gulps)``.

    Returns:
        list[pd.DataFrame]: One hit table per gulp that has hits.
    """
    require_cupy("search_gulps")
    attach_gpu_device(gpu_id)
    kernel_managers = create_kernel_managers()
    n_time = ds.shape[0]
    tsamp = float(ds.time.step.to('s').value)
    foff_hz = float(ds.frequency.step.to('Hz').value)
    ds_offset = gulp_channel_offset(ds)
    n_gulps_total = n_gulps_total or len(gulps)
    resolved_cfg = merge_config(config)
    # If min_fdistance is still 'auto', GulpPipeline.__init__ mutates hitsearch['min_fdistance'],
    # so only pass _config_resolved=True when min_fdistance is already concrete.
    cfg_resolved = not is_auto(resolved_cfg.get('hitsearch', {}).get('min_fdistance', 'auto'))

    # A configured nfpc that the header does not give must reach the coarse-channel hit columns
    nfpc = none_if_auto(resolved_cfg['observation'].get('nfpc'))
    nfpc_from_config = nfpc is not None and nfpc != get_nfpc(ds)

    on_gpu = is_cupy_array(ds.data)
    pool = ThreadPoolExecutor(max_workers=1) if (prefetch and not on_gpu and len(gulps) > 1) else None

    def _load(g: Gulp) -> DataArray:
        """Select one gulp (on the GPU if ``ds`` is there, else read to host memory)."""
        if on_gpu:
            return ds.sel({'frequency': slice(g.start, g.stop)}, space='gpu')
        return _read_gulp(ds, g)

    out = []
    try:
        pending = pool.submit(_load, gulps[0]) if pool else None
        for ii, gulp in enumerate(gulps):
            gulp_idx = gulp_offset + ii + 1
            log_pipeline.info(f"Gulp {gulp_idx}/{n_gulps_total}")
            d_arr = pending.result() if pool else _load(gulp)
            if pool and ii + 1 < len(gulps):
                pending = pool.submit(_load, gulps[ii + 1])
            d_arr.data = cp.asarray(d_arr.data)
            if nfpc_from_config:
                d_arr.attrs['nfpc'] = int(nfpc)     # a gulp has its own copy of attrs

            pipeline = GulpPipeline(d_arr, resolved_cfg, gpu_id=gpu_id, kernel_managers=kernel_managers,
                                    _config_resolved=cfg_resolved)
            hits = pipeline.run()
            if len(hits) == 0:
                continue
            keep = _owned(hits, gulp, n_time, tsamp, foff_hz, channel_offset=ds_offset)
            if not keep.all():
                log_pipeline.debug(f"Gulp {gulp_idx} drops {int((~keep).sum())} hits owned by a neighbour")
                hits = hits[keep].reset_index(drop=True)
            if len(hits) > 0:
                out.append(_annotate_gulp_hits(hits, d_arr, gulp_idx, gulp.stop - gulp.start))
    finally:
        for km in kernel_managers.values():
            km.free()
        if pool:
            pool.shutdown(wait=True)
    return out


def _gulp_worker(filename: str, config: dict, gulps: list, gpu_id: int, prefetch: bool,
                 gulp_offset: int, n_gulps_total: int, log_level: int) -> pd.DataFrame:
    """Process-pool worker: search a share of the gulps of one file on one GPU."""
    set_pipeline_log_level(log_level)
    ds = load_data(filename)
    try:
        out = search_gulps(ds, gulps, config, gpu_id=gpu_id, prefetch=prefetch,
                           gulp_offset=gulp_offset, n_gulps_total=n_gulps_total)
    finally:
        ds.close()
    return pd.concat(out, ignore_index=True) if out else create_empty_hits_table(sk_col=_has_ddsk(config))


def _search_on_gpus(ds: DataArray, filename: str | os.PathLike | None, gulps: list[Gulp], config: dict,
                    gpus: list[int], prefetch: bool) -> pd.DataFrame:
    """Search the gulps, split between one worker process per GPU if there are several.

    Args:
        ds (DataArray): The observation, searched directly when one GPU is used.
        filename (str, PathLike or None): Input file, which the workers open themselves.
            None (data already in memory) limits the search to the first GPU.
        gulps (list[Gulp]): Gulps to search.
        config (dict): Runtime config.
        gpus (list[int]): GPU indexes.
        prefetch (bool): Read the next gulp in a background thread.

    Returns:
        pd.DataFrame: Hits of all gulps, in gulp order.
    """
    if len(gpus) > 1 and filename is None:
        log_pipeline.warning("Several GPUs need a file path as input; using the first GPU only")
        gpus = gpus[:1]
    gpus = gpus[:max(len(gulps), 1)]

    if len(gpus) == 1:
        tables = search_gulps(ds, gulps, config, gpu_id=gpus[0], prefetch=prefetch)
    else:
        shares = np.array_split(np.arange(len(gulps)), len(gpus))
        ctx = multiprocessing.get_context('spawn')      # CUDA does not survive a fork
        with ProcessPoolExecutor(max_workers=len(gpus), mp_context=ctx) as pool:
            futures = [
                pool.submit(_gulp_worker, os.fspath(filename), config, [gulps[i] for i in share], gpu,
                            prefetch, int(share[0]), len(gulps), proglog.level)
                for gpu, share in zip(gpus, shares)
            ]
            tables = [t for t in (f.result() for f in futures) if len(t) > 0]
    if not tables:
        return create_empty_hits_table(sk_col=_has_ddsk(config))
    return pd.concat(tables, ignore_index=True)
