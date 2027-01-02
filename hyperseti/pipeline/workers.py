"""Running the gulps of a search, on one GPU or several."""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

from ..config import merge_config, none_if_auto
from ..core.data_array import DataArray
from ..io.load_data import load_data
from ..observation.coarse_channel import get_nfpc, gulp_channel_offset
from ..processing.hitsearch import create_empty_hits_table
from ..utils.gpu import PinnedHostBuffer, cp, get_transfer_stream, is_cupy_array, require_cupy
from ..utils.log import get_logger, get_stage_logger, set_pipeline_log_level
from ..utils.timing import attach_gpu_device
from .gulp_pipeline import GulpPipeline, _has_ddsk, create_kernel_managers
from .gulps import Gulp, _annotate_gulp_hits, _owned, _read_gulp

proglog = get_logger('find_et')
log_pipeline = get_stage_logger('find_et', 'pipeline')


class _GulpPrefetcher:
    """Context manager yielding GPU-resident gulp DataArrays with optional background I/O.

    Chooses the fastest path automatically:
    - GPU-resident ``ds``: zero-copy GPU slice.
    - Backing store with ``stage_gpu``/``decode_gpu`` (e.g. bitshuffle+LZ4 HDF5): overlaps
      three stages across 2 pinned host slots and a reusable per-device transfer stream:
      ``GulpPipeline(i)`` on the default stream, H2D + GPU bitshuffle decode of ``i + 1``
      on the transfer stream, and ``os.preadv`` staging of ``i + 2`` on the I/O thread.
    - All other sources (``.fil``, uncompressed HDF5, NumPy): reads into host float32 in
      a background thread and uploads with ``cp.asarray``.
    """

    def __init__(self, ds: DataArray, gulps: list[Gulp], gpu_id: int, prefetch: bool) -> None:
        self._ds = ds
        self._gulps = gulps
        self._gpu_id = gpu_id
        self._on_gpu = is_cupy_array(ds.data)
        self._gpu_decode = (not self._on_gpu) and bool(getattr(ds.data, 'can_gpu_read', False))
        self._use_pool = bool(prefetch and not self._on_gpu and len(gulps) > 1)
        self._pool: ThreadPoolExecutor | None = None
        self._decoder = None
        self._xfer_stream = None
        self._slots: list[PinnedHostBuffer] = []

    def __enter__(self) -> _GulpPrefetcher:
        if self._gpu_decode:
            from ..kernels.bitshuffle import BitshuffleDecodeMan
            self._decoder = BitshuffleDecodeMan()
            self._xfer_stream = get_transfer_stream(self._gpu_id)
            n_slots = 2 if self._use_pool else 1
            self._slots = [PinnedHostBuffer(gpu_id=self._gpu_id) for _ in range(n_slots)]
        if self._use_pool:
            self._pool = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._xfer_stream is not None:
            self._xfer_stream.synchronize()
            self._xfer_stream = None
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        for slot in self._slots:
            slot.free()
        self._slots.clear()
        if self._decoder is not None:
            self._decoder.free()
            self._decoder = None

    def _stage_gpu_gulp(self, idx: int):
        g = self._gulps[idx]
        slot_idx = idx % len(self._slots)
        slices, new_scales, out_slice_info, out_parent_shape = self._ds._resolve_sel(
            {'frequency': slice(g.start, g.stop)}
        )
        staged = self._ds.data.stage_gpu(slices, buf=self._slots[slot_idx])
        if staged is None:
            return None, _read_gulp(self._ds, g)
        return staged, (new_scales, out_slice_info, out_parent_shape)

    def _launch_decode(self, staged, meta):
        if staged is None:
            d_arr = meta
            d_arr.data = cp.asarray(d_arr.data)
            return d_arr, None, None
        gpu_arr = self._ds.data.decode_gpu(
            staged, decoder=self._decoder, check=False, stream=self._xfer_stream,
        )
        ev = cp.cuda.Event()
        ev.record(self._xfer_stream)
        return self._ds._wrap_sel(gpu_arr, *meta), ev, staged.source

    def __iter__(self):
        if not self._gulps:
            return
        if self._on_gpu:
            for ii, gulp in enumerate(self._gulps):
                yield ii, gulp, self._ds.sel({'frequency': slice(gulp.start, gulp.stop)}, space='gpu')
            return

        if self._gpu_decode:
            pool = self._pool
            n_gulps = len(self._gulps)
            staged0, meta0 = self._stage_gpu_gulp(0)
            pending_stage = pool.submit(self._stage_gpu_gulp, 1) if (pool and n_gulps > 1) else None
            cur_darr, cur_ev, cur_src = self._launch_decode(staged0, meta0)

            for ii, gulp in enumerate(self._gulps):
                # Synchronize gulp ii's decode (normally already complete during GulpPipeline(ii - 1));
                # this also guarantees slot (ii % n_slots) and decoder workspace are free for reuse.
                if cur_ev is not None:
                    cur_ev.synchronize()
                    self._decoder.check_error(cur_src)
                d_arr = cur_darr

                if ii + 1 < n_gulps:
                    staged_next, meta_next = (
                        pending_stage.result() if pool else self._stage_gpu_gulp(ii + 1)
                    )
                    cur_darr, cur_ev, cur_src = self._launch_decode(staged_next, meta_next)
                    if pool and ii + 2 < n_gulps:
                        pending_stage = pool.submit(self._stage_gpu_gulp, ii + 2)
                    else:
                        pending_stage = None
                else:
                    cur_darr = cur_ev = cur_src = None

                yield ii, gulp, d_arr
            return

        pool = self._pool
        pending = pool.submit(_read_gulp, self._ds, self._gulps[0]) if pool else None
        for ii, gulp in enumerate(self._gulps):
            d_arr = pending.result() if pool else _read_gulp(self._ds, gulp)
            if pool and ii + 1 < len(self._gulps):
                pending = pool.submit(_read_gulp, self._ds, self._gulps[ii + 1])
            d_arr.data = cp.asarray(d_arr.data)
            yield ii, gulp, d_arr


def search_gulps(ds: DataArray, gulps: list[Gulp], config: dict, gpu_id: int = 0, prefetch: bool = True,
                 gulp_offset: int = 0, n_gulps_total: int | None = None) -> list[pd.DataFrame]:
    """Run GulpPipeline over a list of gulps on one GPU, returning a list of hit DataFrames.

    With prefetch=True (and file- or host-memory-backed data), the next gulp is read from
    disk in a background thread while the GPU searches the current one (using direct GPU
    bitshuffle+LZ4 decoding when supported by the backing HDF5 file). Hits owned by a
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

    # A configured nfpc that the header does not give must reach the coarse-channel hit columns
    nfpc = none_if_auto(resolved_cfg['observation'].get('nfpc'))
    nfpc_from_config = nfpc is not None and nfpc != get_nfpc(ds)

    out = []
    n_unfinished = 0
    try:
        with _GulpPrefetcher(ds, gulps, gpu_id=gpu_id, prefetch=prefetch) as prefetcher:
            for ii, gulp, d_arr in prefetcher:
                gulp_idx = gulp_offset + ii + 1
                log_pipeline.info(f"Gulp {gulp_idx}/{n_gulps_total}")
                if nfpc_from_config:
                    d_arr.attrs['nfpc'] = int(nfpc)     # a gulp has its own copy of attrs

                pipeline = GulpPipeline(d_arr, resolved_cfg, gpu_id=gpu_id, kernel_managers=kernel_managers,
                                        _config_resolved=True)
                hits = pipeline.run()
                n_unfinished += pipeline.unfinished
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
    if n_unfinished:
        max_iter = resolved_cfg['hitsearch']['iterative_blanking']['max_iter']
        log_pipeline.warning(
            f"{n_unfinished} of {len(gulps)} gulps still gave new hits in the last of {max_iter} blanking iterations: "
            "weaker signals there may be missing (see hitsearch.iterative_blanking.max_iter)"
        )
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
