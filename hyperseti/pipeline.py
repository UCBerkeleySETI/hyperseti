from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from typing import TYPE_CHECKING, NamedTuple

from .gpu import cp, require_cupy
import logbook
import numpy as np
import pandas as pd

from .blanking import blank_edges, blank_extrema, blank_hits_gpu, edge_channel_mask, remove_dc_spike
from .coarse_channel import check_gulp_size, get_nfpc
from .data_array import DataArray
from .config import max_boxcar, merge_config
from .dedoppler import apply_matched_filter, calc_delta_dd, calc_ndrift, dedoppler, drift_to_shift
from .hit_browser import HitBrowser
from .hits import create_empty_hits_table, hitsearch, merge_hits
from .io import load_data, resolve_config
from .io.hit_db import HitDatabase
from .io.hit_writers import write_dat, write_hits_capnp
from .kurtosis import sk_flag
from .log import get_logger
from .normalize import normalize
from .rfi import block_sk, hit_features
from .screening import screen_hits
from .utils import attach_gpu_device, timeme
from .version import HYPERSETI_VERSION

logger = get_logger('hyperseti.pipeline')

proglog = get_logger('find_et')
proglog.level = logbook.INFO

if TYPE_CHECKING:
    import setigen as stg

    from .kernels.kernel_manager import KernelManager


class GulpPipeline(object):
    """Pipeline class for a single channel or 'gulp'.

    Provides:
        pipeline.preprocess() - Preprocess data
        pipeline.dedoppler()  - Apply dedoppler transform
        pipeline.hitsearch()  - Search dedoppler space for hits
        pipeline.run()        - Run all pipeline stages (boxcar + blanking loop)
    """

    def __init__(self, data_array: DataArray, config: dict, gpu_id: int | None = None,
                 kernel_managers: dict[str, KernelManager] | None = None):
        """Initialize GulpPipeline for a DataArray gulp.

        Data not already on the GPU are copied there and converted to float32. If
        ``hitsearch.min_fdistance`` is unset, it is set to the number of channels a
        signal at ``dedoppler.max_dd`` drifts across the gulp (``calc_ndrift``).

        Args:
            data_array (DataArray): Gulp data, shape (time, beam_id, frequency).
            config (dict): Pipeline config; missing keys are filled from
                DEFAULT_CONFIG (``merge_config``).
            gpu_id (int): GPU to attach to. ``None`` means the current device.
            kernel_managers (dict): Kernel managers keyed ``'dedoppler'``,
                ``'blank_hits'``, ``'peak_find'`` and ``'smear_corr'``, to reuse GPU
                workspace across gulps. ``None`` means a new set
                (``create_kernel_managers``).
        """
        require_cupy("GulpPipeline")
        self.data_array = data_array
        self.config = merge_config(config)
        self._called_count = 0

        if not isinstance(self.data_array.data, cp.ndarray):
            logger.warning("GulpPipeline init: Data not in cupy.ndarray, attempting to copy data to GPU")
            self.data_array.data = cp.asarray(self.data_array.data)

        if self.data_array.data.dtype != cp.float32:
            logger.debug(f"GulpPipeline init: converting {self.data_array.data.dtype} data to float32")
            self.data_array.data = self.data_array.data.astype(cp.float32)

        if gpu_id is not None:
            attach_gpu_device(gpu_id)
        self.gpu_id = gpu_id

        self.metadata = data_array.metadata
        self.N_timesteps = self.data.shape[0]

        logger.debug(f"GulpPipeline init: data.shape={self.data.shape}, metadata={self.metadata}")

        self.peaks = create_empty_hits_table()

        hs_conf = self.config.setdefault('hitsearch', {})
        dd_conf = self.config.setdefault('dedoppler', {})
        pp_conf = self.config.setdefault('preprocess', {})
        pl_conf = self.config.setdefault('pipeline', {})

        min_fdistance = hs_conf.get('min_fdistance', None)
        max_dd = dd_conf.get('max_dd', 0.0)
        if min_fdistance is None:
            min_fdistance = calc_ndrift(data_array, max_dd)
            hs_conf['min_fdistance'] = min_fdistance
            logger.info(f"GulpPipeline: min_fdistance calculated to be {min_fdistance} bins")

        self.kernel_managers = kernel_managers if kernel_managers is not None else create_kernel_managers()

        self.mask = None
        self.blk = None
        self._blank_mask = None
        self._blank_count = 1
        self._peaks_last_iter = None

    @property
    def data(self) -> cp.ndarray:
        """The gulp's data array (``self.data_array.data``)."""
        return self.data_array.data

    def preprocess(self) -> None:
        """Apply preprocessing steps (DC spike, SK/edge mask, normalize, blanking, block SK).

        Steps are switched on by the ``preprocess`` section of the config, in this
        order: DC spike removal; then, if ``normalize`` is set, SK flagging and edge
        masking (used as the normalisation mask), normalisation, edge blanking,
        extrema blanking and block SK. Without ``normalize``, only edge and extrema
        blanking run. Updates ``self.data_array``, ``self.mask`` and ``self.blk``.
        """
        pp_conf = self.config.get('preprocess', {})

        dc_conf = pp_conf.get('dc_spike', False)
        if dc_conf == 'auto':
            # Default: replace the DC spike when the channelisation is known, else skip quietly
            dc_conf = get_nfpc(self.data_array) is not None
        if dc_conf:
            dc_opts = dc_conf if isinstance(dc_conf, dict) else {}
            logger.info("GulpPipeline.preprocess: Removing DC spikes")
            self.data_array = remove_dc_spike(self.data_array, **dc_opts)

        be_conf = pp_conf.get('blank_edges', 0)
        be_kwargs = None
        if be_conf:
            be_kwargs = dict(be_conf) if isinstance(be_conf, dict) else {'n_chan': int(be_conf)}
            # Coarse-channel edges by default ('mode': 'gulp' or 'coarse_only': False for gulp edges)
            mode = be_kwargs.pop('mode', None)
            if 'coarse_only' not in be_kwargs:
                be_kwargs['coarse_only'] = (mode != 'gulp')
        bx_conf = pp_conf.get('blank_extrema', False)

        if pp_conf.get('normalize', False):
            poly_fit = pp_conf.get('poly_fit', 0)
            sk_conf = pp_conf.get('sk_flag', False)
            if sk_conf:
                if self.data_array.data.shape[0] < 2:
                    mask = None
                    logger.warning("GulpPipeline.preprocess: Not enough timesteps in file to SK flag!")
                else:
                    logger.info("GulpPipeline.preprocess: Applying sk_flag before normalization")
                    sk_flag_opts = sk_conf if isinstance(sk_conf, dict) else self.config.get('sk_flag', {})
                    mask = sk_flag(self.data_array, **sk_flag_opts)
            else:
                mask = None

            if be_kwargs is not None:
                edge_mask = edge_channel_mask(self.data_array, **be_kwargs)
                if bool(edge_mask.any()):
                    mask = edge_mask if mask is None else (mask | edge_mask)

            logger.info("GulpPipeline.preprocess: Normalizing data")
            self.data_array = normalize(
                self.data_array, mask=mask, poly_fit=poly_fit,
                bandpass=pp_conf.get('bandpass', None),
                bandpass_n_points=pp_conf.get('bandpass_n_points', 10000),
                bandpass_window=pp_conf.get('bandpass_window', None),
                noise=pp_conf.get('noise', 'std'),
            )
            self.mask = mask

            if be_kwargs is not None:
                logger.info("GulpPipeline.preprocess: Applying edge blanking")
                self.data_array = blank_edges(self.data_array, **be_kwargs)

            if bx_conf:
                logger.info("GulpPipeline.preprocess: Blanking extremely bright signals")
                if isinstance(bx_conf, dict):
                    self.data_array = blank_extrema(self.data_array, **bx_conf)
                else:
                    self.data_array = blank_extrema(self.data_array, float(bx_conf))

            blk_conf = pp_conf.get('blk_sk', False)
            if blk_conf:
                blk_opts = blk_conf if isinstance(blk_conf, dict) else {}
                self.blk = block_sk(self.data_array, **blk_opts)
                n_bb = int(self.blk['bb_flag'].sum())
                proglog.info(
                    f"\tBlock SK median:       {np.median(self.blk['blk_sk']):.3f}, "
                    f"broadband subbands: {n_bb}"
                )

            pp_dict = self.data_array.attrs['preprocess']
            proglog.info(f"\tPreprocess mean:       {pp_dict['mean']}")
            proglog.info(f"\tPreprocess STD:        {pp_dict['std']}")
            proglog.info(f"\tPreprocess flagged:    {pp_dict.get('flagged_fraction', 0) * 100:.2f}%")
        else:
            if pp_conf.get('blk_sk', False):
                logger.warning("GulpPipeline.preprocess: blk_sk requires normalize=True; skipping")
            if be_kwargs is not None:
                logger.info("GulpPipeline.preprocess: Applying edge blanking")
                self.data_array = blank_edges(self.data_array, **be_kwargs)
            if bx_conf:
                logger.info("GulpPipeline.preprocess: Blanking extremely bright signals")
                if isinstance(bx_conf, dict):
                    self.data_array = blank_extrema(self.data_array, **bx_conf)
                else:
                    self.data_array = blank_extrema(self.data_array, float(bx_conf))

    def dedoppler(self) -> None:
        """Apply the dedoppler transform to the gulp (unfiltered; see filter_dedoppler).

        Sets ``self.dedopp_raw`` and ``self.dedopp`` (and ``self.dedopp_sk`` for the
        ``'ddsk'`` kernel, else ``None``). Samples blanked by earlier blanking
        iterations are skipped.
        """
        dd_conf = dict(self.config.get('dedoppler', {}))
        kernel = dd_conf.get('kernel', 'dedoppler')
        dd_conf['boxcar_size'] = 1
        dd_conf['apply_smearing_corr'] = False

        if kernel == 'ddsk':
            logger.info("GulpPipeline.dedoppler: Running DDSK dedoppler kernel")
            self.dedopp_raw, self.dedopp_sk = dedoppler(
                self.data_array, **dd_conf, mm=self.kernel_managers['dedoppler'],
                blank_mask=self._blank_mask,
            )
        else:
            logger.info("GulpPipeline.dedoppler: Running standard dedoppler kernel")
            self.dedopp_raw = dedoppler(
                self.data_array, **dd_conf, mm=self.kernel_managers['dedoppler'],
                blank_mask=self._blank_mask,
            )
            self.dedopp_sk = None
        self.dedopp = self.dedopp_raw

    def filter_dedoppler(self, boxcar_size: int = 1) -> None:
        """Apply the signal-width boxcar and smearing correction to the dedoppler plane.

        Both are one normalised filter applied to the dedoppler output (apply_matched_filter),
        so each boxcar trial costs a filter pass rather than a full dedoppler, and S/N stays
        calibrated when boxcar trials and the smearing correction are combined.

        Args:
            boxcar_size (int): Signal-width boxcar in channels (1 = none). The smearing
                correction is applied if ``dedoppler.apply_smearing_corr`` is set.
                Reads ``self.dedopp_raw`` and sets ``self.dedopp``.
        """
        smear = bool(self.config.get('dedoppler', {}).get('apply_smearing_corr', False))
        self.dedopp = apply_matched_filter(
            self.dedopp_raw, boxcar_size=boxcar_size, smear=smear, mm_sc=self.kernel_managers['smear_corr'],
        )

    def hitsearch(self) -> None:
        """Run search for hits above threshold in dedoppler space.

        New hits get a ``blank_count`` column and the hit features from
        ``hit_features``, and are appended to ``self.peaks``; they are also kept in
        ``self._peaks_last_iter`` (``None`` if there were none).
        """
        conf = deepcopy(self.config)
        blank_count = self._blank_count

        if conf['dedoppler'].get('kernel', 'dedoppler') == 'ddsk':
            conf['hitsearch']['sk_data'] = self.dedopp_sk

        _peaks = hitsearch(self.dedopp, **conf['hitsearch'], mm=self.kernel_managers['peak_find'])
        self._peaks_last_iter = _peaks

        if _peaks is not None:
            _peaks['blank_count'] = blank_count
            _peaks = hit_features(
                _peaks, self.data_array, mask=self.mask, blk=self.blk,
                blank_mask=self._blank_mask,
            )
            logger.info(f"\t Hits in gulp: {len(_peaks)}")

            if len(self.peaks) == 0:
                self.peaks = _peaks
            else:
                self.peaks = pd.concat((self.peaks, _peaks), ignore_index=True)

    def run(self) -> pd.DataFrame:
        """Main pipeline runner.

        Preprocesses the gulp, then for each blanking iteration runs the dedoppler
        once and filters and searches it for each boxcar width (1, 2, 4, ..., up to
        ``2**(n_boxcar - 1)``), merges hits across boxcar trials, and blanks the new hits
        before the next iteration. Stops early when an iteration finds no new hits.

        Returns:
            pd.DataFrame: All hits found in the gulp, with an ``n_blank`` column.
        """
        self._called_count += 1
        t0 = time.time()
        self._blank_mask = None

        self.preprocess()

        pl_conf = self.config.get('pipeline', {})
        n_boxcar = pl_conf.get('n_boxcar', 1)
        n_blank = pl_conf.get('n_blank', 1)
        n_boxcar = 1 if n_boxcar is None else n_boxcar
        n_blank = 1 if n_blank is None else n_blank
        n_padding = 4

        blankdict = pl_conf.get('blank_hits', None)
        if isinstance(blankdict, dict):
            n_padding = blankdict.get('padding', n_padding)
            n_blank = blankdict.get('n_blank', n_blank)

        boxcar_trials = list(map(int, 2**np.arange(0, n_boxcar)))

        for blank_count in range(n_blank):
            self._blank_count = blank_count + 1
            new_peaks_this_blanking_iter = []
            n_hits_blanking_iter = 0
            for boxcar_idx, boxcar_size in enumerate(boxcar_trials):
                logger.debug(
                    f"GulpPipeline.run: boxcar_size {boxcar_size}, ({boxcar_idx + 1} / {len(boxcar_trials)})"
                )
                if boxcar_idx == 0:
                    self.dedoppler()
                self.filter_dedoppler(boxcar_size)
                self.hitsearch()

                if self._peaks_last_iter is not None:
                    n_hits_blanking_iter += len(self._peaks_last_iter)
                    new_peaks_this_blanking_iter.append(self._peaks_last_iter)

            proglog.info(
                f"(iteration {blank_count + 1} / {n_blank}) GulpPipeline.run: New hits: {n_hits_blanking_iter}"
            )

            merge = pl_conf.get(
                'merge_boxcar_trials',
                self.config.get('hitsearch', {}).get('merge_boxcar_trials', True),
            )
            if merge:
                logger.info("GulpPipeline.run: merging hits")
                _, delta_dd = calc_delta_dd(self.data_array)
                self.peaks = merge_hits(self.peaks, use_physical_drift=True, delta_dd=delta_dd)

            if n_blank > 1:
                if n_hits_blanking_iter > 0:
                    if blank_count < n_blank - 1:
                        logger.info(
                            f"(iteration {blank_count + 1} / {n_blank}) GulpPipeline.run: blanking hits"
                        )
                        new_peaks_df = pd.concat(new_peaks_this_blanking_iter, ignore_index=True)
                        if self._blank_mask is None:
                            self._blank_mask = cp.zeros(self.data_array.shape, dtype=cp.bool_)
                        before_zero = (self.data_array.data == 0)
                        self.data_array = blank_hits_gpu(
                            self.data_array, new_peaks_df, padding=n_padding,
                            mm=self.kernel_managers['blank_hits'],
                        )
                        self._blank_mask |= (self.data_array.data == 0) & (~before_zero)
                else:
                    proglog.info(
                        f"(iteration {blank_count + 1} / {n_blank}) GulpPipeline.run: No new hits found, breaking!"
                    )
                    break

        t1 = time.time()
        if self._called_count == 1:
            logger.info(f"GulpPipeline.run: Elapsed time: {(t1 - t0):2.2f}s; {len(self.peaks)} hits found")
        else:
            logger.info(
                f"GulpPipeline.run #{self._called_count}: Elapsed time: {(t1 - t0):2.2f}s; "
                f"{len(self.peaks)} hits found"
            )

        self.peaks['n_blank'] = n_blank
        return self.peaks


def create_kernel_managers() -> dict[str, KernelManager]:
    """Create the set of GPU kernel managers used by GulpPipeline.

    Returns:
        dict[str, KernelManager]: New managers keyed ``'dedoppler'``, ``'blank_hits'``,
        ``'peak_find'`` and ``'smear_corr'``.
    """
    require_cupy("create_kernel_managers")
    from .kernels import BlankHitsMan, DedopplerMan, PeakFinderMan, SmearCorrMan
    return {
        'dedoppler': DedopplerMan(),
        'blank_hits': BlankHitsMan(),
        'peak_find': PeakFinderMan(),
        'smear_corr': SmearCorrMan(),
    }


class Gulp(NamedTuple):
    """One frequency gulp: channels [start, stop) are searched, and hits whose drift-path
    midpoint lies in [own_lo, own_hi) are kept (absolute channel indexes)."""
    start: int
    stop: int
    own_lo: float
    own_hi: float


def auto_overlap(data_array: DataArray, config: dict) -> int:
    """Gulp overlap (channels) so every signal within the drift range lies wholly in one gulp.

    Hits are owned by the gulp holding the midpoint of their drift path, which must sit at
    least half a drift span (plus the widest filter and some margin) from the gulp edge, so
    the overlap is twice that: 2 * (ndrift / 2 + max_boxcar + n_smear + 16), rounded up to a
    multiple of 64.

    Args:
        data_array (DataArray): Data (or one gulp of it), used for the channel width,
            time step and number of time samples.
        config (dict): Pipeline config; reads ``dedoppler.max_dd``, ``dedoppler.min_dd``,
            ``dedoppler.apply_smearing_corr`` and the boxcar settings.

    Returns:
        int: Overlap in channels.
    """
    dd_conf = config.get('dedoppler', {})
    max_dd = abs(float(dd_conf.get('max_dd', 0.0) or 0.0))
    min_dd = dd_conf.get('min_dd', None)
    dd_abs = max(max_dd, abs(float(min_dd)) if min_dd is not None else 0.0)
    ndrift = calc_ndrift(data_array, dd_abs)
    df = abs(float(data_array.frequency.step.to('Hz').value))
    dt = float(data_array.time.step.to('s').value)
    n_smear = int(np.ceil(dd_abs * dt / df)) if dd_conf.get('apply_smearing_corr', False) else 0
    half = int(np.ceil(ndrift / 2)) + max_boxcar(config) + n_smear + 16
    return int(-(-2 * half // 64) * 64)


def plan_gulps(n_chan: int, gulp_size: int, n_overlap: int = 0, nfpc: int | None = None) -> list[Gulp]:
    """Split n_chan channels into gulps of gulp_size channels.

    Gulps never straddle a coarse-channel edge (bandpass removal needs the coarse-channel
    shape), so when nfpc is known each coarse channel is planned on its own; a gulp_size of
    nfpc or more is rounded down to whole coarse channels and needs no overlap. Inside a
    coarse channel, consecutive gulps overlap by at least n_overlap channels and every gulp
    is full size (the last one is shifted back), so kernels are never re-initialised. The
    ownership boundary between two gulps is the middle of their overlap; the first and last
    gulps of each coarse channel own everything beyond their outer edges.

    Args:
        n_chan (int): Total number of channels.
        gulp_size (int): Channels per gulp.
        n_overlap (int): Minimum overlap in channels between consecutive gulps inside a
            coarse channel (negative values are treated as 0).
        nfpc (int): Fine channels per coarse channel. ``None`` (or invalid) means the
            whole band is treated as one coarse channel.

    Returns:
        list[Gulp]: Gulps in channel order.

    Raises:
        ValueError: If ``n_overlap >= gulp_size`` when gulps are smaller than a coarse
            channel.
    """
    gulp_size = int(gulp_size)
    if nfpc is None or nfpc <= 0 or nfpc > n_chan:
        nfpc = n_chan
    if gulp_size >= nfpc:
        n_cc = max(gulp_size // nfpc, 1)
        size = n_cc * nfpc
        gulps = []
        for start in range(0, n_chan, size):
            stop = min(start + size, n_chan)
            gulps.append(Gulp(start, stop, -np.inf, np.inf))
        return gulps

    n_overlap = int(max(n_overlap, 0))
    if n_overlap >= gulp_size:
        raise ValueError(f"plan_gulps: n_overlap ({n_overlap}) must be smaller than gulp_size ({gulp_size})")
    stride = gulp_size - n_overlap
    gulps = []
    for c0 in range(0, n_chan, nfpc):
        c1 = min(c0 + nfpc, n_chan)
        width = c1 - c0
        if width <= gulp_size:
            gulps.append(Gulp(c0, c1, -np.inf, np.inf))
            continue
        starts = sorted(set(list(range(c0, c1 - gulp_size, stride)) + [c1 - gulp_size]))
        for ii, st in enumerate(starts):
            own_lo = -np.inf if ii == 0 else (st + starts[ii - 1] + gulp_size) / 2.0
            own_hi = np.inf if ii == len(starts) - 1 else (starts[ii + 1] + st + gulp_size) / 2.0
            gulps.append(Gulp(st, st + gulp_size, own_lo, own_hi))
    return gulps


def _owned(hits: pd.DataFrame, gulp: Gulp, n_time: int, tsamp: float, foff_hz: float) -> np.ndarray:
    """Boolean mask of hits whose drift-path midpoint lies in the gulp's ownership range."""
    if len(hits) == 0 or (np.isinf(gulp.own_lo) and np.isinf(gulp.own_hi)):
        return np.ones(len(hits), dtype=bool)
    shift = drift_to_shift(hits['drift_rate'].to_numpy(), n_time, tsamp, foff_hz)
    mid = hits['channel_idx'].to_numpy(dtype='float64') + shift / 2.0
    return (mid >= gulp.own_lo) & (mid < gulp.own_hi)


def _annotate_gulp_hits(hits: pd.DataFrame, d_arr: DataArray, gulp_idx: int, gulp_size: int) -> pd.DataFrame:
    """Add per-gulp normalisation columns used to re-normalise cutouts (HitBrowser)."""
    hits['gulp_idx'] = gulp_idx
    hits['gulp_size'] = gulp_size
    hits['hits_in_gulp'] = len(hits)
    if 'preprocess' not in d_arr.attrs:
        return hits
    pp_attrs = d_arr.attrs['preprocess']
    hits['bandpass'] = pp_attrs.get('bandpass', 'poly')
    ff_beams = pp_attrs.get('flagged_fraction_per_beam')
    for beam_idx in range(d_arr.shape[1]):
        hits[f'b{beam_idx}_gulp_mean'] = cp.asnumpy(pp_attrs['mean'][beam_idx])
        hits[f'b{beam_idx}_gulp_std'] = cp.asnumpy(pp_attrs['std'][beam_idx])
        hits[f'b{beam_idx}_gulp_flag_frac'] = (
            ff_beams[beam_idx] if ff_beams is not None else pp_attrs.get('flagged_fraction', 0.0)
        )
    if pp_attrs.get('n_poly', 0) >= 1:
        n_poly = pp_attrs['n_poly']
        hits['n_poly'] = n_poly
        for beam_idx in range(d_arr.shape[1]):
            for pp in range(int(n_poly + 1)):
                hits[f'b{beam_idx}_gulp_poly_c{pp}'] = cp.asnumpy(pp_attrs['poly_coeffs'][beam_idx, pp])
    if pp_attrs.get('bandpass') == 'moving_average' and pp_attrs.get('bandpass_window'):
        hits['bandpass_window'] = int(pp_attrs['bandpass_window'])
        for beam_idx in range(d_arr.shape[1]):
            hits[f'b{beam_idx}_bp_centre'] = float(pp_attrs['bp_centre'][beam_idx])
            hits[f'b{beam_idx}_bp_spread'] = float(pp_attrs['bp_spread'][beam_idx])
    return hits


def _read_gulp(ds: DataArray, gulp: Gulp) -> DataArray:
    """Read one gulp into host memory as contiguous float32 (runs in the prefetch thread)."""
    d_arr = ds.sel({'frequency': slice(gulp.start, gulp.stop)}, space='cpu')
    d_arr.data = np.ascontiguousarray(d_arr.data, dtype=np.float32)
    return d_arr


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
    n_gulps_total = n_gulps_total or len(gulps)

    on_gpu = isinstance(ds.data, cp.ndarray)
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
            proglog.info(f"Progress {gulp_idx}/{n_gulps_total}")
            d_arr = pending.result() if pool else _load(gulp)
            if pool and ii + 1 < len(gulps):
                pending = pool.submit(_load, gulps[ii + 1])
            d_arr.data = cp.asarray(d_arr.data)

            pipeline = GulpPipeline(d_arr, config, gpu_id=gpu_id, kernel_managers=kernel_managers)
            hits = pipeline.run()
            if len(hits) == 0:
                continue
            keep = _owned(hits, gulp, n_time, tsamp, foff_hz)
            if not keep.all():
                logger.debug(f"search_gulps: gulp {gulp_idx} drops {int((~keep).sum())} hits owned by a neighbour")
                hits = hits[keep].reset_index(drop=True)
            if len(hits) > 0:
                out.append(_annotate_gulp_hits(hits, d_arr, gulp_idx, gulp.stop - gulp.start))
    finally:
        if pool:
            pool.shutdown(wait=True)
    return out


def _gulp_worker(filename: str, config: dict, gulps: list, gpu_id: int, prefetch: bool,
                 gulp_offset: int, n_gulps_total: int, log_level: int) -> pd.DataFrame:
    """Process-pool worker: search a share of the gulps of one file on one GPU."""
    proglog.level = log_level
    ds = load_data(filename)
    try:
        out = search_gulps(ds, gulps, config, gpu_id=gpu_id, prefetch=prefetch,
                           gulp_offset=gulp_offset, n_gulps_total=n_gulps_total)
    finally:
        ds.close()
    return pd.concat(out, ignore_index=True) if out else create_empty_hits_table()


def as_gpu_list(gpu_id: int | str | list[int] | tuple[int, ...] | None) -> list[int]:
    """Normalise a GPU spec (int, list, or '0,1' string) to a list of ints.

    Args:
        gpu_id (int, list, tuple, str or None): GPU index, sequence of indexes, or a
            comma-separated string. ``None`` means GPU 0.

    Returns:
        list[int]: GPU indexes.
    """
    if gpu_id is None:
        return [0]
    if isinstance(gpu_id, (list, tuple)):
        return [int(g) for g in gpu_id]
    if isinstance(gpu_id, str):
        return [int(g) for g in gpu_id.split(',') if g.strip() != '']
    return [int(gpu_id)]


def write_hit_output(dframe: pd.DataFrame, filename_out: str | os.PathLike, ds: DataArray, config: dict,
                     filetype_out: str | None = None, obs_id: str | None = None,
                     input_filename: str | None = None, overwrite_obs: bool = True) -> str:
    """Write a hit table as csv, dat, hits (capnp) or a hit database.

    Hit databases are opened in append mode: the hits are stored under obs_id (default:
    the input file's basename) and other observations in the file are kept. An existing
    entry for the same obs_id is replaced (with a warning) when overwrite_obs is True,
    and raises FileExistsError otherwise.

    Args:
        dframe (pd.DataFrame): Hit table.
        filename_out (str or PathLike): Output file.
        ds (DataArray): The searched observation (for header metadata and stamps).
        config (dict): Pipeline config; the ``output`` section sets dat and stamp
            options, and ``dedoppler.max_dd`` is written to dat headers.
        filetype_out (str): 'csv', 'dat', 'hits', 'stamps', or 'h5' / 'db' / 'hitdb' /
            'hdf5' for a hit database. ``None`` means inferred from the extension of
            ``filename_out`` (anything unrecognised is a hit database).
        obs_id (str): Observation name in a hit database. ``None`` means the basename
            of ``input_filename`` (or of the data's file name).
        input_filename (str): Input file name stored in a hit database.
        overwrite_obs (bool): Replace an existing ``obs_id`` in a hit database.

    Returns:
        str: the output type written.

    Raises:
        FileExistsError: If ``obs_id`` is already in the hit database and
            ``overwrite_obs`` is False.
        ValueError: If ``filetype_out`` is unknown.
    """
    out_conf = config.get('output', {}) or {}
    if filetype_out is None:
        lower = os.fspath(filename_out).lower()
        ext = os.path.splitext(lower)[1].lstrip('.')
        if lower.endswith('.stamps.h5') or ext == 'stamps':
            filetype_out = 'stamps'
        else:
            filetype_out = ext if ext in ('csv', 'dat', 'hits') else 'hitdb'
    ftype = filetype_out.lower()
    if ftype == 'csv':
        dframe.to_csv(filename_out, index=False)
    elif ftype in ('h5', 'db', 'hitdb', 'hdf5'):
        name = input_filename if input_filename is not None else (ds._filename or ds.attrs.get('name', 'obs'))
        obs_id = obs_id or os.path.basename(str(name))
        with HitDatabase(filename_out, mode='a') as db:
            if obs_id in db.list_obs():
                if not overwrite_obs:
                    raise FileExistsError(f"{filename_out} already holds observation '{obs_id}'")
                logger.warning(f"write_hit_output: replacing observation '{obs_id}' in {filename_out}")
            db.add_obs(obs_id, dframe, input_filename=str(name), config=config, overwrite=overwrite_obs)
    elif ftype == 'dat':
        write_dat(dframe, filename_out, ds, max_drift_rate=config.get('dedoppler', {}).get('max_dd'),
                  barycentric=out_conf.get('barycentric', True), telescope=out_conf.get('telescope'))
    elif ftype == 'stamps':
        from .io.stamps import write_stamps
        stamp_conf = out_conf.get('stamps', {}) or {}
        write_stamps(dframe, ds, filename_out, padding=stamp_conf.get('padding', 40),
                     normalized=stamp_conf.get('normalized', False))
    elif ftype == 'hits':
        write_hits_capnp(dframe, filename_out, ds)
    else:
        raise ValueError(f"Unknown filetype_out '{filetype_out}'")
    return ftype


@timeme
class _KeepConfig:
    """Sentinel default for find_et overrides: keep the value in pipeline_config."""

    def __repr__(self) -> str:
        return '<keep config value>'


_KEEP = _KeepConfig()


def find_et(filename: str | os.PathLike | DataArray | stg.Frame,
            pipeline_config: dict | str | None = None,
            filename_out: str | None = None,
            filetype_out: str | None = None,
            gulp_size: int | str = 'auto',
            n_overlap: int | str = 'auto',
            sort_hits: bool = True,
            log_config: bool = False,
            log_output: bool | str | os.PathLike = False,
            gpu_id: int | str | list[int] = 0,
            prefetch: bool = True,
            obs_id: str | None = None,
            overwrite_obs: bool = True,
            max_dd: float | None = None,
            threshold: float | None = None,
            plan: str | None = None,
            n_boxcar: int | None = None,
            screening: str | dict | None = _KEEP,
            verbose: bool = True,
            **overrides) -> HitBrowser:
    """Find ET across all frequency gulps in an input observation.

    Args:
        filename (str, DataArray or setigen.Frame): input data.
        pipeline_config (dict, str or None): search options: a dict, a YAML file path, or a
            preset name ('standard', 'cadence', 'gbt', 'wideband'). Missing keys take the
            defaults in hyperseti.config.DEFAULT_CONFIG (the 'standard' preset).
        filename_out (str): optional output file (.csv, .dat, .hits, .stamps.h5, else a hit database).
        filetype_out (str): override the output type ('csv', 'dat', 'hits', 'stamps', 'hitdb').
        gulp_size (int or 'auto'): channels per gulp. 'auto' picks min(nfpc // 4, 2**18) when the
            coarse-channel width is known, else 2**18. Gulps never straddle a coarse channel.
        n_overlap (int or 'auto'): channels of overlap between gulps inside a coarse channel.
            'auto' (default, or pipeline.n_overlap in the config) is enough for any signal
            within the drift range to lie wholly inside one gulp; hits are kept only by the
            gulp holding the midpoint of their drift path.
        sort_hits (bool): sort hits by descending S/N.
        log_config (bool): save the resolved config next to filename_out (.yaml).
        log_output (bool or str): log to a file (path, or next to filename_out).
        gpu_id (int, list of int, or 'a,b'): GPU(s). With several GPUs, gulps are split
            between one worker process per GPU (input must be a file path).
        prefetch (bool): read the next gulp in a background thread while searching.
        obs_id (str): observation name when writing a hit database (default: file basename).
        overwrite_obs (bool): replace an existing obs_id in a hit database.
        max_dd (float): Override for the maximum drift rate (Hz/s).
        threshold (float): Override for the S/N threshold.
        plan (str): Override for the dedoppler plan ('stepped' or 'optimal').
        n_boxcar (int): Override for the number of boxcar trials.
        screening (str, dict or None): Screening rules to apply (a rule-set name, or a
            dict with ``rules`` and optional ``drop``), or ``None`` to switch screening
            off. Left out, the value in pipeline_config is kept. ``None`` for max_dd,
            threshold, plan and n_boxcar likewise keeps the configured value.
        verbose (bool): emit per-gulp progress logs (False for quiet runs).
        ``**overrides``: Any other flat config override accepted by default_config,
            e.g. ``min_dd``, ``kernel``, ``apply_smearing_corr``, ``n_blank``.

    Returns:
        HitBrowser: HitBrowser pairing the input DataArray with the detected hits DataFrame.

    Raises:
        ValueError: If an override name is unknown, if ``log_output=True`` or
            ``log_config=True`` without ``filename_out``, or if the gulp overlap is half
            the gulp size or more.
    """
    require_cupy("find_et")
    # None means "keep the config value" for these, so only pass the ones given
    named = {'max_dd': max_dd, 'threshold': threshold, 'plan': plan, 'n_boxcar': n_boxcar}
    overrides.update({k: v for k, v in named.items() if v is not None})
    if screening is not _KEEP:
        overrides['screening'] = screening
    pipeline_config = resolve_config(pipeline_config, **overrides)
    prev_prog_level = proglog.level
    if not verbose:
        proglog.level = logbook.WARNING

    logger_setup = None
    log_to_file = None
    logfile_out = None
    if log_output:
        from logbook import FileHandler, NestedSetup
        from .log import log_to_screen
        if isinstance(log_output, (str, os.PathLike)):
            logfile_out = os.fspath(log_output)
        elif filename_out is not None:
            logfile_out = os.path.splitext(filename_out)[0] + '.log'
        else:
            raise ValueError("find_et: log_output=True requires filename_out or a log filename")
        log_to_file = FileHandler(logfile_out, bubble=True)
        logger_setup = NestedSetup([log_to_screen, log_to_file])
        logger_setup.push_application()

    try:
        config = merge_config(pipeline_config)
        if n_overlap is None or n_overlap == 'auto':
            n_overlap = config['pipeline'].get('n_overlap', 'auto')

        proglog.info(f"find_et: hyperseti version {HYPERSETI_VERSION}")
        logger.info(config)

        ds = load_data(filename)
        n_chan = ds.data.shape[2]
        nfpc = get_nfpc(ds)
        if gulp_size == 'auto' or gulp_size is None:
            gulp_size = min(nfpc // 4, 2**18) if (nfpc is not None and nfpc >= 4) else 2**18
            logger.info(f"find_et: auto-selected gulp_size={gulp_size}")
        gulp_size = int(gulp_size)
        if gulp_size > n_chan:
            logger.info(f'find_et: gulp_size ({gulp_size}) > channels in file ({n_chan}); using {n_chan}')
            gulp_size = n_chan

        if n_overlap is None or n_overlap == 'auto':
            n_overlap = auto_overlap(ds, config) if gulp_size < n_chan else 0
        n_overlap = int(n_overlap)
        config['pipeline']['n_overlap'] = n_overlap

        # plan_gulps aligns gulps to coarse channels; this only warns if gulp_size doesn't divide nfpc
        check_gulp_size(nfpc, gulp_size, n_chan)
        if gulp_size < n_chan and n_overlap >= gulp_size // 2:
            raise ValueError(
                f"find_et: gulp overlap ({n_overlap} channels) is too large for gulp_size {gulp_size}; "
                f"use a larger gulp_size or a smaller max_dd"
            )
        gulps = plan_gulps(n_chan, gulp_size, n_overlap, nfpc=nfpc)
        proglog.info(f"find_et: {len(gulps)} gulps of {gulp_size} channels, overlap {n_overlap}")

        if log_config:
            import yaml
            if filename_out is None:
                raise ValueError("find_et: log_config=True requires filename_out")
            config_out = os.path.splitext(filename_out)[0] + '.yaml'
            with open(config_out, 'w') as yaml_out:
                yaml.safe_dump(config, yaml_out)

        gpus = as_gpu_list(gpu_id)
        is_path = isinstance(filename, (str, os.PathLike))
        if len(gpus) > 1 and not is_path:
            logger.warning("find_et: several GPUs need a file path as input; using the first GPU only")
            gpus = gpus[:1]
        gpus = gpus[:max(len(gulps), 1)]

        if len(gpus) == 1:
            out = search_gulps(ds, gulps, config, gpu_id=gpus[0], prefetch=prefetch)
        else:
            import multiprocessing
            shares = np.array_split(np.arange(len(gulps)), len(gpus))
            ctx = multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(max_workers=len(gpus), mp_context=ctx) as pool:
                futures = [
                    pool.submit(_gulp_worker, os.fspath(filename), config,
                                [gulps[i] for i in share], gpu, prefetch,
                                int(share[0]) if len(share) else 0, len(gulps), proglog.level)
                    for gpu, share in zip(gpus, shares)
                ]
                out = [f.result() for f in futures]
            out = [o for o in out if len(o) > 0]

        dframe = pd.concat(out, ignore_index=True) if out else create_empty_hits_table()

        if sort_hits:
            dframe = dframe.sort_values('snr', ascending=False).reset_index(drop=True)

        screen_conf = config.get('screening', None)
        if screen_conf:
            tel = screen_conf.get('telescope', ds.attrs.get('telescope_id', None))
            dframe = screen_hits(
                dframe, screen_conf['rules'], telescope=tel,
                drop=screen_conf.get('drop', False),
            ).reset_index(drop=True)

        if filename_out is not None:
            write_hit_output(dframe, filename_out, ds, config, filetype_out=filetype_out, obs_id=obs_id,
                             input_filename=os.fspath(filename) if is_path else None,
                             overwrite_obs=overwrite_obs)

        if log_config:
            print(f"find_et: Pipeline runtime config logged to {config_out}")

        if log_output:
            print(f"find_et: Output logged to {logfile_out}")

        return HitBrowser(ds, dframe, config=config)
    finally:
        proglog.level = prev_prog_level
        if logger_setup is not None:
            logger_setup.pop_application()
        if log_to_file is not None:
            log_to_file.close()
