from __future__ import annotations

import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import logbook
import numpy as np
import pandas as pd
import yaml

from .flagging import FLAGGING_METHODS, NEEDS_TIME_STEPS, pad_flags
from .barycentric import add_rest_frame, check_rest_frame
from .blanking import blank_extrema, blank_hits_gpu, edge_channel_mask, remove_dc_spike
from .classify import classify_hits
from .coarse_channel import check_gulp_size, get_nfpc, gulp_channel_offset
from .comb import COMB_COLUMNS, harvest_comb_teeth, init_comb_columns
from .data_array import DataArray
from .config import (active_methods, boxcar_widths, check_config_files, config_warnings, drift_plan, is_auto,
                     max_search_width, merge_config, none_if_auto, resolve_config)
from .dedoppler import apply_matched_filter, calc_delta_dd, calc_ndrift, dedoppler, drift_grid, drift_to_shift
from .gpu import as_gpu_list, cp, is_cupy_array, require_cupy, to_numpy
from .hit_browser import HitBrowser
from .hits import create_empty_hits_table, hitsearch, merge_hits, yielding_hits
from .io.load_data import load_data
from .io.hit_db import HitDatabase
from .io.hit_writers import write_dat, write_hits_capnp
from .log import (FILE_LOG_FORMAT, get_logger, get_stage_logger,
                  restore_pipeline_log_levels, set_pipeline_log_level)
from .normalize import normalize
from .preflag import preflag_ranges, range_channel_mask
from .rfi import block_sk, hit_features, n_accumulations
from .screening import screen_hits
from .kernels.smear_corr import DEFAULT_SMEARING_WIDTH
from .significance import sum_sigma
from .utils import attach_gpu_device, timeme
from .version import HYPERSETI_VERSION

logger = get_logger('hyperseti.pipeline')

# Hierarchical pipeline stage loggers matching the YAML config structure
proglog = get_logger('find_et')
log_pipeline = get_stage_logger('find_et', 'pipeline')
log_preprocess = get_stage_logger('find_et', 'preprocess')
log_preflag = get_stage_logger('find_et', 'preprocess', 'preflag')
log_dc_spike = get_stage_logger('find_et', 'preprocess', 'dc_spike')
log_flagging = get_stage_logger('find_et', 'preprocess', 'flagging')
log_normalize = get_stage_logger('find_et', 'preprocess', 'normalize')
log_blank_extrema = get_stage_logger('find_et', 'preprocess', 'blank_extrema')
log_block_sk = get_stage_logger('find_et', 'preprocess', 'block_sk')
log_dedoppler = get_stage_logger('find_et', 'dedoppler')
log_hitsearch = get_stage_logger('find_et', 'hitsearch')
log_classification = get_stage_logger('find_et', 'classification')
log_screening = get_stage_logger('find_et', 'screening')
log_out = get_stage_logger('find_et', 'output')

if TYPE_CHECKING:
    import setigen as stg

    from .kernels.jetsum_search import BestTrials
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
                 kernel_managers: dict[str, KernelManager] | None = None,
                 _config_resolved: bool = False):
        """Initialize GulpPipeline for a DataArray gulp.

        Data not already on the GPU are copied there and converted to float32. If
        ``hitsearch.min_fdistance`` is ``'auto'`` (or ``None``), it is set to
        ``ceil(1.25 * calc_ndrift)``, i.e. 1.25x the number of channels a signal
        at ``dedoppler.max_dd`` drifts across the gulp.

        Args:
            data_array (DataArray): Gulp data, shape (time, beam_id, frequency).
            config (dict): Pipeline config; missing keys are filled from
                DEFAULT_CONFIG (``merge_config``).
            gpu_id (int): GPU to attach to. ``None`` means the current device.
            kernel_managers (dict): Kernel managers keyed ``'dedoppler'``,
                ``'blank_hits'``, ``'peak_find'`` and ``'smear_corr'``, to reuse GPU
                workspace across gulps. ``None`` means a new set
                (``create_kernel_managers``). A ``'jetsum'`` manager is added to the
                dictionary if the config needs one.
        """
        require_cupy("GulpPipeline")
        if gpu_id is not None:
            attach_gpu_device(gpu_id)
        self.gpu_id = gpu_id

        self.data_array = data_array
        self.config = config if _config_resolved else merge_config(config)

        if not is_cupy_array(self.data_array.data):
            log_pipeline.warning("Data not in cupy.ndarray, attempting to copy data to GPU")
            self.data_array.data = cp.asarray(self.data_array.data)

        if self.data_array.data.dtype != cp.float32:
            log_pipeline.debug(f"Converting {self.data_array.data.dtype} data to float32")
            self.data_array.data = self.data_array.data.astype(cp.float32)

        self.metadata = data_array.metadata
        self.N_timesteps = self.data.shape[0]

        log_pipeline.debug(f"Gulp init: data.shape={self.data.shape}, metadata={self.metadata}")

        hs_conf = self.config.setdefault('hitsearch', {})
        dd_conf = self.config.setdefault('dedoppler', {})
        self.peaks = create_empty_hits_table(sk_col=_has_ddsk(self.config))

        min_fdistance = hs_conf.get('min_fdistance', 'auto')
        max_dd = abs(float(dd_conf.get('max_dd', 0.0) or 0.0))
        min_dd = none_if_auto(dd_conf.get('min_dd'))
        dd_abs = max(max_dd, abs(float(min_dd)) if min_dd is not None else 0.0)
        if is_auto(min_fdistance):
            min_fdistance = int(np.ceil(1.25 * calc_ndrift(data_array, dd_abs)))
            hs_conf['min_fdistance'] = min_fdistance
            log_hitsearch.debug(f"min_fdistance={min_fdistance} bins")

        self.kernel_managers = kernel_managers if kernel_managers is not None else create_kernel_managers()
        if _uses_jetsum(self.config) and 'jetsum' not in self.kernel_managers:
            from .kernels.jetsum_search import JetsumMan        # imports jetsum, which only this kernel needs
            self.kernel_managers['jetsum'] = JetsumMan()
        if _burst_search_active(self.config) and 'burst' not in self.kernel_managers:
            from .kernels.burst_search import BurstMan
            self.kernel_managers['burst'] = BurstMan()

        self.mask = None
        self.blk = None
        self._blank_mask = None
        self._drift_grid = None
        self._blank_count = 1
        self._peaks_last_iter = None
        self._skipped_beams: set[int] = set()
        self._comb_drift_history: dict[int, dict[int, int]] = {}
        self._preflag_mask = None
        self._flag_mask = None

    @property
    def data(self) -> cp.ndarray:
        """The gulp's data array (``self.data_array.data``)."""
        return self.data_array.data

    def preprocess(self) -> None:
        """Apply the ``preprocess`` steps of the config, in the order they appear there.

        Preflag (edge channels and frequency ranges), DC spike removal, flagging,
        normalization, extrema blanking and block SK. Flagging, normalization and block SK
        run only when ``normalize.enabled`` is set; the preflag mask is used by
        normalization and the preflagged channels are zeroed afterwards. Updates
        ``self.data_array``, ``self.mask`` and ``self.blk``.
        """
        pp_conf = self.config.get('preprocess', {})
        normalize_on = bool(pp_conf.get('normalize', {}).get('enabled', False))
        preflag_mask = self._preflag(pp_conf.get('preflag', {}))
        self._dc_spike(pp_conf.get('dc_spike', {}))
        mask = self._flag(pp_conf.get('flagging', {})) if normalize_on else None
        self._preflag_mask, self._flag_mask = preflag_mask, mask
        if normalize_on:
            if preflag_mask is not None:
                mask = preflag_mask if mask is None else (mask | preflag_mask)
            self._normalize(pp_conf['normalize'], mask)
        elif pp_conf.get('block_sk', {}).get('enabled', False):
            log_block_sk.warning("block_sk requires normalize to be enabled; skipping")
        if preflag_mask is not None:
            log_preflag.debug(f"Zeroing {int(preflag_mask.sum())} preflagged channels")
            self.data_array.data[..., preflag_mask] = 0
        self._blank_extrema(pp_conf.get('blank_extrema', {}))
        if normalize_on:
            self._block_sk(pp_conf.get('block_sk', {}))
            pp_dict = self.data_array.attrs['preprocess']
            log_normalize.info(
                f"mean={pp_dict['mean']}, std={pp_dict['std']}, "
                f"flagged={pp_dict.get('flagged_fraction', 0) * 100:.2f}%"
            )

    def _preflag(self, conf: dict):
        """Channel mask of the preflags (edges and frequency ranges), or None if none is flagged.

        Returns:
            np.ndarray or cp.ndarray or None: 1D boolean mask (True = flagged).
        """
        if not conf.get('enabled', False):
            return None
        mask = None
        edges = conf.get('edges', {})
        if int(edges.get('n_chan', 0)) > 0:
            opts = {'n_chan': int(edges['n_chan']), 'coarse_only': edges.get('mode', 'coarse') != 'gulp'}
            nfpc = self.config.get('observation', {}).get('nfpc')
            if not is_auto(nfpc):
                opts['nfpc'] = int(nfpc)
            mask = edge_channel_mask(self.data_array, **opts)
        ranges = preflag_ranges(conf)
        if ranges:
            rmask = range_channel_mask(self.data_array, ranges)
            if bool(rmask.any()):
                log_preflag.info(f"{int(rmask.sum())} channels in preflag ranges")
            mask = rmask if mask is None else (mask | rmask)
        if mask is None or not bool(mask.any()):
            return None
        return mask

    def _dc_spike(self, conf: dict) -> None:
        """Replace the DC spike of each coarse channel ('auto': when nfpc is known)."""
        enabled = conf.get('enabled', False)
        nfpc = self.config.get('observation', {}).get('nfpc')
        if enabled == 'auto':
            # Default: replace the DC spike when the channelisation is known, else skip quietly
            enabled = not is_auto(nfpc) or get_nfpc(self.data_array) is not None
        if enabled:
            opts = {k: v for k, v in conf.items() if k != 'enabled' and not is_auto(v)}
            if not is_auto(nfpc):
                opts['nfpc'] = int(nfpc)
            log_dc_spike.debug("Removing DC spikes")
            self.data_array = remove_dc_spike(self.data_array, **opts)

    def _flag(self, conf: dict):
        """Channel flags from the selected flagging methods (ORed), padded; None if none.

        Returns:
            cp.ndarray or None: Boolean mask (True = flagged), as ``kurtosis.sk_flag``.
        """
        if not conf.get('enabled', False):
            return None
        mask = None
        for method in active_methods(conf):
            flag_fn = FLAGGING_METHODS[method]
            if method in NEEDS_TIME_STEPS and self.data_array.data.shape[0] < 2:
                log_flagging.warning(f"Not enough timesteps in file to flag with {method}")
                continue
            log_flagging.debug(f"Flagging channels ({method})")
            m = flag_fn(self.data_array, **conf.get(method, {}))
            mask = m if mask is None else (mask | m)
        if mask is not None:
            mask = pad_flags(mask, int(conf.get('padding', 0)))
        return mask

    def _normalize(self, conf: dict, mask) -> None:
        """Flatten the bandpass and convert to S/N, leaving ``mask`` out of the statistics."""
        bp_conf = conf.get('bandpass', {})
        method = bp_conf.get('method') if bp_conf.get('enabled', False) else None
        block = bp_conf.get(method, {}) if method else {}
        log_normalize.debug(
            f"Normalizing data (bandpass={method or 'none'}, noise={conf.get('method', 'mad')})"
        )
        self.data_array = normalize(
            self.data_array, mask=mask,
            poly_fit=int(block.get('order', 0)) if method == 'poly' else 0,
            bandpass=method,
            bandpass_n_points=block.get('n_points', 10000),
            bandpass_window=none_if_auto(block.get('window_size')),
            noise=conf.get('method', 'mad'),
            bandpass_n_iter=int(block.get('n_iter', 3)),
            bandpass_clip_sigma=float(block.get('clip_sigma', 5.0)),
        )
        self.mask = mask

    def _blank_extrema(self, conf: dict) -> None:
        """Zero samples brighter than the S/N threshold."""
        if conf.get('enabled', False) and conf.get('threshold') is not None:
            log_blank_extrema.debug(f"Blanking samples above threshold={conf['threshold']}")
            self.data_array = blank_extrema(
                self.data_array,
                threshold=float(conf['threshold']),
                do_neg=bool(conf.get('do_neg', False)),
            )

    def _block_sk(self, conf: dict) -> None:
        """Block spectral kurtosis and broadband subband flags (``self.blk``)."""
        if conf.get('enabled', False):
            opts = {k: v for k, v in conf.items() if k != 'enabled'}
            self.blk = block_sk(self.data_array, **opts)
            n_bb = int(self.blk['bb_flag'].sum())
            log_block_sk.info(
                f"median={np.median(self.blk['blk_sk']):.3f}, broadband subbands={n_bb}"
            )

    def dedoppler(self, trials: np.ndarray | None = None) -> None:
        """Apply the dedoppler transform to the gulp (unfiltered; see filter_dedoppler).

        Sets ``self.dedopp_raw`` and ``self.dedopp`` (and ``self.dedopp_sk`` for the
        ``'ddsk'`` kernel, else ``None``). Samples blanked by earlier blanking
        iterations are skipped. The ``'jetsum'`` kernel searches without these planes; when
        they are needed all the same, as for combs, they are those of ``'ddsk'``.

        Args:
            trials (np.ndarray): Indices of the drift trials to compute. Default: all.
        """
        dd_conf = dict(self.config.get('dedoppler', {}))
        dd_conf.pop('jetsum', None)         # options of the jetsum search, not of dedoppler()
        dd_conf['plan'] = drift_plan(self.config)       # before the kernel changes: 'auto' depends on it
        if dd_conf.get('kernel') == 'jetsum':
            dd_conf['kernel'] = 'ddsk'
        kernel = dd_conf.get('kernel', 'dedoppler')
        dd_conf['boxcar_size'] = 1
        dd_conf['apply_smearing_corr'] = False
        smearing_width = dd_conf.pop('smearing_width', DEFAULT_SMEARING_WIDTH)     # used by the filters, below
        dd_conf['min_dd'] = none_if_auto(dd_conf.get('min_dd'))

        if kernel == 'ddsk':
            log_dedoppler.debug("Running ddsk kernel")
            self.dedopp_raw, self.dedopp_sk = dedoppler(
                self.data_array, **dd_conf, mm=self.kernel_managers['dedoppler'],
                blank_mask=self._blank_mask, trials=trials,
            )
        else:
            log_dedoppler.debug("Running dedoppler kernel")
            self.dedopp_raw = dedoppler(
                self.data_array, **dd_conf, mm=self.kernel_managers['dedoppler'],
                blank_mask=self._blank_mask, trials=trials,
            )
            self.dedopp_sk = None
        self.dedopp_raw.attrs['smearing_width'] = smearing_width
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
        """Run search for hits above threshold in dedoppler space (``self.dedopp``).

        New hits get a ``blank_count`` column and the hit features from
        ``hit_features``, and are appended to ``self.peaks``; they are also kept in
        ``self._peaks_last_iter`` (``None`` if there were none).
        """
        self._add_hits([self._find_hits()])

    def _find_hits(self, precomputed_max: tuple[cp.ndarray, cp.ndarray] | None = None,
                   filter_spec: tuple[cp.ndarray, int] | None = None,
                   best_trials: BestTrials | None = None) -> pd.DataFrame | None:
        """Hits above threshold in dedoppler space, without hit features.

        Searches ``self.dedopp``, or per-channel maxima computed beforehand: those of one
        boxcar width (``precomputed_max`` with ``filter_spec``, from ``SmearCorrMan``) or of
        all widths together (``best_trials``, from ``JetsumMan``).

        Returns:
            pd.DataFrame | None: Hit table, or None if there are no hits.
        """
        hs_conf = self.config['hitsearch']
        extra = {}
        if best_trials is None:
            sk_data = self.dedopp_sk if _has_ddsk(self.config) else None
            source = self.dedopp_raw if precomputed_max is not None else self.dedopp
        else:
            source, sk_data = self._drift_grid, None        # no planes: ddsk is added below
            precomputed_max = (best_trials.snr, best_trials.trial, best_trials.rank)
            jetsum = self.kernel_managers['jetsum']
            extra = {
                'refine_func': partial(jetsum.refine, self.data_array, best_trials, hs_conf.get('threshold', 10),
                                       self._blank_mask),
                'extent_func': partial(jetsum.extents, self.data_array, blank_mask=self._blank_mask,
                                       lorentzian=best_trials.lorentzian),
            }

        return hitsearch(
            source,
            threshold=hs_conf.get('threshold', 10),
            min_fdistance=hs_conf.get('min_fdistance', 100),
            sk_data=sk_data,
            mm=self.kernel_managers['peak_find'],
            mm_extent=self.kernel_managers.get('signal_extent'),
            precomputed_max=precomputed_max,
            filter_spec=filter_spec,
            **extra,
        )

    def _add_hits(self, tables: list[pd.DataFrame | None]) -> None:
        """Add the hits found with each filter to ``self.peaks``, with their features (see ``hitsearch``).

        The features of all tables are computed together, because each computation has a fixed cost.
        """
        if _burst_search_active(self.config):
            tables = self._join_burst_hits(tables)
        tables = [t for t in tables if t is not None and len(t) > 0]
        self._peaks_last_iter = None
        if not tables:
            return
        _peaks = tables[0] if len(tables) == 1 else pd.concat(tables, ignore_index=True)
        _peaks['blank_count'] = self._blank_count
        _peaks = hit_features(
            _peaks, self.data_array, mask=self.mask, blk=self.blk,
            blank_mask=self._blank_mask,
        )
        if _uses_jetsum(self.config) and 'ddsk' not in _peaks:
            # hit_sk is the same quantity as ddsk: the SK along the unfiltered drift path
            _peaks.insert(_peaks.columns.get_loc('beam_idx') + 1, 'ddsk', _peaks['hit_sk'])
        if self._skipped_beams:
            keep = ~_peaks['beam_idx'].isin(self._skipped_beams)
            if not bool(keep.all()):
                _peaks = _peaks[keep].reset_index(drop=True)
        if len(_peaks) == 0:
            return
        self._peaks_last_iter = _peaks
        log_hitsearch.debug(f"Hits in pass: {len(_peaks)}")

        if len(self.peaks) == 0:
            self.peaks = _peaks
        else:
            self.peaks = pd.concat((self.peaks, _peaks), ignore_index=True)

    def run(self) -> pd.DataFrame:
        """Main pipeline runner.

        Preprocesses the gulp, then for each blanking iteration
        (``hitsearch.iterative_blanking``) runs the dedoppler once and filters and searches
        it for each boxcar width (1 only, or 1, 2, 4, ..., ``2**(n_trials - 1)`` with
        ``hitsearch.boxcar_search``), merges duplicate hits, and blanks the new hits
        before the next iteration. Stops early when an iteration finds no new hits.

        Returns:
            pd.DataFrame: All hits found in the gulp, with an ``n_blank`` column.
        """
        t0 = time.time()
        hs_conf = self.config['hitsearch']
        ib_conf = hs_conf.get('iterative_blanking', {})
        n_blank = int(ib_conf.get('max_iter', 4)) if ib_conf.get('enabled', False) else 1
        merge = bool(hs_conf.get('merge_duplicates', True))
        comb_enabled = _comb_blanking_active(self.config)

        self._blank_mask = None
        self._comb_drift_history = {}
        self.peaks = _empty_peaks_table(sk_col=_has_ddsk(self.config), comb_cols=comb_enabled)

        self.preprocess()
        self._skipped_beams = self._find_overflagged_beams()

        if len(self._skipped_beams) < self.data_array.shape[1]:
            for iteration in range(1, n_blank + 1):
                self._blank_count = iteration
                progress = f"iter {iteration}/{n_blank}"
                new_hits = self._search_boxcar_trials()
                log_hitsearch.info(f"{progress}: {len(new_hits)} new hits")
                if merge:
                    self._merge_peaks()
                    # Hits that were merged into one from an earlier iteration are already blanked
                    new_hits = self.peaks[self._is_new_peak()]
                comb_teeth = self._harvest_combs(progress) if comb_enabled else None

                if iteration == n_blank:
                    break
                if len(new_hits) == 0:
                    log_hitsearch.info(f"{progress}: no new hits, stopping")
                    break
                log_hitsearch.debug(f"{progress}: blanking {len(new_hits)} hits")
                self._blank(new_hits, comb_teeth)

        log_hitsearch.info(f"{len(self.peaks)} hits in gulp ({(time.time() - t0):.2f}s)")
        self.peaks['n_blank'] = n_blank
        if comb_enabled:
            init_comb_columns(self.peaks)
        return self.peaks

    def _find_overflagged_beams(self) -> set[int]:
        """Beams with too many flagged channels to search (``preprocess.flagging.max_flag_frac``).

        The fraction is taken over the channels that are not preflagged: preflagged
        channels are zeroed, and say nothing about how clean the rest of the gulp is.
        """
        n_beam = self.data_array.shape[1]
        max_flag_frac = self.config['preprocess'].get('flagging', {}).get('max_flag_frac')
        if max_flag_frac is None or self._flag_mask is None:
            return set()
        flags = to_numpy(self._flag_mask)
        if self._preflag_mask is not None:
            flags = flags[..., ~to_numpy(self._preflag_mask)]
        if flags.shape[-1] == 0:
            return set(range(n_beam))
        flag_frac = np.broadcast_to(flags.mean(axis=-1), (n_beam,))
        skipped = {beam for beam in range(n_beam) if flag_frac[beam] > max_flag_frac}
        if skipped:
            log_flagging.info(
                f"Flagged fraction above max_flag_frac ({max_flag_frac * 100:.1f}%) in "
                f"{len(skipped)}/{n_beam} beams (up to {flag_frac.max() * 100:.1f}%); not searching them"
            )
        return skipped

    def _search_jetsum(self) -> pd.DataFrame:
        """Search the gulp with jetsum: every drift trial, smeared, with every boxcar width (see ``JetsumMan``).

        Returns:
            pd.DataFrame: The hits, which are also added to ``self.peaks``.
        """
        dd_conf = self.config['dedoppler']
        if self._drift_grid is None:
            self._drift_grid = drift_grid(self.data_array, dd_conf['max_dd'], dd_conf['min_dd'],
                                          drift_plan(self.config))
        jetsum = self.kernel_managers['jetsum']
        jetsum.init(self.data_array, self.config)
        results = jetsum.execute(self.data_array, threshold=float(self.config['hitsearch'].get('threshold', 10)),
                                 blank_mask=self._blank_mask)
        self._add_hits([self._find_hits(best_trials=best) for best in results])
        return self._new_hits()

    def _find_burst_hits(self) -> pd.DataFrame | None:
        """Hits of the burst search over the drift trials of the current search (see ``BurstMan``).

        ``sigma`` is the significance of the burst score, and ``snr`` the ordinary S/N of the same
        track. Must run after the search with the path sum, whose planes (or drift grid) it uses.

        Returns:
            pd.DataFrame | None: Hit table, or None if there are no hits.
        """
        hs_conf = self.config['hitsearch']
        conf = hs_conf['burst_search']
        n_time, n_acc = self.data_array.shape[0], n_accumulations(self.data_array)
        threshold = none_if_auto(conf['threshold'])
        if threshold is None:
            threshold = float(sum_sigma(float(hs_conf['threshold']), n_acc, n_time))
        burst = self.kernel_managers['burst']
        x = self._burst_data()
        lazy = _uses_jetsum(self.config)        # no planes: extents come from the data
        source = self._drift_grid if lazy else self.dedopp_raw
        extra = {}
        if lazy:
            extra['extent_func'] = partial(self.kernel_managers['jetsum'].extents, self.data_array,
                                           blank_mask=self._blank_mask, lorentzian=False)
        shifts = self._hit_shifts(np.asarray(source.drift_rate))
        burst.init(self.data_array.shape, shifts, n_acc, float(conf['cut']))
        hits = hitsearch(
            source, threshold=float(threshold), min_fdistance=hs_conf.get('min_fdistance', 100),
            sk_data=self.dedopp_sk if _has_ddsk(self.config) and not lazy else None,
            mm=self.kernel_managers['peak_find'], mm_extent=self.kernel_managers.get('signal_extent'),
            precomputed_max=burst.execute(x), **extra,
        )
        if hits is None:
            return None
        hits['sigma'] = hits['snr']
        hits['is_burst'] = True
        hits['snr'] = self._path_profiles(hits, x).sum(axis=1) / np.float32(np.sqrt(n_time))
        hits['boxcar_size'] = 1
        return hits

    def _burst_data(self) -> cp.ndarray:
        """The gulp as the burst search needs it: contiguous, finite, with zero-mean noise and no broadband pulses."""
        from .kernels.burst_search import flatten_rows, zero_mean_noise
        x = cp.ascontiguousarray(self.data_array.data, dtype=cp.float32)
        finite = cp.isfinite(x)
        if not bool(finite.all()):
            x = cp.where(finite, x, cp.float32(0))
        x = zero_mean_noise(x, n_accumulations(self.data_array))
        block = int(self.config['hitsearch']['burst_search']['flatten'])
        return flatten_rows(x, block) if block else x

    def _hit_shifts(self, drift_rate: np.ndarray) -> np.ndarray:
        """Total channel shift of drift rates in Hz/s, for this gulp."""
        return drift_to_shift(drift_rate, self.data_array.shape[0], float(self.data_array.time.step.to('s').value),
                              float(self.data_array.frequency.step.to('Hz').value))

    def _path_profiles(self, hits: pd.DataFrame, x: cp.ndarray) -> np.ndarray:
        """S/N of hits in each time sample, shape (N_hit, N_time)."""
        return self.kernel_managers['burst'].profiles(
            x, hits['driftrate_idx'].to_numpy(), hits['beam_idx'].to_numpy(), hits['gulp_channel_idx'].to_numpy())

    def _join_burst_hits(self, tables: list[pd.DataFrame | None]) -> list[pd.DataFrame | None]:
        """Run the burst search and join its hits to those of the path sum.

        Gives every hit the columns ``sigma``, ``is_burst``, ``n_on`` (time samples above the cut) and
        ``on_fraction`` (effective fraction of the scan that holds the power of the hit), and leaves
        out hits that touch a stronger one of the other statistic (see ``yielding_hits``).

        Args:
            tables (list): Hits found with the path sum.

        Returns:
            list: One table with all hits, or an empty list.
        """
        n_time, n_acc = self.data_array.shape[0], n_accumulations(self.data_array)
        tables = [t for t in tables if t is not None]
        found = self._find_burst_hits()
        burst = self.kernel_managers['burst']
        for t in tables:
            # The filter is a box of the smearing width convolved with the boxcar. Its skew is close to
            # that of a plain box as wide as the wider of the two.
            width = np.maximum(burst.width[t['driftrate_idx'].to_numpy()], t.get('boxcar_size', 1))
            t['sigma'] = sum_sigma(t['snr'].to_numpy(dtype='float64'), n_acc, n_time * width)
            t['is_burst'] = False
        if found is not None:
            tables.append(found)
        if not tables:
            return []
        hits = pd.concat(tables, ignore_index=True)
        width = np.maximum(burst.width[hits['driftrate_idx'].to_numpy()], hits['boxcar_size'].to_numpy())
        drop = yielding_hits(hits, self._hit_shifts(hits['drift_rate'].to_numpy()), width)
        if drop.any():
            log_hitsearch.debug(f"{int(drop.sum())} hits touch a stronger hit of the other statistic; "
                                "left for the next blanking iteration")
            hits = hits[~drop].reset_index(drop=True)
        z = self._path_profiles(hits, self._burst_data())
        pos = np.maximum(z, 0.0).astype('float64')
        hits['n_on'] = (z > burst.cut).sum(axis=1).astype('int32')
        hits['on_fraction'] = pos.sum(axis=1) ** 2 / np.maximum((pos ** 2).sum(axis=1), 1e-9) / n_time
        return [hits]

    def _new_hits(self) -> pd.DataFrame:
        """Hits of the latest search, or an empty table."""
        return self.peaks.iloc[:0] if self._peaks_last_iter is None else self._peaks_last_iter

    def _search_boxcar_trials(self) -> pd.DataFrame:
        """Dedoppler the gulp once and search it with every boxcar width.

        Returns:
            pd.DataFrame: The hits of all widths, which are also added to ``self.peaks``.
        """
        if _uses_jetsum(self.config):
            return self._search_jetsum()
        smear = bool(self.config['dedoppler'].get('apply_smearing_corr', False))
        threshold = float(self.config['hitsearch'].get('threshold', 10))
        self.dedoppler()
        found = []
        for boxcar_size in boxcar_widths(self.config):
            log_dedoppler.debug(f"boxcar_size={boxcar_size}")
            if boxcar_size > 1 or smear:
                sc = self.kernel_managers['smear_corr']
                maxval, maxidx, n_smear = sc.reduce_max(
                    self.dedopp_raw, boxcar_size=boxcar_size, smear=smear,
                    threshold=threshold if smear else None,
                )
                precomputed = (maxval, maxidx, sc.workspace['rankval']) if smear else (maxval, maxidx)
                found.append(self._find_hits(precomputed_max=precomputed, filter_spec=(n_smear, boxcar_size)))
            else:
                found.append(self._find_hits())
        self._add_hits(found)
        return self._new_hits()

    def _is_new_peak(self) -> np.ndarray:
        """Boolean mask of the rows of ``self.peaks`` found in the current blanking iteration."""
        if len(self.peaks) == 0:        # an empty table has no blank_count column yet
            return np.zeros(0, dtype=bool)
        return (self.peaks['blank_count'] == self._blank_count).to_numpy()

    def _merge_peaks(self) -> None:
        """Merge duplicate hits in ``self.peaks`` (other boxcar widths, blanking iterations)."""
        path_len, delta_dd = calc_delta_dd(self.data_array)
        self.peaks = merge_hits(
            self.peaks,
            use_physical_drift=True,
            delta_dd=delta_dd,
            track_duration=path_len,
            f_step_hz=float(self.data_array.frequency.step.to('Hz').value),
            rank_col='sigma' if 'sigma' in self.peaks else 'snr',
        )

    def _harvest_combs(self, progress: str) -> pd.DataFrame | None:
        """Collapse the combs among this iteration's hits to one hit each in ``self.peaks``.

        Args:
            progress (str): Prefix for the log message.

        Returns:
            pd.DataFrame | None: The comb teeth to blank with the hits, if any.
        """
        is_new = self._is_new_peak()
        old = self.peaks[~is_new]
        if 'is_burst' in self.peaks:        # combs are recognised in the plane of path sums
            is_new = is_new & ~self.peaks['is_burst'].to_numpy(dtype=bool)
        if not is_new.any():
            return None
        conf = self.config['hitsearch']['comb_blanking']
        lazy = _uses_jetsum(self.config)        # no planes yet: compute them if there may be a comb
        result = harvest_comb_teeth(
            self._drift_grid if lazy else self.dedopp_raw,
            self.data_array,
            self.peaks[is_new],
            threshold=float(self.config['hitsearch'].get('threshold', 10)),
            existing_peaks=old,
            dedopp_sk=None if lazy else self.dedopp_sk,
            make_planes=self._comb_planes if lazy else None,
            blank_mask=self._blank_mask,
            drift_history=self._comb_drift_history,
            mm_extent=self.kernel_managers.get('signal_extent'),
            min_cluster_hits=int(conf.get('min_cluster_hits', 4)),
            drift_tol_steps=int(conf.get('drift_tol_steps', 1)),
            padding=int(conf.get('padding', 3)),
            max_tooth_extent=int(conf.get('max_tooth_extent', 48)),
            max_blank_frac=float(conf.get('max_blank_frac', 0.35)),
            sk_gate=float(conf.get('sk_gate', 4.0)),
            z_mod_gate=float(conf.get('z_mod_gate', 3.0)),
            max_pack_gap_hz=float(conf.get('max_pack_gap_hz', 5000.0)),
            min_pack_coherence=float(conf.get('min_pack_coherence', 0.4)),
        )
        # Combs are written to single rows below; init_comb_columns fills the others at the end
        for col in COMB_COLUMNS:
            if result.rep_updates and col not in self.peaks.columns:
                self.peaks[col] = np.nan
        for updates in (result.rep_updates, result.existing_updates):
            for label, values in updates.items():
                for col, val in values.items():
                    self.peaks.at[label, col] = val
        if result.suppressed_indices:
            self.peaks = self.peaks.drop(index=result.suppressed_indices)
        if len(result.tooth_df) == 0:
            return None
        log_hitsearch.info(
            f"{progress}: harvested {len(result.tooth_df)} comb teeth across {result.n_combs} comb(s), "
            f"collapsed {len(result.suppressed_indices)} hits"
        )
        return result.tooth_df

    def _comb_planes(self, trials: np.ndarray) -> tuple[DataArray, DataArray]:
        """Dedoppler and spectral kurtosis at some drift trials, for comb blanking after a jetsum search."""
        self.dedoppler(trials)
        return self.dedopp_raw, self.dedopp_sk

    def _blank(self, hits: pd.DataFrame, comb_teeth: pd.DataFrame | None) -> None:
        """Zero the drift paths of hits and comb teeth, and mark them in ``self._blank_mask``."""
        hs_conf = self.config['hitsearch']
        if self._blank_mask is None:
            self._blank_mask = cp.zeros(self.data_array.shape, dtype=cp.bool_)
        to_blank = [(hits, int(hs_conf['iterative_blanking'].get('padding', 8)))]
        if comb_teeth is not None:
            to_blank.append((comb_teeth, int(hs_conf['comb_blanking'].get('padding', 3))))
        for table, padding in to_blank:
            self.data_array = blank_hits_gpu(
                self.data_array, table, padding=padding,
                mm=self.kernel_managers['blank_hits'], blank_mask=self._blank_mask,
            )


def _has_ddsk(config: dict) -> bool:
    """True if the search also gives the spectral kurtosis (``ddsk`` hit column)."""
    return config.get('dedoppler', {}).get('kernel', 'dedoppler') in ('ddsk', 'jetsum')


def _uses_jetsum(config: dict) -> bool:
    """True if the gulp is searched with jetsum instead of hyperseti's own kernels."""
    return config.get('dedoppler', {}).get('kernel') == 'jetsum'


def _burst_search_active(config: dict) -> bool:
    """True if the drift trials are searched a second time for tones that are on for part of the scan."""
    return bool(config.get('hitsearch', {}).get('burst_search', {}).get('enabled', False))


def _comb_blanking_active(config: dict) -> bool:
    """True if combs are searched for: comb blanking is part of iterative blanking."""
    hs_conf = config.get('hitsearch', {})
    ib_conf = hs_conf.get('iterative_blanking', {})
    return (
        bool(hs_conf.get('comb_blanking', {}).get('enabled', False))
        and bool(ib_conf.get('enabled', False))
        and int(ib_conf.get('max_iter', 4)) > 1
    )


_EMPTY_PEAKS_TEMPLATES: dict[tuple[bool, bool], pd.DataFrame] = {}


def _empty_peaks_table(sk_col: bool, comb_cols: bool) -> pd.DataFrame:
    """Copy of a cached empty hit table, optionally with the typed ``comb_*`` columns.

    Building the comb columns column by column costs ~2 ms per gulp, so the empty
    template is built once per process and copied.
    """
    key = (bool(sk_col), bool(comb_cols))
    tmpl = _EMPTY_PEAKS_TEMPLATES.get(key)
    if tmpl is None:
        tmpl = create_empty_hits_table(sk_col=sk_col)
        if comb_cols:
            init_comb_columns(tmpl)
        _EMPTY_PEAKS_TEMPLATES[key] = tmpl
    return tmpl.copy()


def create_kernel_managers() -> dict[str, KernelManager]:
    """Create the set of GPU kernel managers used by GulpPipeline.

    Returns:
        dict[str, KernelManager]: New managers keyed ``'dedoppler'``, ``'blank_hits'``,
        ``'peak_find'``, ``'smear_corr'`` and ``'signal_extent'``.
    """
    require_cupy("create_kernel_managers")
    from .kernels import BlankHitsMan, DedopplerMan, PeakFinderMan, SignalExtentMan, SmearCorrMan
    return {
        'dedoppler': DedopplerMan(),
        'blank_hits': BlankHitsMan(),
        'peak_find': PeakFinderMan(),
        'smear_corr': SmearCorrMan(),
        'signal_extent': SignalExtentMan(),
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
    min_dd = none_if_auto(dd_conf.get('min_dd'))
    dd_abs = max(max_dd, abs(float(min_dd)) if min_dd is not None else 0.0)
    ndrift = calc_ndrift(data_array, dd_abs)
    df = abs(float(data_array.frequency.step.to('Hz').value))
    dt = float(data_array.time.step.to('s').value)
    n_smear = int(np.ceil(dd_abs * dt / df)) if dd_conf.get('apply_smearing_corr', False) else 0
    half = int(np.ceil(ndrift / 2)) + max_search_width(config) + n_smear + 16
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


def _owned(hits: pd.DataFrame, gulp: Gulp, n_time: int, tsamp: float, foff_hz: float,
           channel_offset: int = 0) -> np.ndarray:
    """Boolean mask of hits whose drift-path midpoint lies in the gulp's ownership range."""
    if len(hits) == 0 or (np.isinf(gulp.own_lo) and np.isinf(gulp.own_hi)):
        return np.ones(len(hits), dtype=bool)
    shift = drift_to_shift(hits['drift_rate'].to_numpy(), n_time, tsamp, foff_hz)
    mid = hits['channel_idx'].to_numpy(dtype='float64') - float(channel_offset) + shift / 2.0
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
        hits[f'b{beam_idx}_gulp_mean'] = to_numpy(pp_attrs['mean'][beam_idx])
        hits[f'b{beam_idx}_gulp_std'] = to_numpy(pp_attrs['std'][beam_idx])
        hits[f'b{beam_idx}_gulp_flag_frac'] = (
            ff_beams[beam_idx] if ff_beams is not None else pp_attrs.get('flagged_fraction', 0.0)
        )
    if pp_attrs.get('n_poly', 0) >= 1:
        n_poly = pp_attrs['n_poly']
        hits['n_poly'] = n_poly
        for beam_idx in range(d_arr.shape[1]):
            for pp in range(int(n_poly + 1)):
                hits[f'b{beam_idx}_gulp_poly_c{pp}'] = to_numpy(pp_attrs['poly_coeffs'][beam_idx, pp])
    if pp_attrs.get('bandpass') in ('moving_average', 'moving_median') and pp_attrs.get('bandpass_window'):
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


def _beside_output(filename_out: str | os.PathLike, suffix: str) -> str:
    """Path of a companion to an output file: its name with the extension replaced by ``suffix``."""
    base = os.fspath(filename_out).rstrip(os.sep)       # a Parquet hit database is a directory
    return os.path.splitext(base)[0] + suffix


def stamps_filename(filename_out: str | os.PathLike) -> str:
    """``<stem>.stamps.h5`` next to an output file (``hits.hitdb`` -> ``hits.stamps.h5``)."""
    return _beside_output(filename_out, '.stamps.h5')


HIT_DATABASE_TYPES = ('hitdb', 'h5', 'hdf5', 'db')


def _output_type(filename_out: str | os.PathLike, filetype_out: str | None = None) -> str:
    """Output type for ``write_hit_output``: 'csv', 'dat', 'hits', 'stamps' or 'hitdb'.

    Raises:
        ValueError: If ``filetype_out`` is unknown.
    """
    if filetype_out is None:
        lower = os.fspath(filename_out).lower()
        ext = os.path.splitext(lower)[1].lstrip('.')
        if lower.endswith('.stamps.h5') or ext == 'stamps':
            return 'stamps'
        return ext if ext in ('csv', 'dat', 'hits') else 'hitdb'
    ftype = filetype_out.lower()
    if ftype not in ('csv', 'dat', 'hits', 'stamps', *HIT_DATABASE_TYPES):
        raise ValueError(f"Unknown filetype_out '{filetype_out}'")
    return ftype


def _observation_name(ds: DataArray, obs_id: str | None, input_filename: str | None) -> str:
    """Name of an observation in a hit database: ``obs_id``, else the input file's basename."""
    name = input_filename if input_filename is not None else (ds._filename or ds.attrs.get('name', 'obs'))
    return obs_id or os.path.basename(str(name))


def _check_new_observation(filename_out: str | os.PathLike, obs_id: str) -> None:
    """Raise FileExistsError if the hit database exists and already holds ``obs_id``."""
    if not os.path.exists(filename_out):
        return
    with HitDatabase(filename_out, mode='r') as db:
        if obs_id in db.list_obs():
            raise FileExistsError(f"{filename_out} already holds observation '{obs_id}'")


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
        config (dict): Pipeline config; ``output.rest_frame``, ``output.stamps`` and
            ``observation.telescope`` set dat and stamp options, and ``dedoppler.max_dd``
            is written to dat headers.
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
    ftype = _output_type(filename_out, filetype_out)
    nfpc = none_if_auto((config.get('observation') or {}).get('nfpc'))
    if ftype == 'csv':
        dframe.to_csv(filename_out, index=False)
    elif ftype in HIT_DATABASE_TYPES:
        name = input_filename if input_filename is not None else (ds._filename or ds.attrs.get('name', 'obs'))
        obs_id = _observation_name(ds, obs_id, input_filename)
        with HitDatabase(filename_out, mode='a') as db:
            if obs_id in db.list_obs():
                if not overwrite_obs:
                    raise FileExistsError(f"{filename_out} already holds observation '{obs_id}'")
                log_out.warning(f"Replacing observation '{obs_id}' in {filename_out}")
            db.add_obs(obs_id, dframe, input_filename=str(name), config=config, overwrite=overwrite_obs)
    elif ftype == 'dat':
        write_dat(dframe, filename_out, ds, max_drift_rate=config.get('dedoppler', {}).get('max_dd'),
                  rest_frame=check_rest_frame(out_conf.get('rest_frame', 'barycentric')),
                  telescope=none_if_auto((config.get('observation') or {}).get('telescope')), nfpc=nfpc)
    elif ftype == 'stamps':
        from .io.stamps import write_stamps
        stamp_conf = out_conf.get('stamps', {}) or {}
        write_stamps(dframe, ds, filename_out, padding=stamp_conf.get('padding', 40),
                     normalized=stamp_conf.get('normalized', False))
    elif ftype == 'hits':
        write_hits_capnp(dframe, filename_out, ds, nfpc=nfpc)
    return ftype


def _plain_number(val):
    """Convert numpy scalars (or Quantities) to plain Python int/float for YAML serialization."""
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    if hasattr(val, 'value') and np.isscalar(val.value):
        v = val.value
        return int(v) if isinstance(v, (int, np.integer)) else float(v)
    return val


def resolve_runtime_config(config: dict, ds: DataArray, gulp_size: int, n_overlap: int,
                           nfpc: int | None = None) -> dict:
    """Return a deep copy of ``config`` with all effective runtime defaults filled in.

    Resolves the ``'auto'`` values that depend on the observation: ``observation.nfpc``,
    ``dc_spike.enabled``, the active moving bandpass ``window_size``, ``dedoppler.min_dd``,
    ``dedoppler.plan``, ``hitsearch.min_fdistance``, ``pipeline.gulp_size`` and ``pipeline.n_overlap``, and
    switches SK flagging off for data with one time step. The returned dictionary is
    YAML-safe, passes ``validate_config()``, and can be passed back to ``find_et`` to
    reproduce the search.
    """
    cfg = deepcopy(config)
    n_time = int(ds.data.shape[0])

    obs = cfg.setdefault('observation', {})
    if is_auto(obs.get('nfpc')) and nfpc is not None:
        obs['nfpc'] = int(nfpc)
    known_nfpc = not is_auto(obs.get('nfpc'))

    pp = cfg.setdefault('preprocess', {})
    dc = pp.setdefault('dc_spike', {})
    if dc.get('enabled') == 'auto':
        dc['enabled'] = known_nfpc

    if pp.get('normalize', {}).get('enabled', False):
        fl = pp.setdefault('flagging', {})
        methods = active_methods(fl)
        if fl.get('enabled', False) and n_time < 2 and NEEDS_TIME_STEPS.intersection(methods):
            remaining = [m for m in methods if m not in NEEDS_TIME_STEPS]
            if remaining:
                fl['method'] = remaining if isinstance(fl.get('method'), list) else remaining[0]
            else:
                fl['enabled'] = False

        bp = pp['normalize'].setdefault('bandpass', {})
        method = bp.get('method')
        if bp.get('enabled', False) and method in ('moving_average', 'moving_median'):
            block = bp.setdefault(method, {})
            if is_auto(block.get('window_size')):
                n_pts = int(block.get('n_points', 10000))
                block['window_size'] = int(min(max(int(np.ceil(n_pts / max(n_time, 1))), 3), int(gulp_size)))

    dd = cfg.setdefault('dedoppler', {})
    max_dd = _plain_number(dd.get('max_dd', 0.0))
    dd['max_dd'] = max_dd
    if is_auto(dd.get('min_dd')) and float(max_dd) >= 0:
        dd['min_dd'] = -abs(float(max_dd))
    elif not is_auto(dd.get('min_dd')):
        dd['min_dd'] = _plain_number(dd['min_dd'])
    dd['plan'] = drift_plan(cfg)

    hs = cfg.setdefault('hitsearch', {})
    if is_auto(hs.get('min_fdistance')):
        min_dd_val = none_if_auto(dd.get('min_dd'))
        dd_abs = max(abs(float(max_dd or 0.0)), abs(float(min_dd_val)) if min_dd_val is not None else 0.0)
        hs['min_fdistance'] = int(np.ceil(1.25 * calc_ndrift(ds, dd_abs)))
    else:
        hs['min_fdistance'] = int(hs['min_fdistance'])

    pl = cfg.setdefault('pipeline', {})
    pl['gulp_size'] = int(gulp_size)
    pl['n_overlap'] = int(n_overlap)

    return cfg


class _KeepConfig:
    """Sentinel default for find_et overrides: keep the value in pipeline_config."""

    def __repr__(self) -> str:
        return '<keep config value>'


_KEEP = _KeepConfig()


def _adjust_auto_gulp_size(gulp_size: int, nfpc: int | None, n_chan: int, n_overlap: int) -> int:
    """Nudge an auto-selected gulp_size up slightly so k gulps cover nfpc without a sliver tail.

    When gulp_size = min(nfpc // 4, 2**18), any non-zero overlap leaves a small remainder
    that forces a near-duplicate (k + 1)-th gulp per coarse channel (e.g. 5 instead of 4
    for nfpc = 2**20). Rounding up to ceil((nfpc + (k - 1) * n_overlap) / k) (aligned to
    64 channels, capped at +15% and < nfpc) eliminates the redundant gulp safely across
    telescope channelisations.
    """
    if nfpc is None or not (0 < nfpc <= n_chan) or not (0 < n_overlap < gulp_size < nfpc):
        return gulp_size
    k_gulps = max(1, (nfpc + gulp_size - 1) // gulp_size)
    if k_gulps * gulp_size - (k_gulps - 1) * n_overlap >= nfpc:
        return gulp_size
    needed = (nfpc + (k_gulps - 1) * n_overlap + k_gulps - 1) // k_gulps
    adj = int(-(-needed // 64) * 64)
    if adj < nfpc and adj <= int(gulp_size * 1.15):
        logger.info(
            f"find_et: adjusted auto gulp_size {gulp_size} -> {adj} "
            f"so {k_gulps} gulps cover nfpc={nfpc} with overlap={n_overlap}"
        )
        return adj
    return gulp_size


def _plan_search(ds: DataArray, config: dict, gulp_size: int | str | None,
                 n_overlap: int | str | None) -> tuple[dict, list[Gulp]]:
    """Choose the gulp size and overlap, resolve data-dependent config values and plan the gulps.

    Args:
        ds (DataArray): The observation.
        config (dict): Canonical config.
        gulp_size (int, 'auto' or None): As for ``find_et``; ``'auto'`` and None use the config.
        n_overlap (int, 'auto', None or _KEEP): As for ``find_et``.

    Returns:
        (dict, list[Gulp]): The runtime config (``resolve_runtime_config``) and the gulps.

    Raises:
        ValueError: If the overlap is half the gulp size or more.
    """
    n_chan = ds.data.shape[2]
    nfpc = none_if_auto(config['observation'].get('nfpc'))
    nfpc = get_nfpc(ds) if nfpc is None else int(nfpc)

    if is_auto(gulp_size):
        gulp_size = config['pipeline'].get('gulp_size', 'auto')
    gulp_is_auto = is_auto(gulp_size)
    if gulp_is_auto:
        gulp_size = min(nfpc // 4, 2**18) if (nfpc is not None and nfpc >= 4) else 2**18
        log_pipeline.debug(f"auto-selected gulp_size={gulp_size}")
    gulp_size = int(gulp_size)
    if gulp_size > n_chan:
        log_pipeline.info(f"gulp_size ({gulp_size}) > channels in file ({n_chan}); using {n_chan}")
        gulp_size = n_chan

    if n_overlap is _KEEP or n_overlap is None:
        n_overlap = config['pipeline'].get('n_overlap', 'auto')
    overlap_is_auto = is_auto(n_overlap)
    whole_coarse = nfpc is not None and 0 < nfpc <= n_chan and gulp_size >= nfpc
    if gulp_size >= n_chan or whole_coarse:
        n_overlap = 0
    elif overlap_is_auto:
        n_overlap = auto_overlap(ds, config)
    n_overlap = int(n_overlap)
    if gulp_is_auto:
        gulp_size = _adjust_auto_gulp_size(gulp_size, nfpc, n_chan, n_overlap)

    config = resolve_runtime_config(config, ds, gulp_size, n_overlap, nfpc=nfpc)
    log_pipeline.debug(f"Resolved config: {config}")
    for msg in config_warnings(config):
        log_pipeline.warning(msg)

    # plan_gulps aligns gulps to coarse channels; this warns if stride doesn't divide nfpc
    check_gulp_size(nfpc, gulp_size, n_chan, n_overlap, overlap_is_auto=overlap_is_auto)
    if gulp_size < n_chan and not whole_coarse and n_overlap >= gulp_size // 2:
        raise ValueError(
            f"find_et: gulp overlap ({n_overlap} channels) is too large for gulp_size {gulp_size}; "
            f"use a larger gulp_size or a smaller max_dd"
        )
    gulps = plan_gulps(n_chan, gulp_size, n_overlap, nfpc=nfpc)
    log_pipeline.info(f"{len(gulps)} gulps of {gulp_size} channels, overlap {n_overlap}")
    return config, gulps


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


def _classify(hits: pd.DataFrame, conf: dict, telescope: str | int | None) -> pd.DataFrame:
    """Group and label hits as the ``classification`` config section says."""
    if not conf.get('enabled', False):
        return hits
    hits = classify_hits(
        hits,
        catalogs=conf.get('catalogs', 'satellites'),
        telescope=telescope,
        drift_tol=float(conf.get('drift_tol', 0.05)),
        comb_gap_mhz=float(conf.get('comb_gap_mhz', 1.0)),
        sparse_gap_khz=float(conf.get('sparse_gap_khz', 50.0)),
        spacing_tol_hz=float(conf.get('spacing_tol_hz', 15.0)),
    ).reset_index(drop=True)
    n_components = int(hits['component_id'].nunique()) if len(hits) > 0 else 0
    n_known = int((hits['rfi_source'] != '').sum()) if len(hits) > 0 else 0
    log_classification.info(f"{len(hits)} hits in {n_components} components ({n_known} matched known carriers)")
    return hits


def _screen(hits: pd.DataFrame, conf: dict, telescope: str | int | None) -> pd.DataFrame:
    """Apply the RFI screening rules of the ``screening`` config section."""
    if not (conf.get('enabled', False) and conf.get('rules')):
        return hits
    n_before = len(hits)
    hits = screen_hits(
        hits, conf['rules'], telescope=telescope,
        drop=bool(conf.get('drop', False)),
        reject_nan=bool(conf.get('reject_nan', True)),
    ).reset_index(drop=True)
    n_pass = int(hits['screen_pass'].sum()) if 'screen_pass' in hits.columns else len(hits)
    log_screening.info(f"{n_pass}/{n_before} hits pass")
    return hits


@timeme
def find_et(filename: str | os.PathLike | DataArray | stg.Frame,
            pipeline_config: dict | str | None = None,
            filename_out: str | None = None,
            filetype_out: str | None = None,
            gulp_size: int | str = 'auto',
            n_overlap: int | str | None = _KEEP,
            sort_hits: bool = True,
            log_config: bool = False,
            log_output: bool | str | os.PathLike = False,
            gpu_id: int | str | list[int] = 0,
            prefetch: bool = True,
            obs_id: str | None = None,
            overwrite_obs: bool | None = _KEEP,
            max_dd: float | None = None,
            threshold: float | None = None,
            plan: str | None = None,
            n_boxcar: int | None = None,
            classification: str | dict | list | bool | None = _KEEP,
            screening: str | dict | None = _KEEP,
            verbose: bool = True,
            set_values: dict | None = None,
            **overrides) -> HitBrowser:
    """Find ET across all frequency gulps in an input observation.

    Args:
        filename (str, DataArray or setigen.Frame): input data.
        pipeline_config (dict, str or None): search options: a dict, a YAML file path, or a
            preset name ('standard', 'cadence', 'gbt', 'wideband'). Missing keys take the
            defaults in hyperseti.config.DEFAULT_CONFIG (the 'standard' preset).
        filename_out (str): optional output file (.csv, .dat, .hits, .stamps.h5, else a hit database).
            With ``output.stamps.enabled``, per-hit cutouts also go to ``<stem>.stamps.h5``.
        filetype_out (str): override the output type ('csv', 'dat', 'hits', 'stamps', 'hitdb').
        gulp_size (int or 'auto'): channels per gulp. 'auto' picks min(nfpc // 4, 2**18) when the
            coarse-channel width is known (nudged up slightly for non-zero overlap so coarse
            channels are covered without a redundant tail gulp), else 2**18. Gulps never straddle
            a coarse channel.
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
        overwrite_obs (bool): replace an existing obs_id in a hit database. Left out (or
            None), ``output.hit_database.overwrite_obs`` in the config decides (default True).
        max_dd (float): Override for the maximum drift rate (Hz/s).
        threshold (float): Override for the S/N threshold.
        plan (str): Override for the dedoppler plan ('hybrid', 'stepped' or 'optimal').
        n_boxcar (int): Override for the number of boxcar trials (1 switches
            ``hitsearch.boxcar_search`` off).
        screening (str, dict or None): Screening rules to apply (a rule-set name, or a
            dict with ``rules`` and optional ``drop``), or ``None`` to switch screening
            off. Left out, the value in pipeline_config is kept. ``None`` for max_dd,
            threshold, plan and n_boxcar likewise keeps the configured value.
        verbose (bool): emit per-gulp progress logs (False for quiet runs).
        set_values (dict): config values to set by dotted key, applied after the other
            overrides, e.g. ``{'preprocess.flagging.sk.n_sigma_upper': 8}``.
        ``**overrides``: Any other flat config override accepted by default_config,
            e.g. ``min_dd``, ``kernel``, ``apply_smearing_corr``, ``n_blank``.

    Returns:
        HitBrowser: HitBrowser pairing the input DataArray with the detected hits DataFrame.

    Raises:
        ValueError: If an override name is unknown, a rule set, catalog or flag file named
            in the config cannot be loaded, ``log_output=True`` or ``log_config=True``
            is given without ``filename_out``, or the gulp overlap is half the gulp size
            or more.
        FileExistsError: If ``filename_out`` is a hit database that already holds the
            observation and ``overwrite_obs`` is off (checked before the search).
    """
    require_cupy("find_et")
    # None means "keep the config value" for these, so only pass the ones given
    named = {'max_dd': max_dd, 'threshold': threshold, 'plan': plan, 'n_boxcar': n_boxcar}
    overrides.update({k: v for k, v in named.items() if v is not None})
    if classification is not _KEEP:
        overrides['classification'] = classification
    if screening is not _KEEP:
        overrides['screening'] = screening
    config = resolve_config(pipeline_config, set_values=set_values, **overrides)
    # Find mistakes in rule files, catalogs and output options now, not after a long search
    check_config_files(config)
    output_type = _output_type(filename_out, filetype_out) if filename_out is not None else None
    if overwrite_obs is _KEEP or overwrite_obs is None:
        overwrite_obs = bool(config['output']['hit_database'].get('overwrite_obs', True))

    prev_pipeline_levels = None
    log_to_file = None
    logfile_out = None
    ds = None
    opened_ds = False
    try:
        if not verbose:
            prev_pipeline_levels = set_pipeline_log_level(logbook.WARNING)

        if log_output:
            if isinstance(log_output, (str, os.PathLike)):
                logfile_out = os.fspath(log_output)
            elif filename_out is not None:
                logfile_out = _beside_output(filename_out, '.log')
            else:
                raise ValueError("find_et: log_output=True requires filename_out or a log filename")
            log_to_file = logbook.FileHandler(logfile_out, bubble=True)
            log_to_file.format_string = FILE_LOG_FORMAT
            log_to_file.push_application()

        proglog.info(f"hyperseti version {HYPERSETI_VERSION}")

        ds = load_data(filename)
        opened_ds = not isinstance(filename, DataArray)
        input_path = os.fspath(filename) if isinstance(filename, (str, os.PathLike)) else None
        if output_type in HIT_DATABASE_TYPES and not overwrite_obs:
            _check_new_observation(filename_out, _observation_name(ds, obs_id, input_path))
        config, gulps = _plan_search(ds, config, gulp_size, n_overlap)

        if log_config:
            if filename_out is None:
                raise ValueError("find_et: log_config=True requires filename_out")
            config_out = _beside_output(filename_out, '.yaml')
            with open(config_out, 'w') as yaml_out:
                yaml.safe_dump(config, yaml_out, sort_keys=False)

        dframe = _search_on_gpus(ds, input_path, gulps, config, as_gpu_list(gpu_id), prefetch)
        if _comb_blanking_active(config):
            init_comb_columns(dframe)
        if sort_hits:
            dframe = dframe.sort_values('snr', ascending=False).reset_index(drop=True)

        cfg_telescope = none_if_auto(config['observation'].get('telescope'))
        telescope = ds.attrs.get('telescope_id') if cfg_telescope is None else cfg_telescope
        dframe = _classify(dframe, config.get('classification') or {}, telescope)
        dframe = _screen(dframe, config.get('screening') or {}, telescope)

        # f_corrected: f_start in output.rest_frame (one correction for the observation)
        add_rest_frame(dframe, ds, check_rest_frame(config['output'].get('rest_frame', 'barycentric')),
                       telescope=cfg_telescope)

        if filename_out is not None:
            ftype = write_hit_output(dframe, filename_out, ds, config, filetype_out=output_type, obs_id=obs_id,
                                     input_filename=input_path, overwrite_obs=overwrite_obs)
            log_out.info(f"Wrote {len(dframe)} hits to {filename_out} ({ftype})")
            if config['output']['stamps'].get('enabled') and ftype != 'stamps':
                stamps_out = stamps_filename(filename_out)
                write_hit_output(dframe, stamps_out, ds, config, filetype_out='stamps')
                log_out.info(f"Wrote stamps to {stamps_out}")

        if log_config:
            log_out.info(f"Wrote runtime config to {config_out}")

        if log_output:
            log_out.info(f"Output logged to {logfile_out}")

        return HitBrowser(ds, dframe, config=config)
    except Exception:
        if opened_ds and ds is not None:
            ds.close()
        raise
    finally:
        if prev_pipeline_levels is not None:
            restore_pipeline_log_levels(prev_pipeline_levels)
        if log_to_file is not None:
            log_to_file.pop_application()
            log_to_file.close()
