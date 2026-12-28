"""The search of one gulp: preprocessing, then dedoppler and hitsearch with iterative blanking."""
from __future__ import annotations

import time
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..config import active_methods, boxcar_widths, drift_plan, is_auto, merge_config, none_if_auto
from ..core.data_array import DataArray
from ..observation.coarse_channel import get_nfpc
from ..processing.dedoppler import apply_matched_filter, dedoppler, drift_grid
from ..processing.hitsearch import (COMB_COLUMNS, blank_hits_gpu, create_empty_hits_table, harvest_comb_teeth,
                                    hit_features, hitsearch, init_comb_columns, merge_hits)
from ..processing.preprocess import (FLAGGING_METHODS, NEEDS_TIME_STEPS, blank_extrema, block_sk, edge_channel_mask,
                                     normalize, preflag_ranges, range_channel_mask, remove_dc_spike)
from ..utils.drift import calc_delta_dd, calc_ndrift
from ..utils.gpu import cp, is_cupy_array, require_cupy, to_numpy
from ..utils.log import get_stage_logger
from ..utils.masks import pad_flags
from ..utils.timing import attach_gpu_device

log_pipeline = get_stage_logger('find_et', 'pipeline')
log_preflag = get_stage_logger('find_et', 'preprocess', 'preflag')
log_dc_spike = get_stage_logger('find_et', 'preprocess', 'dc_spike')
log_flagging = get_stage_logger('find_et', 'preprocess', 'flagging')
log_normalize = get_stage_logger('find_et', 'preprocess', 'normalize')
log_blank_extrema = get_stage_logger('find_et', 'preprocess', 'blank_extrema')
log_block_sk = get_stage_logger('find_et', 'preprocess', 'block_sk')
log_dedoppler = get_stage_logger('find_et', 'dedoppler')
log_hitsearch = get_stage_logger('find_et', 'hitsearch')

if TYPE_CHECKING:
    from ..kernels.kernel_manager import KernelManager
    from ..processing.dedoppler.jetsum import BestTrials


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
            from ..processing.dedoppler.jetsum import JetsumMan        # imports jetsum, which only this kernel needs
            self.kernel_managers['jetsum'] = JetsumMan()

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
        smearing_width = dd_conf.pop('smearing_width', None)     # an option of filter_dedoppler(), as the two above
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
        if smearing_width is not None:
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
        tables = [t for t in tables if t is not None]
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
        )

    def _harvest_combs(self, progress: str) -> pd.DataFrame | None:
        """Collapse the combs among this iteration's hits to one hit each in ``self.peaks``.

        Args:
            progress (str): Prefix for the log message.

        Returns:
            pd.DataFrame | None: The comb teeth to blank with the hits, if any.
        """
        is_new = self._is_new_peak()
        if not is_new.any():
            return None
        conf = self.config['hitsearch']['comb_blanking']
        lazy = _uses_jetsum(self.config)        # no planes yet: compute them if there may be a comb
        result = harvest_comb_teeth(
            self._drift_grid if lazy else self.dedopp_raw,
            self.data_array,
            self.peaks[is_new],
            threshold=float(self.config['hitsearch'].get('threshold', 10)),
            existing_peaks=self.peaks[~is_new],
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
    from ..kernels import BlankHitsMan, DedopplerMan, PeakFinderMan, SignalExtentMan, SmearCorrMan
    return {
        'dedoppler': DedopplerMan(),
        'blank_hits': BlankHitsMan(),
        'peak_find': PeakFinderMan(),
        'smear_corr': SmearCorrMan(),
        'signal_extent': SignalExtentMan(),
    }
