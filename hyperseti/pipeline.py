import os
import time
from copy import deepcopy

from .gpu import cp, require_cupy
import logbook
import numpy as np
import pandas as pd

from .blanking import blank_edges, blank_extrema, blank_hits_gpu, edge_channel_mask, remove_dc_spike
from .coarse_channel import check_gulp_size, get_nfpc
from .data_array import DataArray
from .dedoppler import calc_delta_dd, calc_ndrift, dedoppler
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


class GulpPipeline(object):
    """Pipeline class for a single channel or 'gulp'.

    Provides:
        pipeline.preprocess() - Preprocess data
        pipeline.dedoppler()  - Apply dedoppler transform
        pipeline.hitsearch()  - Search dedoppler space for hits
        pipeline.run()        - Run all pipeline stages (boxcar + blanking loop)
    """

    def __init__(self, data_array: DataArray, config: dict, gpu_id: int = None, kernel_managers=None):
        """Initialize GulpPipeline for a DataArray gulp."""
        require_cupy("GulpPipeline")
        self.data_array = data_array
        self.config = deepcopy(config)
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

        n_boxcar = pl_conf.get('n_boxcar', 1)
        n_boxcar = 1 if n_boxcar is None else n_boxcar
        if dd_conf.get('apply_smearing_corr', False) and n_boxcar > 1:
            logger.warning(
                "GulpPipeline: combining apply_smearing_corr=True with n_boxcar > 1 applies "
                "boxcar smoothing twice; set one or the other for calibrated S/N."
            )

        self.kernel_managers = kernel_managers if kernel_managers is not None else create_kernel_managers()

        self.mask = None
        self.blk = None
        self._blank_mask = None
        self._blank_count = 1
        self._peaks_last_iter = None

    @property
    def data(self):
        return self.data_array.data

    def preprocess(self):
        """Apply preprocessing steps (DC spike, SK/edge mask, normalize, blanking, block SK)."""
        pp_conf = self.config.get('preprocess', {})

        dc_conf = pp_conf.get('dc_spike', False)
        if dc_conf:
            dc_opts = dc_conf if isinstance(dc_conf, dict) else {}
            logger.info("GulpPipeline.preprocess: Removing DC spikes")
            self.data_array = remove_dc_spike(self.data_array, **dc_opts)

        be_conf = pp_conf.get('blank_edges', 0)
        be_kwargs = None
        if be_conf:
            be_kwargs = be_conf if isinstance(be_conf, dict) else {'n_chan': int(be_conf)}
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

    def dedoppler(self):
        """Apply dedoppler transform to gulp."""
        dd_conf = self.config.get('dedoppler', {})
        kernel = dd_conf.get('kernel', 'dedoppler')

        if kernel == 'ddsk':
            logger.info("GulpPipeline.dedoppler: Running DDSK dedoppler kernel")
            self.dedopp, self.dedopp_sk = dedoppler(
                self.data_array, **dd_conf,
                mm=self.kernel_managers['dedoppler'],
                mm_sc=self.kernel_managers['smear_corr'],
                blank_mask=self._blank_mask,
            )
        else:
            logger.info("GulpPipeline.dedoppler: Running standard dedoppler kernel")
            self.dedopp = dedoppler(
                self.data_array, **dd_conf,
                mm=self.kernel_managers['dedoppler'],
                mm_sc=self.kernel_managers['smear_corr'],
                blank_mask=self._blank_mask,
            )
            self.dedopp_sk = None

    def hitsearch(self):
        """Run search for hits above threshold in dedoppler space."""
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
        """Main pipeline runner."""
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
                self.config['dedoppler']['boxcar_size'] = boxcar_size
                self.dedoppler()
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


def create_kernel_managers() -> dict:
    """Create the set of GPU kernel managers used by GulpPipeline."""
    require_cupy("create_kernel_managers")
    from .kernels import BlankHitsMan, DedopplerMan, PeakFinderMan, SmearCorrMan
    return {
        'dedoppler': DedopplerMan(),
        'blank_hits': BlankHitsMan(),
        'peak_find': PeakFinderMan(),
        'smear_corr': SmearCorrMan(),
    }


@timeme
def find_et(filename: str,
            pipeline_config: dict | str = None,
            filename_out: str = None,
            filetype_out: str = None,
            gulp_size: int | str = 'auto',
            n_overlap: int = 0,
            sort_hits: bool = True,
            log_config: bool = False,
            log_output: bool = False,
            gpu_id: int = 0,
            max_dd: float = None,
            threshold: float = None,
            plan: str = None,
            n_boxcar: int = None,
            screening=None,
            verbose: bool = True,
            *args, **kwargs) -> HitBrowser:
    """Find ET across all frequency gulps in an input observation.

    Args:
        filename (str or DataArray): Input HDF5/filterbank file, DataArray, or setigen Frame.
        pipeline_config (dict, str, or None): Config dictionary, YAML file path, preset name
            (``'standard'``, ``'cadence'``, ``'gbt'``, ``'wideband'``), or ``None`` for
            ``default_config('standard')``.
        filename_out (str, optional): Output path (``.csv``, ``.dat``, ``.hits``, or ``.hitdb``).
        filetype_out (str, optional): Override output format.
        gulp_size (int or 'auto'): Fine channels per gulp. ``'auto'`` picks
            ``min(nfpc // 4, 2**18)`` when coarse-channel info is known, else ``2**18``.
        n_overlap (int): Channel overlap between consecutive gulps.
        sort_hits (bool): Sort returned hits by descending S/N.
        log_config (bool): Save resolved YAML config alongside ``filename_out``.
        log_output (bool or str): Log output to file alongside ``filename_out`` or path.
        gpu_id (int): CUDA device ID.
        max_dd, threshold, plan, n_boxcar, screening: Optional convenience overrides
            applied on top of ``pipeline_config``.
        verbose (bool): Emit per-gulp progress logs (set ``False`` for quiet runs).

    Returns:
        HitBrowser: HitBrowser pairing the input DataArray with the detected hits DataFrame.
    """
    require_cupy("find_et")
    pipeline_config = resolve_config(
        pipeline_config,
        max_dd=max_dd,
        threshold=threshold,
        plan=plan,
        n_boxcar=n_boxcar,
        screening=screening,
    )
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
        if log_config:
            import yaml
            if filename_out is None:
                raise ValueError("find_et: log_config=True requires filename_out")
            config_out = os.path.splitext(filename_out)[0] + '.yaml'
            with open(config_out, 'w') as yaml_out:
                yaml.safe_dump(pipeline_config, yaml_out)

        msg = f"find_et: hyperseti version {HYPERSETI_VERSION}"
        proglog.info(msg)
        logger.info(pipeline_config)

        ds = load_data(filename)
        nfpc = get_nfpc(ds)
        if gulp_size == 'auto' or gulp_size is None:
            gulp_size = min(nfpc // 4, 2**18) if (nfpc is not None and nfpc >= 4) else 2**18
            logger.info(f"find_et: auto-selected gulp_size={gulp_size}")
        else:
            gulp_size = int(gulp_size)

        if gulp_size > ds.data.shape[2]:
            logger.warning(
                f'find_et: gulp_size ({gulp_size}) > Num fine frequency channels ({ds.data.shape[2]}). '
                f'Setting gulp_size = {ds.data.shape[2]}'
            )
            gulp_size = ds.data.shape[2]

        out = []
        check_gulp_size(nfpc, gulp_size, ds.data.shape[2], n_overlap=n_overlap)

        attach_gpu_device(gpu_id)
        kernel_managers = create_kernel_managers()
        counter = 0
        if gulp_size >= ds.data.shape[-1]:
            n_gulps = 1
        else:
            stride = gulp_size - n_overlap
            if stride <= 0:
                raise ValueError(f"find_et: n_overlap ({n_overlap}) must be < gulp_size ({gulp_size})")
            n_gulps = 1 + int(np.ceil((ds.data.shape[-1] - gulp_size) / stride))

        for d_arr in ds.iterate_through_data(
            dims={'frequency': gulp_size},
            overlap={'frequency': n_overlap},
            space='gpu',
        ):
            counter += 1
            proglog.info(f"Progress {counter}/{n_gulps}")
            pipeline = GulpPipeline(d_arr, pipeline_config, gpu_id=gpu_id, kernel_managers=kernel_managers)
            hits = pipeline.run()

            if len(hits) > 0:
                hits['gulp_idx'] = counter
                hits['gulp_size'] = gulp_size
                hits['hits_in_gulp'] = len(hits)

                if 'preprocess' in d_arr.attrs:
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
                                hits[f'b{beam_idx}_gulp_poly_c{pp}'] = cp.asnumpy(
                                    pp_attrs['poly_coeffs'][beam_idx, pp]
                                )

                out.append(hits)

        if len(out) == 0:
            dframe = create_empty_hits_table()
        else:
            dframe = pd.concat(out, ignore_index=True)
            if n_overlap > 0 and len(dframe) > 1:
                _, delta_dd = calc_delta_dd(ds)
                dframe = merge_hits(dframe, use_physical_drift=True, delta_dd=delta_dd)

        if sort_hits:
            dframe = dframe.sort_values('snr', ascending=False).reset_index(drop=True)

        screen_conf = pipeline_config.get('screening', None)
        if screen_conf:
            tel = screen_conf.get('telescope', ds.attrs.get('telescope_id', None))
            dframe = screen_hits(
                dframe, screen_conf['rules'], telescope=tel,
                drop=screen_conf.get('drop', False),
            ).reset_index(drop=True)

        if filename_out is not None:
            if filetype_out is None:
                ext = os.path.splitext(filename_out)[1].lower().lstrip('.')
                filetype_out = ext if ext in ('csv', 'dat', 'hits') else 'hitdb'
            if filetype_out.lower() == 'csv':
                dframe.to_csv(filename_out, index=False)
            elif filetype_out.lower() in ('h5', 'db', 'hitdb', 'hdf5'):
                with HitDatabase(filename_out, mode='w') as db:
                    db.add_obs(
                        os.path.basename(filename), dframe,
                        input_filename=filename, config=pipeline_config,
                    )
            elif filetype_out.lower() == 'dat':
                write_dat(
                    dframe, filename_out, ds,
                    max_drift_rate=pipeline_config.get('dedoppler', {}).get('max_dd', None),
                )
            elif filetype_out.lower() == 'hits':
                write_hits_capnp(dframe, filename_out, ds)
            else:
                raise ValueError(f"Unknown filetype_out '{filetype_out}'")

        if log_config:
            print(f"find_et: Pipeline runtime config logged to {config_out}")

        if log_output:
            print(f"find_et: Output logged to {logfile_out}")

        return HitBrowser(ds, dframe, config=pipeline_config)
    finally:
        proglog.level = prev_prog_level
        if logger_setup is not None:
            logger_setup.pop_application()
        if log_to_file is not None:
            log_to_file.close()
