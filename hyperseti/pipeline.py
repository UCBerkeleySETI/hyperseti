import cupy as cp
import numpy as np
import time
import pandas as pd
import os
import h5py

from astropy import units as u
import setigen as stg

from copy import deepcopy

from .dedoppler import dedoppler, calc_ndrift
from .normalize import normalize
from .hits import hitsearch, merge_hits, create_empty_hits_table
from .io import load_data
from .io.hit_db import HitDatabase
from .kurtosis import sk_flag
from .utils import attach_gpu_device, timeme
from .blanking import blank_edges, blank_extrema, blank_hits_gpu, remove_dc_spike
from .rfi import block_sk, hit_features
from .screening import screen_hits
from .coarse_channel import get_nfpc, check_gulp_size
from .io.hit_writers import write_dat, write_hits_capnp
from .hit_browser import HitBrowser
from .version import HYPERSETI_VERSION
from .data_array import DataArray
from .thirdparty import sigproc
from .kernels import DedopplerMan, PeakFinderMan, SmearCorrMan, BlankHitsMan

#logging
from .log import get_logger
import logbook
logger = get_logger('hyperseti.pipeline')

proglog = get_logger('find_et')
proglog.level = logbook.INFO

# Max threads setup 
os.environ['NUMEXPR_MAX_THREADS'] = '8'

class GulpPipeline(object):
    """ Pipeline class for a single channel or 'gulp' 

    This class is called 
    
    Provides the following methods:
        pipeline.preprocess() - Preprocess data
        pipeline.dedoppler()  - Apply dedoppler transform
        pipeline.hitsearch()  - Search dedoppler space for hits 
        pipeline.run()        - Run all pipeline stages 
                                This loops over boxcar trials / blanking iterations
    
    Inputs/outputs can be accessed via:
        pipeline.config       - Input dict to configure pipeline at init
        pipeline.data_array   - Input data array
        pipeline.dedopp       - Output dedoppler array
        pipeline.dedopp_sk    - Output ddsk array (if selected)
        pipeline.peaks        - Local maxima (hits) output of hitsearch()

    Example usage:
        ```
        pipeline = GulpPipeline(d_arr, config)
        pipeline.run()
        ```
    """

    def __init__(self, data_array: DataArray, config: dict, gpu_id: int=None, kernel_managers=None):
        """ Pipeline class to run on a gulp of data (e.g. a coarse channel)

        Args:
            data_array (DataArray): Data Array object with dims (time, beam_id, frequency)
            config (dict): Dictionary of config values. Dictionary values are passed as 
                           keyword arguments to called functions. 
            gpu_id (int): Choose GPU to run pipeline on by integer ID (default None)
        """
        self.data_array = data_array
        self.config = deepcopy(config)
        self._called_count = 0

        if not isinstance(self.data_array.data, cp.ndarray):
            logger.warning(f"GulpPipeline init: Data not in cupy.ndarray, attempting to copy data to GPU")
            self.data_array.data = cp.asarray(self.data_array.data)

        # GPU kernels expect float32 (e.g. 8/16-bit filterbank data are uint8/uint16)
        if self.data_array.data.dtype != cp.float32:
            logger.debug(f"GulpPipeline init: converting {self.data_array.data.dtype} data to float32")
            self.data_array.data = self.data_array.data.astype(cp.float32)

        if gpu_id is not None:
            attach_gpu_device(gpu_id)
        self.gpu_id = gpu_id

        self.data = data_array.data
        self.metadata = data_array.metadata
        self.N_timesteps = self.data.shape[0]

        logger.debug(f"GulpPipeline init: data.shape={self.data.shape}, metadata={self.metadata}")

        self.peaks = create_empty_hits_table()

        # Calculate order for argrelmax (minimum distance from peak)
        min_fdistance = self.config['hitsearch'].get('min_fdistance', None)
        max_dd = self.config['dedoppler']['max_dd']
        if min_fdistance is None:
            min_fdistance = calc_ndrift(data_array, max_dd)
            self.config['hitsearch']['min_fdistance'] = min_fdistance
            logger.info(f"GulpPipeline: min_fdistance calculated to be {min_fdistance} bins")

        # TODO: Do rigorous testing of interplay between apply_smearing_corr and boxcar_width
        n_boxcar = config['pipeline'].get('n_boxcar', 1) 
        n_boxcar = 1 if n_boxcar is None else n_boxcar
        if config['dedoppler']['apply_smearing_corr'] and n_boxcar > 1:
            logger.warning("GulpPipeline: combining dedoppler/apply_smearing_corr and pipeline/n_boxcar > 1 may produce strange results. Or it may not. Not sure yet.")

        # Create kernel managers (find_et passes one set in, reused across gulps)
        self.kernel_managers = kernel_managers if kernel_managers is not None else create_kernel_managers()

        self.mask = None            # SK flag channel mask (set in preprocess)
        self.blk  = None            # Block SK / broadband detection (set in preprocess)
        self._blank_count = 1       # Current blanking iteration (1-based), recorded per hit

    def preprocess(self):
        """ Apply preprocessing steps

        Preprocessing steps:
            1) Replace DC spike at coarse channel centres (optional, 'dc_spike')
            2) Flag non-gaussian data before computing stats (optional, 'sk_flag')
            3) Normalize data: bandpass removal and conversion into units of SNR
               ('normalize'; options 'poly_fit', 'bandpass', 'bandpass_n_points',
               'bandpass_window', 'noise')
            4) Block spectral kurtosis / broadband RFI detection (optional, 'blk_sk')
            5) Blank edge channels of gulp (optional, 'blank_edges')
            6) Blank any stupidly bright channels (optional, 'blank_extrema')
        """
        pp_conf = self.config['preprocess']

        # DC spike removal is done on raw data, before statistics are computed
        dc_conf = pp_conf.get('dc_spike', False)
        if dc_conf:
            dc_opts = dc_conf if isinstance(dc_conf, dict) else {}
            logger.info(f"GulpPipeline.preprocess: Removing DC spikes")
            self.data_array = remove_dc_spike(self.data_array, **dc_opts)

        # Apply main normalization
        if pp_conf.get('normalize', False):
            poly_fit = pp_conf.get('poly_fit', 0)
            if pp_conf.get('sk_flag', False):
                if self.data_array.data.shape[0] < 2:
                    mask = None
                    logger.warning("GulpPipeline.preprocess: Not enough timesteps in file to SK flag!")
                else:
                    logger.info(f"GulpPipeline.preprocess: Applying sk_flag before normalization")
                    sk_flag_opts = self.config.get('sk_flag', {})
                    mask = sk_flag(self.data_array, **sk_flag_opts)
            else:
                mask = None

            logger.info(f"GulpPipeline.preprocess: Normalizing data")
            self.data_array = normalize(self.data_array, mask=mask, poly_fit=poly_fit,
                                        bandpass=pp_conf.get('bandpass', None),
                                        bandpass_n_points=pp_conf.get('bandpass_n_points', 10000),
                                        bandpass_window=pp_conf.get('bandpass_window', None),
                                        noise=pp_conf.get('noise', 'std'))
            self.mask = mask

            # Block SK / broadband detection (needs normalized data and bandpass level)
            blk_conf = pp_conf.get('blk_sk', False)
            if blk_conf:
                blk_opts = blk_conf if isinstance(blk_conf, dict) else {}
                self.blk = block_sk(self.data_array, **blk_opts)
                n_bb = int(self.blk['bb_flag'].sum())
                proglog.info(f"\tBlock SK median:       {np.median(self.blk['blk_sk']):.3f}, "
                             f"broadband subbands: {n_bb}")

            pp_dict = self.data_array.attrs['preprocess']    # This is added by normalize()
            proglog.info(f"\tPreprocess mean:       {pp_dict['mean']}")
            proglog.info(f"\tPreprocess STD:        {pp_dict['std']}")
            proglog.info(f"\tPreprocess flagged:    {pp_dict.get('flagged_fraction', 0) * 100:.2f}%")

        # Blank edges 
        if self.config['preprocess'].get('blank_edges', 0):
            logger.info(f"GulpPipeline.preprocess: Applying edge blanking")
            self.data_array = blank_edges(self.data_array, **self.config['preprocess']['blank_edges'])

        # Extrema blanking is done *after* normalization
        if self.config['preprocess'].get('blank_extrema'):
            logger.info(f"GulpPipeline.preprocess: Blanking extremely bright signals")
            self.data_array = blank_extrema(self.data_array, **self.config['preprocess']['blank_extrema'])
    
    def dedoppler(self):
        """ Apply dedoppler transform to gulp """
        # Check if kernel is computing DD + SK
        kernel = self.config['dedoppler'].get('kernel', None)

        if kernel == 'ddsk':
            logger.info("GulpPipeline.dedoppler: Running DDSK dedoppler kernel")
            self.dedopp, self.dedopp_sk = dedoppler(self.data_array, **self.config['dedoppler'], 
                                                    mm=self.kernel_managers['dedoppler'], 
                                                    mm_sc=self.kernel_managers['smear_corr'])
        else:
            logger.info("GulpPipeline.dedoppler: Running standard dedoppler kernel")
            self.dedopp = dedoppler(self.data_array,  **self.config['dedoppler'], mm=self.kernel_managers['dedoppler'])
            self.dedopp_sk = None
    
    def hitsearch(self):
        """ Run search for hits above threshold in dedoppler space.
        
        Notes:
            self.dedoppler() must be called first, otherwise there's nothing to search.
        """
        # Adjust SNR threshold to take into account boxcar size and dedoppler sum
        # Noise increases by sqrt(N_timesteps * boxcar_size)
        # sqrt(N_timesteps) is taken into account within dedoppler kernel
        conf = deepcopy(self.config)        # This deepcopy avoids overwriting original threshold value
        boxcar_size = conf['dedoppler'].get('boxcar_size', 1)
        blank_count = self._blank_count

        _threshold0 = conf['hitsearch']['threshold']
        #conf['hitsearch']['threshold'] = _threshold0 * np.sqrt(boxcar_size)

        # Check if in ddsk mode, and if so, pass data on to hitsearch
        if conf['dedoppler'].get('kernel', 'dedoppler') == 'ddsk':
            conf['hitsearch']['sk_data'] = self.dedopp_sk

        # RUN HITSEARCH!
        _peaks = hitsearch(self.dedopp, **conf['hitsearch'], mm=self.kernel_managers['peak_find'])
        
        self._peaks_last_iter = _peaks   # Keep a copy of most recent peaks
        
        if _peaks is not None:
            _peaks['blank_count'] = blank_count
            # RFI features along each hit's drift path (hit_sk, flag_frac, power, blk_sk)
            _peaks = hit_features(_peaks, self.data_array, mask=self.mask, blk=self.blk)
            #_peaks['snr'] /= np.sqrt(boxcar_size)
            logger.info(f"\t Hits in gulp: {len(_peaks)}")
            
            # Concatenating an empty table can cause loss of dtypes

            if len(self.peaks) == 0:
                self.peaks = _peaks
            else:
                self.peaks = pd.concat((self.peaks, _peaks), ignore_index=True)   

    def run(self) -> pd.DataFrame:
        """ Main pipeline runner 
        
        Returns:
            self.peaks (pd.DataFrame): Table of all hits
        """

        self._called_count += 1
        t0 = time.time()

        self.preprocess()

        n_boxcar  = self.config['pipeline'].get('n_boxcar', 1)
        n_blank   = self.config['pipeline'].get('n_blank', 1)
        n_boxcar  = 1 if n_boxcar is None else n_boxcar     # None value breaks loop
        n_blank   = 1 if n_blank is None else n_blank       # None value breaks loop
        n_padding = 4 # Default padding value

        blankdict = self.config['pipeline'].get('blank_hits', None)

        if blankdict is not None:
            n_padding = blankdict['padding']
            n_blank = blankdict['n_blank']
            
        boxcar_trials = list(map(int, 2**np.arange(0, n_boxcar)))
    
        n_hits_last_iter = 0
        
        for blank_count in range(n_blank):
            self._blank_count = blank_count + 1
            new_peaks_this_blanking_iter = []
            n_hits_blanking_iter = 0
            for boxcar_idx, boxcar_size in enumerate(boxcar_trials):
                logger.debug(f"GulpPipeline.run: boxcar_size {boxcar_size}, ({boxcar_idx + 1} / {len(boxcar_trials)})")
                self.config['dedoppler']['boxcar_size'] = boxcar_size
                self.dedoppler()
                self.hitsearch()

                if self._peaks_last_iter is not None:
                    n_hits_blanking_iter += len(self._peaks_last_iter)
                    new_peaks_this_blanking_iter.append(self._peaks_last_iter)

            proglog.info(f"(iteration {blank_count + 1} / {n_blank}) GulpPipeline.run: New hits: {n_hits_blanking_iter}")
            
            # Documented under 'pipeline'; older configs put it under 'hitsearch'
            merge = self.config['pipeline'].get('merge_boxcar_trials',
                                                self.config['hitsearch'].get('merge_boxcar_trials', True))
            if merge:
                logger.info(f"GulpPipeline.run: merging hits")
                self.peaks = merge_hits(self.peaks)

            if n_blank > 1:
                if n_hits_blanking_iter > 0:
                    logger.info(f"(iteration {blank_count + 1} / {n_blank}) GulpPipeline.run: blanking hits")
                    new_peaks_this_blanking_iter = pd.concat(new_peaks_this_blanking_iter, ignore_index=True) 
                    self.data_array = blank_hits_gpu(self.data_array, new_peaks_this_blanking_iter, padding=n_padding, mm=self.kernel_managers['blank_hits'])
                    n_hits_last_iter = n_hits_blanking_iter
                else:
                    proglog.info(f"(iteration {blank_count + 1} / {n_blank}) GulpPipeline.run: No new hits found, breaking!")
                    break

        t1 = time.time()

        if self._called_count == 1:    
            logger.info(f"GulpPipeline.run: Elapsed time: {(t1-t0):2.2f}s; {len(self.peaks)} hits found")
        else:
            logger.info(f"GulpPipeline.run #{self._called_count}: Elapsed time: {(t1-t0):2.2f}s; {len(self.peaks)} hits found")
        
        self.peaks['n_blank']   = n_blank

        return self.peaks

def create_kernel_managers() -> dict:
    """ Create the set of GPU kernel managers used by GulpPipeline """
    return {
        'dedoppler': DedopplerMan(),
        'blank_hits': BlankHitsMan(),
        'peak_find': PeakFinderMan(),
        'smear_corr': SmearCorrMan()
    }


@timeme
def find_et(filename: str, 
            pipeline_config: dict, 
            filename_out: str=None, 
            filetype_out: str=None,
            gulp_size: int=2**20,
            n_overlap: int=0, 
            sort_hits: bool=True,
            log_config: bool=False,
            log_output: bool=False,
            gpu_id: int=0, 
            *args, **kwargs) -> pd.DataFrame:
    """ Find ET, serial version
    
    Wrapper for reading from a file and running run_pipeline() on all subbands within the file.
    
    Args:
        filename (str): Name of input HDF5 file. DataArray/setigen.Frame also supported.
        pipeline_config (dict): See findET.py command-line parameters.
        filename_out (str): Name of output file (optional)
        filetype_out (str): Type of output: 'csv', 'hitdb', 'dat' (turboSETI) or 'hits'
                            (seticore Cap'n Proto). Default: from filename_out extension.
        log_output (bool): If set, will log pipeline output to TXT file.
        log_config (bool): If set, will log pipeline configuration to YAML file.
        sort_hits (bool): Sort hits by SNR after hitsearch is complete.
        gulp_size (int): Number of channels to process in one 'gulp' ('gulp' can be == 'coarse channel')
        n_overlap (int): Number of channels to overlap when reading data from DataArray
        gpu_id (int): GPU device ID to use.
   
    Returns:
        hits (pd.DataFrame): Pandas dataframe of all hits.
    
    Notes:
        Passes keyword arguments on to GulpPipeline.run().
        If pipeline_config has a 'screening' section, e.g.
            {'rules': 'gbt_seticore2', 'drop': False}
        hits are screened (see hyperseti.screening) against the file's telescope_id,
        adding screen_pass / screen_flags columns.
    """
    if log_output:
        from logbook import FileHandler, NestedSetup
        from .log import log_to_screen
        logfile_out = os.path.splitext(filename_out)[0] + '.log'
        log_to_file = FileHandler(logfile_out, bubble=True)
        logger_setup = NestedSetup([log_to_screen, log_to_file])
        logger_setup.push_application()
    
    if log_config:
        import yaml
        config_out = os.path.splitext(filename_out)[0] + '.yaml'
        with open(config_out, 'w') as json_out:
            yaml.dump(pipeline_config, json_out)

    msg = f"find_et: hyperseti version {HYPERSETI_VERSION}"
    proglog.info(msg)
    logger.info(pipeline_config)

    ds = load_data(filename)

    if gulp_size > ds.data.shape[2]:
        logger.warning(f'find_et: gulp_size ({gulp_size}) > Num fine frequency channels ({ds.data.shape[2]}).  Setting gulp_size = {ds.data.shape[2]}')
        gulp_size = ds.data.shape[2]

    out = []

    check_gulp_size(get_nfpc(ds), gulp_size, ds.data.shape[2])

    attach_gpu_device(gpu_id)
    kernel_managers = create_kernel_managers()     # reuse GPU workspace across gulps
    counter = 0
    n_gulps = int(np.ceil(ds.data.shape[-1] / gulp_size))
    for d_arr in ds.iterate_through_data(dims={'frequency': gulp_size}, 
                                         overlap={'frequency': n_overlap}, 
                                         space='gpu'):
        counter += 1
        proglog.info(f"Progress {counter}/{n_gulps}")
        pipeline = GulpPipeline(d_arr, pipeline_config, gpu_id=gpu_id, kernel_managers=kernel_managers)
        hits = pipeline.run()
        
        # Add some runtime info
        if len(hits) > 0:
            hits['gulp_idx']     = counter
            hits['gulp_size']    = gulp_size
            hits['hits_in_gulp'] = len(hits)

            if 'preprocess' in d_arr.attrs.keys():
                for beam_idx in range(d_arr.shape[1]):
                    hits[f'b{beam_idx}_gulp_mean'] = cp.asnumpy(d_arr.attrs['preprocess']['mean'][beam_idx])
                    hits[f'b{beam_idx}_gulp_std']  = cp.asnumpy(d_arr.attrs['preprocess']['std'][beam_idx])
                    hits[f'b{beam_idx}_gulp_flag_frac'] = cp.asnumpy(d_arr.attrs['preprocess'].get('flagged_fraction', 0))
                

                if d_arr.attrs['preprocess'].get('n_poly', 0) >= 1:
                    n_poly = d_arr.attrs['preprocess']['n_poly']
                    hits['n_poly'] = n_poly
                    for beam_idx in range(d_arr.shape[1]):
                        for pp in range(int(n_poly + 1)):
                            hits[f'b{beam_idx}_gulp_poly_c{pp}'] = cp.asnumpy(d_arr.attrs['preprocess']['poly_coeffs'][beam_idx, pp])

            out.append(hits)
    if len(out) == 0:
        dframe = create_empty_hits_table()
    else:
        dframe = pd.concat(out)

    if sort_hits:
        dframe = dframe.sort_values('snr', ascending=False).reset_index(drop=True)

    # Optional hit screening against telescope-specific RFI rules
    screen_conf = pipeline_config.get('screening', None)
    if screen_conf and len(dframe) > 0:
        tel = screen_conf.get('telescope', ds.attrs.get('telescope_id', None))
        dframe = screen_hits(dframe, screen_conf['rules'], telescope=tel,
                             drop=screen_conf.get('drop', False)).reset_index(drop=True)

    if filename_out is not None:
        if filetype_out is None:
            ext = os.path.splitext(filename_out)[1].lower().lstrip('.')
            filetype_out = ext if ext in ('csv', 'dat', 'hits') else 'hitdb'
        if filetype_out.lower() == 'csv':
            dframe.to_csv(filename_out, index=False)
        elif filetype_out.lower() in ('h5', 'db', 'hitdb', 'hdf5'):
            with HitDatabase(filename_out, mode='w') as db:
                db.add_obs(os.path.basename(filename), dframe, input_filename=filename, config=pipeline_config)
        elif filetype_out.lower() == 'dat':
            write_dat(dframe, filename_out, ds, max_drift_rate=pipeline_config['dedoppler']['max_dd'])
        elif filetype_out.lower() == 'hits':
            write_hits_capnp(dframe, filename_out, ds)
        else:
            raise ValueError(f"Unknown filetype_out '{filetype_out}'")

    if log_config:
        print(f"find_et: Pipeline runtime config logged to {config_out}")

    if log_output:
        print(f"find_et: Output logged to {logfile_out}")

    return HitBrowser(ds, dframe, config=pipeline_config)
    