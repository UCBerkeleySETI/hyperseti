"""
Run find_et on the standard Voyager 1 test file (GBT, July 2020, single coarse channel;
see hyperseti.test_data) with several pipeline configurations.

The file holds the Voyager carrier at channel 659989 (8419.5427 MHz, drift ~ -0.36 Hz/s)
and telemetry sidebands +/- 8109 channels either side. With gulp_size = 2**18 the
carrier lies in the third gulp, so hit channel indexes check the gulp offset handling.
"""

import os
import shutil
import logbook
import numpy as np
from hyperseti import find_et
from hyperseti.utils.log import update_levels, get_logger
from hyperseti.utils.timing import time_logger
from hyperseti.io.hit_db import HitDatabase

from hyperseti.test_data import voyager_h5, tmp_file, VOYAGER_CARRIER_IDX


def test_with_voyager():
    try:
        print("hyperseti find_et from file {} .....".format(voyager_h5))
        update_levels(logbook.WARNING, [])
        #time_logger.level = logbook.INFO

        config = {
            'preprocess': {
                'preflag': {'enabled': True, 'edges': {'n_chan': 32}},
                'flagging': {'enabled': True, 'method': 'sk'},
                'normalize': {'enabled': True},
            },
            'dedoppler': {
                'kernel': 'ddsk',
                'max_dd': 5.0,
                'min_dd': 'auto',
                'apply_smearing_corr': False,
                'plan': 'stepped'
            },
            'hitsearch': {
                'threshold': 100,
                'min_fdistance': 'auto',
                'boxcar_search': {'enabled': True, 'n_trials': 10},
                'merge_duplicates': True,
            },
        }

        hit_browser = find_et(voyager_h5, config, 
                        gulp_size=2**18,  # Note: intentionally smaller than 2**20 to test slice offset
                        filename_out=tmp_file('./test_voyager_hits.csv'),
                        log_output=True,
                        log_config=True
                        )
                        
        dframe = hit_browser.hit_table
    
        # dframe column names: drift_rate  f_start  snr  driftrate_idx  channel_idx  boxcar_size  beam_idx  n_integration
        print("Returned dataframe:\n", dframe)
        print(dframe.dtypes)
        list_drate = dframe["drift_rate"].tolist()

        assert os.path.exists(tmp_file('test_voyager_hits.csv'))
        assert os.path.exists(tmp_file('test_voyager_hits.yaml'))
        assert os.path.exists(tmp_file('test_voyager_hits.log'))

        # This is a quick test to check if smaller gulps are taking the channel offset into account:
        # all hits are Voyager signals, within ~8100 channels of the carrier (in the third gulp)
        assert len(dframe) >= 1
        assert np.all(np.abs(dframe['channel_idx'] - VOYAGER_CARRIER_IDX) < 10000)
        # Gulps now overlap, so each hit's offset is the start of the gulp that found it
        from hyperseti.pipeline import plan_gulps
        n_ov = hit_browser.config['pipeline']['n_overlap']
        assert n_ov > 0
        gulps = plan_gulps(2**20, 2**18, n_ov, nfpc=2**20)
        starts = np.array([gulps[int(g) - 1].start for g in dframe['gulp_idx']])
        assert np.all(dframe['channel_idx'] - dframe['gulp_channel_idx'] == starts)

        for drate in list_drate:
            print("Observed drift rate = {}, should be negative.".format(drate))
            assert drate <= 0.0

        # Second iteration -- use iterative_blanking dict
        config['hitsearch']['iterative_blanking'] = {'enabled': True, 'max_iter': 2, 'padding': 10}

        hit_browser = find_et(voyager_h5, config, 
                        gulp_size=2**18,  # Note: intentionally smaller than 2**20 to test slice offset
                        filename_out=tmp_file('./test_voyager_hits.csv'),
                        log_output=True,
                        log_config=True
                        )
                        
        dframe = hit_browser.hit_table
        print(dframe[['f_start', 'snr', 'channel_idx', 'gulp_channel_idx', 'drift_rate', 'extent_lower', 'extent_upper']])

        # Third time -- add in poly fit
        config['preprocess']['normalize']['bandpass'] = {'enabled': True, 'method': 'poly', 'poly': {'order': 5}}
        hit_browser = find_et(voyager_h5, config, 
                        gulp_size=2**18,  # Note: intentionally smaller than 2**20 to test slice offset
                        filename_out=tmp_file('./test_voyager_hits.csv'),
                        log_output=True,
                        log_config=True
                        )
                        
        dframe = hit_browser.hit_table
        print(dframe.dtypes)

        db = HitDatabase(tmp_file('test_voyager_hits.hitdb'), mode='w')
        hit_browser.to_db(db, 'voyager')

        # Print memory managers
        config['dedoppler']['apply_smearing_corr'] = True
        config['hitsearch']['boxcar_search'] = {'enabled': False}
        logger = get_logger('find_et', 'debug')
        hit_browser = find_et(voyager_h5, config, 
                        gulp_size=2**18,  # Note: intentionally smaller than 2**20 to test slice offset
                        filename_out=tmp_file('./test_voyager_hits.csv'),
                        log_output=True,
                        log_config=True
                        )    
        logger.level =  logbook.INFO  

    finally:
        for file_ext in ('.log', '.csv', '.yaml', '.hitdb'):
            cleanup=True
            if cleanup:
                path = tmp_file('test_voyager_hits' + file_ext)
                if os.path.isdir(path):
                    shutil.rmtree(path)    # Parquet hit database
                elif os.path.exists(path):
                    os.remove(path)

if __name__ == "__main__":
    dframe = test_with_voyager()
