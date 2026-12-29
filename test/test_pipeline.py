import pylab as plt
import cupy as cp
import numpy as np
import os
import shutil

from hyperseti.io import from_fil, from_h5
from hyperseti.utils.log import get_logger
get_logger('hyperseti.pipeline', level='warning')

from hyperseti.test_data import voyager_h5

from hyperseti.pipeline import GulpPipeline, find_et

config = {
    'preprocess': {
        'preflag': {'enabled': True, 'edges': {'n_chan': 32768}},
        'flagging': {'enabled': True, 'method': 'sk'},
        'normalize': {
            'enabled': True,
            'bandpass': {'enabled': True, 'method': 'poly', 'poly': {'order': 5}},
        },
        'blank_extrema': {'enabled': True, 'threshold': 10000},
    },
    'dedoppler': {
        'kernel': 'dedoppler',
        'max_dd': 4.0,
        'min_dd': 'auto',
        'apply_smearing_corr': False,
        'plan': 'stepped',
        },
    'hitsearch': {
        'threshold': 20,
        'min_fdistance': 500,
        'boxcar_search': {'enabled': True, 'n_trials': 9},
        'iterative_blanking': {'enabled': True, 'max_iter': 2},
        'merge_duplicates': True,
    },
}

def test_pipeline():
    print("--- Stepped ---")
    hits_et = find_et(voyager_h5, config, gulp_size=2**20)
    print(hits_et)

    print("--- Stepped ---")
    config['dedoppler']['plan']   = 'optimal'
    hits_et = find_et(voyager_h5, config, gulp_size=2**20)
    print(hits_et)

    print("--- boxcar_search disabled ---")
    config['dedoppler']['plan']   = 'stepped'
    config['dedoppler']['apply_smearing_corr'] = False
    config['hitsearch']['boxcar_search'] = {'enabled': False}
    hits_et = find_et(voyager_h5, config, gulp_size=2**20)
    print(hits_et)

    print("--- smearing_corr on ---")
    config['dedoppler']['apply_smearing_corr'] = True
    hits_et = find_et(voyager_h5, config, gulp_size=2**20)
    print(hits_et)

def test_pipeline_to_db():
    try:
        config['hitsearch']['boxcar_search'] = {'enabled': False}
        hits_et = find_et(voyager_h5, 
                            config, 
                            gulp_size=2**20,
                            filename_out='test_voyager.hitdb'
                            )
        print(hits_et)   
    finally:
        fns = ('test_voyager.hitdb', )
        for fn in fns:
            if os.path.isdir(fn):
                shutil.rmtree(fn)          # Parquet hit database
            elif os.path.exists(fn):
                os.remove(fn)


if __name__ == "__main__":
    test_pipeline()
    test_pipeline_to_db()