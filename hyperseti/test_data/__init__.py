""" Test data for hyperseti unit tests

The test observation is a single coarse channel of Voyager 1, observed with the Green
Bank Telescope in July 2020 (scan 0011 of an ON-OFF cadence; Breakthrough Listen
seti_benchmarking data). It has 16 x 1048576 channels (18.25 s, 2.79 Hz), with the
Voyager carrier near 8419.5427 MHz (channel 659989) and telemetry sidebands
+/- 8109 channels (~22.66 kHz) either side.

The file is downloaded once from bldata.berkeley.edu and cached in ~/.hyperseti/cache.
To use a local copy instead, set HYPERSETI_TEST_DATA to a directory containing it.
A sigproc .fil copy and a frequency-flipped .h5 copy are generated in the cache.

(The original test file, Voyager1.single_coarse.fine_res.h5 from 2016, was hosted on
blpd0.ssl.berkeley.edu, which is no longer reachable.)
"""
from types import SimpleNamespace
import os

import numpy as np
import h5py
import hdf5plugin
from astropy.coordinates import Angle
from astropy.utils.data import conf, download_file
from astropy.config.paths import get_cache_dir

from hyperseti.thirdparty import sigproc

conf.remote_timeout = 60

HERE = os.path.dirname(os.path.abspath(__file__))

VOYAGER_FILENAME = 'single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5'
VOYAGER_URL = 'https://bldata.berkeley.edu/seti_benchmarking/voyager/' + VOYAGER_FILENAME

# Known signal positions in the test file (absolute channel index, MHz)
VOYAGER_CARRIER_IDX = 659989
VOYAGER_SIDEBAND_OFFSET = 8109

CACHE_DIR = get_cache_dir('hyperseti')


def _find_voyager_h5() -> str:
    """ Local copy (HYPERSETI_TEST_DATA) if present, else download (cached) """
    local_dir = os.environ.get('HYPERSETI_TEST_DATA', None)
    if local_dir:
        local = os.path.join(local_dir, VOYAGER_FILENAME)
        if os.path.exists(local):
            return local
    return download_file(VOYAGER_URL, pkgname='hyperseti', cache=True, show_progress=True)


def make_fil(h5_path: str) -> str: #pragma: no cover
    """ Write a sigproc filterbank (.fil) copy of the test .h5 file into the cache """
    fil_path = os.path.join(CACHE_DIR, 'Voyager1_59046_80036.fil')
    if not os.path.exists(fil_path):
        print("Generating filterbank (.fil) version of Voyager data...")
        with h5py.File(h5_path, 'r') as h:
            data = h['data'][:].astype('float32')
            a = h['data'].attrs
            header = {k: a[k].item() if hasattr(a[k], 'item') else a[k]
                      for k in ('telescope_id', 'machine_id', 'data_type', 'source_name',
                                'tstart', 'tsamp', 'fch1', 'foff', 'nchans', 'nifs', 'nbits')}
            header['source_name'] = str(header['source_name'])
            header['src_raj'] = Angle(float(a['src_raj']), unit='hourangle')
            header['src_dej'] = Angle(float(a['src_dej']), unit='deg')
        tmp_path = fil_path + '.tmp'
        with open(tmp_path, 'wb') as fh:
            fh.write(sigproc.generate_sigproc_header(SimpleNamespace(header=header)))
            fh.write(data.tobytes())
        os.replace(tmp_path, fil_path)
    return fil_path


def flip_data(h5_path: str) -> str: #pragma: no cover
    """ Write a frequency-flipped copy of the test .h5 file into the cache

    The flipped file is used to check logic works when frequency is inverted.
    """
    flipped = os.path.join(CACHE_DIR, 'Voyager1_59046_80036.flipped.h5')
    if not os.path.exists(flipped):
        print("Generating frequency flipped version of Voyager data...")
        tmp_path = flipped + '.tmp'
        with h5py.File(h5_path, 'r') as h, h5py.File(tmp_path, 'w') as o:
            for k, v in h.attrs.items():
                o.attrs[k] = v
            d = o.create_dataset('data', data=h['data'][:][..., ::-1])
            for k, v in h['data'].attrs.items():
                d.attrs[k] = v
            foff, fch1, nchans = h['data'].attrs['foff'], h['data'].attrs['fch1'], h['data'].attrs['nchans']
            d.attrs['foff'] = -foff
            d.attrs['fch1'] = fch1 + foff * (nchans - 1)
            d.attrs['source_name'] = 'Voyager1Flipped'
            if 'mask' in h:
                o.create_dataset('mask', data=h['mask'][:][..., ::-1])
        os.replace(tmp_path, flipped)
    return flipped


voyager_h5 = _find_voyager_h5()
voyager_fil = make_fil(voyager_h5)
voyager_h5_flipped = flip_data(voyager_h5)

# Reference hit table and the config that produced it (see test_with_voyager.py)
voyager_csv  = os.path.join(HERE, 'Voyager1_59046_80036.csv')
voyager_yaml = os.path.join(HERE, 'Voyager1_59046_80036.yaml')


def tmp_file(filename: str) -> str:
    """ Create a temporary file in ~/.hyperseti"""
    if not os.path.exists(os.path.join(CACHE_DIR, 'tmp')):
        os.makedirs(os.path.join(CACHE_DIR, 'tmp'))
    tmp_filename = os.path.join(CACHE_DIR, 'tmp', filename)
    return tmp_filename

def tmp_dir(dirname: str) -> str:
    """ Create a temporary directory in ~/.hyperseti"""
    if not os.path.exists(os.path.join(CACHE_DIR, 'tmp', dirname)):
        os.makedirs(os.path.join(CACHE_DIR, 'tmp', dirname))
    return os.path.join(CACHE_DIR, 'tmp', dirname)
