"""Test data for hyperseti unit tests and tutorials.

The test observation is a single coarse channel of Voyager 1, observed with the Green
Bank Telescope in July 2020 (scan 0011 of an ON-OFF cadence; Breakthrough Listen
seti_benchmarking data). It has 16 x 1048576 channels (18.25 s, 2.79 Hz), with the
Voyager carrier near 8419.5427 MHz (channel 659989) and telemetry sidebands
+/- 8109 channels (~22.66 kHz) either side.

The file is downloaded once from bldata.berkeley.edu and cached in ~/.hyperseti/cache.
To use a local copy instead, set HYPERSETI_VOYAGER_DIR (or HYPERSETI_TEST_DATA) to a
directory containing it, or put it in ../../seti_benchmarking/voyager (relative to the
repository root).
A sigproc .fil copy and a frequency-flipped .h5 copy are generated lazily on demand.

(The original test file, Voyager1.single_coarse.fine_res.h5 from 2016, was hosted on
blpd0.ssl.berkeley.edu, which is no longer reachable.)
"""
from types import SimpleNamespace
import os

import h5py
import hdf5plugin  # registers the HDF5 compression filters
from astropy.coordinates import Angle
from astropy.utils.data import conf, download_file
from astropy.config.paths import get_cache_dir

from hyperseti.utils.log import get_logger
from hyperseti.thirdparty import sigproc

logger = get_logger('hyperseti.test_data', 'info')

conf.remote_timeout = 60

HERE = os.path.dirname(os.path.abspath(__file__))

VOYAGER_FILENAME = 'single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5'
VOYAGER_BASE_URL = 'https://bldata.berkeley.edu/seti_benchmarking/voyager/'
VOYAGER_URL = VOYAGER_BASE_URL + VOYAGER_FILENAME

VOYAGER_CADENCE_FILENAMES = (
    'single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5',
    'single_coarse_guppi_59046_80354_DIAG_VOYAGER-1_OFF_0012.rawspec.0000.h5',
    'single_coarse_guppi_59046_80672_DIAG_VOYAGER-1_0013.rawspec.0000.h5',
    'single_coarse_guppi_59046_80989_DIAG_VOYAGER-1_OFF_0014.rawspec.0000.h5',
    'single_coarse_guppi_59046_81310_DIAG_VOYAGER-1_0015.rawspec.0000.h5',
    'single_coarse_guppi_59046_81628_DIAG_VOYAGER-1_OFF_0016.rawspec.0000.h5',
)

# Known signal positions in the test file (absolute channel index, MHz)
VOYAGER_CARRIER_IDX = 659989
VOYAGER_SIDEBAND_OFFSET = 8109

CACHE_DIR = get_cache_dir('hyperseti')


def _find_voyager_file(filename: str, data_dir: str | None = None, download: bool = True) -> str:
    """Resolve a Voyager benchmark file from local dirs or astropy cache/download."""
    candidates = []
    if data_dir:
        candidates.append(data_dir)
    for env_var in ('HYPERSETI_VOYAGER_DIR', 'HYPERSETI_TEST_DATA'):
        val = os.environ.get(env_var)
        if val:
            candidates.append(val)
    # Workspace holding both seti_benchmarking/ and repos/hyperseti/
    workspace = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
    candidates.append(os.path.join(workspace, 'seti_benchmarking', 'voyager'))

    for folder in candidates:
        local = os.path.join(folder, filename)
        if os.path.exists(local):
            return local
    if not download:
        raise FileNotFoundError(f"Could not find {filename} locally in {candidates}")
    return download_file(VOYAGER_BASE_URL + filename, pkgname='hyperseti', cache=True, show_progress=True)


def _find_voyager_h5() -> str:
    """Local copy (HYPERSETI_TEST_DATA) if present, else download (cached)."""
    return _find_voyager_file(VOYAGER_FILENAME, download=True)


def find_voyager_cadence(data_dir: str | None = None, download: bool = True) -> list[str]:
    """Return file paths for all 6 scans of the Voyager 1 ABACAD GBT cadence.

    Each file is looked for in data_dir, then in the directories named by the
    HYPERSETI_VOYAGER_DIR and HYPERSETI_TEST_DATA environment variables, then in
    ../../seti_benchmarking/voyager relative to the repository root, and otherwise
    downloaded into the astropy cache.

    Args:
        data_dir (str or None): directory to search first (None: skip).
        download (bool): download files not found locally.

    Returns:
        list[str]: paths to the six .h5 files, in cadence order (ON, OFF, ON, OFF, ON, OFF).

    Raises:
        FileNotFoundError: if a file is not found locally and download is False.
    """
    return [_find_voyager_file(fn, data_dir=data_dir, download=download) for fn in VOYAGER_CADENCE_FILENAMES]


def make_fil(h5_path: str) -> str:  # pragma: no cover
    """Write a sigproc filterbank (.fil) copy of the test .h5 file into the cache.

    The file is written once and reused on later calls.

    Args:
        h5_path (str): path to the Voyager .h5 test file.

    Returns:
        str: path to the cached .fil file (float32 data).
    """
    fil_path = os.path.join(CACHE_DIR, 'Voyager1_59046_80036.fil')
    if not os.path.exists(fil_path):
        logger.info("Generating filterbank (.fil) version of Voyager data...")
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


def flip_data(h5_path: str) -> str:  # pragma: no cover
    """Write a frequency-flipped copy of the test .h5 file into the cache.

    The flipped file is used to check logic works when frequency is inverted.
    The file is written once and reused on later calls.

    Args:
        h5_path (str): path to the Voyager .h5 test file.

    Returns:
        str: path to the cached flipped .h5 file (channels reversed, foff negated and
        fch1 moved to the other band edge).
    """
    flipped = os.path.join(CACHE_DIR, 'Voyager1_59046_80036.flipped.h5')
    if not os.path.exists(flipped):
        logger.info("Generating frequency flipped version of Voyager data...")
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

# Reference hit table and the config that produced it (see test_with_voyager.py)
voyager_csv = os.path.join(HERE, 'Voyager1_59046_80036.csv')
voyager_yaml = os.path.join(HERE, 'Voyager1_59046_80036.yaml')


def __getattr__(name: str) -> str:
    """Lazily materialize .fil and frequency-flipped .h5 copies only when requested."""
    if name == 'voyager_fil':
        val = make_fil(voyager_h5)
        globals()['voyager_fil'] = val
        return val
    if name == 'voyager_h5_flipped':
        val = flip_data(voyager_h5)
        globals()['voyager_h5_flipped'] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def tmp_file(filename: str) -> str:
    """Return a path for a temporary file in the hyperseti cache's tmp directory.

    Creates the tmp directory if needed, but not the file itself.

    Args:
        filename (str): file name within the tmp directory.

    Returns:
        str: full path to the (not yet created) file.
    """
    if not os.path.exists(os.path.join(CACHE_DIR, 'tmp')):
        os.makedirs(os.path.join(CACHE_DIR, 'tmp'))
    tmp_filename = os.path.join(CACHE_DIR, 'tmp', filename)
    return tmp_filename


def tmp_dir(dirname: str) -> str:
    """Create a temporary directory in the hyperseti cache's tmp directory.

    Args:
        dirname (str): directory name within the tmp directory.

    Returns:
        str: full path to the directory (created if it did not exist).
    """
    if not os.path.exists(os.path.join(CACHE_DIR, 'tmp', dirname)):
        os.makedirs(os.path.join(CACHE_DIR, 'tmp', dirname))
    return os.path.join(CACHE_DIR, 'tmp', dirname)
