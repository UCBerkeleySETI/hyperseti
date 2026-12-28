""" Tests for reading filterbank files with different nbits """
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.coordinates import Angle

from hyperseti.utils.gpu import HAS_CUPY, cp
from hyperseti.io import from_fil
from hyperseti.thirdparty import sigproc

N_TIME, N_CHAN = 16, 256


def _write_fil(path, data: np.ndarray, nbits: int, extra_header: dict=None, drop_keys: tuple=()):
    """ Write a minimal sigproc filterbank file with (time, nifs, chan) data """
    header = {
        'telescope_id': 0,
        'machine_id': 0,
        'data_type': 1,
        'source_name': 'test',
        'src_raj': Angle('12h00m00.0s'),
        'src_dej': Angle('-30d00m00.0s'),
        'tstart': 60000.0,
        'tsamp': 1.0,
        'fch1': 1000.0,
        'foff': -0.001,
        'nchans': data.shape[-1],
        'nifs': data.shape[1],
        'nbits': nbits,
    }
    header.update(extra_header or {})
    for key in drop_keys:
        header.pop(key)
    with open(path, 'wb') as fh:
        fh.write(sigproc.generate_sigproc_header(SimpleNamespace(header=header)))
        fh.write(data.tobytes())


@pytest.mark.parametrize('nbits, dtype', [(8, 'uint8'), (16, 'uint16'), (32, 'float32')])
def test_from_fil_nbits(tmp_path, nbits, dtype):
    rng = np.random.default_rng(42)
    data = rng.integers(0, 200, size=(N_TIME, 1, N_CHAN)).astype(dtype)
    fn = str(tmp_path / f'test_{nbits}bit.fil')
    _write_fil(fn, data, nbits)

    d = from_fil(fn)
    assert d.data.dtype == np.dtype(dtype)
    assert d.data.shape == (N_TIME, 1, N_CHAN)
    assert np.array_equal(np.asarray(d.data), data)


def test_from_fil_unsupported_nbits(tmp_path):
    fn = str(tmp_path / 'test_4bit.fil')
    _write_fil(fn, np.zeros((N_TIME, 1, N_CHAN // 2), dtype='uint8'), nbits=4)
    with pytest.raises(ValueError, match='nbits=4'):
        from_fil(fn)


@pytest.mark.skipif(not HAS_CUPY, reason="requires CuPy")
def test_pipeline_converts_to_float32(tmp_path):
    """ GulpPipeline must hand float32 data to the GPU kernels """
    from hyperseti.pipeline import GulpPipeline
    data = np.ones((N_TIME, 1, N_CHAN), dtype='uint8')
    fn = str(tmp_path / 'test_8bit.fil')
    _write_fil(fn, data, 8)

    d = from_fil(fn)
    config = {'preprocess': {},
              'dedoppler': {'max_dd': 1.0, 'apply_smearing_corr': False},
              'hitsearch': {},
              'pipeline': {}}
    pipe = GulpPipeline(d, config)
    assert isinstance(pipe.data_array.data, cp.ndarray)
    assert pipe.data_array.data.dtype == cp.float32


def test_from_fil_one_beam_of_many(tmp_path):
    """ nbeams/ibeam describe the receiver; a file holding one of 13 beams has nifs=1

    Previously the shape used nbeams, so the memmap was 13x the file size and failed.
    """
    data = np.arange(N_TIME * N_CHAN, dtype='float32').reshape(N_TIME, 1, N_CHAN)
    fn = str(tmp_path / 'beam4.fil')
    _write_fil(fn, data, 32, extra_header={'nbeams': 13, 'ibeam': 4})
    d = from_fil(fn)
    assert d.data.shape == (N_TIME, 1, N_CHAN)
    assert np.array_equal(np.asarray(d.data), data)
    assert d.attrs['nbeams'] == 13 and d.attrs['ibeam'] == 4


def test_from_fil_multiple_ifs(tmp_path):
    """ nifs > 1: IFs (e.g. polarisations) go on the second axis """
    rng = np.random.default_rng(1)
    data = rng.random((N_TIME, 2, N_CHAN)).astype('float32')
    fn = str(tmp_path / 'two_ifs.fil')
    _write_fil(fn, data, 32, extra_header={'nbeams': 1})
    d = from_fil(fn)
    assert d.data.shape == (N_TIME, 2, N_CHAN)
    assert np.array_equal(np.asarray(d.data), data)


def test_from_fil_no_nifs_keyword(tmp_path):
    """ nifs is optional in sigproc headers; default to 1 """
    data = np.ones((N_TIME, 1, N_CHAN), dtype='float32')
    fn = str(tmp_path / 'no_nifs.fil')
    _write_fil(fn, data, 32, drop_keys=('nifs',))
    assert 'nifs' not in sigproc.read_header(fn)
    assert from_fil(fn).data.shape == (N_TIME, 1, N_CHAN)
