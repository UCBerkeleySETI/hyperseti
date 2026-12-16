""" Tests for reading filterbank files with different nbits """
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest
from astropy.coordinates import Angle

from hyperseti.io import from_fil
from hyperseti.thirdparty import sigproc

N_TIME, N_CHAN = 16, 256


def _write_fil(path, data: np.ndarray, nbits: int):
    """ Write a minimal sigproc filterbank file with (time, 1, chan) data """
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
        'nifs': 1,
        'nbits': nbits,
    }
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
