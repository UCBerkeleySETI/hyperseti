"""CPU tests for filterbank/HDF5/setigen data readers and sigproc headers."""
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from astropy.coordinates import Angle

from hyperseti.io import load_data
from hyperseti.thirdparty import sigproc


def _make_h5(path: Path, data: np.ndarray, source_name="TEST", with_coords: bool = True, extra_attrs: dict = None):
    with h5py.File(path, "w") as h5:
        dset = h5.create_dataset("data", data=data)
        dset.attrs["source_name"] = source_name
        dset.attrs["tstart"] = 60000.0
        dset.attrs["tsamp"] = 1.0
        dset.attrs["fch1"] = 1000.0
        dset.attrs["foff"] = -0.001
        if with_coords:
            dset.attrs["src_raj"] = 12.0
            dset.attrs["src_dej"] = -30.0
        for k, v in (extra_attrs or {}).items():
            dset.attrs[k] = v


def _make_fil(path: Path, data: np.ndarray):
    header = {
        "telescope_id": 6,
        "machine_id": 0,
        "data_type": 1,
        "source_name": "TEST_FIL",
        "src_raj": Angle("12h00m00.0s"),
        "src_dej": Angle("-30d00m00.0s"),
        "tstart": 60000.0,
        "tsamp": 1.0,
        "fch1": 1000.0,
        "foff": -0.001,
        "nchans": data.shape[-1],
        "nifs": data.shape[1],
        "nbits": 32,
    }
    with open(path, "wb") as fh:
        fh.write(sigproc.generate_sigproc_header(SimpleNamespace(header=header)))
        fh.write(data.astype("float32").tobytes())


def test_io_beam_id_pathlib_and_hdf5_attrs(tmp_path):
    data = np.zeros((4, 2, 16), dtype="float32")
    h5_path = tmp_path / "multi.h5"
    fil_path = tmp_path / "multi.fil"

    _make_h5(h5_path, data, source_name=b"VOYAGER_BYTES", with_coords=False, extra_attrs={"nbeams": 7, "ibeam": 2})
    _make_fil(fil_path, data)

    with load_data(h5_path) as d_h5:
        assert d_h5.attrs["source"] == "VOYAGER_BYTES"
        assert "sky_coord" not in d_h5.attrs
        assert d_h5.attrs["nbeams"] == 7 and d_h5.attrs["ibeam"] == 2
        assert np.array_equal(np.asarray(d_h5.beam_id), [0, 1])
        assert d_h5.beam_id.index(1) == 1

    with load_data(fil_path) as d_fil:
        assert np.array_equal(np.asarray(d_fil.beam_id), [0, 1])
        assert d_fil.beam_id.index(1) == 1


_FCH1, _FOFF = 1000.0, -2.0e-6


def _write_fil(path, extra_header: bytes = b''):
    from astropy import units as u

    header = {'nbits': 32, 'nchans': 8, 'nifs': 1, 'tstart': 59000.0, 'tsamp': 1.0, 'fch1': _FCH1,
              'foff': _FOFF, 'source_name': 'src', 'src_raj': Angle(17.25, u.hour), 'src_dej': Angle(-5.5, u.deg)}
    blob = sigproc.generate_sigproc_header(SimpleNamespace(header=header))
    end = sigproc.to_sigproc_keyword('HEADER_END')
    assert blob.endswith(end)
    path.write_bytes(blob[:-len(end)] + extra_header + end + np.arange(32, dtype='float32').tobytes())
    return str(path)


def test_slice_of_fil_outlives_close(tmp_path):
    import subprocess
    import sys

    fn = _write_fil(tmp_path / 'a.fil')
    code = ("import sys; from hyperseti.io import from_fil\n"
            "with from_fil(sys.argv[1]) as d: s = d.sel({'frequency': slice(0, 2)})\n"
            "print(float(s.data.sum()))")
    res = subprocess.run([sys.executable, '-c', code, fn], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert float(res.stdout.split()[-1]) == np.arange(32).reshape(4, 8)[:, :2].sum()


def test_fil_and_h5_headers_give_same_metadata(tmp_path):
    import pytest
    from hyperseti.io import from_fil

    d_fil = from_fil(_write_fil(tmp_path / 'a.fil'))
    with h5py.File(tmp_path / 'a.h5', 'w') as h5:
        dset = h5.create_dataset('data', data=np.asarray(d_fil))
        dset.attrs.update({'tstart': 59000.0, 'tsamp': 1.0, 'fch1': _FCH1, 'foff': _FOFF,
                           'source_name': 'src', 'src_raj': 17.25, 'src_dej': -5.5})
    with load_data(tmp_path / 'a.h5') as d_h5:
        assert d_h5.attrs['source'] == d_fil.attrs['source'] == 'src'
        assert d_h5.attrs['sky_coord'].separation(d_fil.attrs['sky_coord']).arcsec < 1e-3
        assert d_h5.frequency.val_start == d_fil.frequency.val_start
        assert d_h5.time.time_start.mjd == d_fil.time.time_start.mjd
    assert d_fil.attrs['sky_coord'].ra.hour == pytest.approx(17.25)


def test_unknown_sigproc_keyword_is_named(tmp_path):
    import struct
    import pytest
    from hyperseti.io import from_fil

    fn = _write_fil(tmp_path / 'a.fil', extra_header=struct.pack('<i', 6) + b'signed' + b'\x01')
    with pytest.raises(ValueError, match="signed.*a.fil"):
        from_fil(fn)


def _to_sigproc_cases():
    import struct
    return [
        ('src_raj', 17.5, struct.pack('<d', 173000.0)),
        ('nchans', 8, struct.pack('<l', 8)),
        ('tsamp', 2, struct.pack('<d', 2.0)),
        ('source_name', 'ab', struct.pack('<l', 2) + b'ab'),
    ]


@pytest.mark.parametrize('keyword, value, payload', _to_sigproc_cases())
def test_to_sigproc_keyword(keyword, value, payload):
    import struct

    expected = struct.pack('<l', len(keyword)) + keyword.encode() + payload
    assert sigproc.to_sigproc_keyword(keyword, value) == expected


def test_setigen_start_time_and_source():
    import pytest
    from astropy import units as u

    stg = pytest.importorskip('setigen')
    frame = stg.Frame(fchans=64, tchans=8, df=2 * u.Hz, dt=1 * u.s, fch1=1000 * u.MHz,
                      mjd=59000.0, source_name='ABC')
    d = load_data(frame)
    assert d.time.time_start.mjd == pytest.approx(59000.0, abs=1e-9)
    assert d.attrs['source'] == 'ABC'


def test_sigproc_1bit_and_truncated_string(tmp_path):
    import struct
    import pytest
    from hyperseti.thirdparty.sigproc import calc_n_ints_in_file, read_next_header_keyword, to_sigproc_keyword

    fil = tmp_path / 'onebit.fil'
    hdr = (
        to_sigproc_keyword('HEADER_START')
        + to_sigproc_keyword('nchans', 16)
        + to_sigproc_keyword('nifs', 1)
        + to_sigproc_keyword('nbits', 1)
        + to_sigproc_keyword('HEADER_END')
    )
    fil.write_bytes(hdr + b'\x00' * 10)
    assert calc_n_ints_in_file(str(fil)) == 5

    trunc = tmp_path / 'trunc.fil'
    trunc.write_bytes(to_sigproc_keyword('source_name') + struct.pack('<I', 20) + b'short')
    with open(trunc, 'rb') as fh:
        with pytest.raises(EOFError):
            read_next_header_keyword(fh)


def test_io_submodule_shadowing_prevented():
    import importlib
    import hyperseti.io as hio

    importlib.import_module('hyperseti.io.load_data')
    assert callable(hio.load_data)


def test_bug15_sigproc_and_filterbank_io_robustness(tmp_path):
    import struct
    from hyperseti.io import from_fil

    def _kw(name, val=None, kind=None):
        b = name.encode('ascii')
        out = struct.pack('<I', len(b)) + b
        if kind == '<l':
            out += struct.pack('<l', val)
        elif kind == '<d':
            out += struct.pack('<d', val)
        elif kind == 'str':
            vb = val.encode('ascii')
            out += struct.pack('<I', len(vb)) + vb
        return out

    hdr = (
        _kw('HEADER_START')
        + _kw('nbits', 32, '<l')
        + _kw('nchans', 64, '<l')
        + _kw('nifs', 1, '<l')
        + _kw('nfpc', 64, '<l')
        + _kw('tstart', 60000.0, '<d')
        + _kw('tsamp', 1.0, '<d')
        + _kw('fch1', 1000.0, '<d')
        + _kw('foff', -0.001, '<d')
        + _kw('HEADER_END')
    )
    fil_path = tmp_path / "minimal_nfpc.fil"
    fil_path.write_bytes(hdr + np.zeros((4, 64), dtype='float32').tobytes())
    assert sigproc.is_filterbank(str(fil_path))
    da = from_fil(str(fil_path))
    assert da.attrs['nfpc'] == 64
    assert da.attrs['source'] == 'UNKNOWN'

    straddle_path = tmp_path / "straddle.fil"
    pad_len = 4096 - 4 - len(b'HEADER_START') - len(b'HEADER_')
    blob = struct.pack('<I', len(b'HEADER_START')) + b'HEADER_START' + (b'\x00' * pad_len) + b'HEADER_END'
    straddle_path.write_bytes(blob)
    assert sigproc.len_header(str(straddle_path)) == len(blob)

    no_eoh = tmp_path / "no_eoh.fil"
    no_eoh.write_bytes(b'not a filterbank')
    with pytest.raises(ValueError, match="HEADER_END"):
        sigproc.len_header(str(no_eoh))

    bad_fil = tmp_path / "garbage.bin"
    bad_fil.write_bytes(b'\x05\x00\x00\x00\xff\xfe\xfd\xfc\xfb')
    assert sigproc.is_filterbank(str(bad_fil)) is False

    ang = Angle('-00d15m30.5s')
    decoded = struct.unpack('<d', sigproc.to_sigproc_angle(ang))[0]
    assert np.isclose(decoded, -1530.5, atol=1e-6)
