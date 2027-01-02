"""CPU tests for hit writers (.dat, .hits Cap'n Proto, tsdat formatting, atomic writes)."""
import io
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from astropy import units as u

from hyperseti.cli.tsdat import write_header_lines
from hyperseti.io.hit_writers import write_dat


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


def test_write_dat_quantity_and_tsdat_units(tmp_path):
    data = np.zeros((4, 1, 16), dtype="float32")
    h5_path = tmp_path / "obs.h5"
    _make_h5(h5_path, data)

    hits = pd.DataFrame(
        {
            "drift_rate": [0.5],
            "f_start": [999.995],
            "snr": [25.0],
            "channel_idx": [5],
        }
    )
    dat_path = tmp_path / "obs.dat"
    write_dat(hits, str(dat_path), str(h5_path), max_drift_rate=2.0 * u.Hz / u.s)
    text = dat_path.read_text()
    assert "max_drift_rate:   2.000000" in text

    buf = io.StringIO()
    hdr = {
        "source_name": "TEST",
        "tstart": 60000.0,
        "src_raj": "12:00:00",
        "src_dej": "-30:00:00",
        "tsamp": 1.0,
        "foff": -0.002,
    }
    write_header_lines(buf, str(h5_path), hdr, max_drift_rate=1.0, obs_length=4.0)
    assert "DELTAF(Hz): -2000.000000" in buf.getvalue()


_W_FCH1, _W_FOFF, _W_TSAMP = 1000.0, -2.0e-6, 10.0


def _make_writer_data(n_time=16, n_chan=1024, **attrs):
    from hyperseti.core.data_array import DataArray
    from hyperseti.core.dimension_scale import DimensionScale, TimeScale

    data = np.random.default_rng(0).gamma(20, 5, (n_time, 1, n_chan)).astype('float32')
    scales = {
        'time': TimeScale('time', 59000.0, _W_TSAMP, n_time, time_format='mjd'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', _W_FCH1, _W_FOFF, n_chan, units='MHz'),
    }
    return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'source': 'src', **attrs}, units='counts')


def _make_writer_hits(channels=(700,), drift_rate=0.0, **columns) -> pd.DataFrame:
    chan = np.asarray(channels)
    return pd.DataFrame({
        'snr': 20.0, 'f_start': _W_FCH1 + chan * _W_FOFF, 'drift_rate': drift_rate,
        'channel_idx': chan, 'gulp_channel_idx': chan, 'beam_idx': 0, **columns,
    })


def test_hits_stamp_when_only_the_table_knows_coarse_channels(tmp_path):
    import pytest
    from hyperseti.io.hit_writers import read_hits_capnp, write_hits_capnp

    pytest.importorskip('capnp')
    ds = _make_writer_data()
    ds.data[:, 0, 700] = 5000
    hits = _make_writer_hits(coarse_channel=2, coarse_channel_idx=700 - 512)
    write_hits_capnp(hits, tmp_path / 'a.hits', ds)
    fb = read_hits_capnp(tmp_path / 'a.hits')[0]['filterbank']
    assert fb['numChannels'] == 81
    assert np.argmax(np.reshape(fb['data'], (16, 81))[0]) == 40
    assert fb['fch1'] == pytest.approx(_W_FCH1 + 660 * _W_FOFF, abs=1e-9)


def test_nfpc_argument_sets_coarse_channels(tmp_path):
    import pytest
    from hyperseti.io.hit_writers import read_hits_capnp, write_hits_capnp

    ds, hits = _make_writer_data(), _make_writer_hits(coarse_channel=-1, coarse_channel_idx=-1)
    write_dat(hits, tmp_path / 'a.dat', ds, nfpc=256, rest_frame='topocentric')
    row = (tmp_path / 'a.dat').read_text().splitlines()[-1].split('\t')
    assert (int(row[5]), int(row[10])) == (700 - 512, 2)

    pytest.importorskip('capnp')
    write_hits_capnp(hits, tmp_path / 'a.hits', ds, nfpc=256)
    sig = read_hits_capnp(tmp_path / 'a.hits')[0]['signal']
    assert (sig['index'], sig['coarseChannel']) == (700 - 512, 2)


def test_dat_telescope_overrides_table_frequency(tmp_path):
    from astropy.coordinates import SkyCoord
    from hyperseti.observation.barycentric import add_rest_frame

    ds = _make_writer_data(telescope_id=6, sky_coord=SkyCoord(100 * u.deg, 20 * u.deg))
    hits = add_rest_frame(_make_writer_hits(), ds, 'barycentric')
    f_corr = []
    for telescope in (None, 'parkes'):
        write_dat(hits, tmp_path / 'a.dat', ds, telescope=telescope)
        f_corr.append(float((tmp_path / 'a.dat').read_text().splitlines()[-1].split('\t')[4]))
    assert abs(f_corr[0] - f_corr[1]) > 1e-4


def test_failed_write_keeps_previous_file(tmp_path):
    import importlib.util
    import os
    import pytest
    from hyperseti.io.hit_writers import write_hits_capnp
    from hyperseti.io.stamps import write_stamps

    ds = _make_writer_data()
    bad_hits = _make_writer_hits((700, 701), beam_idx=[0, 5])
    writers = {
        'a.dat': lambda fn: write_dat(bad_hits, fn, ds, max_drift_rate='fast'),
        'a.stamps.h5': lambda fn: write_stamps(bad_hits, ds, fn, compression='no-such-filter'),
    }
    if importlib.util.find_spec('capnp'):
        writers['a.hits'] = lambda fn: write_hits_capnp(bad_hits, fn, ds)
    for name, write in writers.items():
        path = tmp_path / name
        path.write_bytes(b'previous')
        with pytest.raises((ValueError, IndexError)):
            write(path)
        assert path.read_bytes() == b'previous'
    assert not [f for f in os.listdir(tmp_path) if f.endswith('.tmp')]


def test_atomic_write(tmp_path):
    import os
    import pytest
    from hyperseti.io._atomic import atomic_write

    target, link = tmp_path / 'out.txt', tmp_path / 'link.txt'
    target.write_text('old')
    link.symlink_to(target)
    with pytest.raises(RuntimeError), atomic_write(link) as tmp:
        open(tmp, 'w').close()
        raise RuntimeError
    assert target.read_text() == 'old'
    with atomic_write(link) as tmp, open(tmp, 'w') as fh:
        fh.write('new')
    assert link.is_symlink() and target.read_text() == 'new'
    assert sorted(os.listdir(tmp_path)) == ['link.txt', 'out.txt']


def test_writers_refuse_to_replace_input_file(tmp_path):
    from types import SimpleNamespace
    import pytest
    from astropy.coordinates import Angle
    from hyperseti.io.stamps import write_stamps
    from hyperseti.thirdparty import sigproc

    header = {'nbits': 32, 'nchans': 8, 'nifs': 1, 'tstart': 59000.0, 'tsamp': 1.0, 'fch1': _W_FCH1,
              'foff': _W_FOFF, 'source_name': 'src', 'src_raj': Angle(17.25, u.hour), 'src_dej': Angle(-5.5, u.deg)}
    blob = sigproc.generate_sigproc_header(SimpleNamespace(header=header))
    fn = str(tmp_path / 'a.fil')
    (tmp_path / 'a.fil').write_bytes(blob + np.arange(32, dtype='float32').tobytes())
    before = open(fn, 'rb').read()
    with pytest.raises(ValueError, match='input data file'):
        write_stamps(_make_writer_hits((2,)), fn, fn)
    assert open(fn, 'rb').read() == before


def _writer_inputs():
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    from hyperseti.core.data_array import from_metadata

    df_hz, dt_s = 2.79, 18.0
    rng = np.random.default_rng(0)
    n_acc = int(dt_s / (1 / df_hz / 2))
    x = (100.0 * (1 + rng.normal(0, 1, (16, 1, 4096)) / np.sqrt(n_acc))).astype('float32')
    md = {'frequency_start': 1000.0 * u.MHz, 'time_start': Time('2025-01-01T00:00:00'),
          'time_step': dt_s * u.s, 'frequency_step': df_hz * u.Hz, 'dims': ('time', 'beam_id', 'frequency')}
    d = from_metadata(x, md)
    d.attrs.update({'name': 'test', 'source': 'TEST', 'nfpc': 2048, 'telescope_id': 6,
                    'sky_coord': SkyCoord('17h12m40s', '12d24m13s')})
    hits = pd.DataFrame({'f_start': [1000.001, 1000.006], 'f_end': [1000.0011, 1000.0059],
                         'drift_rate': [0.3, -0.3], 'snr': [50.0, 30.0], 'channel_idx': [358, 2150],
                         'beam_idx': [0, 0], 'coarse_channel': [0, 1], 'coarse_channel_idx': [358, 102],
                         'power': [1.0, 2.0], 'hit_sk': [0.5, 1.2], 'blk_sk': [1.0, 1.1]})
    return d, hits, x, df_hz, dt_s


def test_write_dat(tmp_path):
    d, hits, _, _, _ = _writer_inputs()
    fn = str(tmp_path / 'out.dat')
    write_dat(hits, fn, d, max_drift_rate=4.0)
    lines = open(fn).read().splitlines()
    assert lines[3] == '# Source:TEST'
    assert 'max_drift_rate:   4.000000' in lines[5]
    rows = [l.split('\t') for l in lines if not l.startswith('#')]
    assert len(rows) == 2 and all(len(r) == 12 for r in rows)
    assert rows[0][0] == '000001' and int(rows[1][5]) == 102 and int(rows[1][10]) == 1
    write_dat(hits, fn, d, extra_columns=True)
    rows = [l.split('\t') for l in open(fn).read().splitlines() if not l.startswith('#')]
    assert all(len(r) == 14 for r in rows)


def test_write_hits_capnp_roundtrip(tmp_path):
    import pytest
    from hyperseti.io.hit_writers import drift_steps, read_hits_capnp, write_hits_capnp

    pytest.importorskip('capnp')
    d, hits, x, df_hz, dt_s = _writer_inputs()
    fn = str(tmp_path / 'out.hits')
    write_hits_capnp(hits, fn, d, stamp_margin=10)
    r = read_hits_capnp(fn)
    assert len(r) == 2
    s, fb = r[1]['signal'], r[1]['filterbank']
    assert s['index'] == 102 and s['coarseChannel'] == 1 and np.isclose(s['snr'], 30.0)
    ds = drift_steps([-0.3], 16, dt_s, df_hz / 1e6)[0]
    assert s['driftSteps'] == ds
    assert fb['startChannel'] == min(102, 102 + ds) - 10 and fb['telescopeId'] == 6
    stamp = np.array(fb['data'], dtype='float32').reshape(16, fb['numChannels'])
    c0 = 2048 + fb['startChannel']
    assert np.array_equal(stamp, x[:, 0, c0:c0 + fb['numChannels']])
