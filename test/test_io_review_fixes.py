"""Regression tests for file readers and writers, hit databases, HitBrowser and plotting (CPU only)."""
from __future__ import annotations

import importlib.util
import os
import struct
import subprocess
import sys
from types import SimpleNamespace

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import Angle, SkyCoord

from hyperseti.core.data_array import DataArray
from hyperseti.core.dimension_scale import DimensionScale, TimeScale
from hyperseti.hit_browser import HitBrowser
from hyperseti.io import from_fil, load_data
from hyperseti.io._atomic import atomic_write
from hyperseti.io.hit_db import HitDatabase, convert_hit_database
from hyperseti.io.hit_writers import read_hits_capnp, write_dat, write_hits_capnp
from hyperseti.io.stamps import write_stamps
from hyperseti.plotting import (imshow_waterfall, overlay_hits, plot_cadence_diagnostics, plot_hit_summary,
                                plot_screening_summary)
from hyperseti.thirdparty import sigproc

FCH1, FOFF, TSAMP = 1000.0, -2.0e-6, 10.0


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def make_data(n_time=16, n_chan=1024, **attrs) -> DataArray:
    data = np.random.default_rng(0).gamma(20, 5, (n_time, 1, n_chan)).astype('float32')
    scales = {
        'time': TimeScale('time', 59000.0, TSAMP, n_time, time_format='mjd'),
        'beam_id': DimensionScale('beam_id', 0, 1, 1, units=''),
        'frequency': DimensionScale('frequency', FCH1, FOFF, n_chan, units='MHz'),
    }
    return DataArray(data, ('time', 'beam_id', 'frequency'), scales, {'source': 'src', **attrs}, units='counts')


def make_hits(channels=(700,), drift_rate=0.0, **columns) -> pd.DataFrame:
    chan = np.asarray(channels)
    return pd.DataFrame({
        'snr': 20.0, 'f_start': FCH1 + chan * FOFF, 'drift_rate': drift_rate,
        'channel_idx': chan, 'gulp_channel_idx': chan, 'beam_idx': 0, **columns,
    })


def write_fil(path, extra_header: bytes = b''):
    header = {'nbits': 32, 'nchans': 8, 'nifs': 1, 'tstart': 59000.0, 'tsamp': 1.0, 'fch1': FCH1,
              'foff': FOFF, 'source_name': 'src', 'src_raj': Angle(17.25, u.hour), 'src_dej': Angle(-5.5, u.deg)}
    blob = sigproc.generate_sigproc_header(SimpleNamespace(header=header))
    end = sigproc.to_sigproc_keyword('HEADER_END')
    assert blob.endswith(end)
    path.write_bytes(blob[:-len(end)] + extra_header + end + np.arange(32, dtype='float32').tobytes())
    return str(path)


# ------------------------------------------------------------------ readers

def test_slice_of_fil_outlives_close(tmp_path):
    """Run in a subprocess, because reading unmapped memory kills the interpreter."""
    fn = write_fil(tmp_path / 'a.fil')
    code = ("import sys; from hyperseti.io import from_fil\n"
            "with from_fil(sys.argv[1]) as d: s = d.sel({'frequency': slice(0, 2)})\n"
            "print(float(s.data.sum()))")
    res = subprocess.run([sys.executable, '-c', code, fn], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert float(res.stdout.split()[-1]) == np.arange(32).reshape(4, 8)[:, :2].sum()


def test_fil_and_h5_headers_give_same_metadata(tmp_path):
    d_fil = from_fil(write_fil(tmp_path / 'a.fil'))
    with h5py.File(tmp_path / 'a.h5', 'w') as h5:
        dset = h5.create_dataset('data', data=np.asarray(d_fil))
        dset.attrs.update({'tstart': 59000.0, 'tsamp': 1.0, 'fch1': FCH1, 'foff': FOFF,
                           'source_name': 'src', 'src_raj': 17.25, 'src_dej': -5.5})
    with load_data(tmp_path / 'a.h5') as d_h5:
        assert d_h5.attrs['source'] == d_fil.attrs['source'] == 'src'
        assert d_h5.attrs['sky_coord'].separation(d_fil.attrs['sky_coord']).arcsec < 1e-3
        assert d_h5.frequency.val_start == d_fil.frequency.val_start
        assert d_h5.time.time_start.mjd == d_fil.time.time_start.mjd
    assert d_fil.attrs['sky_coord'].ra.hour == pytest.approx(17.25)


def test_unknown_sigproc_keyword_is_named(tmp_path):
    fn = write_fil(tmp_path / 'a.fil', extra_header=struct.pack('<i', 6) + b'signed' + b'\x01')
    with pytest.raises(ValueError, match="signed.*a.fil"):
        from_fil(fn)


@pytest.mark.parametrize('keyword, value, payload', [
    ('src_raj', 17.5, struct.pack('<d', 173000.0)),
    ('nchans', 8, struct.pack('<l', 8)),
    ('tsamp', 2, struct.pack('<d', 2.0)),
    ('source_name', 'ab', struct.pack('<l', 2) + b'ab'),
])
def test_to_sigproc_keyword(keyword, value, payload):
    expected = struct.pack('<l', len(keyword)) + keyword.encode() + payload
    assert sigproc.to_sigproc_keyword(keyword, value) == expected


def test_setigen_start_time_and_source():
    stg = pytest.importorskip('setigen')
    frame = stg.Frame(fchans=64, tchans=8, df=2 * u.Hz, dt=1 * u.s, fch1=1000 * u.MHz,
                      mjd=59000.0, source_name='ABC')
    d = load_data(frame)
    assert d.time.time_start.mjd == pytest.approx(59000.0, abs=1e-9)
    assert d.attrs['source'] == 'ABC'


# ------------------------------------------------------------------ writers

def test_hits_stamp_when_only_the_table_knows_coarse_channels(tmp_path):
    pytest.importorskip('capnp')
    ds = make_data()
    ds.data[:, 0, 700] = 5000
    hits = make_hits(coarse_channel=2, coarse_channel_idx=700 - 512)
    write_hits_capnp(hits, tmp_path / 'a.hits', ds)
    fb = read_hits_capnp(tmp_path / 'a.hits')[0]['filterbank']
    assert fb['numChannels'] == 81
    assert np.argmax(np.reshape(fb['data'], (16, 81))[0]) == 40
    assert fb['fch1'] == pytest.approx(FCH1 + 660 * FOFF, abs=1e-9)


def test_nfpc_argument_sets_coarse_channels(tmp_path):
    ds, hits = make_data(), make_hits(coarse_channel=-1, coarse_channel_idx=-1)
    write_dat(hits, tmp_path / 'a.dat', ds, nfpc=256, rest_frame='topocentric')
    row = (tmp_path / 'a.dat').read_text().splitlines()[-1].split('\t')
    assert (int(row[5]), int(row[10])) == (700 - 512, 2)

    pytest.importorskip('capnp')
    write_hits_capnp(hits, tmp_path / 'a.hits', ds, nfpc=256)
    sig = read_hits_capnp(tmp_path / 'a.hits')[0]['signal']
    assert (sig['index'], sig['coarseChannel']) == (700 - 512, 2)


def test_dat_telescope_overrides_table_frequency(tmp_path):
    from hyperseti.observation.barycentric import add_rest_frame
    ds = make_data(telescope_id=6, sky_coord=SkyCoord(100 * u.deg, 20 * u.deg))
    hits = add_rest_frame(make_hits(), ds, 'barycentric')
    f_corr = []
    for telescope in (None, 'parkes'):
        write_dat(hits, tmp_path / 'a.dat', ds, telescope=telescope)
        f_corr.append(float((tmp_path / 'a.dat').read_text().splitlines()[-1].split('\t')[4]))
    assert abs(f_corr[0] - f_corr[1]) > 1e-4


def test_failed_write_keeps_previous_file(tmp_path):
    ds = make_data()
    bad_hits = make_hits((700, 701), beam_idx=[0, 5])       # beam 5 is not in the data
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
    fn = write_fil(tmp_path / 'a.fil')
    before = open(fn, 'rb').read()
    with pytest.raises(ValueError, match='input data file'):
        write_stamps(make_hits((2,)), fn, fn)
    assert open(fn, 'rb').read() == before


# ------------------------------------------------------------------ hit database

@pytest.mark.parametrize('name', ['db.hitdb', 'db.h5'])
def test_missing_ints_and_bools_survive_storage(tmp_path, name):
    hits = make_hits((1, 2, 3), n_blank=[1, np.nan, 3],
                     screen_pass=pd.Series([True, False, np.nan], dtype=object))
    with HitDatabase(tmp_path / name, 'a') as db:
        db.add_obs('o', hits)
        out = db.get_obs('o')
    np.testing.assert_array_equal(out['n_blank'].to_numpy(dtype='float64'), [1, np.nan, 3])
    assert out['screen_pass'].tolist() == [True, False, None]


def test_missing_values_survive_conversion(tmp_path):
    hits = make_hits((1, 2), n_blank=[1, np.nan], screen_pass=pd.Series([True, None], dtype='boolean'))
    with HitDatabase(tmp_path / 'a.hitdb', 'a') as db:
        db.add_obs('dir/o', hits)
    convert_hit_database(tmp_path / 'a.hitdb', tmp_path / 'b.h5', format='hdf5')
    convert_hit_database(tmp_path / 'b.h5', tmp_path / 'c.hitdb')
    with HitDatabase(tmp_path / 'a.hitdb') as a, HitDatabase(tmp_path / 'c.hitdb') as c:
        assert c.list_obs() == ['dir%2Fo']
        pd.testing.assert_frame_equal(a.get_obs('dir/o'), c.get_obs('dir%2Fo'))


def test_hdf5_failed_overwrite_keeps_old_observation(tmp_path):
    with HitDatabase(tmp_path / 'db.h5', 'a') as db:
        db.add_obs('o', make_hits((1, 2)), config={'dedoppler': {'max_dd': 1.0}})
        with pytest.raises(ValueError):
            db.add_obs('o', make_hits((1, 2), n_blank=['a', 'b']), overwrite=True)
        assert db.list_obs() == ['o'] and list(db.h5) == ['o']
        assert db.get_obs('o')['channel_idx'].tolist() == [1, 2]
        assert 'pipeline_config' in db.get_obs_metadata('o')


@pytest.mark.parametrize('mode', ['r', 'r+', 'a', 'w'])
@pytest.mark.parametrize('attrs', [{'CLASS': 'FILTERBANK'}, {}])
def test_hdf5_data_file_is_not_a_hit_database(tmp_path, mode, attrs):
    with h5py.File(tmp_path / 'raw.h5', 'w') as h5:
        h5['data'] = np.zeros((4, 1, 8))
        h5.attrs.update(attrs)
    with pytest.raises(ValueError, match='not a hyperseti hit database'):
        HitDatabase(tmp_path / 'raw.h5', mode)
    with h5py.File(tmp_path / 'raw.h5') as h5:
        assert list(h5) == ['data'] and dict(h5.attrs) == attrs


@pytest.mark.parametrize('mode', ['r', 'a'])
def test_hdf5_database_without_class_attribute(tmp_path, mode):
    with h5py.File(tmp_path / 'old.h5', 'w') as h5:
        for col, values in make_hits((1, 2)).items():
            h5[f'obs/{col}'] = values.to_numpy()
    with HitDatabase(tmp_path / 'old.h5', mode) as db:
        assert db.list_obs() == ['obs']
        assert len(db.get_obs('obs')) == 2


def test_hdf5_obs_id_with_slash(tmp_path):
    with HitDatabase(tmp_path / 'db.h5', 'a') as db:
        with pytest.raises(ValueError, match="contains '/'"):
            db.add_obs('dir/new', make_hits())
        # Databases from older versions hold such observations as nested groups
        db.add_obs('tmp', make_hits((1, 2)))
        db.h5.move('tmp', 'dir/old')
        assert db.list_obs() == ['dir/old']
        assert db.summary()['n_hits'].tolist() == [2]
        assert db.to_dataframe()['obs_id'].tolist() == ['dir/old'] * 2


@pytest.mark.parametrize('name', ['db.hitdb', 'db.h5'])
def test_closed_database_raises(tmp_path, name):
    with HitDatabase(tmp_path / name, 'a') as db:
        db.add_obs('o', make_hits())
    for use in (db.list_obs, db.summary, lambda: db.get_obs('o'), lambda: db.add_obs('p', make_hits())):
        with pytest.raises(ValueError, match='closed'):
            use()


# ------------------------------------------------------------------ HitBrowser and plots

def test_missing_screen_pass_is_not_a_pass():
    hits = make_hits((100, 200, 300), hit_sk=1.0, screen_flags=[0, 1, np.nan],
                     screen_pass=pd.Series([True, False, np.nan], dtype=object))
    hb = HitBrowser(make_data(), hits)
    assert hb.filter(screen_pass=True).hit_table['channel_idx'].tolist() == [100]
    assert hb.filter(screen_pass=False).hit_table['channel_idx'].tolist() == [200]
    assert hb.summary()['screen_pass'][0] == '1/3'
    assert 'screen_pass 1/3' in hb._repr_html_()
    _, (ax_bar, _) = plot_screening_summary(hits)
    assert '(1/3 pass)' in ax_bar.get_title()
    _, axes = plot_hit_summary(hits)
    assert [len(c.get_offsets()) for c in axes[1, 1].collections] == [2, 1]     # screened out, pass


def test_filter_cuts():
    hits = make_hits((1, 2, 3, 4), snr=[10.0, 20.0, np.nan, 40.0], drift_rate=[-2.0, -0.5, 0.0, 1.0])
    hb = HitBrowser(make_data(), hits)

    def kept(**cuts):
        return hb.filter(**cuts).hit_table['channel_idx'].tolist()

    assert kept(min_snr=20) == [2, 4]
    assert kept(max_snr=20) == [1, 2]
    assert kept(abs_min_drift=1) == [1, 4]
    assert kept(abs_max_drift=0.5, min_drift=-0.5) == [2, 3]
    assert kept(max_hit_sk=1.0) == [1, 2, 3, 4]       # column absent: cut skipped
    assert kept(beam_idx=1) == []


@pytest.mark.parametrize('sign', [1, -1])
def test_extract_hit_covers_whole_drift_path(sign):
    drift_rate = sign * 10 * FOFF * 1e6 / (15 * TSAMP)     # 10 channels over the observation
    hb = HitBrowser(make_data(), make_hits(drift_rate=drift_rate))
    window = hb.extract_hit(0, padding=0, apply_preprocessing=False).slice_info[2]
    assert (window.start, window.stop) == ((700, 711) if sign > 0 else (690, 701))


def test_waterfall_overlay_passes_through_pixel_centres():
    n_time, step = 8, 40
    ds = make_data(n_time=n_time)
    hits = make_hits((300,), drift_rate=step * FOFF * 1e6 / TSAMP, extent_lower=-2, extent_upper=2)
    _, ax = imshow_waterfall(ds, xaxis='channel', yaxis='timestep')
    overlay_hits(hits, ax=ax, show_extent=True)
    x, y = ax.lines[0].get_data()
    rows = np.arange(n_time)
    np.testing.assert_allclose(np.interp(rows + 0.5, y[:2], x[:2]), 300 + step * rows)
    corners = ax.collections[-1].get_paths()[0].vertices[:4, 0]
    np.testing.assert_allclose(corners, [x[0] - 2, x[0] + 2, x[1] + 2, x[1] - 2])


def test_no_figure_left_open_on_bad_arguments():
    with pytest.raises(ValueError, match='missing required columns'):
        plot_cadence_diagnostics(make_hits())
    with pytest.raises(ValueError, match='plot arg'):
        HitBrowser(make_data(), make_hits()).view_hits(plot='bad')
    assert plt.get_fignums() == []
