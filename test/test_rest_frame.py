"""Rest frames: the f_corrected hit-table column, output.rest_frame and --rest-frame on the CLIs."""
import os

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time

from hyperseti.observation.barycentric import (C_M_S, REST_FRAMES, add_rest_frame, barycentric_velocity,
                                               check_rest_frame, lsrk_offset_velocity, rest_frame_velocity)
from hyperseti.core.data_array import from_metadata
from hyperseti.utils.gpu import HAS_CUPY

needs_gpu = pytest.mark.skipif(not HAS_CUPY, reason='needs CuPy and a GPU')


def _array(with_position=True):
    md = {'frequency_start': 8419.0 * u.MHz, 'time_start': Time('2020-07-16T22:13:56'),
          'time_step': 18.25 * u.s, 'frequency_step': -2.79 * u.Hz, 'dims': ('time', 'beam_id', 'frequency')}
    d = from_metadata(np.ones((16, 1, 64), dtype='float32'), md)
    if with_position:
        d.attrs['sky_coord'] = SkyCoord('17h10m03.3s +12d02m08s')
        d.attrs['telescope_id'] = 6        # GBT
    return d


def _hits():
    return pd.DataFrame({'drift_rate': [0.1, -0.2], 'f_start': [8419.5, 8420.25], 'snr': [30.0, 12.0],
                         'channel_idx': [10, 20]})


def test_frames_and_velocities():
    assert REST_FRAMES == ('barycentric', 'lsrk', 'topocentric')
    with pytest.raises(ValueError, match='rest_frame'):
        check_rest_frame('geocentric')
    d = _array()
    assert rest_frame_velocity(d, 'topocentric').to('m/s').value == 0.0
    assert rest_frame_velocity(d, 'barycentric') == barycentric_velocity(d)


def test_lsrk_offset_and_composition():
    """The LSRK offset is +-20 km/s towards / away from the solar apex (RA 18h, Dec +30 deg, B1900),
    and the 'lsrk' v_corr composes the barycentric and LSRK Doppler factors."""
    from astropy.coordinates import FK4, ICRS
    apex = FK4(ra=270 * u.deg, dec=30 * u.deg, equinox='B1900').transform_to(ICRS())
    away = SkyCoord(ra=(apex.ra.deg + 180) * u.deg, dec=-apex.dec)
    assert lsrk_offset_velocity(SkyCoord(apex)).to('km/s').value == pytest.approx(20.0, abs=1e-6)
    assert lsrk_offset_velocity(away).to('km/s').value == pytest.approx(-20.0, abs=1e-6)
    side = SkyCoord(ra=apex.ra, dec=apex.dec - 90 * u.deg) if apex.dec.deg > 0 else apex
    assert abs(lsrk_offset_velocity(side).to('km/s').value) < 1e-6           # 90 deg from the apex
    d = _array()
    vb = barycentric_velocity(d).to('m/s').value
    vo = lsrk_offset_velocity(d.attrs['sky_coord']).to('m/s').value
    vl = rest_frame_velocity(d, 'lsrk').to('m/s').value
    assert 1 + vl / C_M_S == pytest.approx((1 + vb / C_M_S) * (1 + vo / C_M_S), rel=1e-15)
    hits = add_rest_frame(_hits(), d, 'lsrk')
    assert hits.attrs['rest_frame'] == 'lsrk'
    np.testing.assert_allclose(hits['f_corrected'], hits['f_start'] / (1 + vb / C_M_S) / (1 + vo / C_M_S),
                               rtol=1e-14)


def test_add_rest_frame_column_and_attrs():
    d = _array()
    hits = add_rest_frame(_hits(), d, 'barycentric')
    assert list(hits.columns[:3]) == ['drift_rate', 'f_start', 'f_corrected']
    v = barycentric_velocity(d).to('m/s').value
    np.testing.assert_allclose(hits['f_corrected'], hits['f_start'] / (1 + v / 299792458.0), rtol=1e-15)
    assert hits.attrs['rest_frame'] == 'barycentric' and hits.attrs['v_corr'] == pytest.approx(v)
    topo = add_rest_frame(_hits(), d, 'topocentric')
    np.testing.assert_array_equal(topo['f_corrected'], topo['f_start'])
    assert topo.attrs == {'rest_frame': 'topocentric', 'v_corr': 0.0}
    # Recomputing replaces the column in place
    again = add_rest_frame(hits, d, 'topocentric')
    assert list(again.columns).count('f_corrected') == 1


def test_add_rest_frame_falls_back_without_position():
    """Without a sky position the column equals f_start and the frame says topocentric."""
    hits = add_rest_frame(_hits(), _array(with_position=False), 'barycentric')
    np.testing.assert_array_equal(hits['f_corrected'], hits['f_start'])
    assert hits.attrs['rest_frame'] == 'topocentric'


def test_write_dat_uses_matching_f_corrected(tmp_path):
    """write_dat takes f_corrected when its frame matches, and recomputes otherwise."""
    from hyperseti.io.hit_writers import write_dat
    d = _array()

    def corrected(hits, **kw):
        fn = tmp_path / 'x.dat'
        write_dat(hits, fn, d, **kw)
        return [float(line.split('\t')[4]) for line in open(fn) if not line.startswith('#')]

    hits = add_rest_frame(_hits(), d, 'barycentric')
    assert corrected(hits, rest_frame='barycentric') == list(np.round(hits['f_corrected'], 6))
    assert corrected(hits, rest_frame='topocentric') == list(np.round(hits['f_start'], 6))
    assert corrected(hits, barycentric=False) == list(np.round(hits['f_start'], 6))
    fake = hits.copy()
    fake['f_corrected'] = 1.0                # frame matches: the column is used as given
    assert corrected(fake, rest_frame='barycentric') == [1.0, 1.0]
    fake.attrs['rest_frame'] = 'topocentric'  # frame differs: recomputed
    assert corrected(fake, rest_frame='barycentric') == list(np.round(hits['f_corrected'], 6))
    lsrk = add_rest_frame(_hits(), d, 'lsrk')
    assert corrected(hits, rest_frame='lsrk') == list(np.round(lsrk['f_corrected'], 6))
    with pytest.raises(ValueError, match='rest_frame'):
        corrected(hits, rest_frame='lsr')


def test_cli_rest_frame_options():
    from argparse import ArgumentParser
    from hyperseti.cli.findET import build_config, build_parser
    from hyperseti.io.hit_writers import add_rest_frame_args
    p = ArgumentParser()
    add_rest_frame_args(p)
    assert p.parse_args([]).rest_frame == 'barycentric'
    assert p.parse_args(['--rest-frame', 'topocentric']).rest_frame == 'topocentric'
    assert p.parse_args(['--restframe', 'topocentric']).rest_frame == 'topocentric'
    assert p.parse_args(['--no-barycentric']).rest_frame == 'topocentric'
    assert p.parse_args(['--rest-frame', 'lsrk']).rest_frame == 'lsrk'
    with pytest.raises(SystemExit):
        p.parse_args(['--rest-frame', 'geocentric'])
    assert build_config(build_parser().parse_args(['x.h5']))['output']['rest_frame'] == 'barycentric'
    cfg = build_config(build_parser().parse_args(['x.h5', '--rest-frame', 'topocentric']))
    assert cfg['output']['rest_frame'] == 'topocentric'


@needs_gpu
def test_f_corrected_through_outputs_and_clis(tmp_path):
    """On Voyager, f_corrected is in the hit table, survives the hit database, and the .dat files
    written by find_et, tsdat and hsconvert agree; --no-barycentric equals --rest-frame topocentric."""
    import hyperseti
    from hyperseti.cli.convert import cmd_tool as hsconvert
    from hyperseti.io.hit_db import HitDatabase
    from hyperseti.test_data import voyager_h5
    from hyperseti.cli.tsdat import cmd_tool as tsdat

    def dat_freqs(fn):
        rows = [line.split('\t') for line in open(fn) if not line.startswith('#')]
        return np.array([[float(r[3]), float(r[4])] for r in rows])

    cfg = {'dedoppler': {'max_dd': 4.0}, 'hitsearch': {'threshold': 20}}
    db = tmp_path / 'v.hitdb'
    with hyperseti.find_et(voyager_h5, cfg, filename_out=os.fspath(db)) as hb:
        hits = hb.hit_table
        hb.to_dat(tmp_path / 'browser.dat')
        hits.to_csv(tmp_path / 'v.csv', index=False)
    assert hits.attrs['rest_frame'] == 'barycentric'
    shift = (hits['f_corrected'] - hits['f_start']).to_numpy() * 1e6        # Hz
    assert np.all(np.abs(shift) > 1e5)                                      # ~ -14.7 km/s at 8.4 GHz
    with HitDatabase(db) as hdb:
        stored = hdb.get_obs(hdb.list_obs()[0])
    assert stored.attrs['rest_frame'] == 'barycentric'
    np.testing.assert_array_equal(np.sort(stored['f_corrected']), np.sort(hits['f_corrected']))

    ref = dat_freqs(tmp_path / 'browser.dat')
    np.testing.assert_allclose(ref[:, 1], np.round(hits['f_corrected'], 6), atol=1e-6)
    tsdat([os.fspath(tmp_path / 'v.csv'), voyager_h5, '-o', os.fspath(tmp_path / 'ts')])
    hsconvert([os.fspath(db), '-i', voyager_h5, '-t', 'dat', '-o', os.fspath(tmp_path / 'hc.dat')])
    for fn in (tmp_path / 'ts' / os.listdir(tmp_path / 'ts')[0], tmp_path / 'hc.dat'):
        np.testing.assert_array_equal(dat_freqs(fn), ref)
    tsdat([os.fspath(tmp_path / 'v.csv'), voyager_h5, '-o', os.fspath(tmp_path / 'old'), '--no-barycentric'])
    tsdat([os.fspath(tmp_path / 'v.csv'), voyager_h5, '-o', os.fspath(tmp_path / 'new'),
           '--rest-frame', 'topocentric'])
    old = dat_freqs(tmp_path / 'old' / os.listdir(tmp_path / 'old')[0])
    np.testing.assert_array_equal(old, dat_freqs(tmp_path / 'new' / os.listdir(tmp_path / 'new')[0]))
    np.testing.assert_array_equal(old[:, 0], old[:, 1])
