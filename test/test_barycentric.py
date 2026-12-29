""" Tests for hyperseti.observation.barycentric (CPU only, no network) """
import socket

import numpy as np
import pytest
from astropy import units as u
from astropy.constants import c
from astropy.coordinates import SkyCoord, get_body_barycentric_posvel, solar_system_ephemeris
from astropy.time import Time

from hyperseti.core.data_array import from_metadata
from hyperseti.observation.barycentric import (TELESCOPE_LOCATIONS, BarycentricUnavailable, telescope_location,
                                               radial_velocity_correction, barycentric_velocity, barycentric_frequency,
                                               barycentric_factor, obs_midpoint)
from hyperseti.observation.telescopes import TELESCOPE_IDS

GBT = telescope_location('GBT')
T_OBS = Time('2020-07-16T22:13:00', scale='utc')


@pytest.fixture
def no_network(monkeypatch):
    """ Fail any attempt to open a network connection """
    def _refuse(*args, **kwargs):
        raise RuntimeError("network access attempted")
    monkeypatch.setattr(socket.socket, 'connect', _refuse)
    monkeypatch.setattr(socket, 'create_connection', _refuse)


def _observer_velocity(t, loc):
    """ Barycentric velocity of a telescope, from astropy ephemeris + GCRS velocity """
    with solar_system_ephemeris.set('builtin'):
        _, v_earth = get_body_barycentric_posvel('earth', t)
    _, v_site = loc.get_gcrs_posvel(t)
    return (v_earth + v_site).xyz.to('m/s').value


def _direction(vec):
    """ ICRS SkyCoord (no distance) pointing along a Cartesian vector """
    x, y, z = vec / np.linalg.norm(vec)
    return SkyCoord(np.arctan2(y, x) * u.rad, np.arcsin(z) * u.rad, frame='icrs')


def _array(sky_coord=None, telescope_id=6, n_time=16, tsamp=18.0):
    md = {'frequency_start': 1400.0 * u.MHz, 'frequency_step': 2.79 * u.Hz,
          'time_start': T_OBS, 'time_step': tsamp * u.s, 'dims': ('time', 'beam_id', 'frequency')}
    d = from_metadata(np.zeros((n_time, 1, 64), dtype='float32'), md)
    if sky_coord is not None:
        d.attrs['sky_coord'] = sky_coord
    if telescope_id is not None:
        d.attrs['telescope_id'] = telescope_id
    return d


def test_all_real_sigproc_sites_have_locations():
    for name, tid in TELESCOPE_IDS.items():
        if tid == 0:
            with pytest.raises(BarycentricUnavailable):
                telescope_location(tid)
            continue
        loc = telescope_location(name)
        lon, lat, h, _ = TELESCOPE_LOCATIONS[tid]
        assert np.isclose(loc.lat.deg, lat) and np.isclose(loc.lon.deg, lon)
        assert 0 <= h < 3000
    # GBT: NRAO position 38d25m59.236s N, 79d50m23.406s W
    assert abs(GBT.lat.deg - (38 + 25 / 60 + 59.236 / 3600)) < 1e-5
    assert abs(GBT.lon.deg + (79 + 50 / 60 + 23.406 / 3600)) < 1e-5
    with pytest.raises(BarycentricUnavailable):
        telescope_location('not_a_telescope')
    with pytest.raises(BarycentricUnavailable):
        telescope_location(99)


def test_velocity_matches_independent_projection(no_network):
    """ v_corr ~ (observer barycentric velocity) . (unit vector to source) """
    v_obs = _observer_velocity(T_OBS, GBT)
    for ra, dec in [(0, 0), (90, 30), (200, -45), (300, 80)]:
        sc = SkyCoord(ra * u.deg, dec * u.deg)
        n_hat = sc.icrs.cartesian.xyz.value
        expected = float(np.dot(v_obs, n_hat))
        got = radial_velocity_correction(sc, T_OBS, GBT).to('m/s').value
        # Differences: time dilation (~beta^2/2 c ~ 1.5 m/s) and gravitational redshift (~3 m/s)
        assert abs(got - expected) < 10.0, (ra, dec, got, expected)


def test_sign_convention_apex_antapex(no_network):
    """ Moving towards the source: v_corr > 0, source blueshifted, so f_bary < f_topo """
    v_obs = _observer_velocity(T_OBS, GBT)
    apex, antapex = _direction(v_obs), _direction(-v_obs)
    speed = np.linalg.norm(v_obs)
    v_apex = radial_velocity_correction(apex, T_OBS, GBT).to('m/s').value
    v_anti = radial_velocity_correction(antapex, T_OBS, GBT).to('m/s').value
    assert 28e3 < speed < 32e3
    assert abs(v_apex - speed) < 10.0 and abs(v_anti + speed) < 10.0

    f_topo = 1420.405751768                                   # MHz
    f_apex = barycentric_frequency(f_topo, v_apex * u.m / u.s)
    f_anti = barycentric_frequency(f_topo, v_anti * u.m / u.s)
    assert f_apex < f_topo < f_anti
    # Hand calculation: f_bary = f_topo / (1 + v/c) ~ f_topo (1 - v/c) to first order
    beta = v_apex / c.to('m/s').value
    assert np.isclose(f_apex, f_topo / (1 + beta), rtol=0, atol=1e-12)
    assert abs(f_apex - f_topo * (1 - beta)) < 2 * beta ** 2 * f_topo
    assert abs(f_apex - f_topo * (1 - beta)) > 0.5 * beta ** 2 * f_topo     # second order is real


def test_observation_correction_and_midpoint(no_network):
    sc = SkyCoord('17h10m00s', '+12d10m00s')
    d = _array(sky_coord=sc, n_time=16, tsamp=18.0)
    t_mid = obs_midpoint(d)
    assert abs((t_mid - T_OBS).to('s').value - 8 * 18.0) < 1e-6
    v = barycentric_velocity(d)
    assert np.isclose(v.to('m/s').value, radial_velocity_correction(sc, t_mid, GBT).to('m/s').value)
    fac = barycentric_factor(d)
    assert np.isclose(fac, 1 / (1 + v.to('m/s').value / c.to('m/s').value), rtol=1e-15)
    # Telescope can be overridden by name; a different site changes v_corr by < 1 km/s
    v_pks = barycentric_velocity(d, telescope='parkes')
    assert 0 < abs((v - v_pks).to('m/s').value) < 1000
    # A date after the bundled IERS tables still works offline
    v_future = barycentric_velocity(d, obstime=Time('2031-03-01T00:00:00'))
    assert abs(v_future.to('km/s').value) < 35


def test_unavailable(no_network):
    sc = SkyCoord('17h10m00s', '+12d10m00s')
    assert barycentric_factor(_array(sky_coord=None)) is None
    assert barycentric_factor(_array(sky_coord=sc, telescope_id=None)) is None
    assert barycentric_factor(_array(sky_coord=sc, telescope_id=0)) is None
    with pytest.raises(BarycentricUnavailable, match='source position'):
        barycentric_factor(_array(sky_coord=None), strict=True)
    with pytest.raises(BarycentricUnavailable, match='telescope'):
        barycentric_velocity(_array(sky_coord=sc, telescope_id=None))


@pytest.mark.parametrize('value', ['6', ' 6 ', 6, 6.0, np.float64(6), np.int32(6), 'GBT'])
def test_telescope_id_forms(value):
    from hyperseti.observation.telescopes import telescope_id

    assert telescope_id(value) == 6


@pytest.mark.parametrize('value', [6.5, float('nan'), 'nowhere', ''])
def test_telescope_id_rejects(value):
    from hyperseti.observation.telescopes import telescope_id

    with pytest.raises(ValueError, match='Unknown telescope'):
        telescope_id(value)


def test_barycentric_correction_with_numeric_string_telescope():
    from hyperseti.injection import make_background

    bg = make_background(n_chan=16, seed=0)
    bg.attrs['sky_coord'] = SkyCoord('17h12m40s', '+12d24m13s')
    factor = barycentric_factor(bg, telescope='6')
    assert factor is not None and factor == barycentric_factor(bg, telescope='GBT')
