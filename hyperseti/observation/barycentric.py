""" Barycentric frequency correction for an observation, computed offline with astropy

A narrowband signal from a transmitter at rest relative to the solar system barycentre
(SSB) is Doppler shifted by the telescope's motion: Earth's orbit (up to ~30 km/s) and
rotation (up to ~0.46 km/s). The barycentric frequency is the frequency an observer at
rest at the SSB would measure.

Sign convention
---------------
astropy's ``SkyCoord.radial_velocity_correction('barycentric', obstime, location)``
returns v_corr, the velocity to *add* to a measured radial velocity (positive =
receding) to refer it to the barycentre. It is computed as (Wright & Eastman 2014,
eq. 28, optical convention)

    1 + v_corr / c = gamma_obs * (1 + beta_obs . n) / (1 + gravitational redshift term)

where beta_obs is the observer's barycentric velocity / c and n the unit vector to the
source. v_corr > 0 when the telescope moves *towards* the source, which blueshifts it:
the topocentric frequency is too high. The frequencies are related by

    f_topo = f_bary * (1 + v_corr / c)
    f_bary = f_topo / (1 + v_corr / c)  ~=  f_topo * (1 - v_corr / c)   (first order)

This module applies the exact quotient. The first-order form differs from it by
(v_corr / c)^2 ~ 1e-8 of the frequency, i.e. ~14 Hz at 1.4 GHz for v_corr = 30 km/s,
which is several fine channels, so it is not used.

Approximations
--------------
* One correction is computed for the whole observation, at the midpoint
  (tstart + N_time * tsamp / 2). It changes by up to ~0.1 Hz/s * (f / 1 GHz) during an
  observation, mostly from Earth's rotation; that change is part of the measured drift
  rate, which is not corrected.
* The source is assumed to be at infinite distance (no parallax) with no proper motion.
* Telescope positions below are geodetic (WGS84), good to ~100 m. A position error d
  changes v_corr by at most omega_earth * d = 0.07 m/s per km (0.34 Hz at 1.4 GHz),
  so ~100 m errors contribute < 0.05 Hz, far below a fine channel.

Offline operation
-----------------
Nothing here touches the network: IERS auto-download and remote data are disabled
for the duration of the calculation (the bundled IERS-B table is used, and times past
its end fall back to degraded UT1/polar motion, which changes v_corr by < 0.1 m/s),
and the solar system ephemeris is astropy's 'builtin' (ERFA epv00) model.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
from astropy import units as u
from astropy.constants import c as SPEED_OF_LIGHT
from astropy.coordinates import EarthLocation, SkyCoord, solar_system_ephemeris
from astropy.time import Time
from astropy.utils import iers
from astropy.utils import data as astropy_data
from astropy.utils.exceptions import AstropyWarning
from erfa import ErfaWarning

from ..utils.log import get_logger
from .telescopes import telescope_id as _telescope_id

if TYPE_CHECKING:
    import pandas as pd

    from ..core.data_array import DataArray

logger = get_logger('hyperseti.barycentric')

C_M_S = SPEED_OF_LIGHT.to('m/s').value

# Geodetic positions (east longitude deg, latitude deg, height m, name) for the real
# sites in telescopes.TELESCOPE_IDS, keyed by sigproc telescope ID.
# Sources: observatory documentation (NRAO, CSIRO, SARAO, NCRA, MPIfR, INAF, ASTRON,
# JBO, Nancay) and the astropy site registry. Horizontal positions are good to ~100 m
# (LOFAR: ~1 km, the core is several km across); heights to ~50 m.
TELESCOPE_LOCATIONS = {
    1:  (-66.752780,  18.344170,  497.0, 'Arecibo'),
    2:  ( 76.666700,  11.383300, 2150.0, 'Ooty Radio Telescope'),
    3:  (  2.197200,  47.371100,  150.0, 'Nancay Radio Telescope'),
    4:  (148.263510, -32.998406,  415.0, 'Parkes (Murriyang)'),
    5:  ( -2.307139,  53.236250,   77.0, 'Jodrell Bank (Lovell)'),
    6:  (-79.839835,  38.433121,  807.4, 'Green Bank Telescope'),
    7:  ( 74.049742,  19.096517,  650.0, 'GMRT (central square)'),
    8:  (  6.883611,  50.524722,  369.0, 'Effelsberg'),
    9:  (-121.470736, 40.817431,  986.0, 'Allen Telescope Array'),
    10: (  9.245000,  39.492778,  650.0, 'Sardinia Radio Telescope'),
    11: (  6.869700,  52.915300,   15.0, 'LOFAR core (superterp)'),
    12: (-107.618283, 34.078749, 2124.0, 'VLA'),
    64: ( 21.443889, -30.711056, 1035.0, 'MeerKAT (array reference)'),
}


class BarycentricUnavailable(ValueError):
    """ The barycentric correction cannot be computed (unknown sky position or telescope) """


def telescope_location(telescope: str | int) -> EarthLocation:
    """ EarthLocation of a telescope, from a sigproc telescope ID or name (e.g. 'GBT')

    Args:
        telescope (str or int): sigproc telescope ID, or a name known to
            telescopes.telescope_id (case, spaces, hyphens and underscores ignored).

    Returns:
        EarthLocation: geodetic site position from TELESCOPE_LOCATIONS.

    Raises:
        BarycentricUnavailable: telescope unknown, or not a real site (ID 0, 'fake')
    """
    try:
        tid = _telescope_id(telescope)
    except ValueError as e:
        raise BarycentricUnavailable(str(e)) from e
    if tid not in TELESCOPE_LOCATIONS:
        raise BarycentricUnavailable(
            f"No site position for telescope_id={tid} (known: {sorted(TELESCOPE_LOCATIONS)})")
    lon, lat, height, _ = TELESCOPE_LOCATIONS[tid]
    return EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, height * u.m)


def radial_velocity_correction(sky_coord: SkyCoord, obstime: Time, location: EarthLocation) -> u.Quantity:
    """ astropy's barycentric radial velocity correction, guaranteed not to use the network

    Args:
        sky_coord (SkyCoord): source position.
        obstime (Time): time of the correction.
        location (EarthLocation): telescope position.

    Returns:
        v_corr (Quantity, m/s): positive when the telescope moves towards the source
    """
    with iers.conf.set_temp('auto_download', False), \
            iers.conf.set_temp('iers_degraded_accuracy', 'ignore'), \
            astropy_data.conf.set_temp('allow_internet', False), \
            solar_system_ephemeris.set('builtin'), \
            warnings.catch_warnings():
        # Times past the bundled IERS-B table / leap-second list: UT1 and polar motion are
        # extrapolated, which changes v_corr by < 0.1 m/s
        warnings.simplefilter('ignore', iers.IERSWarning)
        warnings.simplefilter('ignore', AstropyWarning)
        warnings.simplefilter('ignore', ErfaWarning)
        v = SkyCoord(sky_coord).radial_velocity_correction('barycentric', obstime=obstime,
                                                           location=location)
    return v.to('m/s')


def obs_midpoint(data_array: DataArray) -> Time:
    """ Time at the middle of an observation: tstart + N_time * tsamp / 2

    Args:
        data_array (DataArray): observation with a ``time`` dimension (or
            ``attrs['time_start']`` and ``attrs['integration_time']``).

    Returns:
        Time: midpoint time.

    Raises:
        BarycentricUnavailable: If the observation midpoint cannot be determined.
    """
    if 'time' in data_array.dims:
        n_time = data_array.shape[data_array.dims.index('time')]
        return data_array.time.time_start + 0.5 * n_time * data_array.time.step.to('s')
    attrs = data_array.attrs
    if 'time_start' in attrs and 'integration_time' in attrs:
        return attrs['time_start'] + 0.5 * attrs['integration_time'].to('s')
    raise BarycentricUnavailable("no observation time (missing 'time' axis or 'time_start'/'integration_time')")


def barycentric_velocity(data_array: DataArray | None = None, telescope: str | int | None = None,
                         sky_coord: SkyCoord | None = None, obstime: Time | None = None) -> u.Quantity:
    """ Barycentric velocity correction v_corr for an observation

    Args:
        data_array (DataArray): observation; supplies sky_coord, telescope_id and the
                                midpoint time unless given explicitly. May be None if
                                the other three arguments are all given.
        telescope (str or int): telescope name or sigproc ID (overrides attrs['telescope_id'])
        sky_coord (SkyCoord): source position (overrides attrs['sky_coord'])
        obstime (Time): time of the correction (overrides the observation midpoint)

    Returns:
        v_corr (Quantity, m/s)

    Raises:
        BarycentricUnavailable: sky position, telescope or time unknown
    """
    attrs = data_array.attrs if data_array is not None else {}
    if sky_coord is None:
        sky_coord = attrs.get('sky_coord', None)
    if sky_coord is None:
        raise BarycentricUnavailable("no source position (sky_coord / src_raj, src_dej)")
    if telescope is None:
        telescope = attrs.get('telescope_id', None)
    if telescope is None:
        raise BarycentricUnavailable("no telescope (telescope_id)")
    location = telescope_location(telescope)
    if obstime is None:
        if data_array is None:
            raise BarycentricUnavailable("no observation time")
        obstime = obs_midpoint(data_array)
    return radial_velocity_correction(sky_coord, obstime, location)


def barycentric_frequency(f_topo: float | np.ndarray | u.Quantity,
                          v_corr: u.Quantity | float) -> float | np.ndarray | u.Quantity:
    """ Barycentric frequency f_topo / (1 + v_corr / c)

    Args:
        f_topo (float, array or Quantity): topocentric frequency (any unit; returned in the same)
        v_corr (Quantity or float): velocity correction (Quantity, or float in m/s)

    Returns:
        float, array or Quantity: barycentric frequency, same type and unit as f_topo.
    """
    v = v_corr.to('m/s').value if isinstance(v_corr, u.Quantity) else float(v_corr)
    return f_topo / (1.0 + v / C_M_S)


def barycentric_factor(data_array: DataArray, telescope: str | int | None = None,
                       strict: bool = False) -> float | None:
    """ Multiplicative factor f_bary / f_topo = 1 / (1 + v_corr / c) for an observation

    Args:
        data_array (DataArray): observation (see barycentric_velocity)
        telescope (str or int): overrides attrs['telescope_id']
        strict (bool): raise BarycentricUnavailable instead of returning None

    Returns:
        factor (float), or None if the correction cannot be computed and strict is False

    Raises:
        BarycentricUnavailable: if strict is True and the correction cannot be computed.
    """
    try:
        v = barycentric_velocity(data_array, telescope=telescope)
    except BarycentricUnavailable:
        if strict:
            raise
        return None
    return float(barycentric_frequency(1.0, v))


# --- Rest frames -----------------------------------------------------------------
# Frames a hit's frequency can be referred to (``output.rest_frame``). To add one, give
# rest_frame_velocity a branch that returns its v_corr (same sign convention as above).
#
# LSRK, the kinematic local standard of rest (astropy.coordinates.LSRK; Gordon 1975):
# the barycentre moves at 20 km/s towards RA 18h, Dec +30 deg (B1900) relative to it.
# An object at rest at the barycentre, in direction n, recedes from the LSRK at
# v_off = n . V_bary,LSRK, which astropy gives as the LSRK radial velocity of a
# barycentric object with zero velocity. Referring f_bary to the LSRK is one more
# Doppler factor, so f_lsrk = f_topo / ((1 + v_bary / c) (1 + v_off / c)); v_corr for
# 'lsrk' is defined by 1 + v_corr / c = (1 + v_bary / c)(1 + v_off / c). Composing the
# factors rather than adding the velocities avoids an error of v_bary * v_off / c^2
# (~1e-8 of the frequency, ~10 Hz at 1.4 GHz).
REST_FRAMES = ('barycentric', 'lsrk', 'topocentric')


def lsrk_offset_velocity(sky_coord: SkyCoord) -> u.Quantity:
    """ Radial velocity, relative to the LSRK, of an object at rest at the barycentre

    Args:
        sky_coord (SkyCoord): source direction (any frame astropy can transform to ICRS).

    Returns:
        Quantity: v_off in m/s, positive when such an object recedes from the LSRK
        (+20 km/s towards the solar apex, -20 km/s away from it).
    """
    from astropy.coordinates import ICRS, LSRK
    icrs = sky_coord.transform_to(ICRS())
    c = SkyCoord(ra=icrs.ra, dec=icrs.dec, distance=1 * u.Mpc, pm_ra_cosdec=0 * u.mas / u.yr,
                 pm_dec=0 * u.mas / u.yr, radial_velocity=0 * u.km / u.s, frame='icrs')
    return c.transform_to(LSRK()).radial_velocity.to('m/s')


def check_rest_frame(frame: str) -> str:
    """ Return ``frame`` if it names a known rest frame

    Args:
        frame (str): 'barycentric', 'lsrk' or 'topocentric'.

    Returns:
        str: ``frame``.

    Raises:
        ValueError: if ``frame`` is not in REST_FRAMES.
    """
    if frame not in REST_FRAMES:
        raise ValueError(f"rest_frame must be one of {list(REST_FRAMES)}, got {frame!r}")
    return frame


def rest_frame_velocity(data_array: DataArray | None, frame: str = 'barycentric',
                        telescope: str | int | None = None) -> u.Quantity:
    """ Velocity correction v_corr that refers an observation's frequencies to ``frame``

    The corrected frequency is ``f_topo / (1 + v_corr / c)`` (see rest_frame_frequency).

    Args:
        data_array (DataArray): observation (see barycentric_velocity); unused for
            'topocentric'.
        frame (str): 'barycentric' (solar system barycentre), 'lsrk' (kinematic local
            standard of rest) or 'topocentric' (the telescope: no correction).
        telescope (str or int): telescope name or sigproc ID, overriding the file's.

    Returns:
        Quantity: v_corr in m/s (0 for 'topocentric'; for 'lsrk', the barycentric and
        LSRK Doppler factors combined, see the notes above REST_FRAMES).

    Raises:
        ValueError: unknown frame.
        BarycentricUnavailable: the correction needs a sky position, telescope or time
            that the observation does not have.
    """
    check_rest_frame(frame)
    if frame == 'topocentric':
        return 0.0 * u.m / u.s
    v_bary = barycentric_velocity(data_array, telescope=telescope)
    if frame == 'barycentric':
        return v_bary
    v_off = lsrk_offset_velocity(data_array.attrs['sky_coord'])
    factor = (1.0 + (v_bary / (C_M_S * u.m / u.s)).decompose().value) * \
             (1.0 + (v_off / (C_M_S * u.m / u.s)).decompose().value)
    return (factor - 1.0) * C_M_S * u.m / u.s


def rest_frame_frequency(f_topo: float | np.ndarray | u.Quantity,
                         v_corr: u.Quantity | float) -> float | np.ndarray | u.Quantity:
    """ Frequency in the rest frame of ``v_corr``: f_topo / (1 + v_corr / c)

    Args:
        f_topo (float, array or Quantity): topocentric frequency (any unit; returned in the same).
        v_corr (Quantity or float): velocity correction (Quantity, or float in m/s).

    Returns:
        float, array or Quantity: corrected frequency, same type and unit as f_topo.
    """
    return barycentric_frequency(f_topo, v_corr)


def add_rest_frame(hits: pd.DataFrame, data_array: DataArray, frame: str = 'barycentric',
                   telescope: str | int | None = None) -> pd.DataFrame:
    """ Add ``f_corrected``: each hit's ``f_start`` in the rest frame ``frame``

    One correction is computed for the observation midpoint (see the module notes);
    drift rates are not corrected. The frame actually applied, and v_corr, are stored in
    ``hits.attrs['rest_frame']`` and ``hits.attrs['v_corr']`` (m/s). If the barycentric
    correction cannot be computed (no sky position or unknown telescope, as for most
    simulated data), ``f_corrected`` equals ``f_start`` and ``attrs['rest_frame']`` is
    'topocentric'.

    Args:
        hits (pd.DataFrame): hit table with ``f_start`` (MHz); modified in place.
        data_array (DataArray): the searched observation.
        frame (str): 'barycentric', 'lsrk' or 'topocentric'.
        telescope (str or int): telescope name or sigproc ID, overriding the file's.

    Returns:
        pd.DataFrame: ``hits``, with ``f_corrected`` (float64, MHz) after ``f_start``.

    Raises:
        ValueError: unknown frame.
    """
    check_rest_frame(frame)
    try:
        v = rest_frame_velocity(data_array, frame, telescope=telescope)
        applied = frame
    except BarycentricUnavailable as e:
        logger.info(f"f_corrected equals f_start: no {frame} correction ({e})")
        v, applied = 0.0 * u.m / u.s, 'topocentric'
    f_start = hits['f_start'].to_numpy(dtype='float64')
    f_corr = rest_frame_frequency(f_start, v)
    if 'f_corrected' in hits.columns:
        hits['f_corrected'] = f_corr
    else:
        hits.insert(int(hits.columns.get_loc('f_start')) + 1, 'f_corrected', f_corr)
    hits.attrs['rest_frame'] = applied
    hits.attrs['v_corr'] = float(v.to('m/s').value)
    return hits
