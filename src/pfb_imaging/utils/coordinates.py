"""Sky directions, tangent-plane offsets and time conversions for imaging.

The imager stores Unix seconds. High-cadence cubes and Solar System
ephemerides use modified Julian date (MJD) seconds. Sky coordinates are
right ascension and declination in radians unless stated otherwise.
"""

from collections.abc import Sequence

import numpy as np

MJD_UNIX_OFFSET = 3506716800.0


def to_unix_time(times: float | np.ndarray) -> float | np.ndarray:
    """Convert MJD seconds to Unix seconds.

    Args:
        times: Scalar or array of MJD seconds.

    Returns:
        Seconds since the Unix epoch, with the input shape.
    """
    return times - MJD_UNIX_OFFSET


def to_mjd_time(times: float | np.ndarray) -> float | np.ndarray:
    """Convert Unix seconds to MJD seconds.

    Args:
        times: Scalar or array of Unix seconds.

    Returns:
        Seconds since the MJD epoch, with the input shape.
    """
    return times + MJD_UNIX_OFFSET


def radec_to_lm(radec: Sequence[float] | np.ndarray, radec0: Sequence[float] | np.ndarray) -> np.ndarray:
    """Direction cosines of ``radec`` w.r.t. the tangent point ``radec0``.

    Pure-numpy equivalent of ``africanus.coordinates.radec_to_lm``. ``l``
    increases towards increasing RA (East), ``m`` towards increasing Dec
    (North).

    Args:
        radec: (ra, dec) of the direction, radians.
        radec0: (ra, dec) of the tangent point, radians.

    Returns:
        A pair of dimensionless direction cosines ``(l, m)``.
    """
    ra, dec = radec
    ra0, dec0 = radec0
    dra = ra - ra0
    ell = np.cos(dec) * np.sin(dra)
    emm = np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(dra)
    return np.array([ell, emm])


def radec_barycentre(radecs: np.ndarray) -> np.ndarray:
    """Spherical mean of pointing directions (the mosaic default centre).

    Args:
        radecs: (n, 2) array of (ra, dec) in radians.

    Returns:
        ``np.ndarray`` (2,) with (ra, dec) in radians, RA wrapped to [0, 2pi).
    """
    radecs = np.atleast_2d(radecs)
    x = np.cos(radecs[:, 1]) * np.cos(radecs[:, 0])
    y = np.cos(radecs[:, 1]) * np.sin(radecs[:, 0])
    z = np.sin(radecs[:, 1])
    xm, ym, zm = x.mean(), y.mean(), z.mean()
    ra = np.arctan2(ym, xm) % (2 * np.pi)
    # (-eps) % (2*pi) rounds to exactly 2*pi in float64, violating [0, 2pi); snap the seam
    if ra >= 2 * np.pi - 1e-10:
        ra = 0.0
    dec = np.arctan2(zm, np.hypot(xm, ym))
    return np.array([ra, dec])


def parse_sky_coords(coord_str: str) -> np.ndarray:
    """Parse ``'HH:MM:SS,DD:MM:SS'`` (fk5) into (ra, dec) radians.

    Args:
        coord_str: Right ascension in hours and declination in degrees,
            separated by a single comma.

    Returns:
        A two-element array of right ascension and declination in radians.

    Raises:
        ValueError: If the string does not contain exactly two valid coordinates.
    """
    # deferred: heavy astropy.coordinates import on a rarely-taken parse path
    from astropy import units
    from astropy.coordinates import SkyCoord

    if coord_str.count(",") != 1:
        raise ValueError(f"Expected sky coordinates 'HH:MM:SS,DD:MM:SS', got {coord_str!r}")
    ra_str, dec_str = coord_str.split(",")
    c = SkyCoord(ra_str, dec_str, frame="fk5", unit=(units.hourangle, units.deg))
    return np.array([np.deg2rad(c.ra.value), np.deg2rad(c.dec.value)])


def resolve_target_radec(target: str, obs_time: float) -> tuple[float, float, bool]:
    """Resolve a fixed coordinate pair or moving target at the observation time.

    Args:
        target: FK5 position such as ``12:00:00,-30:00:00`` or a Solar System
            body name such as ``Sun``, observed from MeerKAT.
        obs_time: Observation time in MJD seconds, used only for moving targets.

    Returns:
        Right ascension and declination in radians followed by a flag
        indicating whether the position varies with time.

    Raises:
        ValueError: If a coordinate pair is malformed.
        KeyError: If the built-in ephemeris does not recognize the body.
        ImportError: If a named target requires the missing casacore extra.
    """
    if "," in target:
        ra, dec = parse_sky_coords(target)
        return ra, dec, False

    # Deferred because only named targets need the optional casacore runtime.
    from pfb_imaging.utils.astrometry import get_coordinates

    ra, dec = get_coordinates(obs_time, target=target)
    return ra, dec, True


def target_offset(target: str | None, grid_radec: np.ndarray, unix_time: float) -> tuple[float, float]:
    """Project an imager target onto the grid's tangent plane.

    Args:
        target: Fixed coordinates or body name accepted by :func:`resolve_target_radec`.
            None keeps the image centred on the tangent point.
        grid_radec: Right ascension and declination of the tangent point in radians.
        unix_time: Observation time in Unix seconds.

    Returns:
        Eastward and northward direction cosines of the image centre.

    Raises:
        ValueError: If a coordinate pair is malformed.
        KeyError: If the built-in ephemeris does not recognize the body.
        ImportError: If a named target requires the missing casacore extra.
    """
    if target is None:
        return 0.0, 0.0
    ra, dec, _ = resolve_target_radec(target, to_mjd_time(unix_time))
    ell, emm = radec_to_lm((ra, dec), grid_radec)
    return float(ell), float(emm)
