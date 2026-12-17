"""Resolve image centres and project station positions into UVW coordinates.

This module requires the casacore extra. Times are measured in MJD seconds.
"""

from functools import lru_cache

import numpy as np
from astropy import units
from astropy.coordinates import EarthLocation, SkyCoord, get_body, solar_system_ephemeris
from astropy.time import Time
from pyrap.measures import measures
from pyrap.quanta import quantity


@lru_cache(maxsize=64)
def observatory_position(name: str) -> tuple[float, float, float] | None:
    """Look up an observatory in the local CASA table.

    Args:
        name: Observatory name recognized by CASA.

    Returns:
        WGS84 latitude and longitude in radians followed by height in metres,
        or ``None`` if the lookup fails.
    """
    dm = measures()
    try:
        position = dm.observatory(name)
    except RuntimeError:  # Unknown observatory in this installation's table.
        return None
    geo = dm.measure(position, "WGS84")
    return geo["m1"]["value"], geo["m0"]["value"], geo["m2"]["value"]


# Based on
# https://github.com/tart-telescope/tart2ms/blob/master/tart2ms/fixvis.py
def synthesize_uvw(
    station_ecef,
    time,
    ant1,
    ant2,
    phase_ref,
    stopctr_units=["rad", "rad"],
    stopctr_epoch="j2000",
    time_tz="UTC",
    time_unit="s",
    posframe="ITRF",
    posunits=["m", "m", "m"],
    reference: tuple[float, float, float] | None = None,
):
    """Project antenna positions into the phase centre's UVW frame using CASA measures.

    Args:
        station_ecef: Earth-centred station coordinates of shape ``(nant, 3)``.
        time: One MJD timestamp in seconds per visibility row.
        ant1: First station index per row into ``station_ecef``.
        ant2: Second station index per row into ``station_ecef``.
        phase_ref: Right ascension and declination of the phase centre.
        stopctr_units: Angular units for the two phase centre coordinates.
        stopctr_epoch: CASA direction frame for the phase centre.
        time_tz: CASA epoch reference, normally UTC.
        time_unit: Initial epoch unit. Use seconds because each projection
            interprets the row timestamp in seconds.
        posframe: CASA frame for the station positions and offsets.
        posunits: Units for the three station coordinates.
        reference: WGS84 latitude and longitude in radians followed by height
            in metres. Defaults to the first station.

    Returns:
        UVW coordinates in metres of shape ``(nrow, 3)``, in input row
        order, with the second station subtracted from the first.

    Raises:
        AssertionError: If the timestamp and antenna index arrays differ in size.
    """
    assert time.size == ant1.size
    assert ant1.size == ant2.size
    unique_time = np.unique(time)

    nrow = ant1.size
    uvw_new = np.zeros((nrow, 3))

    dm = measures()
    epoch = dm.epoch(time_tz, quantity(unique_time[0], time_unit))
    refdir = dm.direction(
        stopctr_epoch, quantity(phase_ref[0], stopctr_units[0]), quantity(phase_ref[1], stopctr_units[1])
    )
    if reference is None:
        obs = dm.position(posframe, *(quantity(x, unit) for x, unit in zip(station_ecef[0], posunits, strict=True)))
    else:
        lat, lon, height = reference
        obs = dm.position("WGS84", quantity(lon, "rad"), quantity(lat, "rad"), quantity(height, "m"))

    # The frame is at the observatory. Any common origin cancels from the
    # baselines, so project short station offsets instead of geocentric vectors.
    offsets = (station_ecef - station_ecef[0]).T
    baselines = dm.baseline(posframe, *(quantity(x, unit) for x, unit in zip(offsets, posunits, strict=True)))
    dm.do_frame(obs)
    dm.do_frame(refdir)
    dm.do_frame(epoch)
    for t in unique_time:
        epoch = dm.epoch(time_tz, quantity(t, "s"))
        dm.do_frame(epoch)

        station_uv = np.asarray(dm.to_uvw(baselines)["xyz"].get_value("m")).reshape(-1, 3)
        rows = np.where(time == t)[0]

        # MSv4 baseline indices already address station_ecef, including after baseline selection.
        uvw_new[rows] = station_uv[ant1[rows]] - station_uv[ant2[rows]]

    return uvw_new


# Pillaged from
# https://github.com/ratt-ru/solarkat/blob/main/solarkat-pipeline/find_sun_stimela.py
def resolve_target_radec(target, obs_time):
    """Resolve a fixed image centre or track a Solar System body from MeerKAT.

    Args:
        target: Fixed FK5 position in ``HH:MM:SS,DD:MM:SS`` format or a body
            name such as ``Moon``.
        obs_time: Observation time in MJD seconds, used only for named bodies.

    Returns:
        A triple of right ascension in radians, declination in radians and
        a boolean indicating whether the position is time-dependent.

    Raises:
        ValueError: If Astropy cannot parse the coordinates.
        KeyError: If the built-in ephemeris does not recognize the body.
    """
    parts = target.split(",")
    if len(parts) == 1:
        ra, dec = get_coordinates(obs_time, target=target)
        return ra, dec, True
    coord = SkyCoord(parts[0], parts[1], frame="fk5", unit=(units.hourangle, units.deg))
    # deg -> rad here and rad -> deg on the way out, so every consumer of this
    # reference goes through the same arithmetic (wiki design-decisions D36)
    return np.deg2rad(coord.ra.value), np.deg2rad(coord.dec.value), False


def get_coordinates(obs_time, obs_lat=-30.71323598930457, obs_lon=21.443001467965008, target="Sun"):
    """Find the apparent direction of a Solar System body at the observing site.

    Args:
        obs_time: UTC observation time in MJD seconds.
        obs_lat: Geodetic latitude in degrees north, defaulting to MeerKAT.
        obs_lon: Longitude in degrees east, defaulting to MeerKAT.
        target: Body name supported by Astropy's built-in ephemeris.

    Returns:
        Apparent GCRS right ascension and declination in radians for the
        specified site at zero ellipsoid height.

    Raises:
        ValueError: If the latitude falls outside the range of ±90 degrees.
        KeyError: If the built-in ephemeris does not recognize the body.
    """
    loc = EarthLocation.from_geodetic(lon=obs_lon, lat=obs_lat)
    t = Time(obs_time / 86400.0, format="mjd")  # factor converts Jsecs to Jdays 24 * 60**2
    with solar_system_ephemeris.set("builtin"):
        sun = get_body(target, t, loc)
        sun_ra = sun.ra.value
        sun_dec = sun.dec.value
    return np.deg2rad(sun_ra), np.deg2rad(sun_dec)
