"""Select a UVW synthesis convention from the recorded MS coordinates."""

import importlib.util
from dataclasses import dataclass
from logging import Logger

import numpy as np
import xarray as xr

from pfb_imaging.utils.coordinates import to_mjd_time
from pfb_imaging.utils.msv4 import wrapped_angle_diff


def same_phase_centre(a: np.ndarray, b: np.ndarray) -> bool:
    """Compare phase centres, wrapping right ascension at zero.

    Args:
        a: First RA and declination in radians.
        b: Second RA and declination in radians.

    Returns:
        True if both coordinates agree to within one nanoradian.
    """
    return bool(np.all(wrapped_angle_diff(a, b) <= 1e-9))


def baseline_antennas(node: xr.DataTree, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map both baseline coordinates into this partition's antenna table.

    Args:
        node: MSv4 partition with antenna names for both ends of each baseline.
        names: Unique antenna names in table order, including every baseline antenna.

    Returns:
        Two int32 index arrays in baseline order, one per end.
    """
    order = np.argsort(names)
    names = names[order]
    a1 = order[np.searchsorted(names, node.baseline_antenna1_name.values)].astype(np.int32)
    a2 = order[np.searchsorted(names, node.baseline_antenna2_name.values)].astype(np.int32)
    return a1, a2


Position = tuple[float, float, float]  # WGS84 latitude, longitude (rad), height (m)


def validate_uvw_engine(requested: str) -> None:
    """Reject unsupported engines even when rephasing is unnecessary.

    Args:
        requested: Engine name, one of ``auto``, ``katpoint`` or ``measures``.

    Raises:
        ValueError: The name is unknown.
    """
    if requested not in ("auto", "katpoint", "measures"):
        raise ValueError(f"Unknown --uvw-engine {requested!r}")


def _reference(engine: str, telescope: str) -> Position | None:
    """Resolve the writer's reference once on the driver, falling back to station zero."""
    if engine == "katpoint" and telescope.casefold() == "meerkat":
        # katdal's array_reference_antenna, as used by mvftoms and xarray-kat.
        return np.deg2rad(-(30 + 42 / 60 + 39.8 / 3600)), np.deg2rad(21 + 26 / 60 + 38 / 3600), 1086.6
    if telescope and importlib.util.find_spec("pyrap") is not None:
        try:
            # Deferred: a katpoint-only installation has no CASA observatory table.
            from pfb_imaging.utils.astrometry import observatory_position

            return observatory_position(telescope)
        except (ImportError, RuntimeError):
            if engine == "measures":
                raise
    return None


def _synthesize(
    engine: str,
    stations: np.ndarray,
    times: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    radec: np.ndarray,
    reference: Position | None = None,
) -> np.ndarray:
    """Row UVW in metres, with UTC Unix seconds at this interface."""
    if engine == "measures":
        # Deferred: measures is supplied by the optional python-casacore extra.
        from pfb_imaging.utils.astrometry import synthesize_uvw

        return synthesize_uvw(stations, to_mjd_time(times), a1, a2, radec, reference=reference)
    # Deferred: only UVW synthesis with katpoint needs its ephemeris runtime.
    import katpoint

    lat, lon, height = reference or katpoint.ecef_to_lla(*stations[0])
    reference = katpoint.Antenna("reference", lat, lon, height)
    enu = np.array(katpoint.ecef_to_enu(lat, lon, height, *stations.T)).T
    unique, inverse = np.unique(times, return_inverse=True)
    target = katpoint.construct_radec_target(*radec)
    basis = target.uvw_basis(unique, antenna=reference)
    # One projection per station/time; the CASA baseline order is station 1 minus station 2.
    if unique.size == times.size:
        # Validation of one baseline per time needs no time-by-station intermediate.
        return np.einsum("ijt,tj->ti", basis[:, :, inverse], enu[a1] - enu[a2])
    station_uvw = np.einsum("ijt,aj->tai", basis, enu)
    return station_uvw[inverse, a1] - station_uvw[inverse, a2]


@dataclass(frozen=True)
class UVWPlan:
    """Engine selected for one MS and whether it reproduced the recorded UVW."""

    # katpoint ships with [full]; measures needs the optional casacore extra
    engine: str = "katpoint"
    direct: bool = False
    reference: Position | None = None
    differential_times: tuple[float, ...] = ()
    sampled: bool = True

    def rephase(
        self,
        recorded: np.ndarray,
        stations: np.ndarray,
        times: np.ndarray,
        a1: np.ndarray,
        a2: np.ndarray,
        old_dir: np.ndarray,
        new_dir: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rotate a set of rows using the same frame as the preflight.

        Args:
            recorded: Original UVW in metres, one triple per row.
            stations: Antenna ITRF positions in metres.
            times: Row timestamps in Unix seconds.
            a1: First antenna index per row.
            a2: Second antenna index per row.
            old_dir: Original RA and Dec in radians.
            new_dir: Requested RA and Dec in radians.

        Returns:
            New UVW and a column of line-of-sight delay differences, both in metres.
        """
        new = _synthesize(self.engine, stations, times, a1, a2, new_dir, self.reference)
        if self.direct:
            # Preserve MS padding so the row filter can discard its missing baselines.
            new[~np.isfinite(recorded).all(axis=1)] = np.nan
            if self.differential_times:
                rows = np.isin(times, self.differential_times)
                if rows.any():
                    old = _synthesize(self.engine, stations, times[rows], a1[rows], a2[rows], old_dir, self.reference)
                    new[rows] = recorded[rows] + (new[rows] - old)
            return new, new[:, 2:] - recorded[:, 2:]
        delta = new - _synthesize(self.engine, stations, times, a1, a2, old_dir, self.reference)
        return recorded + delta, delta[:, 2:]


# Bound each metadata read to about 1.5 MiB of float64 UVW, or one timestamp
# when a single integration already contains more baselines than this.
_PROBE_ROWS = 65536


def _uvw_samples(uvw: xr.DataArray, cross: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Sample at most three usable timestamps and twelve baselines of spread lengths at each."""
    nt = uvw.sizes["time"]
    if nt == 0 or not np.any(cross):
        return None

    def sample(start: int, stop: int, max_times: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
        coord = uvw.isel(time=slice(start, stop)).values
        lengths = np.linalg.norm(coord, axis=-1)
        valid = cross & (lengths > 1) & np.isfinite(lengths)
        times = np.flatnonzero(valid.any(axis=1))
        picked = []
        for t in times[np.linspace(0, times.size - 1, min(times.size, max_times), dtype=int)]:
            baselines = np.flatnonzero(valid[t])
            by_length = baselines[np.argsort(lengths[t, baselines])]
            ib = by_length[np.linspace(0, by_length.size - 1, min(by_length.size, 12), dtype=int)]
            picked.append((start + t, ib, coord[t, ib]))
        return picked

    picks = []
    for t in np.unique(np.linspace(0, nt - 1, 3, dtype=int)):
        picks.extend(sample(t, t + 1, 1))
    if not picks and nt > 3:
        step = max(1, _PROBE_ROWS // cross.size)
        for start in range(0, nt, step):
            picks.extend(sample(start, min(nt, start + step), 3 - len(picks)))
            if len(picks) == 3:
                break
    if not picks:
        return None
    times, baselines, recorded = zip(*picks)
    return np.repeat(times, [b.size for b in baselines]), np.concatenate(baselines), np.concatenate(recorded)


def _centroids_at_time(node: xr.DataTree, tol: float = 1e-6) -> bool:
    """Whether every recorded row's TIME_CENTROID equals its nominal TIME.

    Direct mode synthesises at TIME. A row whose UVW was computed at a different
    centroid (time averaging over partly flagged data, say) would then carry a
    w error of order |b| * omega_earth * offset, which the differential form cancels.
    """
    if "TIME_CENTROID" not in node.ds:
        return True
    centroids = node.TIME_CENTROID.transpose("time", ...)
    step = max(1, _PROBE_ROWS // max(1, int(np.prod(centroids.shape[1:]))))
    for start in range(0, centroids.sizes["time"], step):
        block = centroids.isel(time=slice(start, start + step))
        actual = block.values
        nominal = block.time.values.reshape((-1,) + (1,) * (actual.ndim - 1))
        if np.any(np.isfinite(actual) & (np.abs(actual - nominal) > tol)):
            return False
    return True


@dataclass(frozen=True)
class UVWProbe:
    """Small, detached selection for a possible HCI mosaic after the MS is closed."""

    path: str
    telescope: str
    stations: np.ndarray
    times: np.ndarray
    a1: np.ndarray
    a2: np.ndarray
    recorded: np.ndarray
    centroids_ok: bool
    track: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None


def _track_samples(
    uvw: xr.DataArray, a1: np.ndarray, a2: np.ndarray, sampled: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Pick one long cross baseline per remaining time to detect katpoint basis jumps."""
    if uvw.sizes["time"] <= np.unique(sampled).size:
        return None
    step = max(1, _PROBE_ROWS // a1.size)
    blocks = []
    for start in range(0, uvw.sizes["time"], step):
        block = uvw.isel(time=slice(start, start + step))
        coord = block.values
        lengths = np.einsum("tbi,tbi->tb", coord, coord)
        lengths[~np.isfinite(lengths)] = 0
        lengths[:, a1 == a2] = 0
        ib = lengths.argmax(axis=1)
        it = np.flatnonzero((lengths[np.arange(ib.size), ib] > 1) & ~np.isin(start + np.arange(ib.size), sampled))
        if it.size:
            blocks.append((block.time.values[it], a1[ib[it]], a2[ib[it]], coord[it, ib[it]]))
    if not blocks:
        return None
    return tuple(np.concatenate(parts) for parts in zip(*blocks, strict=True))


def uvw_probe_sample(node: xr.DataTree, uvw: xr.DataArray, *, defer: bool) -> UVWProbe | None:
    """Sample recorded baselines for UVW engine selection.

    Args:
        node: Live MSv4 partition with station positions and times.
        uvw: Recorded coordinates in metres, ordered by time, baseline and axis.
        defer: Collect centroid and track checks now if selection will happen
            after the tree closes. A live tree can defer them until a match.

    Returns:
        A detached probe or None if no usable cross baseline was found.
    """
    antennas = node["antenna_xds"]
    a1, a2 = baseline_antennas(node, antennas.antenna_name.values)
    sample = _uvw_samples(uvw, a1 != a2)
    if sample is None:
        return None
    it, ib, recorded = sample
    centroids_ok = not defer or _centroids_at_time(node)
    return UVWProbe(
        node.path,
        antennas.attrs.get("overall_telescope_name") or "",
        antennas.ANTENNA_POSITION.values,
        node.time.values[it],
        a1[ib],
        a2[ib],
        recorded,
        centroids_ok,
        _track_samples(uvw, a1, a2, it) if defer and centroids_ok else None,
    )


def _relative_error(predicted: np.ndarray, recorded: np.ndarray) -> np.ndarray:
    """Error in units of ten nanometres plus one part in 10^10 of baseline length."""
    return np.linalg.norm(predicted - recorded, axis=1) / (1e-8 + 1e-10 * np.linalg.norm(recorded, axis=1))


def choose_uvw_plan(
    node: xr.DataTree | UVWProbe | None,
    field_dir: np.ndarray,
    requested: str,
    previous: UVWPlan | None = None,
    *,
    uvw: xr.DataArray | None = None,
) -> UVWPlan:
    """Select an engine on the first usable partition and validate subsequent rotations.

    Args:
        node: Live partition or a detached mosaic probe (None for an empty sample).
        field_dir: Original RA and declination in radians.
        requested: User's engine selection.
        previous: Plan for earlier partitions in this MS.
        uvw: Already read coordinates for a live partition, if available.

    Returns:
        A provisional fallback until a sample is available, then one plan per MS.

    Raises:
        ImportError: Explicit measures was requested without casacore.
        ValueError: Invalid engine or no usable predictions.
    """
    if previous is not None and previous.sampled:
        if not previous.direct:
            return previous
        requested = previous.engine
    validate_uvw_engine(requested)
    engines = ["measures", "katpoint"] if requested == "auto" else [requested]
    if "measures" in engines and importlib.util.find_spec("pyrap") is None:
        if requested == "measures":
            raise ImportError("--uvw-engine measures needs python-casacore: install pfb-imaging[casacore]")
        engines.remove("measures")

    live = isinstance(node, xr.DataTree)
    if live:
        if uvw is None:
            uvw = node.UVW
        probe = uvw_probe_sample(node, uvw, defer=False)
    else:
        probe = node
    if probe is None:
        # Padding and autocorrelations supply no evidence about the writer.
        return previous or UVWPlan("katpoint" if requested == "auto" else requested, sampled=False)

    scores = {}
    references = {}
    for engine in engines:
        try:
            reference = previous.reference if previous and previous.sampled else _reference(engine, probe.telescope)
            synth = _synthesize(engine, probe.stations, probe.times, probe.a1, probe.a2, field_dir, reference)
        except (ImportError, RuntimeError, ValueError):
            if requested == "auto":
                continue
            raise
        error = _relative_error(synth, probe.recorded)
        if np.isfinite(error).all():
            scores[engine] = float(np.max(error))
            references[engine] = reference
    if not scores:
        raise ValueError(
            f"No usable --uvw-engine {requested} prediction on {probe.path}; check station positions and times"
        )
    best = min(scores, key=scores.get)
    reference = references[best]
    if scores[best] > 1 or not probe.centroids_ok or (live and not _centroids_at_time(node)):
        return UVWPlan(best, False, reference)

    # MSv2 timestamp quantisation can change katpoint's finite-difference basis
    # at isolated integrations. Keep the fast direct path everywhere else.
    exceptions = previous.differential_times if previous else ()
    if best == "katpoint":
        track = probe.track
        if live and uvw.sizes["time"] > 3:
            a1, a2 = baseline_antennas(node, node["antenna_xds"].antenna_name.values)
            track = _track_samples(uvw, a1, a2, np.flatnonzero(np.isin(node.time.values, probe.times)))
        if track is not None:
            times, a1, a2, recorded = track
            predicted = _synthesize(best, probe.stations, times, a1, a2, field_dir, reference)
            bad = times[~(_relative_error(predicted, recorded) <= 1)]
            if bad.size:
                exceptions = tuple(sorted(set(exceptions).union(bad.tolist())))
                if len(exceptions) > 64:  # bound the plan shipped with every task
                    return UVWPlan(best, False, reference)
    return UVWPlan(best, True, reference, exceptions)


def log_uvw_plans(log: Logger, ms: list[str], plans: dict[int, UVWPlan]) -> None:
    """Log the UVW engine choice once per distinct plan, naming MSs only for short lists.

    Args:
        log: Destination for the preflight summary.
        ms: Measurement set names in input order.
        plans: Plans keyed by zero-based index into ``ms``.
    """
    by_plan = {}
    for ims, plan in sorted(plans.items()):
        key = (plan.engine, plan.direct, bool(plan.differential_times), plan.sampled)
        by_plan.setdefault(key, []).append(ms[ims])
    for (engine, direct, mixed, sampled), names in by_plan.items():
        where = ", ".join(names) if len(names) <= 8 else f"{len(names)} measurement sets"
        mode = "direct" if direct else "differential"
        if mixed:
            mode = "direct with differential corrections"
        if not sampled:
            mode = "differential, no usable baselines"
        log.info(f"UVW preflight {engine} ({mode}): {where}")
