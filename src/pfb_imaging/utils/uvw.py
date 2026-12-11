"""Select a UVW synthesis convention from the recorded MS coordinates."""

import importlib.util
from dataclasses import dataclass

import numpy as np
import xarray as xr

from pfb_imaging.utils.misc import to_mjd_time
from pfb_imaging.utils.msv4 import wrapped_angle_diff


def same_phase_centre(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two RA/Dec pairs coincide to the imaging tolerance of one nanoradian."""
    return bool(np.all(wrapped_angle_diff(a, b) <= 1e-9))


def baseline_antennas(node: xr.DataTree, names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map both baseline coordinates into this partition's antenna table."""
    order = np.argsort(names)
    names = names[order]
    a1 = order[np.searchsorted(names, node.baseline_antenna1_name.values)].astype(np.int32)
    a2 = order[np.searchsorted(names, node.baseline_antenna2_name.values)].astype(np.int32)
    return a1, a2


def _synthesize(
    engine: str, stations: np.ndarray, times: np.ndarray, a1: np.ndarray, a2: np.ndarray, radec: np.ndarray
) -> np.ndarray:
    """Row UVW in metres, with UTC Unix seconds at this interface."""
    if engine == "measures":
        # Deferred: measures is supplied by the optional python-casacore extra.
        from pfb_imaging.utils.astrometry import synthesize_uvw

        return synthesize_uvw(stations, to_mjd_time(times), a1, a2, radec)
    # Deferred: only UVW synthesis with katpoint needs its ephemeris runtime.
    import katpoint

    lat, lon, height = katpoint.ecef_to_lla(*stations[0])
    reference = katpoint.Antenna("reference", lat, lon, height)
    enu = np.array(katpoint.ecef_to_enu(lat, lon, height, *stations.T)).T
    unique, inverse = np.unique(times, return_inverse=True)
    target = katpoint.construct_radec_target(*radec)
    basis = target.uvw_basis(unique, antenna=reference)
    # One projection per station/time; the CASA baseline order is station 1 minus station 2.
    station_uvw = np.einsum("ijt,aj->tai", basis, enu)
    return station_uvw[inverse, a1] - station_uvw[inverse, a2]


@dataclass(frozen=True)
class UVWPlan:
    """Engine selected for one MS and whether it reproduced the recorded UVW."""

    # katpoint ships with [full]; measures needs the optional casacore extra
    engine: str = "katpoint"
    direct: bool = False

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
        """Return the new sampling coordinates and line-of-sight delay in metres."""
        new = _synthesize(self.engine, stations, times, a1, a2, new_dir)
        if self.direct:
            # Preserve MS padding so the row filter can discard its missing baselines.
            new[~np.isfinite(recorded).all(axis=1)] = np.nan
            return new, new[:, 2:] - recorded[:, 2:]
        delta = new - _synthesize(self.engine, stations, times, a1, a2, old_dir)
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


def choose_uvw_plan(
    node: xr.DataTree, field_dir: np.ndarray, requested: str, previous: UVWPlan | None = None
) -> UVWPlan:
    """Compare available engines on up to three times and twelve real baselines per time.

    Direct substitution requires agreement on every sampled row to one micrometre
    plus one part in 10^8 of its 3-D length, and every row's TIME_CENTROID to equal
    its TIME. Otherwise retain the recorded sampling and apply the best engine's
    old-to-new differential rotation. The first rephased partition selects the
    MS engine. Subsequent partitions can only downgrade its direct plan; once
    differential, later partitions need no metadata reads.
    """
    if previous is not None:
        if not previous.direct:
            return previous
        requested = previous.engine
    if requested not in ("auto", "katpoint", "measures"):
        raise ValueError(f"Unknown --uvw-engine {requested!r}")
    engines = ["measures", "katpoint"] if requested == "auto" else [requested]
    if "measures" in engines and importlib.util.find_spec("pyrap") is None:
        if requested == "measures":
            raise ImportError("--uvw-engine measures needs python-casacore: install pfb-imaging[casacore]")
        engines.remove("measures")

    antennas = node["antenna_xds"]
    a1, a2 = baseline_antennas(node, antennas.antenna_name.values)
    stations = antennas.ANTENNA_POSITION.values
    sample = _uvw_samples(node.UVW, a1 != a2)
    if sample is None:
        return UVWPlan("katpoint" if requested == "auto" else requested)
    it, ib, recorded = sample
    times = node.time.isel(time=it).values
    tolerances = 1e-6 + 1e-8 * np.linalg.norm(recorded, axis=1)
    scores = {}
    for engine in engines:
        try:
            synth = _synthesize(engine, stations, times, a1[ib], a2[ib], field_dir)
        except (ImportError, RuntimeError, ValueError):
            if requested == "auto":
                continue  # the other projection may still reproduce the measured coordinates
            raise
        error = np.linalg.norm(synth - recorded, axis=1)
        if np.isfinite(error).all():
            scores[engine] = float(np.max(error / tolerances))
    if not scores:
        raise ValueError(
            f"No usable --uvw-engine {requested} prediction on {node.path}; check station positions and times"
        )
    best = min(scores, key=scores.get)
    return UVWPlan(best, scores[best] <= 1 and _centroids_at_time(node))


def log_uvw_plans(log, ms: list[str], plans: dict) -> None:
    """Log the UVW engine choice once per distinct plan, naming MSs only for short lists."""
    by_plan = {}
    for ims, plan in sorted(plans.items()):
        by_plan.setdefault(plan, []).append(ms[ims])
    for plan, names in by_plan.items():
        where = ", ".join(names) if len(names) <= 8 else f"{len(names)} measurement sets"
        log.info(f"UVW preflight {plan}: {where}")
