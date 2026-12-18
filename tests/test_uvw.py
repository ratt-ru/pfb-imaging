"""UVW synthesis and rephasing conventions."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import katpoint
import numpy as np
import pytest
import xarray as xr
from astropy import units as u
from astropy.coordinates import EarthLocation, angular_separation, get_body
from astropy.time import Time
from astropy.utils import iers

from pfb_imaging.utils import uvw as uvw_module
from pfb_imaging.utils.msv4 import get_engine, select_vis_nodes
from pfb_imaging.utils.uvw import UVWPlan, baseline_antennas, choose_uvw_plan


def test_moon_direction_from_meerkat(needs_measures: None) -> None:
    """Lunar parallax makes a latitude/longitude swap visible at the degree scale."""
    # Deferred: astrometry imports the optional measures runtime.
    from pfb_imaging.utils.astrometry import get_coordinates

    site = EarthLocation(lon=21.443001467965008 * u.deg, lat=-30.71323598930457 * u.deg)
    time = Time(60000.5, format="mjd", scale="utc")
    with iers.conf.set_temp("auto_download", False):
        moon = get_body("moon", time, site, ephemeris="builtin")
        ra, dec = get_coordinates(time.mjd * 86400, target="moon")
    assert angular_separation(ra * u.rad, dec * u.rad, moon.ra, moon.dec) < 1 * u.arcsec


def test_measures_uses_absolute_station_indices(needs_measures: None) -> None:
    # Deferred: this test exercises the optional measures runtime.
    from pfb_imaging.utils.astrometry import synthesize_uvw

    stations = np.array(
        [
            [5109360.0, 2006852.0, -3238948.0],
            [5109460.0, 2006652.0, -3238900.0],
            [5109420.0, 2006800.0, -3238913.0],
            [5109490.0, 2006900.0, -3238999.0],
        ]
    )
    a1 = np.array([0, 1, 2, 3])
    a2 = np.array([2, 0, 1, 2])
    times = np.full(4, 5e9)
    phase = np.array([1.0, -0.5])
    full = synthesize_uvw(stations, times, a1, a2, phase)
    rows = [3, 2]
    np.testing.assert_allclose(synthesize_uvw(stations, times[rows], a1[rows], a2[rows], phase), full[rows])


@pytest.mark.parametrize("ntime", [1, 3])
def test_auto_katpoint_matches_independent_station_uvw_and_unix_time(
    ms_name: str, monkeypatch: pytest.MonkeyPatch, ntime: int
) -> None:
    # Use the public Target.uvw interface as an independent oracle for the
    # vectorised UVW basis in the worker, and remove measures from the choices.
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "pyrap" else real(name))
    with xr.open_datatree(ms_name, **get_engine(ms_name)) as dt:
        sel = select_vis_nodes(dt)[0]
        node = dt[sel.path].isel(time=slice(0, ntime), baseline_id=[20, 1, 9, 0])
        a1, a2 = baseline_antennas(node, node["antenna_xds"].antenna_name.values)
        times = node.time.values
        pos = node["antenna_xds"].ANTENNA_POSITION.values
        antennas = [katpoint.Antenna(str(i), *katpoint.ecef_to_lla(*p)) for i, p in enumerate(pos)]
        old = sel.field_radec
        new = old + np.array([0.01, -0.005])

        def oracle(radec):
            target = katpoint.construct_radec_target(*radec)
            uvw = []
            for t in times:
                station = np.asarray(target.uvw(antennas, timestamp=t, antenna=antennas[0])).T
                uvw.append(station[a1] - station[a2])
            return np.asarray(uvw)

        recorded = oracle(old)
        node["UVW"] = node.UVW.copy(data=recorded)
        plan = choose_uvw_plan(node, old, "auto")
        assert plan == UVWPlan("katpoint", True)
        with pytest.raises(ImportError, match="casacore"):
            choose_uvw_plan(node, old, "measures")
        rows = recorded.reshape(-1, 3)
        args = pos, np.repeat(times, a1.size), np.tile(a1, times.size), np.tile(a2, times.size)
        rotated, dw = plan.rephase(rows, *args, old, new)
        np.testing.assert_allclose(rotated, oracle(new).reshape(-1, 3), atol=1e-6)
        back, undo = plan.rephase(rotated, *args, new, old)
        np.testing.assert_allclose(back, rows, atol=1e-6)
        np.testing.assert_allclose(dw + undo, 0, atol=1e-6)

        bias = np.array([0.02, -0.03, 0.07])
        node["UVW"] = node.UVW.copy(data=recorded + bias)
        fallback = choose_uvw_plan(node, old, "auto")
        assert fallback == UVWPlan("katpoint", False)
        rotated_fallback, delta = fallback.rephase(rows + bias, *args, old, new)
        np.testing.assert_allclose(rotated_fallback, rotated + bias, atol=1e-6)
        np.testing.assert_allclose(delta, dw, atol=1e-6)
        node["UVW"] = node.UVW.copy(data=np.zeros_like(recorded))
        assert not choose_uvw_plan(node, old, "auto").sampled

        # A row whose UVW belongs to a TIME_CENTROID off its TIME cannot be
        # resynthesised at TIME, so the exact match must fall back to differential.
        node["UVW"] = node.UVW.copy(data=recorded)
        assert choose_uvw_plan(node, old, "auto") == UVWPlan("katpoint", True)
        centroid = node.TIME_CENTROID.values.copy()
        centroid[-1, 0] += 10.0
        node["TIME_CENTROID"] = node.TIME_CENTROID.copy(data=centroid)
        assert choose_uvw_plan(node, old, "auto") == UVWPlan("katpoint", False)


def test_probe_finds_usable_timestamps_outside_the_spread_sample(ms_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "pyrap" else real(name))
    original = uvw_module._synthesize
    probed = []

    def spy(engine, stations, times, a1, a2, radec, reference=None):
        probed.append(np.unique(times))
        return original(engine, stations, times, a1, a2, radec, reference)

    monkeypatch.setattr(uvw_module, "_synthesize", spy)
    with xr.open_datatree(ms_name, **get_engine(ms_name)) as dt:
        sel = select_vis_nodes(dt)[0]
        node = dt[sel.path].isel(time=slice(0, 5))
        coord = node.UVW.values.copy()
        coord[[0, 2, 4]] = 0  # the three spread timestamps
        node["UVW"] = node.UVW.copy(data=coord)
        choose_uvw_plan(node, sel.field_radec, "auto")
        assert probed and set(probed[0]) <= set(node.time.values[[1, 3]])


def test_nonfinite_engine_prediction_cannot_win_auto(ms_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulate a broken measures result without requiring the optional runtime.
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "pyrap" else real(name))
    original = uvw_module._synthesize

    monkeypatch.setattr(uvw_module, "_reference", lambda *args: None)

    def invalid_measures(engine, stations, times, a1, a2, radec, reference=None):
        if engine == "measures":
            return np.full((times.size, 3), np.nan)
        return original(engine, stations, times, a1, a2, radec, reference)

    monkeypatch.setattr(uvw_module, "_synthesize", invalid_measures)
    with xr.open_datatree(ms_name, **get_engine(ms_name)) as tree:
        sel = select_vis_nodes(tree)[0]
        assert choose_uvw_plan(tree[sel.path], sel.field_radec, "auto").engine == "katpoint"
        with pytest.raises(ValueError, match="No usable"):
            choose_uvw_plan(tree[sel.path], sel.field_radec, "measures")


@pytest.mark.parametrize("unusable", ["measures", "katpoint"])
def test_auto_uses_the_working_engine_if_one_probe_fails(
    ms_name: str, monkeypatch: pytest.MonkeyPatch, unusable: str
) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "pyrap" else real(name))
    monkeypatch.setattr(uvw_module, "_reference", lambda *args: None)
    working = "katpoint" if unusable == "measures" else "measures"

    def predict(engine, stations, times, a1, a2, radec, reference=None):
        if engine == unusable:
            raise RuntimeError(f"{engine} could not project the station positions")
        return np.zeros((times.size, 3))

    monkeypatch.setattr(uvw_module, "_synthesize", predict)
    with xr.open_datatree(ms_name, **get_engine(ms_name)) as tree:
        sel = select_vis_nodes(tree)[0]
        plan = choose_uvw_plan(tree[sel.path], sel.field_radec, "auto")
        assert plan.engine == working and not plan.direct
        with pytest.raises(RuntimeError, match=unusable):
            choose_uvw_plan(tree[sel.path], sel.field_radec, unusable)


@pytest.mark.parametrize("offset_time", [None, 1, 99])
def test_sparse_probe_bounds_reads_and_checks_centroids_until_the_first_offset(
    monkeypatch: pytest.MonkeyPatch, offset_time: int | None
) -> None:
    nt, nb = 100, 24
    times = np.arange(nt, dtype=float)
    coord = np.zeros((nt, nb, 3))
    coord[[1, 2, 3, 80], :, 0] = 50  # the three spread probe timestamps contain no real rows
    centroid = np.broadcast_to(times[:, None], (nt, nb)).copy()
    centroid[0, 0] = np.nan  # padding has no centroid
    if offset_time is not None:
        centroid[offset_time, -1] += 10
    node = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                {"UVW": (("time", "bl", "xyz"), coord), "TIME_CENTROID": (("time", "bl"), centroid)},
                coords={
                    "time": times,
                    "baseline_antenna1_name": ("bl", ["A"] * nb),
                    "baseline_antenna2_name": ("bl", ["B"] * nb),
                },
            ),
            "antenna_xds": xr.Dataset(
                {"ANTENNA_POSITION": (("antenna", "xyz"), np.ones((2, 3)))},
                coords={"antenna_name": ("antenna", ["A", "B"])},
            ),
        }
    )
    monkeypatch.setattr(uvw_module, "_PROBE_ROWS", 4 * nb)
    blocks = {"UVW": [], "TIME_CENTROID": []}
    original = xr.DataArray.values

    def measure(block):
        if block.name in blocks:
            epochs = original.fget(block.time)
            blocks[block.name].extend(np.atleast_1d(epochs).tolist())
            assert epochs.size <= 4, f"{block.name} materialised {epochs.size} timestamps"
        return original.fget(block)

    monkeypatch.setattr(xr.DataArray, "values", property(measure))
    predictions = []

    def synth(engine, stations, times, a1, a2, direction, reference=None):
        predictions.extend(times)
        return np.tile([50, 0, 0], (len(times), 1))

    monkeypatch.setattr(uvw_module, "_synthesize", synth)
    plan = choose_uvw_plan(node, np.array([0.0, 0.0]), "katpoint")
    assert plan == UVWPlan("katpoint", offset_time is None)
    sampled_times, per_time = np.unique(predictions, return_counts=True)
    np.testing.assert_array_equal(sampled_times[:3], [1, 2, 3])
    assert np.all(per_time[:3] == 12)
    if offset_time is None:
        assert sampled_times[-1] == 80 and per_time[-1] == 1
    else:
        assert len(blocks["UVW"]) <= 3 + 4
    end = 4 if offset_time == 1 else nt
    np.testing.assert_array_equal(blocks["TIME_CENTROID"], times[:end])


def test_measures_reproduces_vla_simulation_without_iers(ms_name: str, tmp_path: Path, needs_measures: None) -> None:
    """The simulator used the VLA frame without polar motion or UT1 corrections."""
    # Deferred: isolate casacore's process-global IERS configuration in a fresh interpreter.
    import casacore

    rc = tmp_path / "noiers.rc"
    data = Path(casacore.__file__).parent / "data"
    rc.write_text(f"measures.directory: {data}\nmeasures.measiers.b_notable: true\n")
    subprocess.run(
        [sys.executable, "-c", "import sys; from tests.test_uvw import _check_vla; _check_vla(sys.argv[1])", ms_name],
        env={**os.environ, "CASARCFILES": str(rc)},
        check=True,
    )


def _check_vla(ms: str) -> None:
    with xr.open_datatree(ms, **get_engine(ms)) as tree:
        sel = select_vis_nodes(tree)[0]
        node = tree[sel.path]
        old = sel.field_radec
        new = old + [0.02, -0.01]
        empty = node.isel(time=slice(0, 1)).copy()
        empty["UVW"] = xr.full_like(empty.UVW, np.nan)
        first = choose_uvw_plan(empty, old, "auto")
        assert not first.sampled
        plan = choose_uvw_plan(node, old, "auto", first)
        assert plan.engine == "measures" and plan.direct and plan.sampled, plan
        ant = node["antenna_xds"]
        a, b = baseline_antennas(node, ant.antenna_name.values)
        times = node.time.values
        args = (ant.ANTENNA_POSITION.values, np.repeat(times, a.size), np.tile(a, times.size), np.tile(b, times.size))
        rows = node.UVW.values.reshape(-1, 3)
        rotated, delay = plan.rephase(rows, *args, old, new)
        assert np.max(np.abs(delay)) > 1
        back, undo = plan.rephase(rotated, *args, new, old)
        np.testing.assert_allclose(back, rows, rtol=0, atol=1e-9)
        np.testing.assert_allclose(delay + undo, 0, rtol=0, atol=1e-9)


@pytest.mark.parametrize("deferred", [False, True])
def test_meerkat_array_reference_and_unsampled_basis_jump(
    ms_name: str, monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    """Reproduce xarray-kat's station projection, including a displaced station zero."""
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "pyrap" else real(name))
    with xr.open_datatree(ms_name, **get_engine(ms_name)) as dt:
        sel = select_vis_nodes(dt)[0]
        node = dt[sel.path].isel(time=slice(0, 5), baseline_id=[20, 1, 9, 0])
        ant = node["antenna_xds"]
        ant.attrs["overall_telescope_name"] = "MeerKat"
        a1, a2 = baseline_antennas(node, ant.antenna_name.values)
        times = node.time.values
        antennas = [
            katpoint.Antenna(f"m{i}, -30:42:39.8, 21:26:38.0, 1086.6, 13.5, {500 + i * 130} {1000 - i * 70} {i}")
            for i in range(ant.sizes["antenna_name"])
        ]
        pos = np.array([a.position_ecef for a in antennas])
        ant["ANTENNA_POSITION"] = ant.ANTENNA_POSITION.copy(data=pos)
        ref = antennas[0].array_reference_antenna()
        old = sel.field_radec
        new = old + [0.01, -0.005]

        def oracle(radec: np.ndarray) -> np.ndarray:
            station = np.asarray(katpoint.construct_radec_target(*radec).uvw(antennas, times, ref)).transpose(1, 2, 0)
            return station[:, a1] - station[:, a2]

        recorded = oracle(old)
        # The three spread times match. One other integration has a small frame offset.
        bias = np.array([0.003, -0.002, 0.0001])
        recorded[1] += bias
        node["UVW"] = node.UVW.copy(data=recorded)
        probe = uvw_module.uvw_probe_sample(node, node.UVW, defer=True) if deferred else node
        plan = choose_uvw_plan(probe, old, "auto")
        assert plan.engine == "katpoint" and plan.direct
        assert plan.differential_times == (times[1],)
        args = pos, np.repeat(times, a1.size), np.tile(a1, times.size), np.tile(a2, times.size)
        rows = recorded.reshape(-1, 3)
        rotated, delay = plan.rephase(rows, *args, old, new)
        expected = oracle(new)
        expected[1] += bias
        np.testing.assert_allclose(rotated, expected.reshape(-1, 3), rtol=0, atol=1e-8)
        back, undo = plan.rephase(rotated, *args, new, old)
        np.testing.assert_allclose(back, rows, rtol=0, atol=1e-8)
        np.testing.assert_allclose(delay + undo, 0, rtol=0, atol=1e-8)

        # Half a micrometre was accepted by the old threshold, even on short baselines.
        node["UVW"] = node.UVW.copy(data=recorded + 5e-7)
        assert not choose_uvw_plan(node, old, "auto").direct
