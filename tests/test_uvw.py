"""UVW synthesis and rephasing conventions."""

import importlib.util

import katpoint
import numpy as np
import pytest
import xarray as xr

from pfb_imaging.utils import uvw as uvw_module
from pfb_imaging.utils.msv4 import get_engine, select_vis_nodes
from pfb_imaging.utils.uvw import UVWPlan, baseline_antennas, choose_uvw_plan


def test_measures_uses_absolute_station_indices(needs_rephasing):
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
def test_auto_katpoint_matches_independent_station_uvw_and_unix_time(ms_name, monkeypatch, ntime):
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
        assert choose_uvw_plan(node, old, "auto") == fallback

        # A row whose UVW belongs to a TIME_CENTROID off its TIME cannot be
        # resynthesised at TIME, so the exact match must fall back to differential.
        node["UVW"] = node.UVW.copy(data=recorded)
        assert choose_uvw_plan(node, old, "auto") == UVWPlan("katpoint", True)
        centroid = node.TIME_CENTROID.values.copy()
        centroid[-1, 0] += 10.0
        node["TIME_CENTROID"] = node.TIME_CENTROID.copy(data=centroid)
        assert choose_uvw_plan(node, old, "auto") == UVWPlan("katpoint", False)


def test_probe_samples_every_timestamp_when_the_spread_ones_are_unusable(ms_name, monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "pyrap" else real(name))
    original = uvw_module._synthesize
    probed = []

    def spy(engine, stations, times, a1, a2, radec):
        probed.append(np.unique(times))
        return original(engine, stations, times, a1, a2, radec)

    monkeypatch.setattr(uvw_module, "_synthesize", spy)
    with xr.open_datatree(ms_name, **get_engine(ms_name)) as dt:
        sel = select_vis_nodes(dt)[0]
        node = dt[sel.path].isel(time=slice(0, 5))
        coord = node.UVW.values.copy()
        coord[[0, 2, 4]] = 0  # the three spread timestamps
        node["UVW"] = node.UVW.copy(data=coord)
        choose_uvw_plan(node, sel.field_radec, "auto")
        assert probed and set(probed[0]) <= set(node.time.values[[1, 3]])


def test_nonfinite_engine_prediction_cannot_win_auto(ms_name, monkeypatch):
    # Simulate a broken measures result without requiring the optional runtime.
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "pyrap" else real(name))
    original = uvw_module._synthesize

    def invalid_measures(engine, stations, times, a1, a2, radec):
        if engine == "measures":
            return np.full((times.size, 3), np.nan)
        return original(engine, stations, times, a1, a2, radec)

    monkeypatch.setattr(uvw_module, "_synthesize", invalid_measures)
    with xr.open_datatree(ms_name, **get_engine(ms_name)) as tree:
        sel = select_vis_nodes(tree)[0]
        assert choose_uvw_plan(tree[sel.path], sel.field_radec, "auto").engine == "katpoint"
        with pytest.raises(ValueError, match="No usable"):
            choose_uvw_plan(tree[sel.path], sel.field_radec, "measures")


@pytest.mark.parametrize("unusable", ["measures", "katpoint"])
def test_auto_uses_the_working_engine_if_one_probe_fails(ms_name, monkeypatch, unusable: str) -> None:
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "pyrap" else real(name))
    working = "katpoint" if unusable == "measures" else "measures"

    def predict(engine, stations, times, a1, a2, radec):
        if engine == unusable:
            raise RuntimeError(f"{engine} could not project the station positions")
        return np.zeros((times.size, 3))

    monkeypatch.setattr(uvw_module, "_synthesize", predict)
    with xr.open_datatree(ms_name, **get_engine(ms_name)) as tree:
        sel = select_vis_nodes(tree)[0]
        assert choose_uvw_plan(tree[sel.path], sel.field_radec, "auto") == UVWPlan(working, False)
        with pytest.raises(RuntimeError, match=unusable):
            choose_uvw_plan(tree[sel.path], sel.field_radec, unusable)
