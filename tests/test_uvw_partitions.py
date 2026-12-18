"""All rephased partitions in one MS share the direct/differential decision."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import xarray as xr
import zarr

from pfb_imaging.core import hci as hci_mod
from pfb_imaging.core import imager as imager_mod
from pfb_imaging.utils.coordinates import parse_sky_coords, to_unix_time
from pfb_imaging.utils.msv4 import get_engine, select_vis_nodes
from pfb_imaging.utils.uvw import _reference, _synthesize, choose_uvw_plan
from tests.conftest import GT_IMAGER_KW

PHASE_DIR = "00:20:00,-30:00:00"


@pytest.fixture
def offset_spw(multi_spw_ms, pctable):
    """Only one row in the second SPW has a ten-second centroid offset."""
    with pctable(f"{multi_spw_ms}::ANTENNA", ack=False) as antennas:
        stations = antennas.getcol("POSITION")
    with pctable(f"{multi_spw_ms}::FIELD", ack=False) as fields:
        direction = fields.getcell("PHASE_DIR", 0)[0]
    with pctable(multi_spw_ms, readonly=False, ack=False) as table:
        time = table.getcol("TIME")
        centroids = time.copy()
        # The offset falls outside the first/middle/last timestamps sampled by the probe.
        later = table.getcol("DATA_DESC_ID") == 1
        offset_row = np.flatnonzero(later & (time == np.unique(time)[1]))[0]
        centroids[offset_row] += 10
        table.putcol("TIME_CENTROID", centroids)
        table.putcol(
            "UVW",
            _synthesize(
                "katpoint",
                stations,
                to_unix_time(centroids),
                table.getcol("ANTENNA1"),
                table.getcol("ANTENNA2"),
                direction,
                _reference("katpoint", "vla"),
            ),
        )

    with xr.open_datatree(multi_spw_ms, **get_engine(multi_spw_ms)) as tree:
        first, second = select_vis_nodes(tree)
        assert choose_uvw_plan(tree[first.path], first.field_radec, "katpoint").direct
        assert not choose_uvw_plan(tree[second.path], second.field_radec, "katpoint").direct
        return multi_spw_ms, second.freq.mean()


@pytest.mark.parametrize("implicit", [False, True])
def test_hci_checks_later_spws_before_using_direct_uvw(offset_spw, tmp_path, monkeypatch, implicit):
    name, _ = offset_spw
    if implicit:
        # An implicit mosaic centre becomes available only after the initial scan.
        monkeypatch.setattr(hci_mod, "default_phase_dir", lambda *args: PHASE_DIR)
    plans = {}

    def capture(log, ms, per_ms):
        plans.update(per_ms)
        raise RuntimeError("preflight finished")

    monkeypatch.setattr(hci_mod, "log_uvw_plans", capture)
    with pytest.raises(RuntimeError, match="preflight finished"):
        hci_mod.hci(
            [name],
            str(tmp_path / "out.zarr"),
            phase_dir=None if implicit else PHASE_DIR,
            uvw_engine="katpoint",
            nx=128,
            ny=128,
        )
    assert not plans[0].direct


def test_imager_checks_later_spws_before_dispatching_direct_uvw(offset_spw, tmp_path, monkeypatch):
    name, second_freq = offset_spw
    plans = {}

    def capture(*, uvw_plan, node_dt, **kwargs):
        plans[node_dt.frequency.values.mean()] = uvw_plan

    monkeypatch.setattr(imager_mod.safe_stokes_vis, "options", Mock(return_value=Mock(remote=capture)))
    monkeypatch.setattr(imager_mod.ray, "wait", Mock(side_effect=RuntimeError("pass one submitted")))
    with pytest.raises(RuntimeError, match="pass one submitted"):
        imager_mod.imager(
            [name],
            str(tmp_path / "out"),
            phase_dir=PHASE_DIR,
            uvw_engine="katpoint",
            field_of_view=1,
            max_field_of_view=10,
            nx=128,
            ny=128,
            keep_ray_alive=True,
        )
    assert len(plans) == 2
    assert not plans[second_freq].direct


def test_imager_native_centre_and_rephased_scratch_need_no_uvw_probe(ms_name, sky_truth, gt_dt, tmp_path, monkeypatch):
    monkeypatch.setattr(imager_mod, "choose_uvw_plan", lambda *args: pytest.fail("unexpected UVW probe"))
    monkeypatch.setattr(imager_mod, "init_ray", Mock(side_effect=RuntimeError("preflight finished")))
    kw = {**GT_IMAGER_KW, "nx": sky_truth.nx, "ny": sky_truth.ny, "cell_size": sky_truth.cell_size}
    with pytest.raises(RuntimeError, match="preflight finished"):
        imager_mod.imager([Path(ms_name)], str(tmp_path / "fresh"), **kw)

    # Reuse is decided entirely by the completed pass-1 record, even for a rotated scratch.
    out = str(tmp_path / "rephased")
    record = imager_mod.read_scratch_record(f"{gt_dt}_I.scratch")
    assert record["inputs"]["uvw_plan_version"] == 2
    record["inputs"]["phase_dir"] = PHASE_DIR
    record["derived"]["radec_new"] = parse_sky_coords(PHASE_DIR).tolist()
    zarr.open_group(out + "_I.scratch", mode="w", zarr_format=2).attrs["pass1"] = json.dumps(record)
    monkeypatch.setattr(imager_mod, "scan_ms", lambda *args, **kwargs: pytest.fail("unexpected MS read"))
    with pytest.raises(RuntimeError, match="preflight finished"):
        imager_mod.imager([Path(ms_name)], out, phase_dir=PHASE_DIR, **kw)
