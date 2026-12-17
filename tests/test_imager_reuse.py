"""imager reuses a .scratch whose pass-1 inputs match the run (#354)."""

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr
from numpy.testing import assert_allclose

import pfb_imaging.core.imager as imager_mod
from pfb_imaging.core.imager import (
    SCRATCH_SCHEMA,
    TIME_PLAN_VERSION,
    chronological_time_ids,
    image_geometry,
    pass1_inputs,
    read_scratch_record,
    record_diffs,
    scratch_time_plan_diff,
)
from pfb_imaging.core.imager import imager as imager_core


def _record(inputs, counts=None):
    return {"schema": SCRATCH_SCHEMA, "inputs": inputs, "counts": counts or {"nx": 2, "ny": 2, "cell": 1.0}}


def test_record_diffs_names_each_changed_input_and_the_counts_grid():
    old = pass1_inputs(ms=["/a.ms"], chan_average=1, precision="double", phase_dir=None)
    assert record_diffs(_record(old), old, {"nx": 2, "ny": 2, "cell": 1.0}) == []
    new = pass1_inputs(ms=["/a.ms"], chan_average=2, precision="double", phase_dir=None)
    assert record_diffs(_record(old), new) == ["chan_average: 1 -> 2"]
    # inputs first: a counts change is only reported once they match
    diffs = record_diffs(_record(old), old, {"nx": 4, "ny": 4, "cell": 0.5})
    assert len(diffs) == 1 and diffs[0].startswith("counts grid:") and "--cell-size" in diffs[0]
    assert "no validity record" in record_diffs(None, old)[0]
    assert record_diffs(_record(old), {**old, "uvw_engine": "auto"}) == []
    rephased = {**_record(old), "derived": {"radec_new": [1.0, 0.5]}}
    assert record_diffs(rephased, {**old, "uvw_engine": "auto"}) == ["uvw_engine: None -> 'auto'"]
    inputs = {**old, "uvw_engine": "auto", "uvw_plan_version": 2}
    legacy = _record({**old, "uvw_engine": "auto"})
    assert record_diffs(legacy, inputs) == []
    # An explicitly requested native field centre also leaves the UVW alone.
    same = {"radec_new": [1.0, 0.5], "field_centres": [[1.0, 0.5]]}
    assert record_diffs({**legacy, "derived": same}, inputs) == []
    rotated = {"radec_new": [1.0, 0.5], "field_centres": [[0.9, 0.5]]}
    assert record_diffs({**legacy, "derived": rotated}, inputs) == ["uvw_plan_version: None -> 2"]
    before = _record({**inputs, "uvw_plan_version": 1})
    assert record_diffs({**before, "derived": rotated}, inputs) == ["uvw_plan_version: 1 -> 2"]
    assert record_diffs({**before, "derived": same}, inputs) == []
    assert record_diffs({**_record(inputs), "derived": rotated}, inputs) == []
    old_counts = dict(_record(old), schema=2)
    assert record_diffs(old_counts, old) == []
    assert "NOISE_SIGMA" in record_diffs(old_counts, old, need_noise_sigma=True)[0]
    stale = dict(_record(old), schema=SCRATCH_SCHEMA - 1)
    assert "schema" in record_diffs(stale, old)[0]


def test_flag_column_changes_invalidate_cached_sample_counts():
    record = _record({"flag_column": "FLAG"})
    assert record_diffs(record, {"flag_column": "MY_FLAGS"}) == ["flag_column: 'FLAG' -> 'MY_FLAGS'"]


@pytest.mark.parametrize("schema", [2, 5])
def test_legacy_time_plan_reuse_checks_only_the_scratch(schema, tmp_path):
    store = tmp_path / "legacy.scratch"
    inputs = {"ms": ["first.ms", "second.ms"], "integrations_per_image": -1, "bda_decorr": 1.0}
    record = dict(_record(inputs), schema=schema)
    # A time-resolved request cannot take old (scan, ordinal) IDs as chronological proof.
    assert "legacy time plan" in scratch_time_plan_diff(record, store, concat_row=False)
    # A current record verifies those IDs without inspecting either scratch pieces or MSs.
    assert scratch_time_plan_diff(dict(record, time_plan_version=TIME_PLAN_VERSION), store, concat_row=False) is None

    root = zarr.open_group(store, mode="w", zarr_format=2)
    first = root.create_group("band0000_time0000")
    for group in ("MM", "MPM"):
        first.create_group(group).attrs.update(msid=0, field_name="F", spw_name="L", scan_name="1")
    second = root.create_group("band0000_time0001")
    second.create_group("all").attrs.update(msid=1, field_name="F", spw_name="L", scan_name="2")
    zarr.consolidate_metadata(store)
    assert scratch_time_plan_diff(record, store, concat_row=True) is None
    # Disjoint observations reused scan 1. The old planner put both in the same parent.
    first.create_group("later").attrs.update(msid=1, field_name="F", spw_name="L", scan_name="1")
    zarr.consolidate_metadata(store)
    assert "combines input nodes" in scratch_time_plan_diff(record, store, concat_row=True)
    for averaging in ({"integrations_per_image": 2}, {"bda_decorr": 0.99}):
        assert scratch_time_plan_diff(dict(record, inputs={**inputs, **averaging}), store, concat_row=True)


def test_imager_refuses_legacy_time_planes_before_pass_one(ms_name, sky_truth, gt_dt, tmp_path, monkeypatch):
    from tests.conftest import GT_IMAGER_KW

    # Build a legacy two-MS record from a real producer record. Contents are
    # unnecessary: the guard must fire before any scratch piece or MS is read.
    record = read_scratch_record(f"{gt_dt}_I.scratch")
    assert record.pop("time_plan_version") == TIME_PLAN_VERSION
    second = tmp_path / "second.ms"
    second.symlink_to(ms_name, target_is_directory=True)
    sources = [Path(ms_name), second]
    record["inputs"]["ms"] = [path.as_uri() for path in sources]
    out = str(tmp_path / "legacy")
    zarr.open_group(out + "_I.scratch", mode="w", zarr_format=2).attrs["pass1"] = json.dumps(record)
    _no_ray(monkeypatch)
    monkeypatch.setattr(imager_mod, "scan_ms", lambda *a, **k: pytest.fail("unexpected MS read"))
    with pytest.raises(RuntimeError, match=r"(?s)legacy time plan.*--rebuild-scratch"):
        imager_core(
            sources,
            out,
            nx=sky_truth.nx,
            ny=sky_truth.ny,
            cell_size=sky_truth.cell_size,
            concat_row=False,
            **GT_IMAGER_KW,
        )


def test_quack_trims_imager_reads_and_track_geometry(ms_name):
    kw = dict(
        partition_columns=None,
        data_group="base",
        field_names=None,
        spw_names=None,
        scan_names=None,
        freq_min=0,
        freq_max=np.inf,
        check_telescope=False,
        phase_dir=None,
        channels_per_image=-1,
    )
    _, original, *_ = imager_mod.scan_ms([ms_name], **kw)
    derived, trimmed, *_ = imager_mod.scan_ms([ms_name], quack=3, **kw)
    times = original[0][3][3:-3]
    np.testing.assert_array_equal(trimmed[0][1].time.values, times)
    np.testing.assert_array_equal(trimmed[0][3], times)
    np.testing.assert_array_equal(derived["times"], [times.min(), times.mean(), times.max()])


def test_pass1_inputs_are_json_canonical_and_a_beam_object_never_matches():
    a = pass1_inputs(ms=(Path("/x.ms"),), nband=np.int64(3), beam_model="L")
    assert a == {"ms": ["/x.ms"], "nband": 3, "beam_model": "L", "beam_flip_y": imager_mod.BeamWizard.flip_y}
    assert json.loads(json.dumps(a)) == a
    obj = object()
    assert pass1_inputs(beam_model=obj) != pass1_inputs(beam_model=object())


@pytest.mark.parametrize("band", ["L", "auto"])
def test_measured_beam_scratch_requires_matching_orientation(band: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(imager_mod.BeamWizard, "flip_y", False)
    inputs = pass1_inputs(beam_model=band)
    legacy = _record({"beam_model": band})
    assert record_diffs(legacy, inputs) == ["beam_flip_y: None -> False"]
    record = _record(inputs)
    assert record_diffs(record, pass1_inputs(beam_model=band)) == []

    monkeypatch.setattr(imager_mod.BeamWizard, "flip_y", True)
    assert record_diffs(record, pass1_inputs(beam_model=band)) == ["beam_flip_y: False -> True"]


@pytest.mark.parametrize("model", [None, "katbeam", "KATBEAM"])
def test_scratch_without_measured_beam_ignores_orientation(model: str | None) -> None:
    legacy = _record({"beam_model": model})
    assert record_diffs(legacy, pass1_inputs(beam_model=model)) == []


def test_counts_grid_follows_the_image_only_under_weight_on_image_grid():
    kw = dict(
        field_of_view=1.0, super_resolution_factor=2.0, cell_size=None, nx=None, ny=None,
        psf_oversize=1.4, min_padding=1.7, max_fov_rad=np.deg2rad(3.0),
    )  # fmt: skip
    a = image_geometry(3000.0, 3100.0, 1.4e9, weight_on_image_grid=True, **kw)
    b = image_geometry(3000.0, 3100.0, 1.4e9, weight_on_image_grid=True, **{**kw, "field_of_view": 1.5})
    assert a["counts"] != b["counts"]
    c = image_geometry(3000.0, 3100.0, 1.4e9, weight_on_image_grid=False, **kw)
    d = image_geometry(3000.0, 3100.0, 1.4e9, weight_on_image_grid=False, **{**kw, "field_of_view": 1.5})
    assert c["counts"] == d["counts"]


def _no_ray(monkeypatch):
    def _boom(*a, **kw):
        raise AssertionError("init_ray was called: the guard fired too late")

    monkeypatch.setattr(imager_mod, "init_ray", _boom)


def test_a_scratch_without_a_record_is_refused_before_the_ms_is_read(ms_name, tmp_path, monkeypatch):
    """An older or interrupted scratch: refused with the --rebuild-scratch hint, before any MS read."""
    _no_ray(monkeypatch)
    monkeypatch.setattr(imager_mod, "scan_ms", lambda *a, **k: (_ for _ in ()).throw(AssertionError("MS read")))
    out = tmp_path / "old"
    zarr.open_group(str(out) + "_I.scratch", mode="w")
    assert read_scratch_record(str(out) + "_I.scratch") is None
    with pytest.raises(RuntimeError, match="no validity record(.|\n)*--rebuild-scratch"):
        imager_core([Path(ms_name)], str(out), product="I", field_of_view=1.0, keep_ray_alive=True)


def test_a_taper_under_weight_sum_density_is_refused_before_the_ms_is_read(ms_name, tmp_path, monkeypatch):
    """The weight-sum density holds the tapered weights, so it would cancel the taper."""
    _no_ray(monkeypatch)
    monkeypatch.setattr(imager_mod, "scan_ms", lambda *a, **k: (_ for _ in ()).throw(AssertionError("MS read")))
    with pytest.raises(ValueError, match="--uv-taper"):
        imager_core(
            [Path(ms_name)],
            str(tmp_path / "taper"),
            product="I",
            field_of_view=1.0,
            robustness=0.0,
            weight_density="weights",
            uv_taper=100.0,
            keep_ray_alive=True,
        )


def test_time_ids_follow_block_start_times_across_measurement_sets():
    # MSs handed over latest first; the later scan spans two spectral windows
    later = np.arange(100.0, 106.0)
    earlier = np.arange(0.0, 6.0)
    tids = chronological_time_ids([("2", later), ("1", earlier), ("2", later)], integrations_per_image=2)
    assert tids == [[3, 4, 5], [0, 1, 2], [3, 4, 5]]


def test_time_ids_separate_reused_scan_names_and_group_coincident_spws():
    morning = np.arange(6.0)
    evening = 100.0 + morning
    nodes = [("1", evening), ("1", morning), ("1", evening.copy())]
    assert chronological_time_ids(nodes, 2) == [[3, 4, 5], [0, 1, 2], [3, 4, 5]]
    assert chronological_time_ids(nodes, -1) == [[1], [0], [1]]
    # Matching endpoints do not imply the same integrations on irregular time axes.
    uneven = morning.copy()
    uneven[2] += 0.25
    distinct = chronological_time_ids([("1", morning), ("1", uneven)], -1)
    assert distinct[0] != distinct[1]


def test_an_existing_dt_is_refused_before_pass_1(ms_name, tmp_path, monkeypatch):
    _no_ray(monkeypatch)
    out = tmp_path / "done"
    (tmp_path / "done_I.dt").mkdir()
    with pytest.raises(RuntimeError, match="done_I.dt exists"):
        imager_core([Path(ms_name)], str(out), product="I", field_of_view=1.0, keep_ray_alive=True)


def _no_pass1(monkeypatch):
    class _Refuse:
        # pass 1 submits through .options(num_cpus=, memory=).remote(...) (D68)
        @classmethod
        def options(cls, **kw):
            return cls

        @staticmethod
        def remote(*a, **kw):
            raise AssertionError("pass 1 ran")

    monkeypatch.setattr(imager_mod, "safe_stokes_vis", _Refuse)


def _bands(path):
    dt = xr.open_datatree(path, engine="zarr", chunks=None)
    return {n: dt[n].ds for n in dt.children if n.startswith("band")}


@pytest.mark.slow
def test_a_robustness_change_reuses_the_scratch_and_matches_a_fresh_run(ms_name, sky_truth, tmp_path, monkeypatch):
    """The issue's acceptance loop: re-image at a new robustness without re-reading the MS."""
    kw = dict(
        integrations_per_image=-1,
        channels_per_image=4,
        product="I",
        field_of_view=1.0,
        fits_mfs=False,
        fits_cubes=False,
        keep_ray_alive=True,
    )
    out = str(tmp_path / "loop")
    imager_core([Path(ms_name)], out, robustness=0.0, **kw)
    record = read_scratch_record(out + "_I.scratch")
    assert record["schema"] == SCRATCH_SCHEMA and record["inputs"]["chan_average"] == 1
    assert record["time_plan_version"] == TIME_PLAN_VERSION

    # without --overwrite the .dt is refused; with it pass 1 is skipped
    with pytest.raises(RuntimeError, match="_I.dt exists"):
        imager_core([Path(ms_name)], out, robustness=-1.0, **kw)
    with monkeypatch.context() as m:
        _no_pass1(m)
        m.setattr(imager_mod, "scan_ms", lambda *a, **k: (_ for _ in ()).throw(AssertionError("MS read")))
        imager_core([Path(ms_name)], out, robustness=-1.0, overwrite=True, **kw)
    reused = _bands(out + "_I.dt")

    fresh_out = str(tmp_path / "fresh")
    imager_core([Path(ms_name)], fresh_out, robustness=-1.0, **kw)
    fresh = _bands(fresh_out + "_I.dt")
    assert reused.keys() == fresh.keys()
    for b in fresh:
        assert np.abs(fresh[b].DIRTY.values).max() > 0
        assert_allclose(reused[b].WSUM.values, fresh[b].WSUM.values, rtol=1e-10)
        assert_allclose(reused[b].DIRTY.values, fresh[b].DIRTY.values, rtol=0, atol=1e-8 * np.abs(fresh[b].DIRTY).max())
        assert reused[b].attrs["freq_out"] == pytest.approx(fresh[b].attrs["freq_out"], rel=1e-12)

    # a pass-1 input changed: refused naming it even under --overwrite, which governs only
    # the .dt; rebuilt under --rebuild-scratch
    with pytest.raises(RuntimeError, match="chan_average: 1 -> 2(.|\n)*--rebuild-scratch"):
        imager_core([Path(ms_name)], out, robustness=-1.0, chan_average=2, overwrite=True, **kw)
    # the image grid changed under --weight-on-image-grid: refused naming the counts grid
    with pytest.raises(RuntimeError, match="counts grid"):
        imager_core([Path(ms_name)], out, robustness=-1.0, **{**kw, "field_of_view": 0.8}, overwrite=True)
    imager_core([Path(ms_name)], out, robustness=-1.0, chan_average=2, overwrite=True, rebuild_scratch=True, **kw)
    assert read_scratch_record(out + "_I.scratch")["inputs"]["chan_average"] == 2

    # --rebuild-scratch runs pass 1 even when nothing changed
    with monkeypatch.context() as m:
        _no_pass1(m)
        with pytest.raises(AssertionError, match="pass 1 ran"):
            imager_core([Path(ms_name)], out, chan_average=2, overwrite=True, rebuild_scratch=True, **kw)


def test_a_refused_run_neither_leaves_nor_deletes_a_scratch(ms_name, tmp_path, monkeypatch):
    """Set-up refusals come before the scratch is touched: none is created, and --rebuild-scratch deletes none."""
    _no_ray(monkeypatch)
    kw = dict(product="I", keep_ray_alive=True, max_field_of_view=0.5)
    out = tmp_path / "refused"
    with pytest.raises(ValueError, match="beyond --max-field-of-view"):
        imager_core([Path(ms_name)], str(out), field_of_view=1.0, **kw)
    assert not Path(str(out) + "_I.scratch").exists()

    # a scratch that cannot serve the run, under --rebuild-scratch, survives a later refusal
    kept = tmp_path / "kept"
    scratch = str(kept) + "_I.scratch"
    zarr.open_group(scratch, mode="w").attrs["pass1"] = json.dumps(_record({}))
    (Path(scratch) / "sentinel").write_text("hours of pass 1")
    with pytest.raises(ValueError, match="beyond --max-field-of-view"):
        imager_core([Path(ms_name)], str(kept), field_of_view=1.0, rebuild_scratch=True, **kw)
    assert (Path(scratch) / "sentinel").exists()


def test_a_corrupt_record_reads_as_none(tmp_path):
    scratch = str(tmp_path / "c.scratch")
    zarr.open_group(scratch, mode="w").attrs["pass1"] = '{"schema": 1, "inp'
    assert read_scratch_record(scratch) is None
    assert read_scratch_record(str(tmp_path / "missing.scratch")) is None


@pytest.mark.slow
def test_the_max_fov_counts_grid_serves_another_image_and_natural_weighting(ms_name, sky_truth, tmp_path, monkeypatch):
    """Under --no-weight-on-image-grid a new field of view reuses the scratch; so does natural after robust."""
    kw = dict(
        integrations_per_image=-1,
        channels_per_image=4,
        product="I",
        max_field_of_view=1.0,
        weight_on_image_grid=False,
        fits_mfs=False,
        fits_cubes=False,
        keep_ray_alive=True,
    )
    out = str(tmp_path / "fov")
    imager_core([Path(ms_name)], out, field_of_view=1.0, robustness=0.0, **kw)
    assert Path(out + "_I.scratch/counts").exists()
    with monkeypatch.context() as m:
        _no_pass1(m)
        imager_core([Path(ms_name)], out, field_of_view=0.6, robustness=None, overwrite=True, **kw)
    # natural weighting writes no counts groups, and the robust run's are gone
    assert not Path(out + "_I.scratch/counts").exists()
    reused = _bands(out + "_I.dt")

    fresh_out = str(tmp_path / "fresh")
    imager_core([Path(ms_name)], fresh_out, field_of_view=0.6, robustness=None, **kw)
    fresh = _bands(fresh_out + "_I.dt")
    assert reused.keys() == fresh.keys()
    for b in fresh:
        assert np.abs(fresh[b].DIRTY.values).max() > 0
        assert reused[b].DIRTY.shape == fresh[b].DIRTY.shape
        assert_allclose(reused[b].DIRTY.values, fresh[b].DIRTY.values, rtol=0, atol=1e-8 * np.abs(fresh[b].DIRTY).max())
