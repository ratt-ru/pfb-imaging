"""stokes2im: one image's read and imaging -- zero-weight images, section timing, refusals."""

from dataclasses import replace

import arcae
import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose
from scipy.constants import c as lightspeed

from pfb_imaging.core.hci import plan_images, plan_ms
from pfb_imaging.core.imager import scan_ms
from pfb_imaging.utils import stokes2im
from pfb_imaging.utils.gains import NodeGains
from pfb_imaging.utils.hci_common import padded_axis_size
from pfb_imaging.utils.misc import to_mjd_time
from pfb_imaging.utils.msv4 import get_engine, select_vis_nodes
from pfb_imaging.utils.stokes2im import HciConfig, image_item, read_item
from pfb_imaging.utils.weighting import UVSelection


def _cfg(**over):
    base = dict(
        dc1="VISIBILITY",
        dc2=None,
        operator=None,
        model_column=None,
        weight_column="WEIGHT",
        sigma_column=None,
        flag_column="FLAG",
        product="I",
        precision="double",
        nx=128,
        ny=128,
        cell_rad=np.deg2rad(5e-3),
        psf_relative_size=None,
        phase_dir=None,
        target=None,
        robustness=0.0,
        min_padding=2.0,
        filter_counts_level=10.0,
        npix_super=0,
        channels_per_bin=-1,
        epsilon=1e-7,
        do_wgridding=True,
        double_accum=True,
        natural_grad=False,
        eta=1e-5,
        cg_tol=1e-3,
        cg_maxit=150,
        psf_out=True,
        wgt_mode="l2",
        inject_transients=None,
        nthreads=2,
    )
    base.update(over)
    return HciConfig(**base)


@pytest.fixture
def node(ms_name):
    dt = xr.open_datatree(ms_name, **get_engine(ms_name))
    sel = select_vis_nodes(dt)[0]
    return dt[sel.path], sel


def test_shuffled_ms_keeps_transient_in_its_chronological_plane(tmp_path, node):
    # Two native MSv4s handed to the driver in reverse time order. Both have
    # scrambled rows. In the earlier scan a pulse occupies one two-integration bin.
    tree, _ = node
    paths = []
    times = tree.time.values[:16]
    cfg = _cfg(robustness=None)
    for start in (8, 0):
        ds = tree.to_dataset()[["VISIBILITY", "UVW", "FLAG", "WEIGHT"]].isel(time=slice(start, start + 8))
        data = np.zeros(ds.VISIBILITY.shape, dtype=np.complex64)
        if start == 0:
            data[3:5] = 1
        ds["VISIBILITY"] = (ds.VISIBILITY.dims, data)
        ms = xr.DataTree()
        ms["vis"] = ds.isel(time=[4, 0, 7, 3, 2, 5, 1, 6])
        for key in ("antenna_xds", ds.attrs["data_groups"]["base"]["field_and_source"].split("/")[-1]):
            ms["vis"][key] = tree[key].to_dataset(inherit=False)
        path = tmp_path / f"{start}.zarr"
        ms.to_zarr(path, mode="w", zarr_format=2)
        paths.append(str(path))

    plan = plan_ms(paths, quack=1, integrations_per_image=2, channels_per_image=-1, images_per_chunk=2)
    expected = np.concatenate([times[1:7], times[9:15]]).reshape(-1, 2)
    np.testing.assert_array_equal(plan.out_times, to_mjd_time(expected).mean(axis=1))
    for item in plan.items:
        with xr.open_datatree(paths[item.ms_index], **get_engine(paths[item.ms_index])) as root:
            inp = read_item(root[item.node_path], item.region, cfg)
        np.testing.assert_array_equal(inp.time_mjd, to_mjd_time(expected[item.time_index]))
        image = image_item(inp, cfg, None, 128, 128)
        assert image["cube"][0, 64, 64] == pytest.approx(float(item.time_index == 1), abs=2e-5)

    _, selected, *_ = scan_ms(
        paths,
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
        quack=1,
    )
    for ims, node, _, selected_times, _, _ in selected:
        start = 8 if ims == 0 else 0
        np.testing.assert_array_equal(selected_times, times[start + 1 : start + 7])
        expected_pulse = (selected_times >= times[3]) & (selected_times <= times[4])
        np.testing.assert_array_equal(node.isel(time=slice(1, 5)).VISIBILITY.values[:, 0, 0, 0], expected_pulse[1:5])


def test_read_item_shapes_and_dtypes(node):
    tree, sel = node
    inp = read_item(tree, {"time": slice(0, 2), "frequency": slice(0, sel.nchan)}, _cfg())
    nt, nbl, nchan, ncorr = inp.data.shape
    assert (nt, nchan) == (2, sel.nchan)
    assert inp.flag.dtype == bool and inp.flag.shape == inp.data.shape
    assert inp.uvw.shape == (nt, nbl, 3)
    assert inp.ant1.shape == (nbl,) and inp.ant1.dtype == np.int32
    assert inp.jones.shape == (1, 1, inp.antpos.shape[0], 1, 2)
    assert np.isfinite(inp.data).all() and np.isfinite(inp.uvw).all()
    assert inp.time_mjd[0] > 4e9  # MJD seconds, not unix


# filter_extreme_counts takes the mean of an all-zero counts grid (robust weighting,
# unchanged from the legacy path, which warns identically)
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered in scalar divide:RuntimeWarning")
def test_image_item_fully_flagged_returns_zero_weight(node):
    tree, sel = node
    inp = read_item(tree, {"time": slice(0, 1), "frequency": slice(0, sel.nchan)}, _cfg())
    inp.flag[:] = True
    out = image_item(inp, _cfg(), None, 128, 128)
    assert out["weight"][0] == 0
    assert not out["nonzero"][0]
    assert out["cube"].shape == (1, 128, 128) and out["cube"].dtype == np.float32
    assert np.all(out["cube"] == 0)
    assert "weight_grid" not in out
    # a zero-weight image stores NaN beam parameters, as the retired dask hci did
    for key in ("psf_maj", "psf_min", "psf_pa"):
        assert out[key].shape == (1,) and np.isnan(out[key]).all()


def test_uv_selection_matches_flagged_and_tapered_input_under_briggs(node):
    tree, sel = node
    inp = read_item(tree, {"time": slice(0, 1), "frequency": slice(0, sel.nchan)}, _cfg())
    r = np.linalg.norm(inp.uvw[..., :2], axis=-1)[..., None] * inp.freq / lightspeed
    lo, hi = np.quantile(r, [0.25, 0.75])
    sigma = np.median(r)
    reject = (r < lo) | (r > hi)
    assert reject.any() and (~reject).any()
    rng = np.random.default_rng(418)
    inp = replace(inp, data=rng.normal(size=inp.data.shape).astype(inp.data.dtype))
    reference = replace(
        inp,
        flag=inp.flag | reject[..., None],
        weight=inp.weight * -np.expm1(-0.5 * (r / sigma) ** 2)[..., None],
    )
    want = image_item(reference, _cfg(), None, 128, 128)
    got = image_item(inp, _cfg(uv_selection=UVSelection(lo, hi, sigma)), None, 128, 128)
    assert got["weight"][0] > 0
    for key in ("cube", "psf", "weight"):
        assert_allclose(got[key], want[key], rtol=1e-6, atol=1e-7)


def test_worker_telemetry_times_the_read_and_each_imaging_section(ms_name, node, tmp_path, monkeypatch):
    """The worker's per-image clock: a prefetched read is timed apart from the wait on it.

    With PFB_CPROFILE_DIR set, close writes the worker's one capture of its calls.
    """
    import pstats

    from pfb_imaging.core.hci import WorkItem
    from pfb_imaging.utils.hci_actors import HciWorkerImpl
    from pfb_imaging.utils.memprof import CPROFILE_DIR_ENV, MEMRAY_DIR_ENV
    from pfb_imaging.utils.stokes2im import IMAGE_SECTIONS

    monkeypatch.delenv(MEMRAY_DIR_ENV, raising=False)
    monkeypatch.setenv(CPROFILE_DIR_ENV, str(tmp_path))
    _, sel = node
    items = [WorkItem(0, sel.path, slice(t, t + 1), slice(0, sel.nchan), t, 0, 0) for t in range(2)]
    worker = HciWorkerImpl([ms_name], _cfg(robustness=None), 128, 128)
    try:
        _, first = worker.image(items[0], items[1])
        _, second = worker.image(items[1])
    finally:
        worker.close()
    for mem in (first, second):
        assert {"wall_s", "cpu_s", "read_s", "wait_s"} | {f"{k}_s" for k in IMAGE_SECTIONS} <= set(mem)
        assert mem["dirty_s"] > 0 and mem["psf_s"] > 0
        sections = sum(mem[f"{k}_s"] for k in IMAGE_SECTIONS)
        assert mem["wait_s"] + sections <= mem["wall_s"]
    assert first["wait_s"] >= first["read_s"]  # nothing prefetched: the call read it itself
    assert second["read_s"] > 0  # read on the prefetch thread, still reported
    (f,) = tmp_path.glob("hci_worker-*.pstats")
    assert "image_item" in {k[2] for k in pstats.Stats(str(f)).stats}


def test_read_item_gain_flags_follow_antennas(node, monkeypatch):
    """A gain-flagged antenna flags every baseline it is on, at the flagged channels only."""
    tree, sel = node
    seen = {}

    def fake_gains(spec, scan_name, times_unix, freqs, antenna_names, field_name=None):
        seen.update(
            spec=spec,
            times=times_unix.tolist(),
            scan=scan_name,
            field=field_name,
            ntime=times_unix.size,
            nchan=freqs.size,
            ants=list(antenna_names),
        )
        nant = len(antenna_names)
        flags = np.zeros((1, freqs.size, nant), dtype=bool)
        flags[0, 1, 3] = True  # antenna 3, second channel of the region
        return NodeGains(np.full((1, freqs.size, nant, 1, 2), 2.0 + 0j), flags)

    plan = plan_images(
        [tree.root],
        integrations_per_image=2,
        channels_per_image=3,
        images_per_chunk=1,
        quack=2,
        freq_min=tree.frequency.values[4],
        freq_max=tree.frequency.values[6],
    )
    region = plan.items[0].region
    assert region == {"time": slice(2, 4), "frequency": slice(4, 7)}
    base = read_item(tree, region, _cfg()).flag
    monkeypatch.setattr(stokes2im, "load_node_gains", fake_gains)
    inp = read_item(tree, region, _cfg(), gain_spec="g.qc/NET")
    assert seen == {
        "spec": "g.qc/NET",
        "times": tree.time.values[2:4].tolist(),
        "scan": sel.scan_name,
        "field": sel.field_name,
        "ntime": 2,
        "nchan": 3,
        "ants": list(tree["antenna_xds"].antenna_name.values),
    }
    assert inp.jones.shape == (1, 3, inp.antpos.shape[0], 1, 2) and inp.jones.dtype == np.complex128
    on3 = (inp.ant1 == 3) | (inp.ant2 == 3)
    assert on3.any()
    assert not base[:, on3, 1].all() and inp.flag[:, on3, 1].all()
    assert (inp.flag[:, ~on3, 1] == base[:, ~on3, 1]).all()
    assert (inp.flag[:, :, [0, 2]] == base[:, :, [0, 2]]).all()


@pytest.mark.slow  # numba compiles the CORRECTED_DATA path: ~30 s cold (D45)
def test_model_column_is_subtracted_like_the_column_difference(writable_ms):
    """--model-column never worked in hci (a broadcast error); pin it against dc1 - dc2."""
    # The downloaded MS ships CORRECTED_DATA and MODEL_DATA all zero, so the
    # comparison is vacuous (0 - 0) unless both are filled, and differently.
    rng = np.random.default_rng(7)
    with arcae.table(writable_ms, readonly=False) as tab:
        shape = np.asarray(tab.getcol("DATA")).shape
        for col in ("CORRECTED_DATA", "MODEL_DATA"):
            vis = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
            tab.putcol(col, vis.astype(np.complex64))
    dt = xr.open_datatree(writable_ms, **get_engine(writable_ms))
    sel = select_vis_nodes(dt)[0]
    tree = dt[sel.path]
    region = {"time": slice(0, 1), "frequency": slice(0, sel.nchan)}
    cfg_m = _cfg(dc1="CORRECTED_DATA", model_column="MODEL_DATA", robustness=None, psf_out=False)
    cfg_d = _cfg(dc1="CORRECTED_DATA", dc2="MODEL_DATA", operator="-", robustness=None, psf_out=False)
    cfg_m = replace(cfg_m, dirty_column=cfg_m.dc1)
    cfg_d = replace(cfg_d, dirty_column=cfg_d.dc1)
    with_model = image_item(read_item(tree, region, cfg_m), cfg_m, None, 128, 128)
    difference = image_item(read_item(tree, region, cfg_d), cfg_d, None, 128, 128)
    cfg_dirty = replace(cfg_m, dirty_column=None, model_column=None)
    dirty_ref = image_item(read_item(tree, region, cfg_dirty), cfg_dirty, None, 128, 128)["cube"]
    assert np.abs(dirty_ref).max() > 0
    for paired in (with_model, difference):
        assert_allclose(paired["dirty"], dirty_ref, rtol=0, atol=1e-6 * np.abs(dirty_ref).max())
    assert np.abs(with_model["cube"]).max() > 0
    assert_allclose(with_model["cube"], difference["cube"], rtol=0, atol=1e-6 * np.abs(difference["cube"]).max())


def test_dirty_column_shares_the_psf_and_keeps_the_unsubtracted_data(node, monkeypatch):
    from ducc0 import wgridder

    tree, _ = node
    cfg = _cfg(robustness=None, channels_per_bin=2)
    inp = read_item(tree, {"time": slice(0, 1), "frequency": slice(0, 4)}, cfg)
    inp = replace(inp, data=np.ones_like(inp.data), flag=np.zeros_like(inp.flag))
    calls = []
    grid = wgridder.vis2dirty

    def counted_grid(**kwargs):
        calls.append(kwargs["vis"].shape)
        return grid(**kwargs)

    monkeypatch.setattr(wgridder, "vis2dirty", counted_grid)

    reference = image_item(inp, cfg, None, 128, 128)
    assert "dirty" not in reference and np.abs(reference["cube"]).max() > 0
    assert len(calls) == 4  # two subbands, each with one PSF and one image
    calls.clear()
    paired = image_item(replace(inp, model=0.25 * inp.data), replace(cfg, dirty_column=cfg.dc1), None, 128, 128)
    assert len(calls) == 6
    assert_allclose(paired["dirty"], reference["cube"], rtol=0, atol=1e-6)
    assert_allclose(paired["cube"], 0.75 * reference["cube"], rtol=0, atol=1e-6)
    assert_allclose(paired["weight"], reference["weight"])

    separate = image_item(replace(inp, dirty=-2 * inp.data), replace(cfg, dirty_column="OTHER"), None, 128, 128)
    assert_allclose(separate["cube"], reference["cube"], rtol=0, atol=1e-6)
    assert_allclose(separate["dirty"], -2 * reference["cube"], rtol=0, atol=1e-6)

    calls.clear()
    aliased = image_item(inp, replace(cfg, dirty_column=cfg.dc1), None, 128, 128)
    assert aliased["dirty"] is aliased["cube"] and len(calls) == 4


@pytest.mark.parametrize("robustness", [-2.0, 0.0])
def test_weight_grid_tracks_the_applied_briggs_factor_on_a_rectangular_grid(node, robustness):
    tree, _ = node
    cfg = _cfg(nx=64, ny=96, min_padding=1.55, robustness=robustness, weight_grid_out=True)
    inp = read_item(tree, {"time": slice(0, 1), "frequency": slice(0, 1)}, cfg)
    # One measured cross-correlation in an asymmetric cell of the folded grid.
    baseline = np.flatnonzero(inp.ant1 != inp.ant2)[0]
    inp.flag[:] = True
    inp.flag[:, baseline] = False
    inp.weight[:] = 2
    inp.uvw[:] = 0
    nx_pad, ny_pad = (padded_axis_size(size, cfg.min_padding) for size in (cfg.nx, cfg.ny))
    wavelength = lightspeed / inp.freq[0]
    inp.uvw[:, baseline, 0] = 4.2 * wavelength / (nx_pad * cfg.cell_rad)
    inp.uvw[:, baseline, 1] = 2.7 * wavelength / (ny_pad * cfg.cell_rad)
    natural = image_item(inp, replace(cfg, robustness=None, weight_grid_out=False), None, 128, 128)
    robust = image_item(inp, cfg, None, 128, 128)
    assert natural["weight"][0] > 0
    grid = robust["weight_grid"]
    assert grid.shape == (1, ny_pad, nx_pad) and grid.dtype == np.float32
    v, u = ny_pad // 2 + 2, nx_pad // 2 - 5
    assert grid[0, v, u] == pytest.approx(robust["weight"][0] / natural["weight"][0], rel=1e-5)
    assert 0 < grid[0, v, u] < 1
    assert grid[0, 0, 0] == (0 if robustness == -2 else 1)


def test_dirty_only_nonfinite_never_changes_the_primary_mask(node):
    tree, _ = node
    region = {"time": slice(0, 1), "frequency": slice(0, 1)}
    cfg = _cfg(weight_column=None)
    base = read_item(tree, region, cfg)
    cross = np.flatnonzero((base.ant1 != base.ant2) & ~base.flag[0, :, 0].any(axis=-1))[:2]
    assert len(cross) == 2
    data = tree.ds[cfg.dc1].copy(data=tree.ds[cfg.dc1].values.copy())
    flags = tree.ds[cfg.flag_column].copy(data=tree.ds[cfg.flag_column].values.copy())
    data.values[0, cross, 0] = np.nan
    flags.values[0, cross, 0] = True
    tree["DIRTY_INPUT"] = data
    tree["FLAG"] = flags
    cfg = replace(cfg, dirty_column="DIRTY_INPUT")
    inp = read_item(tree, region, cfg)
    assert np.isfinite(inp.dirty).all()
    np.testing.assert_array_equal(inp.flag, read_item(tree, region, replace(cfg, dirty_column=None)).flag)
    flags.values[0, cross[0], 0] = False
    tree["FLAG"] = flags
    with pytest.raises(ValueError, match="DIRTY_INPUT is non-finite"):
        read_item(tree, region, cfg)
