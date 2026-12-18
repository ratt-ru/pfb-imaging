"""stokes2im: one image's read and imaging -- zero-weight images, section timing, refusals."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import arcae
import katpoint
import numpy as np
import pytest
import xarray as xr
from arcae.lib.arrow_tables import ms_descriptor
from numpy.testing import assert_allclose
from scipy.constants import c as lightspeed

from pfb_imaging.core.hci import plan_images, plan_ms
from pfb_imaging.core.imager import scan_ms
from pfb_imaging.hci.stokes2im import HciConfig, image_item, read_item
from pfb_imaging.hci.weights import padded_axis_size, weight_grid_axes, weight_grid_factors
from pfb_imaging.utils import gains as gains_module
from pfb_imaging.utils.coordinates import parse_sky_coords, to_mjd_time
from pfb_imaging.utils.gains import NodeGains
from pfb_imaging.utils.msv4 import VisibilityColumns, get_engine, select_vis_nodes
from pfb_imaging.utils.stokes2vis import needed_variables, stokes_vis
from pfb_imaging.utils.uvw import UVWPlan
from pfb_imaging.utils.weighting import UVSelection, _compute_counts, box_sum_counts, counts_to_weights
from tests.test_gains import _write_term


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


def test_katpoint_rephasing_centres_a_unit_point_source(node, tmp_path):
    tree, sel = node
    phase_dir = "00:20:00,-30:00:00"
    cfg = _cfg(phase_dir=phase_dir, robustness=None, dirty=True)
    inp = read_item(tree, {"time": slice(0, 1), "frequency": slice(0, sel.nchan)}, cfg)
    antennas = [katpoint.Antenna(str(i), *katpoint.ecef_to_lla(*p)) for i, p in enumerate(inp.antpos)]

    def uvw(radec):
        target = katpoint.construct_radec_target(*radec)
        station = np.asarray(target.uvw(antennas, timestamp=tree.time.values[0], antenna=antennas[0])).T
        return station[inp.ant1] - station[inp.ant2]

    old = uvw(inp.radec)
    new = uvw(parse_sky_coords(phase_dir))
    fringe = np.exp(2j * np.pi * (new[:, 2] - old[:, 2])[:, None] * inp.freq / lightspeed)
    # Unity parallel hands at the new centre, predicted independently on the original phase centre.
    data = np.zeros_like(inp.data)
    data[0, :, :, 0] = fringe
    data[0, :, :, -1] = fringe
    for direct in (False, True):
        observed = replace(inp, data=data, dirty=2 * data, uvw=old[None] + (0.0 if direct else 0.03))
        result = image_item(observed, cfg, None, 128, 128, uvw_plan=UVWPlan("katpoint", direct))
        assert result["weight"][0] > 0
        assert result["cube"][0, 64, 64] == pytest.approx(1.0, abs=2e-6)
        np.testing.assert_allclose(result["cube"], result["psf"], atol=2e-6)
        np.testing.assert_allclose(result["dirty"], 2 * result["psf"], atol=4e-6)

        # Pass 1 must apply the same delay before it writes visibilities and UVW for imaging.
        part = tree.isel(time=slice(0, 1)).copy()
        part["OBS"] = part.VISIBILITY.copy(data=data)
        part["FLAG"] = xr.zeros_like(part.FLAG)
        part["UVW"] = part.UVW.copy(data=observed.uvw)
        store = tmp_path / f"direct-{direct}.scratch"
        _, _, name = stokes_vis(
            dc1="OBS",
            node_dt=part,
            scratch_store=store,
            bandid=0,
            timeid=0,
            msid=0,
            counts_nx=64,
            counts_ny=64,
            counts_cell=1e-8,
            freq_nominal=inp.freq.mean(),
            max_blength=10000.0,
            max_freq=inp.freq.max(),
            radec_new=parse_sky_coords(phase_dir),
            uvw_plan=UVWPlan("katpoint", direct),
        )
        with xr.open_zarr(store, group=f"band0000_time0000/{name}", consolidated=False, chunks=None) as piece:
            np.testing.assert_allclose(piece.VIS.values, 1.0, atol=2e-6, rtol=0)
            expected = new + (0.0 if direct else 0.03)
            np.testing.assert_allclose(piece.UVW.values, expected[inp.ant1 != inp.ant2], atol=2e-6, rtol=0)


def test_selected_ms_flag_column_drives_both_readers_and_raw_counts(writable_ms, tmp_path):
    with arcae.table(writable_ms, readonly=False) as tab:
        flags = np.ones_like(tab.getcol("FLAG"), dtype=bool)
        tab.putcol("FLAG", flags)
        tab.addcols({"MY_FLAGS": ms_descriptor("MAIN", complete=True)["FLAG"]}, None)
        flags[:, 1:, :] = False
        tab.putcol("MY_FLAGS", flags)

    with xr.open_datatree(writable_ms, **get_engine(writable_ms)) as dt:
        node = dt[select_vis_nodes(dt)[0].path].isel(time=slice(0, 1), frequency=slice(0, 3))
        cfg = _cfg(flag_column="MY_FLAGS")
        hci_flags = read_item(node, {}, cfg).flag
        assert read_item(node, {}, _cfg()).flag.all()
        assert hci_flags[:, :, 0].all() and not hci_flags[:, :, 1:].any()
        assert "FLAG" not in needed_variables(node.ds, "VISIBILITY", None, None, None, "MY_FLAGS")
        store = tmp_path / "custom.scratch"
        _, _, piece = stokes_vis(
            dc1="VISIBILITY",
            flag_column="MY_FLAGS",
            node_dt=node,
            scratch_store=store,
            bandid=0,
            timeid=0,
            msid=0,
            max_blength=float(np.linalg.norm(node.ds.UVW.values, axis=-1).max()),
            max_freq=float(node.ds.frequency.max()),
            counts_nx=64,
            counts_ny=64,
            counts_cell=1e-8,
            freq_nominal=float(node.ds.frequency.mean()),
        )
    with xr.open_zarr(store, group=f"band0000_time0000/{piece}", consolidated=False, chunks=None) as ds:
        expected = ~hci_flags[0].any(axis=-1)
        np.testing.assert_equal(ds.MASK.values, expected)
        assert ds.COUNTS_VALUE.sum().item() == expected.sum()


def test_row_flag_variable_is_broadcast_without_loading_the_standard_flags(node):
    tree, _ = node
    tree = tree.isel(time=slice(0, 1), frequency=slice(0, 2)).copy()
    rows = np.zeros((1, tree.sizes["baseline_id"]), dtype=bool)
    rows[0, 1] = True
    tree["ROW_MASK"] = xr.DataArray(rows, dims=("time", "baseline_id"))
    inp = read_item(tree, {}, _cfg(flag_column="ROW_MASK"))
    np.testing.assert_equal(inp.flag, np.broadcast_to(rows[..., None, None], inp.flag.shape))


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
        if start == 0:
            ds = ds.rename({"baseline_id": "baseline"})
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
        np.testing.assert_array_equal(inp.time_unix, expected[item.time_index])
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


@pytest.mark.parametrize("invalid", ["model_dims", "reversed_hands", "cross_hand_pair"])
def test_imaging_rejects_ambiguous_visibility_layout_before_reads(node, ms_name, invalid, monkeypatch):
    from pfb_imaging.hci import stokes2im
    from pfb_imaging.utils import stokes2vis

    tree, _ = node
    tree = tree.isel(time=slice(0, 4), frequency=slice(0, 4))
    if invalid == "model_dims":
        # Equal extents conceal transposition from a shape check or reshape.
        tree["MODEL_INPUT"] = tree["VISIBILITY"].transpose("frequency", "baseline_id", "time", "polarization")
        assert tree["MODEL_INPUT"].shape == tree["VISIBILITY"].shape
        msg = "MODEL_INPUT.*dimensions"
    else:
        picks = [3, 2, 1, 0] if invalid == "reversed_hands" else [1, 2]
        tree = tree.isel(polarization=picks)
        tree["MODEL_INPUT"] = tree["VISIBILITY"]
        msg = "Unsupported correlations"

    def forbidden_read(ds):
        pytest.fail("Read correlated data before validating its layout")

    monkeypatch.setattr(stokes2im, "load_detached", forbidden_read)
    monkeypatch.setattr(stokes2vis, "load_detached", forbidden_read)
    with pytest.raises(ValueError, match=msg):
        read_item(tree, {}, _cfg(model_column="MODEL_INPUT"))
    with pytest.raises(ValueError, match=msg):
        stokes2vis.stokes_vis(node_dt=tree, dc1="VISIBILITY", model_column="MODEL_INPUT")
    with pytest.raises(ValueError, match=msg):
        plan_images(
            [tree],
            integrations_per_image=1,
            channels_per_image=-1,
            images_per_chunk=2,
            visibility_columns=VisibilityColumns("DATA", model="MODEL_INPUT"),
        )
    monkeypatch.setattr(xr, "open_datatree", lambda *args, **kwargs: tree)
    with pytest.raises(ValueError, match=msg):
        scan_ms(
            [ms_name],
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
            visibility_columns=VisibilityColumns("DATA", model="MODEL_INPUT"),
        )


@pytest.mark.parametrize("command", ["imager", "hci"])
@pytest.mark.parametrize("operand,model", [("MODEL_DATA", "MODEL_DATA"), ("DATA", "VISIBILITY")])
def test_cli_refuses_duplicate_model_subtraction_before_overwrite(ms_name, tmp_path, command, operand, model):
    from typer.testing import CliRunner

    from pfb_imaging.cli import app

    path = tmp_path / "image"
    store = tmp_path / "image_I.dt" if command == "imager" else path
    store.mkdir()
    marker = store / "previous-output"
    marker.write_text("preserved")
    base = "DATA" if operand == "MODEL_DATA" else "CORRECTED_DATA"
    option = "--output-filename" if command == "imager" else "--output-dataset"
    result = CliRunner().invoke(
        app,
        [
            command,
            "--backend",
            "native",
            "--ms",
            str(ms_name),
            option,
            str(path),
            "--data-column",
            f"{base}-{operand}",
            "--model-column",
            model,
            "--overwrite",
        ],
    )
    assert result.exit_code != 0
    diagnostic = f"{result.exception} {result.output}"
    assert "subtracted twice" in diagnostic and f"--data-column {base}" in diagnostic
    assert marker.read_text() == "preserved"


def test_subtraction_allows_distinct_models_and_data_arithmetic(node):
    tree, _ = node
    group = tree.ds.attrs["data_groups"]["base"]
    for columns in (
        VisibilityColumns("DATA", "MODEL_DATA", "-"),
        VisibilityColumns("DATA", "CORRECTED_DATA", "-", model="MODEL_DATA"),
        VisibilityColumns("DATA", "MODEL_DATA", "+", model="MODEL_DATA"),
    ):
        columns.validate(tree.ds, group)


def _stokes_scratch(tree: xr.DataTree, store: Path, **options: Any) -> xr.Dataset:
    """Run imager pass 1 on one test node and open its scratch partition."""
    _, _, piece = stokes_vis(
        dc1="VISIBILITY",
        node_dt=tree,
        scratch_store=store,
        msid=0,
        bandid=0,
        timeid=0,
        counts_nx=64,
        counts_ny=64,
        counts_cell=1e-8,
        max_blength=1000,
        max_freq=1.5e9,
        freq_nominal=1.4e9,
        **options,
    )
    return xr.open_zarr(store, group=f"band0000_time0000/{piece}", chunks=None, consolidated=False)


@pytest.mark.parametrize(
    "axes,sigma",
    [((), False), (("polarization",), True), (("frequency",), False), (("frequency", "polarization"), True)],
)
def test_row_or_spectral_uncertainty_reaches_stokes_noise(node, tmp_path, axes, sigma):
    tree, _ = node
    tree = tree.isel(time=slice(0, 2), baseline_id=slice(0, 3), frequency=slice(0, 4)).copy()
    data = tree["VISIBILITY"]
    dims = data.dims[:2] + axes
    shape = tuple(tree.sizes[dim] for dim in dims)
    values = 1.0 + np.arange(np.prod(shape)).reshape(shape)
    tree["UNC"] = xr.DataArray(values, dims=dims)
    tree["FLAG"] = xr.zeros_like(tree["FLAG"])
    options = dict(sigma_column="UNC", weight_column=None) if sigma else dict(weight_column="UNC")
    expected = tree["UNC"].broadcast_like(data).values
    expected = expected**-2 if sigma else expected
    assert_allclose(read_item(tree, {}, _cfg(**options)).weight, expected)
    with _stokes_scratch(tree, tmp_path / "input.scratch", **options) as ds:
        sigma2 = (1 / expected[..., 0] + 1 / expected[..., -1]) / 8
        assert_allclose(ds.NOISE_SIGMA.values[0] ** 2, sigma2.reshape(ds.MASK.shape), rtol=1e-7)
    # Equal-size hand and channel axes cannot be silently interchanged.
    tree["UNC"] = data.real.transpose("time", "baseline_id", "polarization", "frequency")
    with pytest.raises(ValueError, match="Weight or sigma column 'UNC' has dimensions"):
        plan_images(
            [tree],
            integrations_per_image=-1,
            channels_per_image=-1,
            images_per_chunk=1,
            visibility_columns=VisibilityColumns("DATA", uncertainty="UNC"),
        )


@pytest.mark.parametrize("spectral", [False, True], ids=["broadcast-sigma", "sigma-spectrum"])
@pytest.mark.parametrize("calibrate", [False, True], ids=["raw", "gains"])
def test_msv2_sigma_in_both_imagers(writable_ms: str, tmp_path: Path, spectral: bool, calibrate: bool) -> None:
    """Use raw MSv2 sigmas even when WEIGHT describes an earlier calibration (#458)."""
    flux = np.array([12.0, 24.0])
    sigma = np.array([4.0, 8.0] if spectral else [2.0, 2.0])
    column = "SIGMA_SPECTRUM"
    with arcae.table(writable_ms, readonly=False) as tab:
        data = np.zeros_like(tab.getcol("DATA"))
        data[:, :2, :] = flux[:, None]
        tab.putcol("DATA", data)
        tab.putcol("FLAG", np.zeros(data.shape, dtype=bool))
        tab.putcol("SIGMA", np.full_like(tab.getcol("SIGMA"), 2.0))
        assert column not in tab.columns()
        if spectral:
            tab.addcols({column: ms_descriptor("MAIN", complete=True)[column]}, None)
            spectrum = np.full(data.shape, 4.0, dtype=np.float32)
            spectrum[:, :2, :] = sigma[:, None]
            tab.putcol(column, spectrum)

    with xr.open_datatree(writable_ms, **get_engine(writable_ms)) as dt:
        tree = dt[select_vis_nodes(dt)[0].path].isel(time=slice(0, 2), baseline_id=slice(0, 3), frequency=slice(0, 2))
        term = None
        if calibrate:
            ants = tree["antenna_xds"].antenna_name.values
            gains = np.full((2, 2, len(ants), 1, 2), 2.0, dtype=np.complex128)
            flags = np.zeros(gains.shape[:-1], dtype=np.int8)
            term = _write_term(
                tmp_path / "g.qc", [({}, tree.time.values, tree.frequency.values, gains, flags)], ants=ants
            )

        # The two antenna gains multiply. Each hand's sigma is divided by the same factor as its flux.
        scale = 4 if calibrate else 1
        cfg = _cfg(dc1="DATA", weight_column=None, sigma_column=column, robustness=None, psf_out=False)
        inp = read_item(tree, {}, cfg, gain_spec=term)
        weights = 1 / sigma**2
        assert_allclose(inp.weight, np.broadcast_to(weights[:, None], inp.weight.shape))
        image = image_item(inp, cfg, None, 128, 128)
        assert_allclose(image["cube"][0, 64, 64], np.average(flux, weights=weights) / scale, rtol=1e-6)

        with _stokes_scratch(
            tree, tmp_path / "sigma.scratch", sigma_column=column, gain_spec=term, wgt_mode="l2"
        ) as ds:
            assert_allclose(ds.VIS.values, np.broadcast_to(flux / scale, ds.VIS.shape))
            # Averaging two independent hands and taking one real component gives sigma / 2.
            assert_allclose(ds.NOISE_SIGMA.values, np.broadcast_to(sigma / (2 * scale), ds.NOISE_SIGMA.shape))


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_invalid_sigma_flags_the_sample_in_both_imagers(node, tmp_path, bad):
    """A zero, negative or NaN sigma flags its sample instead of spoiling the band's weights."""
    tree, _ = node
    tree = tree.isel(time=slice(0, 2), baseline_id=slice(0, 3), frequency=slice(0, 4)).copy()
    sample = (0, 1, 2, 0)
    sigma = np.ones(tree["VISIBILITY"].shape)
    sigma[sample] = bad
    tree["UNC"] = xr.DataArray(sigma, dims=tree["VISIBILITY"].dims)
    tree["FLAG"] = xr.zeros_like(tree["FLAG"])
    reference = tree.copy()
    reference["UNC"] = xr.ones_like(tree["UNC"])
    flags = np.zeros(tree["FLAG"].shape, dtype=bool)
    flags[sample] = True
    reference["FLAG"] = xr.DataArray(flags, dims=tree["FLAG"].dims)

    options = dict(sigma_column="UNC", weight_column=None)
    inp = read_item(tree, {}, _cfg(**options))
    assert inp.flag[sample] and inp.weight[sample] == 0
    with (
        _stokes_scratch(tree, tmp_path / "bad.scratch", **options) as ds,
        _stokes_scratch(reference, tmp_path / "ref.scratch", **options) as ref,
    ):
        for var in ("VIS", "WEIGHT", "WSUM_VALUE"):
            assert np.isfinite(ds[var].values).all(), var
        # NOISE_SIGMA is infinite exactly where the reference flags the sample.
        for var in ("VIS", "WEIGHT", "WSUM_VALUE", "NOISE_SIGMA", "MASK"):
            assert_allclose(ds[var].values, ref[var].values, err_msg=var)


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
    assert inp.time_unix[0] == tree.time.values[0]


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


def _uv_selection_case(node):
    tree, sel = node
    inp = read_item(tree, {"time": slice(0, 1), "frequency": slice(0, sel.nchan)}, _cfg())
    r = np.linalg.norm(inp.uvw[..., :2], axis=-1)[..., None] * inp.freq / lightspeed
    lo, hi = np.quantile(r, [0.25, 0.75])
    reject = (r < lo) | (r > hi)
    assert reject.any() and (~reject).any()
    rng = np.random.default_rng(418)
    inp = replace(inp, data=rng.normal(size=inp.data.shape).astype(inp.data.dtype))
    return inp, r, lo, hi, np.median(r), reject


def test_uv_cuts_match_flagged_input_under_briggs(node):
    inp, _, lo, hi, _, reject = _uv_selection_case(node)
    want = image_item(replace(inp, flag=inp.flag | reject[..., None]), _cfg(), None, 128, 128)
    got = image_item(inp, _cfg(uv_selection=UVSelection(lo, hi)), None, 128, 128)
    assert got["weight"][0] > 0
    for key in ("cube", "psf", "weight"):
        assert_allclose(got[key], want[key], rtol=1e-6, atol=1e-7)


def test_uv_taper_matches_tapered_input_under_natural_weighting(node):
    inp, r, lo, hi, sigma, reject = _uv_selection_case(node)
    reference = replace(
        inp,
        flag=inp.flag | reject[..., None],
        weight=inp.weight * -np.expm1(-0.5 * (r / sigma) ** 2)[..., None],
    )
    want = image_item(reference, _cfg(robustness=None), None, 128, 128)
    got = image_item(inp, _cfg(robustness=None, uv_selection=UVSelection(lo, hi, sigma)), None, 128, 128)
    for key in ("cube", "psf", "weight"):
        assert_allclose(got[key], want[key], rtol=1e-6, atol=1e-7)


def test_uv_taper_survives_uniform_weighting(node):
    # The HCI density is the weight sum per cell. A tapered density would divide
    # the taper straight back out at robust -2, so the density must stay untapered.
    inp, _, lo, hi, sigma, _ = _uv_selection_case(node)
    cfg = dict(robustness=-2.0, filter_counts_level=0, weight_grid_out=True)
    untapered = image_item(inp, _cfg(**cfg, uv_selection=UVSelection(lo, hi)), None, 128, 128)
    tapered = image_item(inp, _cfg(**cfg, uv_selection=UVSelection(lo, hi, sigma)), None, 128, 128)
    assert untapered["weight_grid"].any()
    np.testing.assert_array_equal(tapered["weight_grid"], untapered["weight_grid"])
    # every kept sample has taper < 1, so the uniform weight sum must drop
    assert tapered["weight"][0] < 0.9 * untapered["weight"][0]
    assert np.abs(tapered["psf"] - untapered["psf"]).max() > 1e-2


def test_worker_telemetry_times_the_read_and_each_imaging_section(ms_name, node, tmp_path, monkeypatch):
    """The worker's per-image clock: a prefetched read is timed apart from the wait on it.

    With PFB_CPROFILE_DIR set, close writes the worker's one capture of its calls.
    """
    import pstats

    from pfb_imaging.core.hci import WorkItem
    from pfb_imaging.hci.actors import HciWorkerImpl
    from pfb_imaging.hci.stokes2im import IMAGE_SECTIONS
    from pfb_imaging.utils.memprof import CPROFILE_DIR_ENV, MEMRAY_DIR_ENV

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

    def fake_gains(spec, scan_name, times_unix, freqs, antenna_names, field_name=None, revision=None):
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
    monkeypatch.setattr(gains_module, "load_node_gains", fake_gains)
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


@pytest.mark.parametrize("kind,mode", [("scalar", "l2"), ("diagonal", "l2"), ("diagonal", "minvar"), ("full", "l2")])
def test_calibrated_residual_and_noise_from_a_real_gain_table(node, tmp_path, kind, mode):
    from pfb_imaging.utils.gains import subtract_gained_model
    from pfb_imaging.utils.weighting import weight_data

    tree, _ = node
    tree = tree.isel(time=slice(0, 2), baseline_id=slice(0, 3), frequency=slice(0, 2)).copy()
    inp = read_item(tree, {}, _cfg())
    rng = np.random.default_rng(19)
    nt, nb, nf, nc = inp.data.shape
    assert nc == 4
    ants = tree["antenna_xds"].antenna_name.values
    model = rng.normal(size=inp.data.shape) + 1j * rng.normal(size=inp.data.shape)
    sky = rng.normal(size=inp.data.shape) + 1j * rng.normal(size=inp.data.shape)
    if kind == "full":
        j = rng.normal(size=(nt, nf, len(ants), 2, 2)) + 1j * rng.normal(size=(nt, nf, len(ants), 2, 2))
        j += 2 * np.eye(2)
        j[1, 1, inp.ant2[0], 0] = j[1, 1, inp.ant2[0], 1]  # singular at one sample
        matrix = j
    else:
        nhand = 1 if kind == "scalar" else 2
        j = rng.normal(size=(nt, nf, len(ants), nhand)) + 1j * rng.normal(size=(nt, nf, len(ants), nhand))
        j[1, 1, inp.ant2[0], 0] = 0
        matrix = j[..., None] * np.eye(2)
    gain_flags = np.zeros(j.shape[:3], dtype=np.int8)
    gain_flags[0, 0, inp.ant2[0]] = 1
    # Reverse the gain table antenna axis: the readers must align by name.
    spec = _write_term(
        tmp_path / "g.qc",
        [
            (
                {},
                tree.time.values,
                tree.frequency.values,
                j.reshape(nt, nf, len(ants), 1, -1)[:, :, ::-1],
                gain_flags[:, :, ::-1, None],
            )
        ],
        ncorr=int(np.prod(j.shape[3:])),
        ants=list(ants[::-1]),
    )
    jp = matrix[:, :, inp.ant1].swapaxes(1, 2)
    jqh = matrix[:, :, inp.ant2].swapaxes(1, 2).conj().swapaxes(-1, -2)
    corrupted = (jp @ (model + sky).reshape(nt, nb, nf, 2, 2) @ jqh).reshape(inp.data.shape)
    dims = tree["VISIBILITY"].dims
    tree["OBS"] = xr.DataArray(corrupted, dims=dims)
    tree["MODEL"] = xr.DataArray(model, dims=dims)
    tree["W"] = xr.DataArray(rng.uniform(0.2, 3, size=model.shape), dims=dims)
    tree["FLAGS"] = xr.DataArray(np.zeros(model.shape, dtype=bool), dims=dims)
    taper = UVSelection(sigma=5000)
    cfg = _cfg(
        dc1="OBS",
        dirty=True,
        model_column="MODEL",
        flag_column="FLAGS",
        weight_column="W",
        product="IQUV",
        wgt_mode=mode,
        robustness=None,
        psf_out=False,
        uv_selection=taper,
    )
    measured = read_item(
        tree,
        {},
        cfg,
        gain_spec=spec,
    )
    residual = subtract_gained_model(measured.data, measured.model, measured.flag, measured.jones, inp.ant1, inp.ant2)
    vis, wgt = weight_data(
        residual, measured.weight, measured.flag, measured.jones, inp.ant1, inp.ant2, "linear", "IQUV", "4", mode
    )

    paired = image_item(measured, cfg, None, 128, 128)
    cfg_single = replace(cfg, dirty=False, model_column=None)
    dirty = image_item(replace(measured, model=None), cfg_single, None, 128, 128)
    sky_only = (jp @ sky.reshape(nt, nb, nf, 2, 2) @ jqh).reshape(inp.data.shape)
    primary = image_item(replace(measured, data=sky_only, model=None), cfg_single, None, 128, 128)
    assert_allclose(paired["dirty"], dirty["cube"], atol=1e-7)
    assert_allclose(paired["cube"], primary["cube"], atol=1e-7)

    store = tmp_path / "cal.scratch"
    _, _, name = stokes_vis(
        dc1="OBS",
        model_column="MODEL",
        weight_column="W",
        flag_column="FLAGS",
        gain_spec=spec,
        node_dt=tree,
        scratch_store=store,
        bandid=0,
        timeid=0,
        msid=0,
        product="IQUV",
        wgt_mode=mode,
        uv_selection=taper,
        counts_nx=64,
        counts_ny=64,
        counts_cell=1e-8,
        freq_nominal=1.4e9,
        max_blength=1000,
        max_freq=1.5e9,
    )
    with xr.open_zarr(store, group=f"band0000_time0000/{name}", consolidated=False, chunks=None) as ds:
        mask = ~measured.flag.any(axis=-1)
        assert mask.any() and not mask[0, 0, 0] and not mask[1, 0, 1]
        np.testing.assert_array_equal(ds.MASK.values, mask.reshape(nt * nb, nf))
        assert ds.COUNTS_VALUE.values.sum() == mask.sum()
        assert_allclose(ds.VIS.values, vis.reshape(4, nt * nb, nf), atol=1e-11)
        radius = np.linalg.norm(measured.uvw[..., :2], axis=-1)[:, :, None] * measured.freq / 299792458
        tweight = -np.expm1(-0.5 * (radius / taper.sigma) ** 2)
        assert_allclose(ds.WEIGHT.values, (wgt * tweight).reshape(4, nt * nb, nf))
        for t, b, f in zip(*np.nonzero(mask)):
            # Apply the calibrated Stokes linear map to each of the four unit input hands.
            # Independent circular complex noise has half its variance in each real component.
            transform = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, -1j, 1j, 0]]) * 0.5
            corrected = np.linalg.inv(jp[t, b, f]) @ np.eye(4).reshape(4, 2, 2) @ np.linalg.inv(jqh[t, b, f])
            response = transform @ corrected.reshape(4, 4).T
            variance = (np.abs(response) ** 2 / measured.weight[t, b, f]).sum(axis=1) / 2
            assert_allclose(ds.VIS.values[:, t * nb + b, f], transform @ sky[t, b, f], atol=1e-11)
            assert_allclose(ds.NOISE_SIGMA.values[:, t * nb + b, f] ** 2, variance, rtol=1e-11)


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
    cfg_m = replace(cfg_m, dirty=True)
    cfg_d = replace(cfg_d, dirty=True)
    with_model = image_item(read_item(tree, region, cfg_m), cfg_m, None, 128, 128)
    difference = image_item(read_item(tree, region, cfg_d), cfg_d, None, 128, 128)
    cfg_dirty = replace(cfg_m, dirty=False, model_column=None)
    dirty_ref = image_item(read_item(tree, region, cfg_dirty), cfg_dirty, None, 128, 128)["cube"]
    assert np.abs(dirty_ref).max() > 0
    for paired in (with_model, difference):
        assert_allclose(paired["dirty"], dirty_ref, rtol=0, atol=1e-6 * np.abs(dirty_ref).max())
    assert np.abs(with_model["cube"]).max() > 0
    assert_allclose(with_model["cube"], difference["cube"], rtol=0, atol=1e-6 * np.abs(difference["cube"]).max())


def test_dirty_shares_the_psf_and_keeps_the_unsubtracted_data(node, monkeypatch):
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
    paired = image_item(replace(inp, model=0.25 * inp.data), replace(cfg, dirty=True), None, 128, 128)
    assert len(calls) == 6
    assert_allclose(paired["dirty"], reference["cube"], rtol=0, atol=1e-6)
    assert_allclose(paired["cube"], 0.75 * reference["cube"], rtol=0, atol=1e-6)
    assert_allclose(paired["weight"], reference["weight"])

    # read_item supplies a separate dirty input (dc1) when --data-column subtracts dc2
    separate = image_item(replace(inp, dirty=-2 * inp.data), replace(cfg, dirty=True), None, 128, 128)
    assert_allclose(separate["cube"], reference["cube"], rtol=0, atol=1e-6)
    assert_allclose(separate["dirty"], -2 * reference["cube"], rtol=0, atol=1e-6)

    calls.clear()
    aliased = image_item(inp, replace(cfg, dirty=True), None, 128, 128)
    assert aliased["dirty"] is aliased["cube"] and len(calls) == 4


@pytest.mark.parametrize("robustness", [-2.0, 0.0])
def test_weight_grid_labels_each_sample_by_its_folded_uv(node, robustness):
    """Each sample's factor sits under the cell labelled (u, v) or (-u, -v); unsampled cells are 0."""
    tree, _ = node
    # 72 pixels at this padding give 112 v rows. The origin in wavelengths rounded below row 56.
    cell_rad = 13.75 * np.pi / 60 / 60 / 180
    cfg = _cfg(nx=64, ny=72, cell_rad=cell_rad, min_padding=1.55, robustness=robustness, weight_grid_out=True)
    inp = read_item(tree, {"time": slice(0, 1), "frequency": slice(0, 1)}, cfg)
    nx_pad, ny_pad = (padded_axis_size(size, cfg.min_padding) for size in (cfg.nx, cfg.ny))
    du, dv = 1 / (nx_pad * cfg.cell_rad), 1 / (ny_pad * cfg.cell_rad)
    # Positive v, negative v folded to (-u, -v), and the boundary at v=0.
    baselines = np.flatnonzero(inp.ant1 != inp.ant2)[:6]
    uv = np.array([[4.2 * du, 2.7 * dv], [-1.3 * du, -3.6 * dv], [6.25 * du, 0.0]])
    inp.flag[:] = True
    inp.flag[:, baselines] = False
    inp.weight[:] = 2
    inp.uvw[:] = 0
    # Pair each sample with a neighbour in the same cell. Splitting the zero-v
    # pair across two rows would change its imaging weights even with export off.
    inp.uvw[:, baselines, :2] = np.concatenate([uv, uv + [0, dv / 8]]) * lightspeed / inp.freq[0]
    natural = image_item(inp, replace(cfg, robustness=None, weight_grid_out=False), None, 128, 128)
    robust = image_item(inp, cfg, None, 128, 128)
    without_export = image_item(inp, replace(cfg, weight_grid_out=False), None, 128, 128)
    assert_allclose(without_export["weight"], robust["weight"], rtol=1e-6, atol=0)
    assert_allclose(without_export["psf"], robust["psf"], rtol=1e-6, atol=1e-7)
    grid = robust["weight_grid"]
    v_axis, u_axis = weight_grid_axes(ny_pad, nx_pad, cfg.cell_rad)
    assert grid.shape == (1, ny_pad // 2, nx_pad) and grid.dtype == np.float32
    folded = np.where(uv[:, 1:] < 0, -uv, uv)
    expected = {(np.argmin(np.abs(v_axis - v)), np.argmin(np.abs(u_axis - u))) for u, v in folded}
    assert set(zip(*np.nonzero(grid[0]))) == expected
    # equal densities give all three cells one factor: the ratio of the summed weights
    for iv, iu in expected:
        assert grid[0, iv, iu] == pytest.approx(robust["weight"][0] / natural["weight"][0], rel=1e-5)
        assert 0 < grid[0, iv, iu] < 1


def test_super_uniform_grid_reports_natural_weight_for_nonpositive_divisors() -> None:
    """The diagnostic agrees with the weights applied after cancellation in the box sum."""
    # At one-metre wavelength and with unit uv bins, these hit (u, v) cells (2, 6), (4, 6), (7, 6).
    uvw = np.array([[-2.5, 1.5, 0.0], [-0.5, 1.5, 0.0], [2.5, 1.5, 0.0]])
    freq = np.array([lightspeed])
    natural = np.array([1e20, 1.0, 0.5])[None, :, None]
    mask = np.ones((3, 1), dtype=np.uint8)
    density = _compute_counts(uvw, freq, mask, natural, 10, 10, 0.1, 0.1, np.float64, vsign=1.0, packed_v=True)
    divisor = box_sum_counts(density, npix_super=1)
    # Model the cancellation at the two faint cells explicitly: different box-sum
    # implementations can round differently. The comparison is to the applied weights.
    divisor[0, [4, 7], 6] = [0.0, -0.5]
    applied = counts_to_weights(
        divisor, uvw, freq, natural.copy(), mask, 10, 10, 0.1, 0.1, -2.0, vsign=1.0, packed_v=True
    )
    np.testing.assert_array_equal(applied[0, 1:], natural[0, 1:])

    grid = weight_grid_factors(divisor, density > 0)
    assert_allclose(grid[0, 1, [2, 4, 7]], (applied / natural).ravel(), rtol=1e-6, atol=0)
    assert np.count_nonzero(grid) == 3


def test_dirty_reads_the_first_column_under_the_shared_mask(node):
    """With 'A-B', --dirty reads A alone; a sample bad in B is masked in both images."""
    tree, _ = node
    region = {"time": slice(0, 1), "frequency": slice(0, 1)}
    cfg = _cfg(weight_column=None)
    base = read_item(tree, region, cfg)
    cross = np.flatnonzero((base.ant1 != base.ant2) & ~base.flag[0, :, 0].any(axis=-1))[:2]
    assert len(cross) == 2
    other = tree.ds[cfg.dc1].copy(data=0.25 * tree.ds[cfg.dc1].values)
    other.values[0, cross[0], 0, 0] = np.nan
    tree["OTHER"] = other
    cfg = replace(cfg, dc2="OTHER", operator="-")
    plain = read_item(tree, region, cfg)
    assert plain.dirty is None
    inp = read_item(tree, region, replace(cfg, dirty=True))
    np.testing.assert_array_equal(inp.flag, plain.flag)
    # read_item flags per correlation; image_item masks the whole sample
    assert inp.flag[0, cross[0], 0, 0] and not inp.flag[0, cross[1], 0].any()
    first = tree.ds[cfg.dc1].isel(region).values
    good = ~inp.flag
    np.testing.assert_array_equal(inp.dirty[good], first[good])
    np.testing.assert_allclose(inp.data[good], 0.75 * first[good], rtol=1e-6)
    assert np.isfinite(inp.dirty).all() and inp.dirty[0, cross[0], 0, 0] == 0
