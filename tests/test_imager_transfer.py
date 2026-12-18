"""imager --transfer-model-from (#309): upfront refusals and the pass-2 residual."""

from pathlib import Path

import numpy as np
import pytest

from pfb_imaging.core import imager as imager_mod
from pfb_imaging.core.imager import imager as imager_core


def _ms_radec(ms_name):
    import arcae

    with arcae.table(f"{ms_name}::FIELD") as tab:
        return tuple(float(v) for v in np.asarray(tab.getcol("PHASE_DIR")).squeeze())


def _write_mds(
    path,
    *,
    radec,
    cell_rad,
    stokes=("I",),
    nx=32,
    ny=32,
    freqs=(1.0e9, 1.1e9),
    flux_scale=None,
    freq_bounds=True,
    attrs=None,
):
    from pfb_model_spec.utils.io import build_mds_dataset

    freqs = np.asarray(freqs)
    ns = len(stokes)
    coeffs = np.ones((ns, 1, 1))  # one flat-spectrum component per plane
    ds = build_mds_dataset(
        coeffs,
        np.array([ny // 2]),
        np.array([nx // 2]),
        "t0",
        ["t0"],
        "t",
        "f",
        np.array([1.62393461e9]),
        freqs,
        cell_rad,
        nx,
        ny,
        0.0,
        0.0,
        False,
        True,
        False,
        radec,
        list(stokes),
        "test",
        freq_bounds=np.stack([freqs - 5e7, freqs + 5e7], axis=1) if freq_bounds else None,
        flux_scale=flux_scale,
    )
    # the fit weighting, written as landmanbester/pfb-model-spec#57 records it
    ds.attrs.update(attrs or {})
    ds.to_zarr(str(path), mode="w")
    return str(path)


def _no_ray(monkeypatch):
    def _boom(*a, **kw):
        raise AssertionError("init_ray was called: the guard fired too late")

    monkeypatch.setattr(imager_mod, "init_ray", _boom)


def test_transfer_refuses_a_missing_product_before_ray(ms_name, tmp_path, monkeypatch):
    _no_ray(monkeypatch)
    mds = _write_mds(tmp_path / "q.mds", radec=_ms_radec(ms_name), cell_rad=1e-5, stokes=("Q",))
    with pytest.raises(ValueError, match="missing"):
        imager_core(
            [Path(ms_name)],
            str(tmp_path / "out"),
            product="I",
            transfer_model_from=mds,
            overwrite=True,
            keep_ray_alive=True,
            log_directory=str(tmp_path / "logs"),
        )


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(l2_reweight_dof=5.0), "needs --transfer-model-from"),
        (dict(l2_reweight_dof=-1.0, transfer_model_from="m"), "must be positive"),
        (dict(l2_reweight_dof=5.0, transfer_model_from="m", fit={"weighting": "uniform"}), "weighting"),
        pytest.param(
            dict(
                l2_reweight_dof=5.0,
                transfer_model_from="m",
                uv_taper=100.0,
                fit={"weighting": "briggs", "robustness": 0.0, "weight_density": "weights"},
            ),
            "model fitted with --weight-density counts",
            id="tapered-fit-density",
        ),
    ],
)
def test_l2_refusals_before_ray(ms_name, tmp_path, monkeypatch, kw, match):
    """L2 reweighting needs a transferred model, a sane dof and a known fit weighting, checked before Ray (#432)."""
    _no_ray(monkeypatch)
    fit = kw.pop("fit", None)
    if kw.get("transfer_model_from") == "m":
        kw["transfer_model_from"] = _write_mds(tmp_path / "m.mds", radec=_ms_radec(ms_name), cell_rad=1e-5, attrs=fit)
    with pytest.raises(ValueError, match=match):
        imager_core(
            [Path(ms_name)],
            str(tmp_path / "out"),
            overwrite=True,
            keep_ray_alive=True,
            log_directory=str(tmp_path / "logs"),
            **kw,
        )


@pytest.mark.parametrize(
    "fit, weight_column, warned",
    [
        ({}, "WEIGHT", ["does not record the weighting"]),
        ({"weighting": "natural"}, "WEIGHT", []),
        ({"weighting": "briggs", "robustness": 0.0, "weight_density": "counts"}, "WEIGHT", []),
        ({"weighting": "natural"}, None, ["calibrated"]),
    ],
)
def test_l2_reads_the_fit_weighting_before_ray(ms_name, tmp_path, monkeypatch, fit, weight_column, warned):
    """An unknown fit weighting, or uncalibrated unit weights, is said out loud, not refused (D72).

    Captured off the module logger: the pfb root logger does not propagate, so caplog sees nothing.
    """
    _no_ray(monkeypatch)
    warnings, infos = [], []
    monkeypatch.setattr(imager_mod.log, "warning", lambda msg, *a, **k: warnings.append(str(msg)))
    monkeypatch.setattr(imager_mod.log, "info", lambda msg, *a, **k: infos.append(str(msg)))
    mds = _write_mds(tmp_path / "fit.mds", radec=_ms_radec(ms_name), cell_rad=1e-9, attrs=fit)
    with pytest.raises(AssertionError, match="init_ray was called"):
        imager_core(
            [Path(ms_name)],
            str(tmp_path / "out"),
            product="I",
            field_of_view=1.0,
            transfer_model_from=mds,
            l2_reweight_dof=5.0,
            weight_column=weight_column,
            overwrite=True,
            keep_ray_alive=True,
            log_directory=str(tmp_path / "logs"),
        )
    l2_warnings = [w for w in warnings if "L2" in w or "weighting" in w]
    assert len(l2_warnings) == len(warned) and all(m in w for m, w in zip(warned, l2_warnings)), l2_warnings
    weighting = fit.get("weighting", "unknown")
    assert any(f"against the model's {weighting} fit weighting" in m for m in infos)


def test_transfer_refuses_a_missing_path_before_ray(ms_name, tmp_path, monkeypatch):
    _no_ray(monkeypatch)
    with pytest.raises(ValueError, match="No .mds"):
        imager_core(
            [Path(ms_name)],
            str(tmp_path / "out"),
            transfer_model_from=str(tmp_path / "nope.mds"),
            overwrite=True,
            keep_ray_alive=True,
            log_directory=str(tmp_path / "logs"),
        )


def test_transfer_checks_an_apparent_model_before_ray(ms_name, tmp_path, monkeypatch):
    """An apparent model is valid with 1/n alone, but a primary beam would attenuate it twice."""
    _no_ray(monkeypatch)
    mds = _write_mds(tmp_path / "app.mds", radec=_ms_radec(ms_name), cell_rad=1e-5, flux_scale="apparent")
    kwargs = dict(
        ms=[Path(ms_name)],
        output_filename=str(tmp_path / "out"),
        product="I",
        field_of_view=1.0,
        transfer_model_from=mds,
        overwrite=True,
        keep_ray_alive=True,
        log_directory=str(tmp_path / "logs"),
    )
    with pytest.raises(ValueError, match="intrinsic-flux model"):
        imager_core(**kwargs, beam_model="L", beam=False)
    with pytest.raises(AssertionError, match="init_ray was called"):
        imager_core(**kwargs, beam=True)


@pytest.mark.parametrize("flux_scale", ["intrinsic", None])
def test_transfer_accepts_an_intrinsic_or_legacy_model(ms_name, tmp_path, monkeypatch, flux_scale):
    """Reaching init_ray means every pre-Ray transfer check passed, the geometry included."""
    _no_ray(monkeypatch)
    warnings = []
    monkeypatch.setattr(imager_mod.log, "warning", warnings.append)
    # a model cell much finer than the run's: coarsening is no longer refused
    mds = _write_mds(tmp_path / "ok.mds", radec=_ms_radec(ms_name), cell_rad=1e-9, flux_scale=flux_scale)
    with pytest.raises(AssertionError, match="init_ray was called"):
        imager_core(
            [Path(ms_name)],
            str(tmp_path / "out"),
            product="I",
            field_of_view=1.0,
            transfer_model_from=mds,
            overwrite=True,
            keep_ray_alive=True,
            log_directory=str(tmp_path / "logs"),
        )
    assert sum("no primary beam" in w for w in warnings) == int(flux_scale == "intrinsic")


def test_check_transfer_geometry(tmp_path):
    from pfb_model_spec.utils.spec import open_mds

    from pfb_imaging.core.imager import check_transfer_geometry

    radec = (1.0, -0.5)
    ds = open_mds(_write_mds(tmp_path / "m.mds", radec=radec, cell_rad=1e-5))

    # the cell no longer enters: the render remaps flux-conservingly (pfb-model-spec#32)
    check_transfer_geometry(ds, grid_radec=radec)
    # RA either side of zero is a tiny separation, not ~2 pi
    ds0 = open_mds(_write_mds(tmp_path / "z.mds", radec=(1e-12, -0.5), cell_rad=1e-5))
    check_transfer_geometry(ds0, grid_radec=(2 * np.pi - 1e-12, -0.5))

    with pytest.raises(ValueError, match="[Tt]angent"):
        check_transfer_geometry(ds, grid_radec=(1.0, -0.4))


def test_transfer_coverage_warning_uses_the_rendered_frequencies(tmp_path):
    from pfb_model_spec.utils.spec import open_mds

    from pfb_imaging.core.imager import transfer_coverage_warning, transfer_freq_coverage

    radec = (1.0, -0.5)
    # freq_bounds = fitted freqs -/+ 50 MHz
    cov = transfer_freq_coverage(open_mds(_write_mds(tmp_path / "m.mds", radec=radec, cell_rad=1e-5)))
    assert cov == (0.95e9, 1.15e9, True)
    assert transfer_coverage_warning([0.96e9, 1.14e9], cov) is None
    msg = transfer_coverage_warning([1.0e9, 1.3e9], cov)
    assert "extrapolated" in msg and "1300.000 MHz" in msg and "freq_bounds)" in msg

    # a legacy .mds: coverage is the fitted (effective) frequencies, so a run with
    # identical settings renders exactly at them and must not warn -- the nominal
    # band centres, which lie outside them, never enter the check
    legacy = open_mds(_write_mds(tmp_path / "l.mds", radec=radec, cell_rad=1e-5, freq_bounds=False))
    cov = transfer_freq_coverage(legacy)
    assert cov == (1.0e9, 1.1e9, False)
    assert transfer_coverage_warning(legacy.freqs.values * (1 + 1e-12), cov) is None
    msg = transfer_coverage_warning([0.9e9, 1.05e9], cov)
    assert "900.000 MHz" in msg and "1050" not in msg and "records no freq_bounds" in msg


def test_transfer_refuses_a_tangent_point_mismatch_before_ray(ms_name, tmp_path, monkeypatch):
    """Geometry is only known after the MS metadata read, which still precedes init_ray."""
    _no_ray(monkeypatch)
    ra, dec = _ms_radec(ms_name)
    mds = _write_mds(tmp_path / "off.mds", radec=(ra, dec + 1e-3), cell_rad=1e-5)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="[Tt]angent point mismatch"):
        imager_core(
            [Path(ms_name)],
            str(out),
            channels_per_image=2,
            product="I",
            field_of_view=1.0,
            transfer_model_from=mds,
            overwrite=True,
            keep_ray_alive=True,
            log_directory=str(tmp_path / "logs"),
        )
    assert not list(Path(f"{out}_I.scratch").glob("band*"))


def test_transfer_path_is_resolved_to_absolute(ms_name, tmp_path, monkeypatch):
    _no_ray(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _write_mds(tmp_path / "rel.mds", radec=_ms_radec(ms_name), cell_rad=1e-5, stokes=("Q",))
    # relative path that only resolves from tmp_path; the product refusal proves it was opened
    with pytest.raises(ValueError, match="missing"):
        imager_core(
            [Path(ms_name)],
            "out",
            product="I",
            transfer_model_from="rel.mds",
            overwrite=True,
            keep_ray_alive=True,
            log_directory=str(tmp_path / "logs"),
        )


def test_transfer_planes_follow_the_band_corr():
    from pfb_imaging.core.imager import _transfer_planes

    assert _transfer_planes(["I", "Q", "U", "V"], ["I"]) == [0]
    assert _transfer_planes(["I", "V"], ["V", "I"]) == [1, 0]


def test_residual_sweep_holds_one_streamed_partition():
    """Partition N is freed before the iterator loads N+1, so pass 2 holds one at a time."""
    import weakref

    import xarray as xr

    from pfb_imaging.operators.gridder import residual_from_partitions

    held = []  # whether the previous partition's arrays were still alive at each advance

    def parts(k):
        prev = None
        for _ in range(k):
            held.append(prev is not None and prev() is not None)
            sub = xr.Dataset(
                {
                    "UVW": (("row", "three"), np.array([[10.0, 20.0, 0.0], [30.0, -5.0, 0.0]])),
                    "WEIGHT": (("corr", "row", "chan"), np.ones((1, 2, 1), np.float32)),
                    "MASK": (("row", "chan"), np.ones((2, 1), np.uint8)),
                    "FREQ": (("chan",), np.array([1e9])),
                    "BEAM": (("corr", "y", "x"), np.ones((1, 16, 16), np.float32)),
                }
            )
            prev = weakref.ref(sub["WEIGHT"].values)
            yield sub
            del sub

    dirty = np.zeros((1, 16, 16), np.float32)
    model = np.zeros_like(dirty)
    model[0, 8, 8] = 1
    residual_from_partitions(dirty, parts(3), model, 1e-5, epsilon=1e-4, do_wgridding=False)
    assert held == [False, False, False]


def _truth_mds(ms, sky_truth, ms_meta, common, tmp_path):
    """Image ``ms`` once and write the injected sky at its bands' frequencies as an .mds.

    Returns:
        ``(mds_path, model, wsum, dirty_peak, bdirty_peak)``: the model cube
        ``(band, 1, ny, nx)``, the first run's total wsum and its wsum-normalised
        DIRTY and BDIRTY peaks.
    """
    import xarray as xr
    from pfb_model_spec.utils.io import model_to_ds

    from pfb_imaging.operators.gridder import wgridder_conventions

    first = str(tmp_path / "first")
    imager_core([Path(ms)], first, **common)
    dt = xr.open_datatree(first + "_I.dt", engine="zarr", chunks=None)
    try:
        nodes = sorted(n for n in dt.children if n.startswith("band"))
        freq_out = np.array([float(dt[n].ds.attrs["freq_out"]) for n in nodes])
        time_out = np.array([float(dt[nodes[0]].ds.attrs["time_out"])])
        radec = (float(dt[nodes[0]].ds.attrs["ra"]), float(dt[nodes[0]].ds.attrs["dec"]))
        wsum = sum(float(dt[n].ds.WSUM.values[0]) for n in nodes)
        dirty_peak = float(np.abs(sum(dt[n].ds.DIRTY[0] for n in nodes).values).max() / wsum)
        bdirty_peak = float(np.abs(sum(dt[n].ds.BDIRTY[0] for n in nodes).values).max() / wsum)
    finally:
        dt.close()

    nx, ny = sky_truth.nx, sky_truth.ny
    model = np.zeros((freq_out.size, 1, ny, nx))
    for b, f in enumerate(freq_out):
        for s in range(sky_truth.lpix.size):
            ix = nx // 2 - int(sky_truth.lpix[s])
            iy = ny // 2 + int(sky_truth.mpix[s])
            model[b, 0, iy, ix] = sky_truth.ref_flux[s] * (f / ms_meta.freq0) ** sky_truth.alpha[s]
    flip_u, flip_v, flip_w, x0, y0 = wgridder_conventions(0.0, 0.0)
    mds_path = str(tmp_path / "truth.mds")
    model_to_ds(
        time=time_out,
        freq=freq_out,
        fsel=np.ones(freq_out.size, dtype=bool),
        model=model,
        wgt=np.ones((freq_out.size, 1)),
        mds_name=mds_path,
        cell_rad=sky_truth.cell_rad,
        nx=nx,
        ny=ny,
        x0=x0,
        y0=y0,
        flip_u=flip_u,
        flip_v=flip_v,
        flip_w=flip_w,
        radec=radec,
        stokes=["I"],
        writer_version="test",
    )
    return mds_path, model, wsum, dirty_peak, bdirty_peak


@pytest.mark.slow
def test_transferred_truth_nulls_the_residual(sky_truth, ms_meta, ms_name, tmp_path):
    """Transfer the injected sky; pass 2's RESIDUAL must be ~0 and deconv must resume.

    Same construction as test_imager_degrid_nulls_the_residual, but the
    subtraction happens in the imager's pass 2 instead of via degrid.
    """
    import xarray as xr

    common = dict(
        channels_per_image=4,
        integrations_per_image=-1,
        product="I",
        nx=sky_truth.nx,
        ny=sky_truth.ny,
        cell_size=sky_truth.cell_size,
        robustness=0.0,
        psf=True,
        fits_mfs=False,
        fits_cubes=False,
        overwrite=True,
        keep_ray_alive=True,
    )
    mds_path, model, wsum, dirty_peak, bdirty_peak = _truth_mds(ms_name, sky_truth, ms_meta, common, tmp_path)
    nx, ny = sky_truth.nx, sky_truth.ny

    second = str(tmp_path / "second")
    fits_dir = tmp_path / "fits"
    imager_core(
        [Path(ms_name)],
        second,
        transfer_model_from=mds_path,
        **{**common, "fits_mfs": True},
        fits_output_folder=str(fits_dir),
        fits_per_partition=True,
    )
    # the transferred residual reaches FITS beside the dirty image
    assert list(fits_dir.glob("*_residual_*mfs.fits")) and list(fits_dir.glob("*_dirty_*mfs.fits"))
    from astropy.io import fits as afits

    dt = xr.open_datatree(second + "_I.dt", engine="zarr", chunks=None)
    try:
        nodes = sorted(n for n in dt.children if n.startswith("band"))
        for n in nodes:
            band = dt[n].ds
            assert {"MODEL", "RESIDUAL", "BRESIDUAL"} <= set(band.data_vars)
            assert band.attrs["transferred_from"] == mds_path
            assert band.MODEL.dtype == band.DIRTY.dtype
            # each partition's own residual FITS, wsum-normalised: undoing the
            # normalisation and summing gives the band RESIDUAL
            parts = sorted(c for c in dt[n].children if c.startswith("part"))
            total = np.zeros(band.RESIDUAL.shape[1:])
            for pid, c in enumerate(parts):
                (path,) = (fits_dir / "second_I_partitions").glob(f"residual_{n}_part{pid:04d}_*.fits")
                wsum_p = float(dt[n][c].attrs["wsum"][0])
                total += wsum_p * np.squeeze(afits.getdata(path))
            ref = band.RESIDUAL.values[0]
            np.testing.assert_allclose(total, ref, rtol=0, atol=1e-5 * np.abs(ref).max())
        residual = sum(dt[n].ds.RESIDUAL[0] for n in nodes).values
        peak = float(np.abs(residual).max() / wsum)
        bresidual = sum(dt[n].ds.BRESIDUAL[0] for n in nodes).values
        bpeak = float(np.abs(bresidual).max() / wsum)
    finally:
        dt.close()
    assert peak < 0.05 * dirty_peak, f"residual peak {peak:.3e} vs dirty peak {dirty_peak:.3e}"
    # BRESIDUAL = BDIRTY - sum_p B_p G_p^T W_p G_p (B_p model) is the beam-attenuated
    # gradient; deconv normalises it by the same total wsum as RESIDUAL. Its model-free
    # term is BDIRTY, not DIRTY, so BDIRTY's peak is the like-for-like reference.
    assert bpeak < 0.05 * bdirty_peak, f"bresidual peak {bpeak:.3e} vs bdirty peak {bdirty_peak:.3e}"

    # onto a x2 coarser grid over the same field: the flux-conserving remap
    # (landmanbester/pfb-model-spec#32) keeps every band's model flux
    coarse = str(tmp_path / "coarse")
    imager_core(
        [Path(ms_name)],
        coarse,
        transfer_model_from=mds_path,
        **{**common, "nx": nx // 2, "ny": ny // 2, "cell_size": 2 * sky_truth.cell_size, "psf": False},
    )
    dt = xr.open_datatree(coarse + "_I.dt", engine="zarr", chunks=None)
    try:
        cnodes = sorted(n for n in dt.children if n.startswith("band"))
        cflux = np.array([float(dt[n].ds.MODEL[0].sum()) for n in cnodes])
        cwsum = sum(float(dt[n].ds.WSUM.values[0]) for n in cnodes)
        cdirty_peak = float(np.abs(sum(dt[n].ds.DIRTY[0] for n in cnodes).values).max() / cwsum)
        cpeak = float(np.abs(sum(dt[n].ds.RESIDUAL[0] for n in cnodes).values).max() / cwsum)
    finally:
        dt.close()
    # the old bilinear-times-area-ratio render inflated a point's flux x4 here
    np.testing.assert_allclose(cflux, model.sum(axis=(1, 2, 3)), rtol=1e-5)
    # not ~0 like the same-grid run: each source lands on its coarse pixel's centre,
    # off its true position by up to half a coarse cell (measured 8.7%)
    assert cpeak < 0.15 * cdirty_peak, f"coarse residual peak {cpeak:.3e} vs dirty peak {cdirty_peak:.3e}"

    # deconv resumes from the transferred tree without the "MODEL but no BRESIDUAL" refusal
    from pfb_imaging.core.deconv import deconv as deconv_core

    deconv_core(
        second,
        product="I",
        niter=1,
        nthreads=1,
        fits_mfs=False,
        fits_cubes=False,
        log_directory=str(tmp_path / "logs"),
    )


def _stamp_fit(mds_path, out_path, **fit):
    """A copy of ``mds_path`` recording the weighting its model was fitted with (landmanbester/pfb-model-spec#57)."""
    from pfb_model_spec.utils.spec import open_mds

    ds = open_mds(mds_path)
    ds.attrs.update(fit)
    ds.to_zarr(out_path, mode="w")
    return out_path


@pytest.mark.slow
def test_l2_reweighting_suppresses_corrupted_visibilities(sky_truth, ms_meta, writable_ms, tmp_path):
    """Visibilities corrupted far beyond the noise get tau ~ 0, and the residual is cleaner (#432, D72).

    The truth sky plus Gaussian noise, with calibrated weights and 0.5% of
    (row, channel) samples corrupted at 100x the noise, is imaged at robustness
    0 against the transferred truth, without L2 and with it. With the model's
    fit weighting unknown the residuals are measured against the natural
    weights; with a robustness -1 fit, against those weights, rebuilt from their
    own density grid, which protects the densely sampled cells.
    """
    import arcae
    import xarray as xr
    from arcae.lib.arrow_tables import ms_descriptor

    rng = np.random.default_rng(11)
    with arcae.table(writable_ms, readonly=False) as tab:
        data = np.asarray(tab.getcol("DATA"))
        flag = np.asarray(tab.getcol("FLAG"))
        sigma = 0.01 * np.abs(data).max()
        noise = sigma * (rng.standard_normal(data.shape) + 1j * rng.standard_normal(data.shape))
        bad = rng.random(data.shape[:2]) < 0.005
        data = data + noise + 100 * bad[:, :, None] * noise
        tab.putcol("DATA", data.astype(data.dtype))
        # ESO137 input convention: each hand has complex noise power 2 * sigma**2.
        column = "WEIGHT_SPECTRUM"
        if column not in tab.columns():
            tab.addcols({column: ms_descriptor("MAIN", complete=True)[column]}, None)
        tab.putcol(column, np.full(data.shape, 1 / (2 * sigma**2), dtype=np.float32))
    unflagged = ~flag.all(axis=-1)
    nbad = float((bad & unflagged).sum()) / float(unflagged.sum())

    common = dict(
        channels_per_image=4,
        integrations_per_image=-1,
        product="I",
        nx=sky_truth.nx,
        ny=sky_truth.ny,
        cell_size=sky_truth.cell_size,
        robustness=0.0,
        weight_column="WEIGHT",  # MSv4 name for MSv2 WEIGHT_SPECTRUM
        wgt_mode="minvar",
        psf=False,
        fits_mfs=False,
        fits_cubes=False,
        overwrite=True,
        keep_ray_alive=True,
    )
    mds_path, *_ = _truth_mds(writable_ms, sky_truth, ms_meta, common, tmp_path)
    briggs_path = _stamp_fit(
        mds_path, str(tmp_path / "briggs.mds"), weighting="briggs", robustness=-1.0, weight_density="counts"
    )

    def run(mds, name, **kw):
        out = str(tmp_path / name)
        imager_core([Path(writable_ms)], out, transfer_model_from=mds, **common, **kw)
        dt = xr.open_datatree(out + "_I.dt", engine="zarr", chunks=None)
        bands = {n: dt[n] for n in sorted(dt.children) if n.startswith("band")}
        return dt, bands

    dt, plain = run(mds_path, "plain")
    plain_w = {n: {p: b[p].ds.WEIGHT.values for p in b.children} for n, b in plain.items()}
    plain_rms = {n: float(np.std(b.ds.RESIDUAL.values) / b.ds.WSUM.values[0]) for n, b in plain.items()}
    dt.close()

    unknown = _check_l2_run(run(mds_path, "unknown", l2_reweight_dof=5.0), "unknown", plain_w, plain_rms, nbad)
    briggs = _check_l2_run(run(briggs_path, "briggs", l2_reweight_dof=5.0), "briggs", plain_w, plain_rms, nbad)
    # the fit's taper only lowers |r|^2 w_fit, so no sample keeps less weight than
    # against the natural weights, and the densely sampled cells keep more
    for n, parts in briggs.items():
        for p, w in parts.items():
            assert (w >= unknown[n][p] * (1 - 1e-6)).all(), (n, p)
            assert np.median(w / unknown[n][p]) > 1.2


def _check_l2_run(dt_bands, fit_weighting, plain_w, plain_rms, nbad):
    """One L2 run against the plain run's weights and residual; returns its unflagged weights per partition."""
    dt, l2 = dt_bands
    weights = {}
    try:
        for n, band in l2.items():
            a = band.ds.attrs
            assert a["l2_reweight_dof"] == 5.0 and a["l2_fit_weighting"] == fit_weighting
            assert a.get("l2_fit_robustness") == (-1.0 if fit_weighting == "briggs" else None)
            # the model was rendered at the prediction; the band reports what was gridded
            assert a["model_freq"] > 0 and abs(a["freq_out"] / a["model_freq"] - 1) < 1e-2
            ratios = []
            weights[n] = {}
            for p, part in band.children.items():
                assert 0 <= part.attrs["l2_down"][0] < 1
                on = part.ds.MASK.values.astype(bool)
                weights[n][p] = part.ds.WEIGHT.values[0][on]
                ratios.append(weights[n][p] / plain_w[n][p][0][on])
            ratios = np.concatenate(ratios)
            # the corrupted samples, and essentially only they, are all but removed; a
            # robust fit lets those on its most tapered cells keep more (0.85 of them cut)
            frac = float((ratios < 0.05).mean())
            assert 0.5 * nbad < frac < 2 * nbad, (frac, nbad)
            rms = float(np.std(band.ds.RESIDUAL.values) / band.ds.WSUM.values[0])
            # the model-mismatch floor of the transferred truth (up to 5% of the dirty
            # peak, test_transferred_truth_nulls_the_residual) stays; 0.31-0.52x measured
            assert rms < 0.75 * plain_rms[n], (rms, plain_rms[n])
    finally:
        dt.close()
    return weights
