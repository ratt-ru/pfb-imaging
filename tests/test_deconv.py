"""Tests for the ``.dt``-native ``pfb deconv`` driver.

``test_deconv_groundtruth`` runs ``imager``+``deconv`` on simulated
visibilities predicted from an injected ``sky_truth`` sky and checks recovery
against that ground truth directly (no legacy oracle). The remaining tests
build a synthetic ``.dt`` store in-process (``_write_synthetic_dt``, no
MS/imager needed) for fast smoke coverage: ``test_deconv_two_band_smoke``
guards the nband>1 Ray actor-pool deadlock, and
``test_band_workers_load_matches_driver_side`` checks that band-worker-side
loading of vis-scale inputs from the store reproduces driver-side reads
exactly.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr
from astropy.io import fits

from pfb_imaging.core.deconv import _gradient_products


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_deconv_groundtruth(sky_truth, gt_deconv_dt):
    """deconv on the noiseless predicted sky recovers the injected fluxes.

    Replaces test_deconv_matches_legacy_sara: the reference is the injected
    truth itself rather than the legacy sara implementation. The wavelet
    model legitimately spreads a point source over neighbouring pixels, so
    flux is asserted as a +/-4-pixel box sum (measured recovery ~1.08-1.12x
    after 5 cycles at eta=0.001; single-pixel values plateau near ~40%),
    position as the box argmax, and convergence as the normalised residual
    peak dropping well below the faintest source.

    Single band (channels_per_image=-1) and nthreads=1 on purpose: for
    nband==1 the Hessian/Psi pools use their local in-process path, so no
    Ray actors are started -- multi-band actor distribution is covered by
    test_hess_tree_ray.py/test_psi_operator.py.
    """
    outname = gt_deconv_dt  # shared and read-only here: restore takes its own copy

    dt = xr.open_datatree(outname + "_I.dt", engine="zarr", chunks=None)
    # This imager run stores the geometric 1/n but uses no primary beam.
    assert dt.attrs["has_primary_beam"] is False
    with xr.open_zarr(f"{outname}_I_main.mds", chunks=None) as mds:
        assert mds.attrs["flux_scale"] == "apparent"
    assert not Path(f"{outname}_I_main_mopped.mds").exists()
    nodes = sorted(n for n in dt.children if n.startswith("band"))
    for n in nodes:
        assert "MODEL" in dt[n].ds and "UPDATE" in dt[n].ds
    model_mean = sum(dt[n].ds.MODEL[0] for n in nodes) / len(nodes)
    residual = sum(dt[n].ds.RESIDUAL[0] for n in nodes).values
    wsum = sum(float(dt[n].ds.WSUM.values[0]) for n in nodes)

    # converged: normalised residual peak well below the faintest source
    assert np.abs(residual).max() / wsum < 0.1 * sky_truth.ref_flux.min()

    half = 4  # box half-width for the flux sums
    for s in range(sky_truth.lpix.size):
        ixm = sky_truth.nx // 2 - int(sky_truth.lpix[s])
        iym = sky_truth.ny // 2 + int(sky_truth.mpix[s])
        box = model_mean.isel(x=slice(ixm - half, ixm + half + 1), y=slice(iym - half, iym + half + 1))
        # the n-term is folded into the stored BEAM (D22), so the model is in
        # intrinsic flux units -- no legacy *n correction
        got = float(box.values.sum())
        want = sky_truth.ref_flux[s]
        assert abs(got - want) < 0.2 * want, f"source {s}: box flux {got} vs {want}"
        # the box is centred on the source in both axes, so the argmax must
        # sit at its centre regardless of the ('x','y')/('y','x') dim order
        i0, i1 = np.unravel_index(int(np.argmax(box.values)), box.shape)
        assert (i0, i1) == (half, half), f"source {s}: model peak off-centre ({i0},{i1})"

    # mopped products (#311). --mop is on by default, so this run wrote them.
    # The claim is that model + M^-1 r very nearly cancels the residual:
    # A(m + M^-1 r) = A m + A M^-1 r ~= A m + r = data wherever M ~= A. Needs
    # consistent data to mean anything, which is why it is asserted here and
    # not on the synthetic tree.
    for n in nodes:
        assert "MODEL_MOPPED" in dt[n].ds and "RESIDUAL_MOPPED" in dt[n].ds
    residual_mopped = sum(dt[n].ds.RESIDUAL_MOPPED[0] for n in nodes).values
    peak, peak_mopped = np.abs(residual).max(), np.abs(residual_mopped).max()
    assert peak_mopped < 0.5 * peak, f"mopped peak {peak_mopped:.3e} vs deconvolved {peak:.3e}"
    # and it must be a different model, not a copy of MODEL
    assert not np.allclose(dt[nodes[0]].ds.MODEL.values, dt[nodes[0]].ds.MODEL_MOPPED.values)

    # per-partition debug FITS: with a single partition per band, the
    # re-gridded partition residual must reproduce the stored band RESIDUAL
    import glob

    from astropy.io import fits as afits

    pdir = str(Path(outname).parent / "fits" / "gtdec_I_main_partitions")
    hits = sorted(glob.glob(f"{pdir}/residual_band*_part0000_*.fits"))
    assert len(hits) == len(nodes), f"expected {len(nodes)} partition residual FITS"
    n0 = nodes[0]
    wsum_p = float(np.asarray(dt[n0][sorted(dt[n0].children)[0]].ds.attrs["wsum"]).ravel()[0])
    with afits.open(hits[0]) as hdul:
        img = np.squeeze(hdul[0].data).astype(np.float64)
    ref = dt[n0].ds.RESIDUAL.values[0] / wsum_p
    np.testing.assert_allclose(img, ref, rtol=0, atol=1e-5 * np.abs(ref).max())


def _write_synthetic_dt(store, nx, ny, nrow, nchan, rng, parts_per_band=(1, 1), l0=0.0, m0=0.0):
    """Build a minimal synthetic 2-band .dt store matching what core/deconv.py reads.

    No MS / imager pipeline involved -- just the native DataTree groups the
    driver's ``deconv()`` opens directly (see architecture.md §8 tree layout).
    ``parts_per_band`` sets the number of ``part####`` children per band --
    bands legitimately carry different partition counts when a field's chunk
    is fully flagged (stokes_vis writes no scratch piece for it).
    ``l0``/``m0`` are the in-plane offset of the image centre from the tangent
    point, as a ``--target`` run writes them onto both the band and its parts.
    """
    nx_psf, ny_psf = 2 * nx, 2 * ny
    xo2 = nx + 1
    freqs = [1e9, 1.1e9]

    for b, freq in enumerate(freqs):
        bandname = f"band{b:04d}_time0000"
        dirty = rng.standard_normal((1, ny, nx))
        band_ds = xr.Dataset(
            data_vars={
                "DIRTY": (("corr", "y", "x"), dirty),
                # unit partition beams -> BDIRTY == DIRTY (D23)
                "BDIRTY": (("corr", "y", "x"), dirty.copy()),
                "RESIDUAL": (("corr", "y", "x"), rng.standard_normal((1, ny, nx))),
                "PSF": (("corr", "y_psf", "x_psf"), np.ones((1, ny_psf, nx_psf))),
                "WSUM": (("corr",), np.array([1.0])),
            },
            coords={"corr": ["I"]},
            attrs={
                "bandid": b,
                "timeid": 0,
                "freq_out": freq,
                "time_out": 1.7e9,
                "ra": 0.0,
                "dec": 0.0,
                "cell_rad": 2.5e-6,
                "niters": 0,
                "l0": l0,
                "m0": m0,
            },
        )
        band_ds.to_zarr(store, group=bandname, mode="a")

        for pid in range(parts_per_band[b]):
            uvw = rng.uniform(-50.0, 50.0, size=(nrow, 3))
            part_ds = _make_part(uvw, nrow, nchan, nx, ny, ny_psf, xo2, freq, parts_per_band[b], l0=l0, m0=m0)
            part_ds.to_zarr(store, group=f"{bandname}/part{pid:04d}", mode="a")


def _make_part(uvw, nrow, nchan, nx, ny, ny_psf, xo2, freq, nparts, l0=0.0, m0=0.0):
    return xr.Dataset(
        data_vars={
            # delta-function PSF -> Fourier-domain magnitude is all ones
            # (scaled by the per-part wsum share so the band's Hessian stays
            # the identity), matching the abs()'d PSFHAT convention
            # core/deconv.py expects.
            "PSFHAT": (("corr", "y_psf", "xo2"), np.full((1, ny_psf, xo2), 1.0 / nparts)),
            "BEAM": (("corr", "y", "x"), np.ones((1, ny, nx))),
            "VIS": (("corr", "row", "chan"), np.ones((1, nrow, nchan), dtype=np.complex128)),
            "UVW": (("row", "three"), uvw),
            "WEIGHT": (("corr", "row", "chan"), np.ones((1, nrow, nchan))),
            "MASK": (("row", "chan"), np.ones((nrow, nchan), dtype=np.uint8)),
            "FREQ": (("chan",), np.array([freq])),
        },
        attrs={
            "wsum": [1.0 / nparts],
            "l0": l0,
            "m0": m0,
            "msid": 0,
            "field_name": "f0",
            "spw_name": "s0",
            "baseline_group": "all",
        },
    )


@pytest.mark.timeout(120)
@pytest.mark.slow
def test_deconv_two_band_smoke(tmp_path):
    """Multi-band driver smoke test: regression guard for the nband>1 Ray deadlock.

    Builds a synthetic 2-band .dt store directly (no MS/imager needed) and
    runs the deconv driver with default-ish worker settings (nworkers=1):
    this MUST NOT hang (see the HessTreeRay/WaveletDictionaryRay actor-pool CPU
    claim fix -- previously the aggregate actor CPU claim could exceed the
    driver's Ray cluster capacity for nband > 1).
    """
    from pfb_imaging.core.deconv import deconv as deconv_core

    rng = np.random.default_rng(42)
    nx = ny = 32
    nrow, nchan = 64, 1

    output_filename = str(tmp_path / "synth")
    dt_name = f"{output_filename}_I.dt"
    _write_synthetic_dt(dt_name, nx, ny, nrow, nchan, rng)

    deconv_core(
        output_filename,
        product="I",
        minor_cycle="sara",
        opt_backend="primal-dual",
        niter=1,
        hess_norm=1.0,
        pd_maxit=20,
        cg_maxit=20,
        bases=["self"],
        nlevels=1,
        l1_reweight_from=100,
        nthreads=2,
        nworkers=1,
        fits_mfs=False,
        fits_cubes=False,
        fits_per_partition=True,
        debug=True,
        verbosity=0,
    )

    # --debug: chi2 trajectories (baseline snapshot + 1 iteration) and
    # baseline-binned residual profiles in a machine-readable JSON
    import json

    with open(tmp_path / "fits" / "synth_I_main_debug.json") as f:
        rec = json.load(f)
    assert len(rec["iterations"]) == 2  # iter0 baseline + niter=1
    for entry in rec["iterations"]:
        assert len(entry["bands"]) == 2
        for bnd in entry["bands"]:
            for p in bnd["partitions"]:
                assert np.isfinite(p["chi2"][0]) and p["ndata"] > 0
    assert set(rec["uv_profiles"]) == {e["band"] for e in rec["iterations"][0]["bands"]}
    prof = next(iter(rec["uv_profiles"].values()))[0]
    assert len(prof["uvdist_edges_lambda"]) == len(prof["resid_power"]) + 1
    assert np.isfinite(prof["resid_power"]).all() and sum(prof["count"]) > 0

    # per-partition debug FITS written at the end of the run
    import glob

    from astropy.io import fits as afits

    pdir = str(tmp_path / "fits" / "synth_I_main_partitions")
    for var in ("dirty", "residual", "model_apparent"):
        hits = glob.glob(f"{pdir}/{var}_band*_part*.fits")
        assert len(hits) == 2, f"{var}: expected 2 partition FITS, got {len(hits)}"
    with afits.open(sorted(glob.glob(f"{pdir}/residual_band*.fits"))[0]) as hdul:
        assert np.isfinite(hdul[0].data).all()
        for card in ("WSUMP", "CHI2", "NDATA", "RCHI2", "FIELDNAM"):
            assert card in hdul[0].header

    dt = xr.open_datatree(dt_name, engine="zarr", chunks=None)
    nodes = sorted(n for n in dt.children if n.startswith("band"))
    assert len(nodes) == 2
    for n in nodes:
        ds = dt[n].ds
        assert "MODEL" in ds and "UPDATE" in ds
        assert "BRESIDUAL" in ds  # gradient residual written back (D23)
        assert ds.attrs["niters"] == 1
        assert np.isfinite(ds.MODEL.values).all()


@pytest.mark.timeout(120)
@pytest.mark.slow
def test_band_workers_load_matches_driver_side(tmp_path):
    """Worker-side load_bands reproduces driver-side reads exactly.

    The band workers read their own vis-scale inputs (PSFHAT/BEAM/wsum for
    the Hessian, UVW/WEIGHT/MASK/FREQ/BEAM/DIRTY for the exact residual)
    straight from the .dt store; this checks the resulting operators against
    the same data loaded in the test process.
    """
    from numpy.testing import assert_allclose

    from pfb_imaging.operators.band_worker import BandWorkerPool
    from pfb_imaging.operators.gridder import residual_from_partitions
    from pfb_imaging.operators.hessian import HessianTree, HessTreeRay

    rng = np.random.default_rng(99)
    nx = ny = 16
    nrow, nchan = 32, 1
    dt_name = str(tmp_path / "synth_I.dt")
    _write_synthetic_dt(dt_name, nx, ny, nrow, nchan, rng)

    # randomise the PSF magnitudes so the Hessian check is non-trivial
    root = zarr.open_group(dt_name, mode="a")
    for _, grp in root.groups():
        # non-trivial BDIRTY so the gradient-residual check is meaningful
        grp["BDIRTY"][:] = rng.standard_normal(grp["BDIRTY"].shape)
        for _, child in grp.groups():
            child["PSFHAT"][:] = rng.uniform(0.5, 2.0, size=child["PSFHAT"].shape)
            # distinct non-unit per-partition beams: the exact gradient is the
            # per-partition beam-weighted sum, not a band-average (D23)
            child["BEAM"][:] = rng.uniform(0.3, 1.0, size=child["BEAM"].shape)
    zarr.consolidate_metadata(dt_name)

    dt = xr.open_datatree(dt_name, engine="zarr", chunks=None)
    nodes = sorted(n for n in dt.children if n.startswith("band"))
    nband = len(nodes)
    cell_rad = dt[nodes[0]].ds.attrs["cell_rad"]

    pool = BandWorkerPool(nband, nthreads=1)
    pool.load_bands(dt_name, nodes)
    hess = HessTreeRay(None, nx, ny, 2 * nx, 2 * ny, etas=0.1, wsums=1.0, workers=pool)

    x = rng.standard_normal((nband, nx, ny))
    out_pool = hess.dot(x)
    model = rng.standard_normal((nband, 1, nx, ny))
    res_pool, bres_pool = pool.residual(model, cell_rad)

    for b, n in enumerate(nodes):
        band = dt[n]
        parts, hess_parts = [], []
        for cname in sorted(band.children):
            child = band[cname].ds
            pds = child[["UVW", "WEIGHT", "MASK", "FREQ", "BEAM"]].load()
            pds.attrs.update(child.attrs)
            hess_parts.append(
                {
                    "psfhat": np.abs(child.PSFHAT.values),
                    "beam": pds.BEAM.values,
                    "wsum": np.asarray(child.attrs["wsum"]),
                }
            )
            parts.append(pds)
        ref_hess = HessianTree(hess_parts, nx, ny, 2 * nx, 2 * ny, eta=0.1, wsum=1.0)
        assert_allclose(out_pool[b], ref_hess.dot(x[b])[0], rtol=1e-12, atol=1e-12)
        ref_res, ref_bres = residual_from_partitions(
            band.ds.DIRTY.values, parts, model[b], cell_rad, bdirty=band.ds.BDIRTY.values
        )
        assert_allclose(res_pool[b], ref_res, rtol=1e-12, atol=1e-12)
        assert_allclose(bres_pool[b], ref_bres, rtol=1e-12, atol=1e-12)


@pytest.mark.timeout(120)
@pytest.mark.slow
def test_deconv_unequal_partition_counts(tmp_path):
    """Bands legitimately carry different partition counts (a fully flagged
    field chunk writes no scratch piece, so its band node has fewer part####
    children -- e.g. a mosaic field flagged out of one band only). The deconv
    driver and band workers must be partition-count-agnostic per band.
    """
    from pfb_imaging.core.deconv import deconv as deconv_core

    rng = np.random.default_rng(7)
    nx = ny = 32
    nrow, nchan = 64, 1

    output_filename = str(tmp_path / "unequal")
    dt_name = f"{output_filename}_I.dt"
    _write_synthetic_dt(dt_name, nx, ny, nrow, nchan, rng, parts_per_band=(1, 3))

    deconv_core(
        output_filename,
        product="I",
        minor_cycle="sara",
        opt_backend="primal-dual",
        niter=1,
        hess_norm=1.0,
        pd_maxit=20,
        cg_maxit=20,
        bases=["self"],
        nlevels=1,
        l1_reweight_from=100,
        nthreads=2,
        nworkers=1,
        fits_mfs=False,
        fits_cubes=False,
        verbosity=0,
    )

    dt = xr.open_datatree(dt_name, engine="zarr", chunks=None)
    nodes = sorted(n for n in dt.children if n.startswith("band"))
    assert len(nodes) == 2
    assert len(dt[nodes[0]].children) == 1 and len(dt[nodes[1]].children) == 3
    for n in nodes:
        ds = dt[n].ds
        assert "MODEL" in ds and "UPDATE" in ds
        assert "BRESIDUAL" in ds  # gradient residual written back (D23)
        assert ds.attrs["niters"] == 1
        assert np.isfinite(ds.MODEL.values).all()
        assert np.isfinite(ds.RESIDUAL.values).all()


@pytest.mark.timeout(120)
def test_deconv_requires_bdirty(tmp_path):
    """A .dt without BDIRTY (pre-D23 imager) is refused with a clear error."""
    from pfb_imaging.core.deconv import deconv as deconv_core

    rng = np.random.default_rng(5)
    output_filename = str(tmp_path / "nobd")
    dt_name = f"{output_filename}_I.dt"
    _write_synthetic_dt(dt_name, 16, 16, 32, 1, rng)

    import shutil

    root = zarr.open_group(dt_name, mode="a")
    for gname, _ in root.groups():
        shutil.rmtree(f"{dt_name}/{gname}/BDIRTY")
    zarr.consolidate_metadata(dt_name)

    with pytest.raises(ValueError, match="BDIRTY"):
        deconv_core(
            output_filename, product="I", nthreads=1, fits_mfs=False, fits_cubes=False, log_directory=str(tmp_path)
        )


@pytest.mark.timeout(180)
@pytest.mark.slow
def test_resume_keeps_the_best_rms_and_model_best(tmp_path):
    """A resume measures against the stored MODEL_BEST, not the resumed model (#380).

    Every run stores best_rms/best_rmax next to rms/rmax, which are the written
    MODEL's. A resume handed an unbeatable earlier best may not overwrite
    MODEL_BEST, whether that best is in best_rms or, on a .dt written before
    best_rms existed, in the rms/rmax attrs.
    """
    from pfb_imaging.core.deconv import deconv as deconv_core

    rng = np.random.default_rng(3)
    output_filename = str(tmp_path / "resume")
    dt_name = f"{output_filename}_I.dt"
    _write_synthetic_dt(dt_name, 16, 16, 32, 1, rng)
    kw = dict(
        product="I",
        minor_cycle="sara",
        niter=1,
        hess_norm=1.0,
        pd_maxit=10,
        cg_maxit=10,
        bases=["self"],
        nlevels=1,
        l1_reweight_from=100,
        nthreads=1,
        nworkers=1,
        mop=False,
        fits_mfs=False,
        fits_cubes=False,
        verbosity=0,
        log_directory=str(tmp_path),
    )

    def bands():
        dt = xr.open_datatree(dt_name, engine="zarr", chunks=None)
        return {n: dt[n].ds for n in dt.children if n.startswith("band")}

    def plant_best(**attrs):
        """A sentinel MODEL_BEST with the given attrs, as an earlier run would leave it."""
        for n, ds in bands().items():
            sentinel = np.full_like(ds.DIRTY.values, 7.0)
            # to_zarr(mode="a") replaces the group's attrs, so carry them
            xr.Dataset({"MODEL_BEST": (("corr", "y", "x"), sentinel)}, attrs=ds.attrs).to_zarr(
                dt_name, group=n, mode="a"
            )
        root = zarr.open_group(dt_name, mode="a")
        for _, grp in root.groups():
            for key in ("best_rms", "best_rmax"):
                grp.attrs.pop(key, None)
            grp.attrs.update(**attrs)
        zarr.consolidate_metadata(dt_name)

    def assert_best_kept(niters):
        for ds in bands().values():
            assert ds.attrs["niters"] == niters
            assert ds.attrs["best_rms"] == 0.0 and ds.attrs["best_rmax"] == 0.0
            assert ds.attrs["rms"] > 0.0  # the written MODEL's, not the best
            assert np.all(ds.MODEL_BEST.values == 7.0)

    plant_best(best_rms=0.0, best_rmax=0.0)
    deconv_core(output_filename, **kw)
    assert_best_kept(1)

    plant_best(rms=0.0, rmax=0.0)  # pre-#380 layout: rms/rmax held the best values
    deconv_core(output_filename, **kw)
    assert_best_kept(2)


def test_deconv_refuses_an_unknown_fit_mode(tmp_path):
    """--fit-mode is checked before any work, not when the first .mds fit fails and is logged."""
    from pfb_imaging.core.deconv import deconv as deconv_core

    with pytest.raises(ValueError, match="fit_mode must be one of"):
        deconv_core(str(tmp_path / "nofit"), fit_mode="legendre", log_directory=str(tmp_path))


@pytest.mark.slow
def test_deconv_driver_runs_with_the_frequency_prior(tmp_path):
    """End-to-end driver path with --gp-length-scale on (issue #307).

    The unit tests stop at presets; this is the only coverage of the whole
    chain -- core params -> geometry["freq_out"] -> _build_hess -> HessTreeRay
    -> the cube-level CG that replaces the band-parallel one -> the exact
    residual -> the hess_norm signature written back to the band attrs.
    """
    import xarray as xr

    from pfb_imaging.core.deconv import _m_signature
    from pfb_imaging.core.deconv import deconv as deconv_core

    rng = np.random.default_rng(43)
    nx = ny = 32
    output_filename = str(tmp_path / "synthgp")
    dt_name = f"{output_filename}_I.dt"
    _write_synthetic_dt(dt_name, nx, ny, 64, 1, rng)

    opts = dict(
        product="I",
        minor_cycle="sara",
        opt_backend="primal-dual",
        niter=1,
        hess_norm=None,  # exercise the power method on the coupled operator
        pd_maxit=20,
        cg_maxit=20,
        pm_maxit=20,
        bases=["self"],
        nlevels=1,
        l1_reweight_from=100,
        nthreads=2,
        nworkers=1,
        fits_mfs=False,
        fits_cubes=False,
        verbosity=0,
        # the synthetic tree has a unit PSF, so at the default eta=1e-3 the data
        # term swamps the prior and it moves the update by only ~3e-4. Raise eta
        # so the test probes the regime the prior is for (eta a real share of M).
        eta=0.1,
    )
    deconv_core(output_filename, gp_length_scale=0.5, gp_cap=10.0, **opts)

    dt = xr.open_datatree(dt_name, engine="zarr", chunks=None)
    band = dt["band0000_time0000"].ds
    assert np.isfinite(band.MODEL.values).all()
    assert np.isfinite(band.UPDATE.values).all()
    assert band.attrs["niters"] == 1

    # the cached norm must be labelled with the prior settings, so a later run
    # without them re-estimates rather than reusing lambda_max of a different M
    sig = band.attrs["hess_norm_opts"]
    assert sig == _m_signature(dict(eta=0.1, eta_mode=None, eta_cap=100.0, gp_length_scale=0.5, gp_cap=10.0))
    assert sig != _m_signature(dict(eta=0.1, eta_mode=None, eta_cap=100.0, gp_length_scale=None, gp_cap=10.0))

    # the prior actually changed the update: same tree, same seed, prior off
    out2 = str(tmp_path / "synthref")
    _write_synthetic_dt(f"{out2}_I.dt", nx, ny, 64, 1, np.random.default_rng(43))
    deconv_core(out2, gp_length_scale=None, **opts)
    ref = xr.open_datatree(f"{out2}_I.dt", engine="zarr", chunks=None)["band0000_time0000"].ds
    rel = np.linalg.norm(band.UPDATE.values - ref.UPDATE.values) / np.linalg.norm(ref.UPDATE.values)
    assert rel > 1e-2, f"the prior left the update unchanged (rel={rel:.3e})"


# ---------------------------------------------------------------------------
# --eta-in-grad (issue #310): the prior enters the objective, not only M
# ---------------------------------------------------------------------------


def _eta_grad_opts(**over):
    """Driver opts for the --eta-in-grad tests.

    eta is 0.1, not the 1e-3 default: the synthetic tree has a unit PSF, so at
    the default the data term swamps the prior and the correction is lost in
    the CG tolerance (same reason as the frequency-prior driver test).
    """
    opts = dict(
        product="I",
        minor_cycle="sara",
        opt_backend="primal-dual",
        niter=1,
        hess_norm=1.0,
        pd_maxit=20,
        cg_maxit=20,
        bases=["self"],
        nlevels=1,
        l1_reweight_from=100,
        nthreads=2,
        nworkers=1,
        fits_mfs=False,
        fits_cubes=False,
        verbosity=0,
        eta=0.1,
    )
    opts.update(over)
    return opts


def _run_two_cycles(tmp_path, tag, eta_in_grad):
    """Two major cycles on a fresh synthetic tree; returns the final UPDATE."""
    import xarray as xr

    from pfb_imaging.core.deconv import deconv as deconv_core

    output_filename = str(tmp_path / tag)
    dt_name = f"{output_filename}_I.dt"
    _write_synthetic_dt(dt_name, 32, 32, 64, 1, np.random.default_rng(51))
    deconv_core(output_filename, eta_in_grad=eta_in_grad, **_eta_grad_opts(niter=2))
    ds = xr.open_datatree(dt_name, engine="zarr", chunks=None)["band0000_time0000"].ds
    return ds.UPDATE.values.copy()


@pytest.mark.slow
def test_eta_in_grad_changes_the_update_once_the_model_is_nonzero(tmp_path):
    """The prior term is -K^-1 m, so it bites from the second cycle on.

    Cycle 1 starts from a zero model and is identical either way; cycle 2 sees
    a gradient that differs by K^-1 m, so its update must differ too.
    """
    off = _run_two_cycles(tmp_path, "eig0", False)
    on = _run_two_cycles(tmp_path, "eig1", True)

    assert not np.allclose(off, on, rtol=1e-6, atol=1e-12)


@pytest.mark.slow
def test_eta_in_grad_is_a_no_op_on_the_first_step_from_a_zero_model(tmp_path):
    """K^-1 * 0 == 0: a fresh tree's first update cannot move, bit for bit.

    Also guards the scale. Applying the correction to the raw residual instead
    of the wsum-normalised one, or dropping the model factor, would perturb
    this even at a zero model.
    """
    import xarray as xr

    from pfb_imaging.core.deconv import deconv as deconv_core

    updates = {}
    for flag in (False, True):
        output_filename = str(tmp_path / f"eigz{int(flag)}")
        dt_name = f"{output_filename}_I.dt"
        _write_synthetic_dt(dt_name, 32, 32, 64, 1, np.random.default_rng(52))
        opts = _eta_grad_opts(fits_mfs=True)
        deconv_core(output_filename, eta_in_grad=flag, **opts)
        with xr.open_datatree(dt_name, engine="zarr", chunks=None) as dt:
            bands = [dt[n].ds for n in sorted(dt.children) if n.startswith("band")]
            updates[flag] = bands[0].UPDATE.values.copy()
            # The first update is unchanged, but the first nonzero model
            # separates the data residual from the corrected diagnostic (#435).
            wsum = sum(b.WSUM.values[0] for b in bands)
            data = sum(b.RESIDUAL.values[0] for b in bands) / wsum
            correction = opts["eta"] * sum(b.MODEL.values[0] for b in bands)
            assert data.any() and correction.any()
            stem = tmp_path / "fits" / f"eigz{int(flag)}_I_main"
            for name in ("residual_1", "residual_time0_mfs"):
                np.testing.assert_allclose(fits.getdata(f"{stem}_{name}.fits").squeeze(), data, rtol=1e-6)
            gradient = Path(f"{stem}_gradient_1.fits")
            assert gradient.exists() == flag
            if flag:
                np.testing.assert_allclose(fits.getdata(gradient).squeeze(), data - correction, rtol=1e-6)
                np.testing.assert_allclose(bands[0].attrs["rms"], np.std(data - correction))

    np.testing.assert_allclose(updates[False], updates[True], rtol=0, atol=0)


def test_gradient_products_keep_the_data_residual_separate() -> None:
    """Only the solver rhs and corrected diagnostic receive the prior (#435).

    ``residual``/``bresidual`` reaching the solver are already divided by the
    total wsum, and ``prior_dot`` is defined on that same normalised operator
    (--eta is a fraction of the total wsum), so the correction is subtracted
    with no further scaling. It must not touch the caller's arrays: the raw
    ones are what get stored, and storing an eta-inclusive gradient would
    double-count it on every resume.
    """
    rng = np.random.default_rng(54)
    nband, ny, nx = 2, 4, 4
    residual = rng.standard_normal((nband, ny, nx))
    bresidual = rng.standard_normal((nband, ny, nx))
    model = rng.standard_normal((nband, ny, nx))
    r0, b0 = residual.copy(), bresidual.copy()

    rhs, data, gradient = _gradient_products(residual, bresidual, model, None)
    np.testing.assert_array_equal(rhs, b0)
    np.testing.assert_array_equal(data, r0.sum(axis=0))
    assert gradient is None

    rhs, data, gradient = _gradient_products(residual, bresidual, model, lambda x: 0.25 * x)
    np.testing.assert_array_equal(data, r0.sum(axis=0))
    np.testing.assert_allclose(gradient, (r0 - 0.25 * model).sum(axis=0), rtol=0, atol=1e-15)
    np.testing.assert_allclose(rhs, b0 - 0.25 * model, rtol=0, atol=1e-15)
    np.testing.assert_allclose(residual, r0, rtol=0, atol=0)
    np.testing.assert_allclose(bresidual, b0, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# --mop (issue #311): the near-perfect-residual products
# ---------------------------------------------------------------------------


def _run_mop(tmp_path, tag, **over):
    """One major cycle on a fresh synthetic tree; returns the band 0 dataset."""
    import xarray as xr

    from pfb_imaging.core.deconv import deconv as deconv_core

    output_filename = str(tmp_path / tag)
    dt_name = f"{output_filename}_I.dt"
    _write_synthetic_dt(dt_name, 32, 32, 64, 1, np.random.default_rng(61))
    deconv_core(output_filename, **_eta_grad_opts(**over))
    return xr.open_datatree(dt_name, engine="zarr", chunks=None)["band0000_time0000"].ds


@pytest.fixture(scope="module")
def mop_ds(tmp_path_factory):
    """One default --mop run, shared by the three tests that asserted on it.

    test_mop_writes_mopped_products_by_default, _leaves_the_deconvolved_model_alone
    and _preserves_the_run_attrs called _run_mop with no overrides and the same
    seed, so they ran the same ~11.5 s driver three times and differed only in
    what they checked. Read-only: none of the three writes to the tree.

    The dataset is lazily zarr-backed (chunks=None): a consumer that needs to
    write must take its own copy, not write through this fixture.
    """
    folder = tmp_path_factory.mktemp("mop_shared")
    previous = folder / "mop_shared_I_main_mopped.mds"
    _previous_mds(previous)
    ds = _run_mop(folder, "mop_shared")
    assert not previous.exists()
    return ds


def _previous_mds(path: Path, *, mopped: bool = True) -> None:
    # Import the shared model writer here to avoid loading the imager on collection.
    from tests.test_imager_transfer import _write_mds

    _write_mds(path, radec=(0.0, 0.0), cell_rad=1e-5, attrs={"pfb-mopped": True} if mopped else {})


def test_clear_mopped_mds(tmp_path: Path) -> None:
    """A regular --suffix main_mopped model must survive a --suffix main rerun.

    Only a run that will export stops on it. Any other run leaves it in place.
    """
    from pfb_imaging.core.deconv import _clear_mopped_mds

    path = tmp_path / "out_I_main_mopped.mds"
    regular = tmp_path / "out_I_main.mds"
    _previous_mds(regular, mopped=False)
    _previous_mds(path)
    _clear_mopped_mds(str(path), exporting=False)  # a stale export goes even when skipping it
    assert regular.exists() and not path.exists()

    path.symlink_to(regular, target_is_directory=True)
    with pytest.raises(FileExistsError, match="symbolic link"):
        _clear_mopped_mds(str(path), exporting=True)
    _clear_mopped_mds(str(path), exporting=False)  # a run that will not export leaves it alone
    assert path.is_symlink()
    path.unlink()
    assert regular.exists()
    regular.rename(path)
    with pytest.raises(FileExistsError, match="unmarked"):
        _clear_mopped_mds(str(path), exporting=True)
    _clear_mopped_mds(str(path), exporting=False)
    assert (path / "coefficients").exists()

    path.rename(regular)
    zarr.create_array(str(path), shape=(1,), dtype="f4", zarr_format=3)  # a lone array is not a group
    with pytest.raises(FileExistsError, match="unmarked"):
        _clear_mopped_mds(str(path), exporting=True)
    _clear_mopped_mds(str(path), exporting=False)
    assert zarr.open_array(str(path), mode="r").shape == (1,)


@pytest.mark.slow
def test_mop_writes_mopped_products_by_default(mop_ds):
    """--mop is on by default and lands both products in the band node."""
    ds = mop_ds

    assert "MODEL_MOPPED" in ds
    assert "RESIDUAL_MOPPED" in ds
    assert ds.MODEL_MOPPED.dims == ("corr", "y", "x")
    assert np.isfinite(ds.MODEL_MOPPED.values).all()
    assert np.isfinite(ds.RESIDUAL_MOPPED.values).all()


@pytest.mark.slow
def test_no_mop_writes_neither_product(tmp_path):
    """It costs a forward solve and a gridding sweep, so it must be skippable."""
    _previous_mds(tmp_path / "mop_off_I_main_mopped.mds")
    ds = _run_mop(tmp_path, "mop_off", mop=False, mop_mds=True)

    assert "MODEL_MOPPED" not in ds
    assert "RESIDUAL_MOPPED" not in ds
    assert not (tmp_path / "mop_off_I_main_mopped.mds").exists()
    assert "MODEL" in ds  # the ordinary products are unaffected


@pytest.mark.slow
def test_mop_leaves_the_deconvolved_model_alone(mop_ds):
    """MODEL stays the regularised model; the mop is a separate product.

    MODEL_MOPPED adds a least-squares update to MODEL and can be dense.
    It must not overwrite what deconv converged to.
    """
    ds = mop_ds

    assert not np.allclose(ds.MODEL.values, ds.MODEL_MOPPED.values, rtol=1e-6, atol=1e-12)


# Note: "mopping lowers the residual" is NOT tested on _write_synthetic_dt.
# That fixture's DIRTY and its partitions' VIS are independent random draws, so
# the operator and the right-hand side describe different data and M is nowhere
# near A -- M^-1 r is then a large least-squares answer to an inconsistent
# system and the exact residual against it is worse, not better (measured:
# 5.2e8 against 9.5e3). The claim needs consistent data, so it lives in
# test_deconv_groundtruth, which images a real MS with a known injected sky.


@pytest.mark.slow
def test_mop_preserves_the_run_attrs(mop_ds):
    """The mop write must not wipe niters/rms/hess_norm off the band node.

    to_zarr(mode="a") merges variables but REPLACES attrs wholesale, so a
    second write built from the band's original attrs silently drops
    everything the major cycle recorded -- and a resumed run would then restart
    from iteration 0 and re-estimate the norm.
    """
    ds = mop_ds

    assert ds.attrs["niters"] == 1
    assert "hess_norm" in ds.attrs
    assert "hess_norm_opts" in ds.attrs
    assert "rms" in ds.attrs and "rmax" in ds.attrs
    assert ds.attrs["bandid"] == 0  # the original attrs survive too


def _seed_model(store, rng, nband=2, nx=32, ny=32):
    """Put a nonzero MODEL and its matching BRESIDUAL into a synthetic tree.

    Lets a run start from a model without spending a major cycle to build one,
    which is what makes a niter=0 comparison possible.
    """
    import xarray as xr

    for b in range(nband):
        n = f"band{b:04d}_time0000"
        ds = xr.open_datatree(store, engine="zarr", chunks=None)[n].ds
        model = rng.standard_normal((1, ny, nx))
        xr.Dataset(
            {
                "MODEL": (("corr", "y", "x"), model),
                "BRESIDUAL": (("corr", "y", "x"), ds.BDIRTY.values.copy()),
            },
            attrs=dict(ds.attrs),
        ).to_zarr(store, group=n, mode="a")


@pytest.mark.slow
def test_mop_uses_the_data_gradient_not_the_eta_corrected_one(tmp_path):
    """The mop must solve against r_data, whatever --eta-in-grad is doing.

    "Near perfect residual" means the *data* residual is near zero, so the mop
    direction is M^-1 r_data. Solving against the eta-corrected gradient
    r_data - K^-1 m instead makes the mop collapse to nothing exactly where it
    is wanted: at a regularised fixed point that gradient is ~0, so
    MODEL_MOPPED -> MODEL and the residual is not mopped at all.

    Pinned by holding the model fixed (niter=0, seeded MODEL) so the only thing
    the flag can change is the mop right-hand side. The two must agree exactly.
    """
    import xarray as xr

    from pfb_imaging.core.deconv import deconv as deconv_core

    mopped = {}
    for flag in (False, True):
        output_filename = str(tmp_path / f"moprhs{int(flag)}")
        dt_name = f"{output_filename}_I.dt"
        _write_synthetic_dt(dt_name, 32, 32, 64, 1, np.random.default_rng(71))
        _seed_model(dt_name, np.random.default_rng(72))
        deconv_core(output_filename, eta_in_grad=flag, **_eta_grad_opts(niter=0))
        ds = xr.open_datatree(dt_name, engine="zarr", chunks=None)["band0000_time0000"].ds
        mopped[flag] = ds.MODEL_MOPPED.values.copy()
        assert not np.allclose(ds.MODEL_MOPPED.values, ds.MODEL.values), "mop was a no-op"

    np.testing.assert_allclose(mopped[False], mopped[True], rtol=0, atol=0)


@pytest.mark.slow
def test_mds_is_written_with_the_image_centre_offset(tmp_path):
    """deconv writes a .mds, and it carries the grid's in-plane offset (#326).

    Two bugs in one block, the second hiding the first. `model` is
    (nband, ny, nx) and the write did `model.transpose(0, 1, 3, 2)` -- a 4-axis
    transpose of a 3-axis cube, which always raises -- inside a bare
    `except Exception` that logged at INFO. So **no run of deconv had ever
    written a .mds**, and the centre bug below was unreachable. The guard
    against that returning is simply that this test opens the file: get the
    inbound transpose wrong and model_to_ds raises, nothing is written, and
    this fails on FileNotFoundError.

    `radec` in the .mds is the *tangent point*; `center_x`/`center_y` are what
    carry the offset of the image centre from it (D21, D37). deconv used the
    real (l0, m0) for every FITS header it wrote but passed (0.0, 0.0) to
    `wgridder_conventions` when writing the component model, so a `--target`
    run produced an .mds claiming a grid centred on the tangent point while its
    pixels were centred on the target. A consumer does what it is told: the
    legacy degrid reads center_x/center_y straight into `dirty2vis`, so every
    predicted source came out displaced by (l0, m0) -- silently, because the
    visibilities are perfectly well-formed.
    """
    import xarray as xr
    from pfb_model_spec.utils.degrid import render_model_region

    from pfb_imaging.core.deconv import deconv as deconv_core
    from pfb_imaging.operators.gridder import wgridder_conventions

    l0, m0 = 1.5e-4, -2.5e-4

    rng = np.random.default_rng(97)
    output_filename = str(tmp_path / "offset")
    _write_synthetic_dt(f"{output_filename}_I.dt", 32, 32, 64, 1, rng, l0=l0, m0=m0)

    deconv_core(
        output_filename,
        product="I",
        mop_mds=True,
        niter=1,
        nthreads=1,
        bases=["self", "db1"],
        nlevels=2,
        fits_mfs=False,
        fits_cubes=False,
        log_directory=str(tmp_path),
    )

    mds = xr.open_zarr(f"{output_filename}_I_main.mds", chunks=None)
    assert mds.attrs["flux_scale"] == "intrinsic"
    assert list(mds.stokes.values) == ["I"]
    # the synthetic .dt records no robustness: natural weighting (D72)
    assert mds.attrs["weighting"] == "natural" and "robustness" not in mds.attrs
    _, _, _, x0, y0 = wgridder_conventions(l0, m0)
    assert float(mds.center_x) == pytest.approx(x0)
    assert float(mds.center_y) == pytest.approx(y0)
    # and the offset is what makes this test non-vacuous
    assert x0 != 0.0 and y0 != 0.0
    # the tangent point is NOT moved: the offset lives in center_x/center_y
    assert float(mds.ra) == 0.0 and float(mds.dec) == 0.0

    dt = xr.open_datatree(f"{output_filename}_I.dt", engine="zarr", chunks=None)
    bands = sorted(n for n in dt.children if n.startswith("band"))
    # Each component model must render its own cube on the original grid (#421).
    mopped = xr.open_zarr(f"{output_filename}_I_main_mopped.mds", chunks=None)
    assert mopped.attrs == {**mds.attrs, "pfb-mopped": True}
    for n in bands:
        ds = dt[n].ds
        assert ds.MODEL.shape == (1, 32, 32)
        assert np.isfinite(ds.MODEL.values).all()
        assert not np.allclose(ds.MODEL.values, ds.MODEL_MOPPED.values)
        for store, var in ((mds, "MODEL"), (mopped, "MODEL_MOPPED")):
            rendered = render_model_region(store, time=ds.attrs["time_out"], freq_out=ds.attrs["freq_out"])
            np.testing.assert_allclose(rendered, ds[var].values, atol=1e-12)


@pytest.mark.parametrize(
    "attrs, expected",
    [
        ({}, {"weighting": "natural"}),
        (
            {"robustness": 0.0, "weight_density": "counts"},
            {"weighting": "briggs", "robustness": 0.0, "weight_density": "counts"},
        ),
        # a .dt from before #436 summed the weights
        ({"robustness": -1}, {"weighting": "briggs", "robustness": -1.0, "weight_density": "weights"}),
    ],
)
def test_fit_weighting_reads_the_band_attrs(attrs, expected):
    """The .mds records the weighting the model was fitted with, for L2 reweighting against it (D72)."""
    from pfb_imaging.core.deconv import fit_weighting

    assert fit_weighting({"bandid": 0, **attrs}) == expected


@pytest.mark.slow
def test_mds_carries_the_band_sampling_bounds(tmp_path):
    """Band-node bounds reach the .mds; a .dt without them still writes one (#327)."""
    from pfb_imaging.core.deconv import deconv as deconv_core

    rng = np.random.default_rng(99)
    with_bounds = str(tmp_path / "bounded")
    store = f"{with_bounds}_I.dt"
    _write_synthetic_dt(store, 32, 32, 64, 1, rng)
    root = zarr.open_group(store, mode="a")
    root.attrs["has_primary_beam"] = True
    names = sorted(n for n in root.group_keys() if n.startswith("band"))
    for k, n in enumerate(names):
        root[n].attrs.update(freq_bounds=[1.0e9 + k * 1e8, 1.1e9 + k * 1e8], time_bounds=[10.0 + k, 20.0 + k])
        # robust, from before #436: no weight_density recorded
        root[n].attrs["robustness"] = -0.5
    zarr.consolidate_metadata(store)

    without = str(tmp_path / "unbounded")
    _write_synthetic_dt(f"{without}_I.dt", 32, 32, 64, 1, np.random.default_rng(99))

    for out in (with_bounds, without):
        deconv_core(
            out,
            product="I",
            niter=1,
            nthreads=1,
            bases=["self", "db1"],
            nlevels=2,
            fits_mfs=False,
            fits_cubes=False,
            log_directory=str(tmp_path),
        )

    mds = xr.open_zarr(f"{with_bounds}_I_main.mds", chunks=None)
    np.testing.assert_allclose(mds.freq_bounds.values, [[1.0e9 + k * 1e8, 1.1e9 + k * 1e8] for k in range(len(names))])
    np.testing.assert_allclose(mds.time_bounds.values, [[10.0, 20.0 + len(names) - 1]])
    assert mds.weights.dims == ("stokes", "t", "f")
    assert mds.attrs["flux_scale"] == "intrinsic"
    assert (mds.attrs["weighting"], mds.attrs["robustness"], mds.attrs["weight_density"]) == ("briggs", -0.5, "weights")

    bare = xr.open_zarr(f"{without}_I_main.mds", chunks=None)
    assert "freq_bounds" not in bare.variables and "time_bounds" not in bare.variables
    assert "weights" in bare.variables


@pytest.mark.slow
def test_the_model_fit_does_not_re_enter_the_solver(tmp_path, monkeypatch):
    """The .mds fit is an output. Its re-rendered cube must not reach the loop.

    `solver.backward()` returns `solver._model` itself, so assigning
    model_to_ds's return value to `model` -- which is what the original,
    never-executing code did -- would detach the two: the residual would be
    computed from the fitted cube while the next cycle's `forward()` builds
    xtilde from the raw one, and the solver's own model, the reweighting and
    the stored MODEL would disagree. Beyond the inconsistency, the fit is the
    component model's own parametrisation of the band cube, so feeding it back
    makes the iteration's fixed point depend on it. A non-default --fit-mode
    also checks that the option reaches model_to_ds.

    Two major cycles, because a one-cycle run cannot observe anything about
    what the next cycle consumes. The stand-in returns a cube that is
    impossible to confuse with a real model, so any path that feeds it back
    shows up immediately.
    """
    import pfb_imaging.core.deconv as deconv_mod
    from pfb_imaging.core.deconv import deconv as deconv_core

    sentinel = 1.0e6
    calls = []

    def fake_model_to_ds(*args, **kwargs):
        calls.append(kwargs.get("method"))
        if kwargs["mds_name"].endswith(".partial"):
            Path(kwargs["mds_name"]).mkdir()
            raise RuntimeError("simulated fit failure after starting the write")
        model = kwargs["model"]
        return np.full_like(np.asarray(model, dtype=np.float64), sentinel)

    monkeypatch.setattr(deconv_mod, "model_to_ds", fake_model_to_ds)

    rng = np.random.default_rng(98)
    output_filename = str(tmp_path / "nofeedback")
    _write_synthetic_dt(f"{output_filename}_I.dt", 32, 32, 64, 1, rng)

    deconv_core(
        output_filename,
        product="I",
        niter=2,
        nthreads=1,
        bases=["self", "db1"],
        nlevels=2,
        fit_mode="box",
        mop_mds=True,
        fits_mfs=False,
        fits_cubes=False,
        log_directory=str(tmp_path),
    )

    assert not Path(f"{output_filename}_I_main_mopped.mds").exists()
    assert not list(tmp_path.glob("*.partial"))
    assert calls == ["box", "box", "box"], f"expected one box fit per major cycle plus the mop, got {calls}"

    dt = xr.open_datatree(f"{output_filename}_I.dt", engine="zarr", chunks=None)
    for n in sorted(n for n in dt.children if n.startswith("band")):
        ds = dt[n].ds
        for var in ("MODEL", "RESIDUAL", "UPDATE"):
            peak = np.abs(ds[var].values).max()
            assert peak < sentinel / 100.0, (
                f"{n}/{var} peaks at {peak:.3e}: the fitted cube reached the deconvolution loop"
            )


@pytest.mark.slow
@pytest.mark.parametrize(
    "l1_reweight_from, niter, weighted, warns",
    [
        (1, 5, [False, True], False),  # converges on the arming iteration (#427)
        (100, 5, [False, True], False),  # converges before the threshold (#104)
        (1, 1, [False], True),  # --niter runs out on the arming iteration
    ],
)
def test_deconv_never_converges_before_a_reweighted_solve(
    tmp_path, monkeypatch, l1_reweight_from, niter, weighted, warns
):
    """The real major-cycle loop, with a tol that every iteration meets.

    eps < tol from the first iteration on, so the loop stops at the first
    converged iteration whose backward solve used the l1 weights. Before #427
    it stopped as soon as the weights were armed (one unweighted solve), or,
    converging before --l1-reweight-from, after a second unweighted one. When
    --niter leaves no solve to apply the armed weights, the run says so.
    """
    import pfb_imaging.core.deconv as deconv_mod
    from pfb_imaging.core.deconv import deconv as deconv_core
    from pfb_imaging.deconv.pfb import PFBSolver

    seen = []
    backward = PFBSolver.backward

    def spy(self, lam):
        seen.append(bool(self.reg.reweight_active))
        return backward(self, lam)

    monkeypatch.setattr(PFBSolver, "backward", spy)
    warnings = []
    monkeypatch.setattr(deconv_mod.log, "warning", lambda msg, *a, **k: warnings.append(str(msg)))

    rng = np.random.default_rng(427)
    output_filename = str(tmp_path / "rw")
    _write_synthetic_dt(f"{output_filename}_I.dt", 32, 32, 64, 1, rng)

    deconv_core(
        output_filename,
        product="I",
        niter=niter,
        tol=np.inf,  # every finite eps converges
        l1_reweight_from=l1_reweight_from,
        nthreads=1,
        bases=["self", "db1"],
        nlevels=2,
        mop=False,
        fits_mfs=False,
        fits_cubes=False,
        log_directory=str(tmp_path),
    )

    assert seen == weighted
    assert any("never applied" in w for w in warnings) is warns, warnings
