"""Iterative deconvolution of a gridded image tree with a configurable solver."""

import gc
import glob
import json
import os
import time
from collections.abc import Callable

import numpy as np
import psutil
import xarray as xr
import zarr
from ducc0.misc import resize_thread_pool
from pfb_model_spec.utils.io import model_to_ds

from pfb_imaging import init_ray, pfb_version, set_envs, setup_ray_worker
from pfb_imaging.deconv import DeconvSolver
from pfb_imaging.deconv.presets import PRESETS
from pfb_imaging.operators.band_worker import BandWorkerPool
from pfb_imaging.operators.gridder import wgridder_conventions
from pfb_imaging.operators.hessian import ETA_MODES
from pfb_imaging.operators.psi import compile_band_dictionary
from pfb_imaging.utils import inplace
from pfb_imaging.utils import logging as pfb_logging
from pfb_imaging.utils.fits import dt2fits, save_fits, set_wcs
from pfb_imaging.utils.memprof import PhaseClock, dump_timeline, profile_env
from pfb_imaging.utils.naming import set_output_names, uri_and_fs

log = pfb_logging.get_logger("DECONV")

# The options that define the preconditioner M. hess_norm is lambda_max(M) and is
# cached in the band attrs across runs, so it is only reusable when every one of
# these matches -- otherwise the primal-dual step sizes are derived from the norm
# of a different operator.
_M_OPTS = ("eta", "eta_mode", "eta_cap", "gp_length_scale", "gp_cap")

# pfb-model-spec fit_image_cube methods for the .mds frequency axis (landmanbester/pfb-model-spec#33)
FIT_MODES = ("tent", "box", "fakenodes", "Legendre", "poly")


def _clear_mopped_mds(path: str, *, exporting: bool) -> None:
    """Only discard a previous export that deconv marked as mopped.

    Args:
        path: The ``_mopped.mds`` path this run would export to.
        exporting: Whether this run will write the export. Only then does a
            symlink or an unmarked store at ``path`` stop the run. Otherwise
            it is left in place.

    Raises:
        FileExistsError: When exporting and ``path`` is a symlink or an unmarked store.
        ValueError: If a marked store's path is unsafe to delete.
    """
    fs, url = uri_and_fs(path)

    def not_ours(what: str) -> None:
        if exporting:
            raise FileExistsError(f"Move the {what} at {url} before rerunning deconv")
        # this run never writes here, so it has no reason to fail or touch it
        log.info(f"Leaving the {what} at {url} in place")

    # A dangling link also needs protection, even though exists() returns False.
    if hasattr(fs, "islink") and fs.islink(url):
        not_ours("symbolic link")
        return
    if not fs.exists(url):
        return
    # A regular run with suffix main_mopped has the same path as a
    # mopped export with suffix main. Never infer ownership from the name.
    try:
        marked = zarr.open_group(url, mode="r", use_consolidated=False).attrs.get("pfb-mopped") is True
    except (FileNotFoundError, NotADirectoryError, zarr.errors.ContainsArrayError):
        marked = False
    if not marked:
        not_ours("unmarked model or directory")
        return
    if glob.has_magic(url) or not url.endswith("_mopped.mds"):
        raise ValueError(f"Unsafe mopped model path {url}")
    log.info(f"Removing mopped model at {url}")
    fs.rm(url, recursive=True)


def _m_signature(opts):
    """JSON string identifying the preconditioner these options build.

    Args:
        opts: The deconv options dict.

    Returns:
        A sorted-key JSON string, safe to store as a zarr attribute.
    """
    return json.dumps({k: opts.get(k) for k in _M_OPTS}, sort_keys=True)


def _cached_hess_norm(attrs, opts):
    """Cached ``hess_norm`` when it was written for this preconditioner, else None.

    Args:
        attrs: A band node's attrs.
        opts: The deconv options dict.

    Returns:
        The cached ``lambda_max(M)``, or None when it is absent or was written
        for different preconditioner options. Trees written before this
        signature existed carry no ``hess_norm_opts`` and are re-estimated,
        which is the safe direction.
    """
    if "hess_norm" not in attrs:
        return None
    if attrs.get("hess_norm_opts") != _m_signature(opts):
        return None
    return float(attrs["hess_norm"])


def _gradient_products(
    residual: np.ndarray,
    bresidual: np.ndarray,
    model: np.ndarray,
    prior_dot: Callable[[np.ndarray], np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Separate the solver rhs, data residual and optional corrected diagnostic (D34).

    Without ``--eta-in-grad`` the prior lives in ``M`` only, so it reshapes
    each update without entering the objective: the fixed point is the
    unregularised one and the reported residual is the pure data misfit. With
    the flag, the objective gains ``0.5 m^T K^-1 m``, whose gradient is
    ``K^-1 m``, and in pfb's sign convention (residual = -grad) both gradients
    lose it.

    No scaling: ``residual``/``bresidual`` are already divided by the total
    wsum and ``prior_dot`` is defined on that same normalised operator (--eta
    is a fraction of the total wsum, wiki D4).

    The beam is deliberately absent from the correction. ``bresidual`` carries
    the outer per-partition beam because the data Hessian is ``B G^T W G B``
    (D23), but the prior acts on the intrinsic model, so ``K^-1`` has no beam
    on either side and the same term is subtracted from both.

    Args:
        residual: ``(nband, ny, nx)`` apparent data gradient, wsum-normalised.
        bresidual: ``(nband, ny, nx)`` beam-attenuated data gradient.
        model: ``(nband, ny, nx)`` current model.
        prior_dot: The preconditioner's prior operator if --eta-in-grad is on.

    Returns:
        The beam-attenuated rhs cube, the summed apparent data residual and
        the summed prior-corrected apparent gradient (or None). Inputs stay
        unchanged so a resumed solve never subtracts the prior twice.
    """
    if prior_dot is None:
        return bresidual, residual.sum(axis=0), None

    kinv_m = prior_dot(model)
    # Reduce the corrected cube before allocating the rhs (D58).
    gradient_mfs = (residual - kinv_m).sum(axis=0)
    rhs = bresidual - kinv_m
    del kinv_m
    return rhs, residual.sum(axis=0), gradient_mfs


@pfb_logging.log_exceptions
def fit_weighting(band_attrs: dict) -> dict:
    """The imaging weighting a ``.dt``'s model is fitted with, as ``.mds`` attrs (D72).

    The imager records ``robustness`` on every band under robust weighting and
    nothing under natural weighting. A ``.dt`` from before #436 records no
    ``weight_density``: its Briggs density was the weight sums.

    Args:
        band_attrs: One band node's attrs (every band shares the weighting).

    Returns:
        ``model_to_ds``'s ``weighting``/``robustness``/``weight_density`` keywords.
    """
    robustness = band_attrs.get("robustness")
    if robustness is None:
        return {"weighting": "natural"}
    return {
        "weighting": "briggs",
        "robustness": float(robustness),
        "weight_density": band_attrs.get("weight_density", "weights"),
    }


def deconv(
    output_filename: str,
    suffix: str = "main",
    log_directory: str | None = None,
    product: str = "I",
    fits_output_folder: str | None = None,
    fits_mfs: bool = True,
    fits_cubes: bool = True,
    fits_per_partition: bool = False,
    debug: bool = False,
    minor_cycle: str = "sara",
    opt_backend: str = "primal-dual",
    bases: list[str] = ["self", "db1", "db2", "db3"],
    nlevels: int = 3,
    l1_reweight_from: int = 5,
    alpha: float = 2.0,
    hess_norm: float | None = None,
    rmsfactor: float = 1.0,
    eta: float = 0.001,
    eta_mode: str | None = None,
    eta_cap: float = 100.0,
    eta_in_grad: bool = False,
    mop: bool = True,
    gp_length_scale: float | None = None,
    gp_cap: float = 10.0,
    gamma: float = 0.95,
    nbasisf: int | None = None,
    fit_mode: str = "tent",
    positivity: int = 1,
    niter: int = 10,
    tol: float = 0.0005,
    diverge_count: int = 5,
    rms_outside_model: bool = False,
    init_factor: float = 0.5,
    verbosity: int = 1,
    nthreads: int = 2,
    nworkers: int = 1,
    ray_address: str = "local",
    epsilon: float = 1e-5,
    do_wgridding: bool = True,
    double_accum: bool = True,
    pd_tol: float = 0.0003,
    pd_maxit: int = 1000,
    pd_verbose: int = 1,
    pd_report_freq: int = 100,
    single_precision_dual: bool = False,
    fb_tol: float = 0.0003,
    fb_maxit: int = 1000,
    fb_verbose: int = 1,
    fb_report_freq: int = 100,
    acceleration: bool = True,
    pm_tol: float = 0.001,
    pm_maxit: int = 500,
    pm_verbose: int = 1,
    pm_report_freq: int = 100,
    cg_tol: float = 0.001,
    cg_maxit: int = 150,
    cg_verbose: int = 1,
    cg_report_freq: int = 10,
    robust_rms: bool = False,
    coefficient_rms_per: str = "basis",
    mop_mds: bool = False,
):
    """Fit a sky model to the image tree produced by the imager.

    Deconvolution uses double precision for the model and gridding, even
    when the imager wrote a single-precision tree. Band products are stored
    at the input precision.

    The minor cycle combines a Hessian, forward and backward algorithms
    and a regulariser. See ``pfb deconv --help`` for solver controls and
    output options. Use the Python signature for defaults. The command
    uses different defaults for ``nlevels``, ``gamma``, ``nworkers``,
    ``pd_maxit``, ``fb_maxit``, ``pd_report_freq``, ``fb_report_freq``
    and ``pm_maxit``.

    Args:
        output_filename: Base name shared with the imager run.
        product: Single Stokes parameter of the input image tree.
        suffix: Identifier for this model and its residuals.
        minor_cycle: Preset used to assemble the solver.
        mop_mds: Export the mopped component model if mopping is enabled.
    """
    opts_dict = locals().copy()
    if coefficient_rms_per not in ("basis", "level"):
        raise ValueError("coefficient_rms_per must be basis or level")
    if eta_mode is not None and eta_mode not in ETA_MODES:
        # validated before Ray starts; the profile itself is built in the workers
        log.error_and_raise(f"eta_mode must be one of {ETA_MODES} or None, got '{eta_mode}'", ValueError)
    if fit_mode not in FIT_MODES:
        log.error_and_raise(f"fit_mode must be one of {FIT_MODES}, got '{fit_mode}'", ValueError)
    time_start = time.time()
    phases = PhaseClock(log)
    output_filename, fits_output_folder, log_directory, oname = set_output_names(
        output_filename,
        product,
        fits_output_folder,
        log_directory,
    )
    opts_dict["output_filename"] = output_filename
    opts_dict["fits_output_folder"] = fits_output_folder
    opts_dict["log_directory"] = log_directory
    # before the .dt is opened and validated, so log_exceptions has a file (#348)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    logname = f"{str(log_directory)}/deconv_{timestamp}.log"
    pfb_logging.log_to_file(logname)

    # Lazy load at the outset because we need nband to set default worker count
    # unlike the legacy .dds (which the `suffix` convention comes from),
    # imager() never appends a suffix to the .dt tree name (see
    # architecture.md §8: "<output>_<PRODUCT>.dt") -- `suffix` still
    # namespaces the FITS/.mds outputs below, just not the .dt path itself.
    basename = output_filename
    fits_oname = f"{fits_output_folder}/{oname}"
    dt_name = f"{basename}.dt"
    if mop_mds and not mop:
        log.warning("--mop-mds has no effect with --no-mop.")

    # cache=False: xarray would otherwise keep every variable read below
    # (RESIDUAL/BRESIDUAL/MODEL/UPDATE) alive in the tree, a second copy of
    # four cubes for the whole run
    dt = xr.open_datatree(dt_name, engine="zarr", chunks=None, cache=False)
    image_names = sorted(n for n in dt.children if n.startswith("band"))
    if not image_names:
        log.error_and_raise(f"No band nodes found in {dt_name}", ValueError)

    timeids = {int(dt[n].ds.attrs["timeid"]) for n in image_names}
    if len(timeids) > 1:
        log.error_and_raise("Only static models currently supported", NotImplementedError)

    nodes = sorted(image_names, key=lambda n: int(dt[n].ds.attrs["bandid"]))
    first = dt[nodes[0]].ds
    if first.DIRTY.dims != ("corr", "y", "x"):
        log.error_and_raise(
            f"{dt_name} has image dims {first.DIRTY.dims}; this version reads the "
            "(corr, y, x) layout introduced in 0.1.0 -- re-run pfb imager to regenerate the .dt",
            ValueError,
        )
    if first.corr.size > 1:
        log.error_and_raise("Joint polarisation deconvolution not yet supported", NotImplementedError)

    # a psf=False imager tree is quicklook-only: the PSF products the minor
    # cycle needs were never gridded
    first_part = next(iter(dt[nodes[0]].children.values()), None)
    if first_part is None or "PSFHAT" not in first_part.ds:
        log.error_and_raise(
            f"{dt_name} has no per-partition PSFHAT (imager run with --no-psf?) -- "
            "re-run pfb imager with --psf to deconvolve",
            ValueError,
        )
    if "BDIRTY" not in first:
        log.error_and_raise(
            f"{dt_name} has no BDIRTY (beam-attenuated dirty) -- this version feeds "
            "the forward solver the exact beam-attenuated gradient (D23); re-run "
            "pfb imager to regenerate the .dt",
            ValueError,
        )

    # Imager writes all bands at one precision (D27), so the first DIRTY
    # determines the write dtype. Driver cubes stay float64 throughout.
    tree_dtype = first.DIRTY.dtype
    if tree_dtype == np.float32:
        log.warning(
            f"{dt_name} is in single precision. Deconv uses double precision, roughly doubling "
            "worker memory for partition weights, beams and PSF magnitudes."
        )

    def band_image(image: np.ndarray) -> tuple[tuple[str, ...], np.ndarray]:
        return ("corr", "y", "x"), image[None].astype(tree_dtype, copy=False)

    nband = len(nodes)
    if nworkers is None:
        nworkers = nband
    ncpu = np.minimum(nthreads, psutil.cpu_count(logical=False))
    opts_dict["nthreads"] = nthreads
    opts_dict["nworkers"] = nworkers
    log.info(f"Using {nworkers} workers with {nthreads} threads per worker")
    resize_thread_pool(nthreads)
    env_vars = set_envs(nthreads, ncpu, log=log)

    log.log_options_dict(opts_dict, title="DECONV options")

    # every deconv worker claims a nominal CPU (they are thread-pool-bound,
    # see BandWorkerPool), so num_cpus only sets the raylet's worker-process
    # startup throttle (max(1, num_cpus)); size it for the nband band
    # workers plus the driver so startup is not serialised and the raylet
    # does not warn about exceeding its expected startup concurrency.
    init_ray(
        nworkers,
        ray_address=ray_address,
        runtime_env={
            # profile_env: PFB_CPROFILE_DIR / PFB_MEMRAY_DIR for the band workers
            "env_vars": {**env_vars, **profile_env()},
            "worker_process_setup_hook": setup_ray_worker,
        },
        log=log,
    )
    ny, nx = first.y.size, first.x.size
    ny_psf, nx_psf = first.y_psf.size, first.x_psf.size
    cell_rad = first.attrs["cell_rad"]
    cell_deg = np.rad2deg(cell_rad)
    radec = [first.attrs["ra"], first.attrs["dec"]]
    freq_out = np.array([dt[n].ds.attrs["freq_out"] for n in nodes])
    time_out = np.array([first.attrs["time_out"]])
    iter0 = int(first.attrs.get("niters", 0))
    geometry = {"nx": nx, "ny": ny, "nx_psf": nx_psf, "ny_psf": ny_psf, "freq_out": freq_out}

    # load band cubes and attrs required on driver (MODEL/RESIDUAL/UPDATE/WSUM)
    # partition data (UVW/WEIGHT/MASK/FREQ/BEAM/PSFHAT/DIRTY) is read worker-side by BandWorkerPool.load_bands
    # They never enter the driver or the Ray object store
    # image rasters are (Y, X)-ordered end to end (wiki D19)
    # before any cube exists: the first compile of a jitclass pins its caller
    # frames for the life of the process (D58). Only sara builds a wavelet
    # dictionary; the compile is ~7 s that other presets would pay for nothing.
    if minor_cycle == "sara":
        compile_band_dictionary()

    # the data gradients, divided by the total wsum once it is known; the raw
    # (stored) versions are recovered per band on write, never held as cubes
    residual = np.zeros((nband, ny, nx))
    bresidual = np.zeros((nband, ny, nx))  # beam-attenuated gradient (D23)
    model = np.zeros((nband, ny, nx))
    update = np.zeros((nband, ny, nx))
    wsums = np.zeros(nband)
    band_attrs = []  # original band attrs (bandid, freq_out, cell_rad, ...) to merge back on write

    for b, n in enumerate(nodes):
        bds = dt[n].ds
        band_attrs.append(dict(bds.attrs))
        residual[b] = bds.RESIDUAL.values[0] if "RESIDUAL" in bds else bds.DIRTY.values[0]
        if "MODEL" in bds:
            model[b] = bds.MODEL.values[0]
        if "UPDATE" in bds:
            update[b] = bds.UPDATE.values[0]
        if "BRESIDUAL" in bds:
            bresidual[b] = bds.BRESIDUAL.values[0]
        elif not model[b].any():
            # fresh tree: with a zero model the gradient is its model-free term
            bresidual[b] = bds.BDIRTY.values[0]
        else:
            log.error_and_raise(
                f"{n} has a MODEL but no BRESIDUAL; resuming needs a .dt written by "
                "this version -- restart the deconvolution from the imager output",
                ValueError,
            )
        wsums[b] = bds.WSUM.values[0]

    wsum = wsums.sum()

    # Legacy trees do not say whether BEAM includes a primary beam. Keep
    # their historical intrinsic label instead of guessing from 1/n (D54).
    flux_scale = "intrinsic" if dt.attrs.get("has_primary_beam", True) else "apparent"

    # sampling bounds for the .mds (#327); absent on a .dt from an older imager,
    # in which case the .mds simply omits them (they are optional since spec 0.1)
    if all("freq_bounds" in a and "time_bounds" in a for a in band_attrs):
        freq_bounds = np.array([a["freq_bounds"] for a in band_attrs], dtype=np.float64)
        tb = np.array([a["time_bounds"] for a in band_attrs], dtype=np.float64)
        time_bounds = np.array([[tb[:, 0].min(), tb[:, 1].max()]])
    else:
        freq_bounds = time_bounds = None
    inplace.scale(residual, 1.0 / wsum)
    inplace.scale(bresidual, 1.0 / wsum)
    fsel = wsums > 0
    model_mfs = np.mean(model[fsel], axis=0)
    if nbasisf is None:
        nbasisf = int(np.sum(fsel))

    l0 = float(first.attrs.get("l0", 0.0))
    m0 = float(first.attrs.get("m0", 0.0))
    hdr_mfs = set_wcs(
        cell_deg, cell_deg, nx, ny, radec, np.mean(freq_out), casambm=False, l0=l0, m0=m0, stokes=first.corr.values
    )

    # hess_norm from the tree cache when available; solver estimates it otherwise
    if hess_norm is None:
        hess_norm = _cached_hess_norm(first.attrs, opts_dict)
        if hess_norm is not None:
            opts_dict["hess_norm"] = hess_norm
            log.info(f"Using previously estimated hess_norm of {hess_norm:.3e}")
        elif "hess_norm" in first.attrs:
            log.info("Preconditioner options changed since the cached hess_norm was written; re-estimating.")

    if minor_cycle not in PRESETS:
        log.error_and_raise(f"Unknown minor_cycle '{minor_cycle}'", ValueError)

    # one worker process per band co-locating all per-band state:
    # the Hessian and Psi (initialised by the preset's facades) and the exact residual.
    # Each worker reads its own band's vis-scale inputs straight from the store and pins them for the life of the run.
    # TODO - this only works for a local cluster, nworkers not configurable on remote cluster.
    # Need to round robin bands across workers.
    phases.lap("set-up", mem=True)
    workers = BandWorkerPool(nband, nthreads)
    try:
        workers.load_bands(dt_name, nodes)
        phases.lap("load bands")

        # includes the power method for hess_norm when it is not cached
        solver = PRESETS[minor_cycle](None, geometry, model, update, opts_dict, workers=workers, wsums=wsums)
        if not isinstance(solver, DeconvSolver):
            raise TypeError(f"Solver must be a DeconvSolver, got {type(solver)}")
        # the solver keeps its own model and update; drop the driver's copies so
        # neither is held twice
        model = getattr(solver, "model", model)
        update = getattr(solver, "update", update)
        phases.lap("build solver", mem=True)
        # band-worker time against Ray round trips, and per-worker post-gc memory
        # (docs/wiki/memory-and-ray.md); each call reports since the previous one
        if verbosity:
            workers.log_telemetry(log)

        # dump the Tikhonov profile once per run: it is the preconditioner's only
        # tunable spatial structure, so seeing it is the way to sanity-check an
        # --eta-mode choice (issue #287, D26). A cube, not an MFS collapse, so that
        # band-to-band variation is visible -- 'radial' is pure geometry and must be
        # identical across bands, the beam-driven modes are not.
        if eta_mode is not None and hasattr(getattr(solver, "hess", None), "get_eta"):
            etas = solver.hess.get_eta()
            hdr_eta = set_wcs(
                cell_deg,
                cell_deg,
                nx,
                ny,
                radec,
                freq_out,
                unit="",
                casambm=False,
                l0=l0,
                m0=m0,
                stokes=first.corr.values,
            )
            hdr_eta["ETAMODE"] = (eta_mode, "eta-mode profile shape")
            hdr_eta["ETA"] = (eta, "baseline eta (profile floor)")
            hdr_eta["ETACAP"] = (eta_cap, "profile dynamic range")
            name = fits_oname + f"_{suffix}_eta.fits"
            # (band, corr, ny, nx): band belongs on the FREQ axis, so keep it 4D --
            # a 3D array would put it on STOKES instead (to4d prepends)
            save_fits(etas[:, None], name, hdr_eta, yx_order=True)
            spread = float(np.abs(etas - etas[0]).max()) / max(float(etas.max()), 1e-30)
            log.info(
                f"eta_mode '{eta_mode}': {etas.min():.3e} to {etas.max():.3e} "
                f"({etas.max() / etas.min():.1f}x), band-to-band spread {100 * spread:.2f}% -> {name}"
            )
            # nothing reads it again, but a local outlives the whole run: ~1 GB of
            # f8 at 4096^2 x 8 bands, and HessTreeRay._prior_s keeps its own copy
            # of sqrt(D) when --eta-in-grad is on
            del etas

        # the prior is the only band-coupling channel in M besides the prox, so its
        # spectrum is what to read when a GP run converges differently (issue #307)
        stats = getattr(getattr(solver, "hess", None), "get_freq_prior_stats", lambda: None)()
        if stats is not None:
            log.info(
                f"GP prior spectrum: precision {stats['prec_min']:.3e} to {stats['prec_max']:.3e} "
                f"({stats['prec_max'] / stats['prec_min']:.1f}x relaxation); contribution to M "
                f"{stats['lam_min']:.3e} to {stats['lam_max']:.3e}"
            )

        def report_gradient(iteration: int, *, initial: bool = False) -> tuple[np.ndarray, float, float, float]:
            """Return the solver rhs, stopping statistics and pure data peak.

            With --eta-in-grad, the prior corrects both the beam-attenuated
            solver rhs and the apparent diagnostic used for λ and stopping.
            The residual FITS and mop comparison use the pure data residual (#435).
            """
            outside = rms_outside_model and (not initial or model.any())

            def statistics(image: np.ndarray) -> tuple[float, float]:
                return np.std(image[model_mfs == 0] if outside else image), np.abs(image).max()

            rhs, data_mfs, gradient_mfs = _gradient_products(
                residual, bresidual, model, solver.hess.prior_dot if eta_in_grad else None
            )
            if not initial:
                save_fits(data_mfs, f"{fits_oname}_{suffix}_residual_{iteration}.fits", hdr_mfs, yx_order=True)
            data_rms, data_peak = statistics(data_mfs)
            if gradient_mfs is None:
                return rhs, data_rms, data_peak, data_peak

            log.info(f"Iter {iteration}: peak residual = {data_peak:.3e}, rms = {data_rms:.3e}")
            del data_mfs
            if not initial:
                save_fits(gradient_mfs, f"{fits_oname}_{suffix}_gradient_{iteration}.fits", hdr_mfs, yx_order=True)
            rms, peak = statistics(gradient_mfs)
            return rhs, rms, peak, data_peak

        # The initial gradient came from the tree (or is BDIRTY on a fresh one).
        if eta_in_grad:
            log.info("Including the eta term in the gradient (--eta-in-grad)")
        diagnostic = "eta-corrected apparent gradient" if eta_in_grad else "residual"
        rhs, rms, rmax, data_peak = report_gradient(iter0, initial=True)
        residual = None
        # MODEL_BEST is written when a cycle improves on best_rms, so the best
        # model never needs to be held in memory. A resume carries best_rms over
        # from the run that wrote MODEL_BEST (#380); before best_rms was stored,
        # the rms/rmax attrs held the last run's best, so an older .dt falls back
        # to them. Without a MODEL_BEST (say, a hand reset) there is no best to keep.
        if "MODEL_BEST" in first and "best_rms" in first.attrs:
            best_rms, best_rmax = first.attrs["best_rms"], first.attrs["best_rmax"]
        elif "MODEL_BEST" in first and "rms" in first.attrs:
            best_rms, best_rmax = first.attrs["rms"], first.attrs["rmax"]
        else:
            best_rms, best_rmax = rms, rmax
        diverge_count_curr = 0
        log.info(f"Iter {iter0}: peak {diagnostic} = {rmax:.3e}, rms = {rms:.3e}")

        # --debug: per-iteration per-partition chi2 trajectories, collected into a
        # machine-readable record next to the FITS outputs (D23 debugging aid)
        debug_record = {"iterations": [], "uv_profiles": None} if debug else None

        def _chi2_snapshot(iter_id):
            stats = workers.partition_chi2(model[:, None], cell_rad, epsilon=epsilon, do_wgridding=do_wgridding)
            entry = {"iter": int(iter_id), "bands": []}
            for n, plist in zip(nodes, stats):
                entry["bands"].append({"band": n, "partitions": plist})
                for pid, p in enumerate(plist):
                    rchi2 = p["chi2"][0] / max(p["ndata"], 1.0)
                    log.info(f"debug chi2 iter {iter_id} {n}/part{pid:04d} field={p['field']} rchi2={rchi2:.6e}")
            debug_record["iterations"].append(entry)

        if debug:
            _chi2_snapshot(iter0)  # baseline against the starting model

        # Invalidate the old export before publishing a new regular model,
        # including on runs with --no-mop or --no-mop-mds (#421).
        mopped_path = f"{basename}_{suffix}_mopped.mds"
        _clear_mopped_mds(mopped_path, exporting=mop and mop_mds)

        def write_mds(cube: np.ndarray, path: str) -> None:
            """Fit a component model for degrid without feeding the fit back into the solve (D49)."""
            log.info(f"Writing model to {path}")
            # A failed optional fit can leave an incomplete store. Publish
            # only a complete, marked fit and clean up only our own staging path.
            staged = f"{path}.{os.urandom(16).hex()}.partial" if path == mopped_path else None
            if staged:
                fs, url = uri_and_fs(staged)
                if glob.has_magic(url):
                    raise ValueError(f"Unsafe mopped model path {path}")
            try:
                # radec is the tangent point. Carry the image centre offset
                # separately so --target sources stay on their grid (#326).
                flip_u, flip_v, flip_w, x0, y0 = wgridder_conventions(l0, m0)
                # Discard the re-rendered fit. The solver and residual must
                # both use the original cube, whatever the fit mode.
                model_to_ds(
                    time=time_out,
                    freq=freq_out,
                    fsel=fsel,
                    model=cube[:, None],  # (nband, 1, ny, nx): one Stokes plane
                    wgt=(wsums / wsum)[:, None],
                    mds_name=staged or path,
                    cell_rad=cell_rad,
                    nx=nx,
                    ny=ny,
                    x0=x0,
                    y0=y0,
                    flip_u=flip_u,
                    flip_v=flip_v,
                    flip_w=flip_w,
                    radec=radec,
                    stokes=[product],
                    writer_version=pfb_version,
                    nbasisf=nbasisf,
                    method=fit_mode,
                    freq_bounds=freq_bounds,
                    time_bounds=time_bounds,
                    flux_scale=flux_scale,
                    # what L2 reweighting against this model must undo (D72)
                    **fit_weighting(band_attrs[0]),
                )
                if staged:
                    zarr.open_group(staged, mode="r+", use_consolidated=False).attrs["pfb-mopped"] = True
                    zarr.consolidate_metadata(staged)
            except Exception as e:
                # The .dt products remain usable even when a fit fails.
                log.warning(f"Model fit failed for {path} ({type(e).__name__}: {e}).")
            else:
                if staged:
                    if fs.exists(path) or (hasattr(fs, "islink") and fs.islink(path)):
                        raise FileExistsError(f"Move the existing output at {path} before rerunning deconv")
                    # An object-store move may fail after copying only some keys.
                    # Propagate the error rather than silently expose a partial model.
                    try:
                        fs.mv(url, path, recursive=True)
                    except Exception:
                        log.error(f"Publication failed. Inspect {path} for a partial model before reuse.")
                        raise
            finally:
                if staged and fs.exists(url):
                    fs.rm(url, recursive=True)

        # what was last written to each band node's attrs; the mop block writes
        # again afterwards and to_zarr replaces attrs wholesale
        final_attrs = [dict(a) for a in band_attrs]
        diverged = False
        mrange = range(iter0, iter0 + niter)
        for k in mrange:
            log.info("Solving for update")
            # The forward solve uses the beam-attenuated gradient (D23),
            # including the prior when --eta-in-grad is set (D34).
            solver.first(rhs)
            update = solver.forward(rhs)
            update_mfs = np.mean(update, axis=0)
            save_fits(update_mfs, fits_oname + f"_{suffix}_update_{k + 1}.fits", hdr_mfs, yx_order=True)
            phases.lap("forward")
            # the gradients are dead until the residual is recomputed after the
            # backward step, and the solver has dropped its reference: free their
            # cubes so the backward step's buffers take their place
            residual = bresidual = rhs = None

            # a PFBSolver reports the relative model change itself; any other
            # DeconvSolver costs a model copy
            modelp = None if hasattr(solver, "model_change") else model.copy()
            lam = (init_factor if iter0 == 0 and k == 0 else 1.0) * rmsfactor * rms
            log.info(f"Solving for model with lambda = {lam:.3e}")
            model = solver.backward(lam)
            phases.lap("backward", mem=True)

            write_mds(model, f"{basename}_{suffix}.mds")
            model_mfs = np.mean(model[fsel], axis=0)
            save_fits(model_mfs, fits_oname + f"_{suffix}_model_{k + 1}.fits", hdr_mfs, yx_order=True)
            phases.lap("model fit")

            log.info("Computing residual")
            residual, bresidual = workers.residual(
                model[:, None],
                cell_rad,
                epsilon=epsilon,
                do_wgridding=do_wgridding,
                double_accum=double_accum,
            )
            residual, bresidual = residual[:, 0], bresidual[:, 0]
            inplace.scale(residual, 1.0 / wsum)
            inplace.scale(bresidual, 1.0 / wsum)
            rmsp, rmaxp = rms, rmax
            rhs, rms, rmax, data_peak = report_gradient(k + 1)

            if debug:
                _chi2_snapshot(k + 1)
            phases.lap("residual")

            # post-iteration hook (e.g. arming l1 reweighting)
            solver.last()
            phases.lap("reweight")

            if modelp is None:
                eps = solver.model_change
            else:
                eps = np.linalg.norm(model - modelp) / np.linalg.norm(model)
                del modelp

            is_best = rms < best_rms
            if is_best:
                best_rms, best_rmax = rms, rmax

            hess_norm = getattr(solver, "hess_norm", hess_norm)

            # write back into the band nodes (native DataTree API)
            for b, n in enumerate(nodes):
                data_vars = {
                    "MODEL": band_image(model[b]),
                    "UPDATE": band_image(update[b]),
                    # stored raw (the imager's convention); one band at a time
                    "RESIDUAL": band_image(residual[b] * wsum),
                    "BRESIDUAL": band_image(bresidual[b] * wsum),
                }
                if is_best:
                    data_vars["MODEL_BEST"] = data_vars["MODEL"]
                # to_zarr(mode="a") replaces a group's attrs wholesale (unlike
                # variables, which merge), so start from the band's original
                # attrs (bandid, freq_out, cell_rad, ra, dec, ...) -- mirrors the
                # legacy sara() convention of ds.assign_attrs(**attrs) onto a
                # dataset read from the existing store, which merges rather than
                # replaces.
                # to_zarr REPLACES attrs, so anything written later must start
                # from these, not from band_attrs (the mop block below does)
                final_attrs[b] = {
                    **band_attrs[b],
                    # rms/rmax are the written MODEL's; best_* are MODEL_BEST's
                    "rms": rms,
                    "rmax": rmax,
                    "best_rms": best_rms,
                    "best_rmax": best_rmax,
                    "niters": k + 1,
                    "hess_norm": hess_norm,
                    "hess_norm_opts": _m_signature(opts_dict),
                }
                ds_out = xr.Dataset(data_vars, attrs=final_attrs[b])
                ds_out.to_zarr(dt_name, group=n, mode="a")
            residual = ds_out = data_vars = None
            # the written Datasets sit in reference cycles holding the per-band
            # temporaries (and views of the cubes) until a collection
            gc.collect()
            phases.lap("write", mem=True)
            if verbosity:
                workers.log_telemetry(log)

            log.info(f"Iter {k + 1}: peak {diagnostic} = {rmax:.3e}, rms = {rms:.3e}, eps = {eps:.3e}")

            if eps < tol:
                # reweight_active is True only once a backward solve has used the
                # l1 weights, so a run cannot stop on the un-reweighted model (#427)
                if not getattr(solver, "reweight_active", True):
                    log.info("Converged without a reweighted solve; continuing with l1 reweighting.")
                    solver.trigger_reweight()  # reweight instead of stopping
                else:
                    log.info(f"Converged after {k + 1} iterations.")
                    break

            if (rms > rmsp) and (rmax > rmaxp):
                diverge_count_curr += 1
                if diverge_count_curr > diverge_count:
                    log.info("Algorithm is diverging. Terminating.")
                    diverged = True
                    break

        # a converged exit always follows a reweighted solve, but --niter running
        # out (or divergence) on the iteration that armed the weights leaves them unused
        if getattr(solver, "reweight_pending", False):
            why = "on divergence" if diverged else f"at --niter {niter}"
            log.warning(
                f"Stopped {why} with l1 weights armed but never applied by a backward solve, "
                "so the final model is not reweighted."
            )

        if mop:
            # Mopped products (#311). A prior necessarily makes the residual look
            # worse, but m + M^-1 r very nearly cancels it: A(m + M^-1 r) = A m +
            # A M^-1 r ~= A m + r = data whenever M ~= A. So this is the model whose
            # residual is near perfect, and the pair is stored so `restore` can
            # build restored images from it (--model-name/--residual-name).
            #
            # The update is solved FRESH here rather than reusing the loop's last
            # one. That update was computed at the pre-backward model, so
            # model + update is only the near-perfect point if the prox barely
            # moved -- true at convergence, false on a maxiter or divergence exit.
            # bresidual is already the gradient against the final model, so the
            # extra cost is one CG solve and no extra gridding for the gradient.
            # The right-hand side is the pure DATA gradient, never the
            # eta-corrected one. "Near perfect residual" means the *data* residual
            # is near zero, so the direction wanted is M^-1 r_data. Solving against
            # r_data - K^-1 m instead would make the mop collapse to nothing
            # exactly where it is wanted: at a regularised fixed point that
            # gradient is ~0, so MODEL_MOPPED -> MODEL and nothing is mopped.
            # It also keeps MODEL_MOPPED meaning the same thing with and without
            # --eta-in-grad, which is what makes the two comparable.
            log.info("Mopping: solving for the final update against the converged model")
            # bresidual is the pure data gradient (the eta correction only ever
            # went into rhs); the mopped model is formed in the update's own cube
            solver.first(bresidual)
            model_mopped = solver.forward(bresidual)
            bresidual = None
            inplace.add(model_mopped, model)
            model_mopped_mfs = np.mean(model_mopped[fsel], axis=0)
            save_fits(model_mopped_mfs, fits_oname + f"_{suffix}_model_mopped.fits", hdr_mfs, yx_order=True)

            log.info("Mopping: computing the residual against the mopped model")
            residual_mopped_raw, bresidual = workers.residual(
                model_mopped[:, None],
                cell_rad,
                epsilon=epsilon,
                do_wgridding=do_wgridding,
                double_accum=double_accum,
            )
            residual_mopped_raw = residual_mopped_raw[:, 0]
            bresidual = None  # the mop has no use for the beam-attenuated one
            residual_mopped_mfs = np.sum(residual_mopped_raw, axis=0) / wsum
            save_fits(residual_mopped_mfs, fits_oname + f"_{suffix}_residual_mopped.fits", hdr_mfs, yx_order=True)
            log.info(f"Mopped peak residual = {np.abs(residual_mopped_mfs).max():.3e} (deconvolved {data_peak:.3e})")

            for b, n in enumerate(nodes):
                xr.Dataset(
                    data_vars={
                        "MODEL_MOPPED": band_image(model_mopped[b]),
                        "RESIDUAL_MOPPED": band_image(residual_mopped_raw[b]),
                    },
                    attrs=final_attrs[b],
                ).to_zarr(dt_name, group=n, mode="a")
            phases.lap("mop")

        if fits_per_partition:
            # per-partition misfit localisation (D23 debugging aid): re-gridded
            # dirty, residual against the final model, apparent model B_p*m and
            # vis-space chi2 for every data partition, computed worker-side
            pdir = f"{fits_oname}_{suffix}_partitions"
            os.makedirs(pdir, exist_ok=True)
            log.info(f"Writing per-partition debug FITS to {pdir}")
            parts_per_band = workers.partition_debug(
                model[:, None],
                cell_rad,
                epsilon=epsilon,
                do_wgridding=do_wgridding,
                double_accum=double_accum,
            )
            for b, (n, plist) in enumerate(zip(nodes, parts_per_band)):
                for pid, part in enumerate(plist):
                    field = str(part["field"]).replace(" ", "_").replace("/", "-")
                    rchi2 = part["chi2"][0] / max(part["ndata"], 1.0)
                    hdr = set_wcs(
                        cell_deg,
                        cell_deg,
                        nx,
                        ny,
                        radec,
                        freq_out[b],
                        stokes=first.corr.values,
                        ms_time=time_out[0],
                        time_is_unix=True,
                        l0=float(band_attrs[b].get("l0", 0.0)),
                        m0=float(band_attrs[b].get("m0", 0.0)),
                    )
                    hdr["FIELDNAM"] = part["field"]
                    hdr["WSUMP"] = (float(part["wsum"][0]), "partition weight sum")
                    hdr["CHI2"] = (float(part["chi2"][0]), "sum w|V - G(B m)|^2 over unflagged")
                    hdr["NDATA"] = (float(part["ndata"]), "unflagged vis samples")
                    hdr["RCHI2"] = (float(rchi2), "CHI2 / NDATA")
                    wsum_p = part["wsum"][:, None, None]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        dirty_n = np.where(wsum_p > 0, part["dirty"] / wsum_p, 0.0)
                        resid_n = np.where(wsum_p > 0, part["residual"] / wsum_p, 0.0)
                    stem = f"{pdir}/{{var}}_{n}_part{pid:04d}_{field}.fits"
                    save_fits(dirty_n, stem.format(var="dirty"), hdr, yx_order=True)
                    save_fits(resid_n, stem.format(var="residual"), hdr, yx_order=True)
                    save_fits(part["amodel"], stem.format(var="model_apparent"), hdr, yx_order=True)
                    log.info(
                        f"{n}/part{pid:04d} field={part['field']}: "
                        f"wsum_frac={float(part['wsum'][0]) / wsum:.3f} "
                        f"resid_rms={float(np.std(resid_n[0])):.3e} Jy/beam "
                        f"resid_peak={float(np.abs(resid_n[0]).max()):.3e} rchi2={rchi2:.6e}"
                    )

            phases.lap("partition FITS")

        if debug:
            # baseline-length-binned residual power per partition: flat for
            # noise-like residuals, structured when the misfit lives at specific
            # baseline lengths (calibration/beam/astrometry signatures differ)
            log.info("Computing baseline-binned residual profiles")
            profs = workers.partition_uvprofile(model[:, None], cell_rad, epsilon=epsilon, do_wgridding=do_wgridding)
            debug_record["uv_profiles"] = dict(zip(nodes, profs))
            debug_name = f"{fits_oname}_{suffix}_debug.json"
            with open(debug_name, "w") as f:
                json.dump(debug_record, f, indent=2)
            log.info(f"Debug record written to {debug_name}")
            phases.lap("debug profiles")

        # Release the solver and other cubes before fitting the potentially
        # dense mopped model and rendering the FITS products.
        solver = model = update = residual = bresidual = rhs = residual_mopped_raw = None
        gc.collect()  # the written Datasets' reference cycles (see the write phase)
        if mop and mop_mds:
            write_mds(model_mopped, mopped_path)
            phases.lap("mopped model fit")
        model_mopped = None

        if fits_mfs or fits_cubes:
            log.info(f"Writing fits files to {fits_oname}_{suffix}")
            for column, norm in (("RESIDUAL", True), ("MODEL", False), ("UPDATE", False)):
                dt2fits(
                    dt_name,
                    column,
                    f"{fits_oname}_{suffix}",
                    norm_wsum=norm,
                    nthreads=nthreads,
                    do_mfs=fits_mfs,
                    do_cube=fits_cubes,
                )
                log.info(f"Done writing {column}")
            phases.lap("FITS")

        if verbosity:
            workers.log_telemetry(log)
    finally:
        # opt-in diagnostics (utils/memprof): the band workers' captures are only
        # written when closed, and the timeline needs Ray still up -- so a run
        # that raises still leaves its profile
        workers.stop_capture()
        dump_timeline(log)
    phases.summary()
    log.info(f"All done after {time.time() - time_start:.1f}s")
