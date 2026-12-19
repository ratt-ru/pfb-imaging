"""Build a deconvolution solver from the options used by ``pfb deconv``.

The ``PRESETS`` mapping selects :func:`make_sara` for a wavelet dictionary,
:func:`make_ista` for image-domain sparsity or :func:`make_airi` for a shelf
of learned denoisers. All use conjugate gradients for the forward step and
normalise the Hessian by the total weight sum across bands.

Supply one list of partition dictionaries per band, each dictionary
containing ``psfhat``, ``beam`` and ``wsum``. Alternatively, pass
``partitions_per_band=None`` with a pool prepared by ``load_bands`` and
the per-band weight sums. The presets take ownership of the model and
update buffers.
"""

import os

import numpy as np

from pfb_imaging.deconv.pfb import PFBSolver
from pfb_imaging.operators.band_worker import BandWorkerPool
from pfb_imaging.operators.hessian import HessTreeRay, freq_correlation, freq_precision
from pfb_imaging.operators.psi import IdentityPsi, WaveletDictionaryRay
from pfb_imaging.opt.forward_backward import ForwardBackward
from pfb_imaging.opt.pcg import PCG
from pfb_imaging.opt.primal_dual import PrimalDual
from pfb_imaging.prox.airi import AIRI
from pfb_imaging.prox.l1 import L1
from pfb_imaging.prox.l21 import L21
from pfb_imaging.prox.positivity import positivity_prox
from pfb_imaging.utils import logging as pfb_logging

log = pfb_logging.get_logger("DECONV")


def _total_wsum(partitions_per_band, wsums=None):
    """The weight sum over all bands, which normalises every band's Hessian.

    ``wsums`` (per-band, raw) must be passed when ``partitions_per_band`` is
    None (worker-side loaded data); otherwise it is derived from the
    partition dicts.
    """
    if wsums is None:
        wsum_b = np.array([sum(float(np.sum(p["wsum"])) for p in parts) for parts in partitions_per_band])
    else:
        wsum_b = np.asarray(wsums, dtype=float)
    return float(wsum_b.sum())


def _build_hess(partitions_per_band, geometry, opts, workers=None, wsums=None):
    """HessTreeRay with the legacy total-wsum normalisation convention.

    See :func:`_total_wsum` for ``wsums``.
    """
    wsum_tot = _total_wsum(partitions_per_band, wsums)
    # GP prior over frequency (issue #307): generalises the scalar eta to an
    # nband x nband precision. None when --gp-length-scale is unset, which keeps
    # the band-parallel in-worker CG path. Short-circuited on the option so
    # geometry["freq_out"] is only required of callers that ask for the prior.
    freq_prec = (
        freq_precision(geometry["freq_out"], opts["gp_length_scale"], opts.get("gp_cap", 10.0))
        if opts.get("gp_length_scale") is not None
        else None
    )
    if freq_prec is not None:
        row = freq_correlation(geometry["freq_out"], opts["gp_length_scale"])[0]
        log.info(
            f"GP frequency prior: length_scale={opts['gp_length_scale']} of the band span, "
            f"cap={opts.get('gp_cap', 10.0)}; band 0 correlation with each band: " + " ".join(f"{v:.2f}" for v in row)
        )
    elif opts.get("gp_length_scale") is not None:
        # freq_precision returns None for a single band or a degenerate band
        # span. Say so: the request was explicit, and the nband > 1 case logs a
        # whole correlation row, which makes silence here read as "it is on".
        nu = np.atleast_1d(np.asarray(geometry["freq_out"], dtype=float))
        log.warning(
            f"--gp-length-scale {opts['gp_length_scale']} was requested but there is nothing to correlate: "
            f"{nu.size} band(s) spanning {nu.max() - nu.min():.3e} Hz. "
            "Running with an uncorrelated eta, i.e. as if the option were unset."
        )
    # --eta is a fraction of the TOTAL wsum: the band operators are normalised
    # by wsum_tot, so the Tikhonov term is a uniform +eta*x on every band
    # (eta*wsum_tot in raw units), invariant to how the data is split into
    # bands. Replaces the legacy-matching eta*wsum_b/wsum_tot (wiki D4).
    return HessTreeRay(
        partitions_per_band,
        geometry["nx"],
        geometry["ny"],
        geometry["nx_psf"],
        geometry["ny_psf"],
        etas=opts["eta"],
        eta_mode=opts.get("eta_mode"),
        eta_cap=opts.get("eta_cap", 1e2),
        freq_prec=freq_prec,
        nthreads=opts["nthreads"],
        wsums=wsum_tot,
        cg_tol=opts["cg_tol"],
        cg_maxit=opts["cg_maxit"],
        cg_verbose=opts["cg_verbose"],
        workers=workers,
    )


def _build_backward(opts):
    """Backward solver from opt_backend; primal_prox from the positivity mode."""
    pprox = positivity_prox(opts["positivity"])
    if opts["opt_backend"] == "primal-dual":
        return PrimalDual(
            tol=opts["pd_tol"],
            maxit=opts["pd_maxit"],
            verbosity=opts["pd_verbose"],
            report_freq=opts["pd_report_freq"],
            gamma=opts["gamma"],
            primal_prox=pprox,
        )
    if opts["opt_backend"] == "forward-backward":
        return ForwardBackward(
            tol=opts["fb_tol"],
            maxit=opts["fb_maxit"],
            verbosity=opts["fb_verbose"],
            report_freq=opts["fb_report_freq"],
            gamma=opts["gamma"],
            acceleration=opts["acceleration"],
            primal_prox=pprox,
        )
    raise ValueError(f"Unknown opt_backend '{opts['opt_backend']}'")


def _common_kwargs(model, update, opts):
    return dict(
        model=model,
        update=update,
        gamma=opts["gamma"],
        hessnorm=opts["hess_norm"],
        l1_reweight_from=opts["l1_reweight_from"],
        pm_tol=opts["pm_tol"],
        pm_maxit=opts["pm_maxit"],
        pm_verbose=opts["pm_verbose"],
        pm_report_freq=opts["pm_report_freq"],
        verbosity=opts["verbosity"],
    )


def make_sara(partitions_per_band, geometry, model, update, opts, workers=None, wsums=None):
    """Build a SARA solver with a wavelet dictionary shared across bands.

    The dictionary and Hessian share a single pool. The squared frame
    bound for the L21 regulariser is the number of bases, including the
    identity when selected.

    Args:
        partitions_per_band: Partition lists, or None for preloaded bands.
        geometry: Mapping with ``nx``, ``ny``, ``nx_psf`` and ``ny_psf``.
            Include ``freq_out`` in Hz for a frequency prior.
        model: Initial model cube of shape ``(nband, ny, nx)``.
        update: Initial forward estimate of the same shape.
        opts: Deconvolution options including ``bases`` (sequence or
            comma-separated string), ``nlevels`` and ``opt_backend``
            (``primal-dual`` or ``forward-backward``).
        workers: Optional shared ``BandWorkerPool`` matching the band count.
        wsums: Raw weight sum per band, required for preloaded bands.

    Returns:
        A configured :class:`~pfb_imaging.deconv.pfb.PFBSolver`.

    Raises:
        ValueError: The pool is missing for preloaded bands, its size
            differs from the band count, or the backend is unknown.
    """
    if partitions_per_band is None and workers is None:
        raise ValueError("partitions_per_band=None requires a workers pool with loaded bands")
    nband = workers.nband if partitions_per_band is None else len(partitions_per_band)
    if workers is None:
        workers = BandWorkerPool(nband, opts["nthreads"])
    if opts.get("single_precision_dual", False) and opts["opt_backend"] != "primal-dual":
        log.warning(f"opt_backend='{opts['opt_backend']}' holds no l21 dual; single_precision_dual is ignored.")
    if opts.get("robust_rms", False) and opts["l1_reweight_from"] < 0:
        log.warning("l1 reweighting is disabled (l1_reweight_from < 0); robust_rms is ignored.")
    if opts.get("coefficient_rms_per") == "level" and opts["l1_reweight_from"] < 0:
        log.warning("l1 reweighting is disabled; coefficient_rms_per is ignored.")
    bases = tuple(opts["bases"]) if not isinstance(opts["bases"], str) else tuple(opts["bases"].split(","))
    psi = WaveletDictionaryRay(
        nband,
        geometry["nx"],
        geometry["ny"],
        bases,
        opts["nlevels"],
        opts["nthreads"],
        workers=workers,
        dual_dtype=np.float32 if opts.get("single_precision_dual", False) else np.float64,
    )
    # nu = ||Psi Psi^T|| = nbasis for a concatenation of orthonormal bases;
    # legacy sara passes nu=nbasis to primal_dual. Leaving the tight-frame
    # default of 1.0 makes the PD dual step ~nbasis x too large and the
    # backward solve diverges (observed on multi-band runs).
    reg = L21(
        psi,
        bases,
        nu=len(bases),
        rmsfactor=opts["rmsfactor"],
        alpha=opts["alpha"],
        robust_rms=opts.get("robust_rms", False),
        coefficient_rms_per=opts.get("coefficient_rms_per", "basis"),
        debug=opts.get("debug", False),
    )
    hess = _build_hess(partitions_per_band, geometry, opts, workers=workers, wsums=wsums)
    fwd = PCG(
        tol=opts["cg_tol"], maxit=opts["cg_maxit"], verbosity=opts["cg_verbose"], report_freq=opts["cg_report_freq"]
    )
    return PFBSolver(hess, fwd, _build_backward(opts), reg, **_common_kwargs(model, update, opts))


def make_ista(partitions_per_band, geometry, model, update, opts, workers=None, wsums=None):
    """Build an ISTA solver with an image-domain L1 penalty.

    ISTA always uses forward-backward steps without acceleration or
    iterative reweighting.

    Args:
        partitions_per_band: Partition lists, or None for preloaded bands.
        geometry: Image and PSF dimensions as in :func:`make_sara`, plus
            ``freq_out`` in Hz for a frequency prior.
        model: Initial model cube of shape ``(nband, ny, nx)``.
        update: Initial forward estimate of the same shape.
        opts: Deconvolution options including the ``fb_`` solver controls
            and ``positivity``. The ``opt_backend`` option is ignored.
        workers: Optional shared ``BandWorkerPool`` matching the band count.
        wsums: Raw weight sum per band, required for preloaded bands.

    Returns:
        A configured :class:`~pfb_imaging.deconv.pfb.PFBSolver`.

    Raises:
        ValueError: The pool is missing for preloaded bands or its size
            differs from the band count.
    """
    if opts.get("opt_backend") == "primal-dual":
        log.warning("ista always uses forward-backward; opt_backend='primal-dual' is ignored.")
    if opts.get("single_precision_dual", False):
        log.warning("ista holds no l21 dual; single_precision_dual is ignored.")
    if opts.get("robust_rms", False):
        log.warning("ista does no l1 reweighting; robust_rms is ignored.")
    if opts.get("coefficient_rms_per") == "level":
        log.warning("ista does no l1 reweighting; coefficient_rms_per is ignored.")
    if partitions_per_band is None and workers is None:
        raise ValueError("partitions_per_band=None requires a workers pool with loaded bands")
    nband = workers.nband if partitions_per_band is None else len(partitions_per_band)
    # (Y, X) raster order: IdentityPsi buffer axes follow the image axes
    reg = L1(IdentityPsi(nband, geometry["nx"], geometry["ny"]))
    hess = _build_hess(partitions_per_band, geometry, opts, workers=workers, wsums=wsums)
    fwd = PCG(
        tol=opts["cg_tol"], maxit=opts["cg_maxit"], verbosity=opts["cg_verbose"], report_freq=opts["cg_report_freq"]
    )
    bwd = ForwardBackward(
        tol=opts["fb_tol"],
        maxit=opts["fb_maxit"],
        verbosity=opts["fb_verbose"],
        report_freq=opts["fb_report_freq"],
        gamma=opts["gamma"],
        acceleration=False,
        primal_prox=positivity_prox(opts["positivity"]),
    )
    return PFBSolver(hess, fwd, bwd, reg, **_common_kwargs(model, update, opts))


def make_airi(partitions_per_band, geometry, model, update, opts, workers=None, wsums=None):
    """Build a solver whose backward step uses an AIRI denoiser as its prox.

    The backward step is solved by unaccelerated forward-backward against the
    Hessian metric, with each band denoised on its own. FISTA is not used: a
    learned denoiser is not an exact prox, and momentum can make it diverge.
    Each band steps ``gamma / hessnorm_b`` (``1 / L_b``), so with a Hessian
    close to ``hessnorm_b * I`` the first iteration is one denoise of
    ``xtilde``. Each band's denoiser noise level comes from its Hessian norm
    and the total weight sum (see :meth:`AIRI.calibrate`, which assumes natural
    weights), so the residual-based ``lam`` the driver passes is ignored. Inference uses
    ``nworkers * nthreads`` threads, since the band workers idle during it.

    Args:
        partitions_per_band: Partition lists, or None for preloaded bands.
        geometry: Image and PSF dimensions as in :func:`make_sara`, plus
            ``freq_out`` in Hz for a frequency prior.
        model: Initial model cube of shape ``(nband, ny, nx)``.
        update: Initial forward estimate of the same shape.
        opts: Deconvolution options including the ``fb_`` solver controls,
            ``positivity``, ``rmsfactor``, ``gamma`` and the ``airi_`` options.
            ``airi_shelf`` is required. ``opt_backend`` and ``acceleration`` are ignored.
        workers: Optional shared ``BandWorkerPool`` matching the band count.
        wsums: Raw weight sum per band, required for preloaded bands.

    Returns:
        A configured :class:`~pfb_imaging.deconv.pfb.PFBSolver`.

    Raises:
        ValueError: ``airi_shelf`` is missing, the pool is missing for
            preloaded bands, or its size differs from the band count.
    """
    if opts.get("airi_shelf") is None:
        raise ValueError("algo='airi' needs a denoiser shelf; pass --airi-shelf")
    log.info("airi runs unaccelerated forward-backward; opt_backend and acceleration are not used.")
    if opts.get("gp_length_scale") is not None:
        log.warning(
            "airi with a frequency prior: the bands share the largest Hessian norm, so "
            "low-weight bands get the denoiser noise level of the highest-weight band."
        )
    if opts.get("single_precision_dual", False):
        log.warning("airi holds no l21 dual; single_precision_dual is ignored.")
    if opts.get("robust_rms", False) or opts.get("coefficient_rms_per") == "level":
        log.warning("airi does no l1 reweighting; robust_rms and coefficient_rms_per are ignored.")
    if partitions_per_band is None and workers is None:
        raise ValueError("partitions_per_band=None requires a workers pool with loaded bands")
    nband = workers.nband if partitions_per_band is None else len(partitions_per_band)
    reg = AIRI(
        IdentityPsi(nband, geometry["nx"], geometry["ny"]),
        opts["airi_shelf"],
        rmsfactor=opts["rmsfactor"],
        wsum=_total_wsum(partitions_per_band, wsums),
        device=opts.get("airi_device", "cpu"),
        tile_size=opts.get("airi_tile_size"),
        tile_margin=opts.get("airi_tile_margin", 16),
        nthreads=max(1, min(opts.get("nworkers", 1) * opts["nthreads"], os.cpu_count() or 1)),
    )
    hess = _build_hess(partitions_per_band, geometry, opts, workers=workers, wsums=wsums)
    fwd = PCG(
        tol=opts["cg_tol"], maxit=opts["cg_maxit"], verbosity=opts["cg_verbose"], report_freq=opts["cg_report_freq"]
    )
    bwd = ForwardBackward(
        tol=opts["fb_tol"],
        maxit=opts["fb_maxit"],
        verbosity=opts["fb_verbose"],
        report_freq=opts["fb_report_freq"],
        gamma=opts["gamma"],
        step_factor=1.0,
        acceleration=False,
        primal_prox=positivity_prox(opts["positivity"]),
    )
    return PFBSolver(hess, fwd, bwd, reg, **_common_kwargs(model, update, opts))


PRESETS = {"sara": make_sara, "ista": make_ista, "airi": make_airi}
