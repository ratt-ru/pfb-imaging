"""Estimate the spectral norm of a real positive semidefinite Hessian by power iteration."""

from time import time

import numpy as np
from numba import njit, prange
from scipy.linalg import norm

from pfb_imaging.utils import inplace
from pfb_imaging.utils import logging as pfb_logging

log = pfb_logging.get_logger("PM")

_FAST_JIT = {"nogil": True, "cache": True, "parallel": True, "fastmath": True}


@njit(**_FAST_JIT)
def _nb_vdot_triple(bp, b):
    """Compute vdot(bp, b), vdot(bp, bp) and vdot(b, b) in a single pass."""
    n = bp.size
    bp_f = bp.ravel()
    b_f = b.ravel()
    num = 0.0
    den = 0.0
    bsq = 0.0
    for i in prange(n):
        num += bp_f[i] * b_f[i]
        den += bp_f[i] * bp_f[i]
        bsq += b_f[i] * b_f[i]
    return num, den, bsq


def power_method_numba(aop, imsize, b0=None, tol=1e-5, maxit=250, verbosity=1, report_freq=25):
    """Estimate the dominant eigenpair using a fused Numba reduction.

    Args:
        aop: Linear operator returning a real array of the input shape.
            Its output buffer can be reused on successive calls.
        imsize: Shape of the real image or cube used for a random start.
        b0: Optional nonzero initial vector. Normalisation leaves this array unchanged.
        tol: Stop when the relative change in the Rayleigh quotient reaches this tolerance.
        maxit: Maximum number of operator applications.
        verbosity: Zero for silence, one for final status, two for progress and timings.
        report_freq: Positive interval between progress messages.

    Returns:
        Estimated dominant eigenvalue and the last normalised iterate.
    """
    if b0 is None:
        b = np.random.randn(*imsize)
        b /= norm(b)
    else:
        b = b0 / norm(b0)
    beta = 1.0
    eps = 1.0
    k = 0
    bp = b.copy()
    taop = 0.0
    tnorm = 0.0
    tcopy = 0.0
    tii = time()
    while eps > tol and k < maxit:
        ti = time()
        b = aop(bp)
        taop += time() - ti
        ti = time()
        beta_num, beta_den, bsq = _nb_vdot_triple(bp, b)
        bnorm = np.sqrt(bsq)
        tnorm += time() - ti
        betap = beta
        beta = beta_num / beta_den
        eps = np.abs(beta - betap) / betap
        k += 1
        ti = time()
        # normalise straight into bp: b may be aop's reused output buffer
        inplace.axpby(bp, 1.0 / bnorm, b, 0.0, b)
        tcopy += time() - ti

        if not k % report_freq and verbosity > 1:
            log.info(f"At iteration {k} eps = {eps:.3e}")
    ttot = time() - tii
    if verbosity > 1:
        ttally = taop + tnorm + tcopy
        log.info(
            f"power_method_numba timing breakdown (fraction of {ttot:.3f}s): aop {taop / ttot:.3f}, "
            f"norms {tnorm / ttot:.3f}, normalise {tcopy / ttot:.3f}, accounted {ttally / ttot:.3f}"
        )

    if k == maxit:
        if verbosity:
            log.info(f"Maximum iterations reached. eps = {eps:.3e}, beta = {beta:.3e}")
    else:
        if verbosity:
            log.info(f"Success, converged after {k} iterations. beta = {beta:.3e}")
    return beta, bp


def power_method(aop, imsize, b0=None, tol=1e-5, maxit=250, verbosity=1, report_freq=25):
    """Estimate the dominant eigenpair using NumPy reductions.

    Args:
        aop: Linear operator returning a writable array of the input shape.
            The loop normalises this result in place.
        imsize: Shape of the real image or cube used for a random start.
        b0: Optional nonzero initial vector. Normalisation leaves this array unchanged.
        tol: Stop when the relative change in the Rayleigh quotient reaches this tolerance.
        maxit: Maximum number of operator applications.
        verbosity: Zero for silence, one for final status, two for progress and timings.
        report_freq: Positive interval between progress messages.

    Returns:
        Estimated dominant eigenvalue and the last normalised iterate.
        The iterate may alias the operator's output buffer.
    """
    if b0 is None:
        b = np.random.randn(*imsize)
        b /= norm(b)
    else:
        b = b0 / norm(b0)
    beta = 1.0
    eps = 1.0
    k = 0
    bp = b.copy()
    taop = 0.0
    tnorm = 0.0
    tvdot = 0.0
    tcopy = 0.0
    tii = time()
    while eps > tol and k < maxit:
        ti = time()
        b = aop(bp)
        taop += time() - ti
        ti = time()
        bnorm = np.linalg.norm(b)
        tnorm += time() - ti
        betap = beta
        ti = time()
        beta = np.vdot(bp, b) / np.vdot(bp, bp)
        b /= bnorm
        tvdot += time() - ti
        # this is a scalar
        eps = np.linalg.norm(beta - betap) / betap
        k += 1
        ti = time()
        bp[...] = b[...]
        tcopy += time() - ti

        if not k % report_freq and verbosity > 1:
            log.info(f"At iteration {k} eps = {eps:.3e}")
    ttot = time() - tii
    if verbosity > 1:
        ttally = taop + tnorm + tvdot + tcopy
        log.info(
            f"power_method timing breakdown (fraction of {ttot:.3f}s): aop {taop / ttot:.3f}, "
            f"norm {tnorm / ttot:.3f}, vdot+div {tvdot / ttot:.3f}, copyto {tcopy / ttot:.3f}, "
            f"accounted {ttally / ttot:.3f}"
        )

    if k == maxit:
        if verbosity:
            log.info(f"Maximum iterations reached. eps = {eps:.3e}, beta = {beta:.3e}")
    else:
        if verbosity:
            log.info(f"Success, converged after {k} iterations. beta = {beta:.3e}")
    return beta, b


def power(aop, bp, bnorm, eta):
    """Perform one power iteration and collect terms for a Rayleigh quotient.

    Args:
        aop: Callable accepting a normalised iterate and ``eta``.
        bp: Writable real iterate, divided by its norm in place.
        bnorm: Nonzero norm of the input iterate.
        eta: Operator parameter passed through unchanged.

    Returns:
        The operator result, its squared norm, its inner product with the
        normalised input, and the squared norm of the normalised input.
    """
    bp /= bnorm
    b = aop(bp, eta)
    bsumsq = np.sum(b**2)
    beta_num = np.vdot(b, bp)
    beta_den = np.vdot(bp, bp)

    return b, bsumsq, beta_num, beta_den
