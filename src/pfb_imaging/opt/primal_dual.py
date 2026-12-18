"""Primal-dual splitting with a warm-started dual and optional image constraints."""

from time import time

import numpy as np
from numba import njit, prange

from pfb_imaging.deconv import Regulariser
from pfb_imaging.operators import PsiOperator, require_protocol
from pfb_imaging.prox.positivity import positivity as _positivity_fn
from pfb_imaging.prox.positivity import positivity_band as _positivity_band_fn
from pfb_imaging.prox.prox_21m import dual_update_numba_fast
from pfb_imaging.utils import inplace
from pfb_imaging.utils import logging as pfb_logging
from pfb_imaging.utils.memprof import SectionClock

log = pfb_logging.get_logger("PD")

_FAST_JIT = {"nogil": True, "cache": True, "parallel": True, "fastmath": True}


@njit(**_FAST_JIT)
def _nb_extrapolate_dual(v, vp):
    """Compute vp = 2*v - vp in-place."""
    inplace.require_c(vp)
    n = v.size
    v_f = v.ravel()
    vp_f = vp.ravel()
    for i in prange(n):
        vp_f[i] = 2.0 * v_f[i] - vp_f[i]


@njit(**_FAST_JIT)
def _nb_primal_step(x, xp, xout, tau):
    """Compute x = xp - tau * xout."""
    inplace.require_c(x)
    n = x.size
    x_f = x.ravel()
    xp_f = xp.ravel()
    xo_f = xout.ravel()
    for i in prange(n):
        x_f[i] = xp_f[i] - tau * xo_f[i]


@njit(**_FAST_JIT)
def _nb_primal_step_keep(x, xout, tau):
    """``x -= tau * xout`` and ``xout = x_old``: the step and the previous iterate in two cubes."""
    inplace.require_c(x)
    inplace.require_c(xout)
    x_f = x.ravel()
    xo_f = xout.ravel()
    for i in prange(x_f.size):
        old = x_f[i]
        x_f[i] = old - tau * xo_f[i]
        xo_f[i] = old


@njit(**_FAST_JIT)
def _nb_norm_diff(x, xp):
    """Relative norm of difference: ||x - xp|| / ||x||."""
    n = x.size
    x_f = x.ravel()
    xp_f = xp.ravel()
    num = 0.0
    den = 0.0
    for i in prange(n):
        d = x_f[i] - xp_f[i]
        num += d * d
        den += x_f[i] * x_f[i]
    den = max(den, 1e-12)
    return np.sqrt(num / den)


@njit(nogil=True, cache=True, fastmath=True)
def _nb_any_nonzero(x):
    """Check if any element is nonzero."""
    n = x.size
    x_f = x.ravel()
    for i in range(n):
        if x_f[i] != 0.0:
            return True
    return False


def primal_dual_numba(
    x,  # initial guess for primal variable
    v,  # initial guess for dual variable
    lam,  # regulariser strength
    psih,  # linear operator in dual domain
    psi,  # adjoint of psi
    hessnorm,  # spectral norm of Hessian
    prox,  # prox of regulariser
    l1weight,
    reweighter,
    grad,  # gradient of smooth term
    nu=1.0,  # spectral norm of psi
    sigma=None,  # step size of dual update
    mask=None,  # regions where mask is False will be masked
    tol=1e-5,
    maxit=1000,
    positivity=1,
    report_freq=10,
    gamma=1.0,
    verbosity=1,
    maxreweight=20,
):
    """Run the legacy primal-dual iteration used for numerical comparisons.

    This implementation uses ``sigma * nu**2`` in the primal step denominator.
    The current :class:`PrimalDual` uses ``sigma * nu``.

    Warning:
        A zero model or nonfinite relative change enters the interactive debugger.

    Args:
        x: Writable C-contiguous image cube in band, Y, X order.
        v: Writable dual coefficients in band, basis, Y, X order.
        lam: Regularisation strength.
        psih: Synthesis callable writing coefficients into an output image.
        psi: Analysis callable writing an image's coefficients into an output buffer.
        hessnorm: Spectral norm of the Hessian.
        prox: Unused compatibility argument. The dual update uses band sums.
        l1weight: Coefficient weights shared across bands.
        reweighter: Optional callable returning new weights from the current image at convergence.
        grad: Callable returning the smooth-term gradient at a given primal iterate.
        nu: Squared frame bound, equal to the number of concatenated orthonormal bases.
        sigma: Dual step size, defaulting to ``hessnorm / (2 * gamma * nu)``.
        mask: Unused compatibility argument.
        tol: Convergence tolerance on relative primal change.
        maxit: Maximum iteration count, at least one.
        positivity: Zero disables clipping, one clips individual pixels and two
            clears all bands at pixels with a nonpositive value in any band.
        report_freq: Positive interval between progress messages.
        gamma: Factor scaling the smooth term's Lipschitz bound.
        verbosity: Zero suppresses progress, one logs status, two adds timings.
        maxreweight: Limit on consecutive reweighting steps.

    Returns:
        The original ``(x, v)`` buffers holding the final primal and dual iterates.
    """
    # initialise
    xp = x.copy()
    vp = v.copy()
    xout = np.zeros_like(x)

    if sigma is None:
        sigma = hessnorm / (2.0 * gamma) / nu

    tau = 0.98 / (hessnorm / (2.0 * gamma) + sigma * nu**2)

    eps = 1.0
    numreweight = 0
    last_reweight_iter = 0
    # for timing
    tpsi = 0.0
    tupdate = 0.0
    textrap = 0.0
    tpsih = 0.0
    tgrad = 0.0
    tprimal = 0.0
    tpos = 0.0
    tnorm = 0.0
    tcopy = 0.0
    tii = time()
    for k in range(maxit):
        ti = time()
        psi(xp, v)
        tpsi += time() - ti
        ti = time()
        dual_update_numba_fast(vp, v, lam, sigma=sigma, weight=l1weight)
        tupdate += time() - ti
        ti = time()
        _nb_extrapolate_dual(v, vp)
        textrap += time() - ti
        ti = time()
        psih(vp, xout)
        tpsih += time() - ti
        ti = time()
        xout += grad(xp)
        tgrad += time() - ti
        ti = time()
        _nb_primal_step(x, xp, xout, tau)
        tprimal += time() - ti

        ti = time()
        if positivity == 1:
            _positivity_fn(x)
        elif positivity == 2:
            _positivity_band_fn(x)
        tpos += time() - ti
        # convergence check
        if _nb_any_nonzero(x):
            ti = time()
            eps = _nb_norm_diff(x, xp)
            tnorm += time() - ti
        else:
            # deferred: debug-only breakpoint in the frozen legacy oracle (wiki design-decisions: Known debt)
            import pdb

            pdb.set_trace()
            eps = 1.0
        if eps < tol:
            if reweighter is not None and numreweight < maxreweight:
                l1weight = reweighter(x)
                if k - last_reweight_iter == 1:
                    numreweight += 1
                else:
                    numreweight = 0
                last_reweight_iter = k

            else:
                if numreweight >= maxreweight:
                    log.info("Maximum reweighting steps reached")
                break

        ti = time()
        np.copyto(xp, x)
        np.copyto(vp, v)
        tcopy += time() - ti
        if np.isnan(eps) or np.isinf(eps):
            # deferred: debug-only breakpoint in the frozen legacy oracle (wiki design-decisions: Known debt)
            import pdb

            pdb.set_trace()

        if not k % report_freq and verbosity > 1:
            log.info(f"At iteration {k} eps = {eps:.3e}")

    ttot = time() - tii
    ttally = tpsi + tpsih + tgrad + tupdate + textrap + tprimal + tpos + tnorm + tcopy
    if verbosity > 1:
        print(f"primal_dual_numba timing breakdown (fraction of {ttot:.3f}s):")
        print(f"  psi:        {tpsi / ttot:.3f}")
        print(f"  dual_upd:   {tupdate / ttot:.3f}")
        print(f"  extrap:     {textrap / ttot:.3f}")
        print(f"  psih:       {tpsih / ttot:.3f}")
        print(f"  grad:       {tgrad / ttot:.3f}")
        print(f"  primal_stp: {tprimal / ttot:.3f}")
        print(f"  positivity: {tpos / ttot:.3f}")
        print(f"  norm_diff:  {tnorm / ttot:.3f}")
        print(f"  copyto:     {tcopy / ttot:.3f}")
        print(f"  accounted:  {ttally / ttot:.3f}")

    if k == maxit - 1:
        if verbosity:
            log.info(f"Max iters reached. eps = {eps:.3e}")
    else:
        if verbosity:
            log.info(f"Success, converged after {k} iterations")

    return x, v


class PrimalDual:
    """Primal-dual solver for ``min_x f(x) + lam * g(Psi^T x)``.

    Concrete class satisfying the ``BackwardSolver`` Protocol; the
    regulariser arrives via ``setup``.  The dual update prefers the fused
    ``reg.dual_update(vp, v, lam, sigma)`` fast path when the regulariser
    provides one, falling back to the generic Moreau decomposition
    ``v = vtilde - sigma * prox_{(lam/sigma) g}(vtilde/sigma)`` via
    ``reg.prox``.  The dual variable is internal state, warm-started
    across ``solve`` calls; ``reset()`` zeros it. When the regulariser's
    ``holds_dual`` is true (``L21`` over band workers) the dual lives with the
    regulariser instead and each iteration's dual half is one
    ``reg.dual_step(xp, xout, lam, sigma)``.

    Args:
        tol: Convergence tolerance on relative primal change.
        maxit: Maximum iterations, at least 1.
        report_freq: Log every this many iterations at verbosity > 1.
        verbosity: 0 silent, 1 convergence message, 2 per-iter logging.
        gamma: Step-size safety factor.
        sigma: Dual step size; computed from hessnorm/gamma/nu when None.
        on_converge: Optional ``cb(x, k, eps) -> bool`` fired when
            ``eps < tol``; return False to continue iterating.
        primal_prox: Optional in-place image-domain prox (e.g. positivity).

    Raises:
        ValueError: If ``maxit < 1``.
    """

    def __init__(
        self,
        tol: float = 1e-5,
        maxit: int = 1000,
        report_freq: int = 10,
        verbosity: int = 1,
        gamma: float = 1.0,
        sigma: float | None = None,
        on_converge=None,
        primal_prox=None,
    ):
        if maxit < 1:
            # solve() reports on the last iteration, so it needs at least one (#377)
            raise ValueError(f"PrimalDual needs maxit >= 1, got {maxit}")
        self.tol = tol
        self.maxit = maxit
        self.report_freq = report_freq
        self.verbosity = verbosity
        self.gamma = gamma
        self._sigma_opt = sigma
        self.on_converge = on_converge
        self.primal_prox = primal_prox
        self._grad = None
        self._reg = None
        self._v = None
        self._held = False

    def setup(self, prox, hessnorm: float) -> None:
        """Bind the regulariser, set both step sizes and zero the dual.

        The primal step is ``0.98 / (hessnorm / (2 * gamma) + sigma * prox.nu)``.
        Use the number of bases for ``prox.nu`` with concatenated orthonormal bases.

        Args:
            prox: Regulariser supplying the dictionary, its squared frame bound
                and the coefficient proximal operator.
            hessnorm: Positive spectral norm estimate for the cube Hessian.

        Raises:
            TypeError: If the regulariser or its dictionary fails the protocol check.
        """
        require_protocol(prox, Regulariser, "prox")
        require_protocol(prox.psi, PsiOperator, "prox.psi")
        self._reg = prox
        self.hessnorm = hessnorm
        nu = prox.nu
        sigma = self._sigma_opt
        if sigma is None:
            sigma = hessnorm / (2.0 * self.gamma) / nu
        self.sigma = sigma
        # Condat-Vu: tau * (L_f/2 + sigma * ||Psi||^2) < 1 with L_f = hessnorm/gamma.
        # nu is ||Psi Psi^T|| = ||Psi||^2 itself (nbasis for SARA); the legacy
        # primal_dual_numba squares it again, a step nbasis/2.5 x too small at
        # four bases for no gain in stability (wiki D57)
        self.tau = 0.98 / (hessnorm / (2.0 * self.gamma) + sigma * nu)
        psi = prox.psi
        # a regulariser whose psi holds the dual per band (L21 over band
        # workers) runs the dual half of the iteration itself, and the
        # driver never holds the (nband, nbasis, ...) dual cube
        self._held = getattr(prox, "holds_dual", False)
        if self._held:
            prox.reset_dual()
            self._v = None
        else:
            self._v = np.zeros((psi.nband, psi.nbasis, psi.nymax, psi.nxmax))

    def set_grad(self, grad) -> None:
        """Set the gradient for this major cycle.

        Args:
            grad: Callable mapping an image cube to its smooth-term gradient.
                The result may be a buffer reused on the next call.
        """
        self._grad = grad

    def reset(self) -> None:
        """Drop the warm-started dual variable."""
        if self._held:
            self._reg.reset_dual()
        elif self._v is not None:
            self._v[...] = 0.0

    def _dual_update(self, v, vp, lam):
        """Dual proximal update of ``v = Psi^T xp``; fused fast path when available."""
        reg = self._reg
        if hasattr(reg, "dual_update"):
            reg.dual_update(vp, v, lam, sigma=self.sigma)
        else:
            # generic Moreau: v holds Psi^T xp on entry
            vtilde = vp + self.sigma * v
            reg.prox(vtilde, v, lam, sigma=self.sigma)
            np.subtract(vtilde, self.sigma * v, out=v)

    def solve(self, x, lam: float):
        """Update the image in place and retain the dual for the next solve.

        Args:
            x: Writable C-contiguous image cube in band, Y, X order.
            lam: Regularisation strength.

        Returns:
            The input buffer containing the final primal iterate.
            The loop stops at the iteration limit or when relative
            primal change falls below the tolerance and the optional convergence
            callback accepts the result. A zero iterate has relative change one.

        Raises:
            RuntimeError: If setup or the gradient is missing.
            ValueError: If the destination array is not C-contiguous.
        """
        if self._reg is None:
            raise RuntimeError("regulariser not bound; call setup() before solve()")
        if self._grad is None:
            raise RuntimeError("grad not set; call set_grad() before solve()")

        # no copy of the iterate: x is the previous iterate at the top of every
        # iteration, and the primal step parks it in xout (rewritten by the
        # next dual half) for the convergence test -- one cube less (D58)
        held = self._held
        if held:
            self._reg.sync_dual()
        else:
            v = self._v
            vp = v.copy()
        xout = np.zeros_like(x)

        eps = 1.0
        # always on: psi_dot/psi_hdot/grad are Ray round trips for a
        # multi-band run, and this split is what says whether an iteration's
        # time is wavelet work, transfers or the driver-side dual passes
        dual_sections = ("dual_step",) if held else ("psi_dot", "dual_update", "extrapolate", "psi_hdot")
        clock = SectionClock((*dual_sections, "grad", "primal", "convergence", "reweight", "copy"))
        for k in range(self.maxit):
            clock.start()
            if held:
                self._reg.dual_step(x, xout, lam, sigma=self.sigma)
                clock.tick("dual_step")
            else:
                self._reg.psi.dot(x, v)
                clock.tick("psi_dot")
                self._dual_update(v, vp, lam)
                clock.tick("dual_update")
                _nb_extrapolate_dual(v, vp)
                clock.tick("extrapolate")
                self._reg.psi.hdot(vp, xout)
                clock.tick("psi_hdot")
            inplace.add(xout, self._grad(x))
            clock.tick("grad")
            _nb_primal_step_keep(x, xout, self.tau)
            if self.primal_prox is not None:
                self.primal_prox(x)
            clock.tick("primal")

            eps = _nb_norm_diff(x, xout) if _nb_any_nonzero(x) else 1.0
            clock.tick("convergence")
            if eps < self.tol:
                stop = self.on_converge is None or self.on_converge(x, k, eps)
                clock.tick("reweight")
                if stop:
                    break

            if not held:
                inplace.copy(vp, v)
            clock.tick("copy")

            if not k % self.report_freq and self.verbosity > 1:
                log.info(f"At iteration {k} eps = {eps:.3e}")

        self.clock = clock
        if self.verbosity:
            log.info(f"Primal-dual took {clock.summary(k + 1)}")
        if k == self.maxit - 1:
            if self.verbosity:
                log.info(f"Max iters reached. eps = {eps:.3e}")
        elif self.verbosity:
            log.info(f"Success, converged after {k} iterations")
        return x
