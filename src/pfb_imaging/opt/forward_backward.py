"""Forward-backward splitting (with optional FISTA acceleration).

Concrete solver satisfying the ``BackwardSolver`` Protocol: the regulariser
arrives as data via ``setup`` — no subclassing.  The tight-frame proximal
composition ``x + (1/nu) * Psi(prox_g(Psi^T x) - Psi^T x)`` is implemented
once here, generically for any ``Regulariser``.
"""

import numpy as np

from pfb_imaging.deconv import Regulariser
from pfb_imaging.operators import PsiOperator, require_protocol
from pfb_imaging.opt._convergence import any_nonzero, relative_change
from pfb_imaging.utils import logging as pfb_logging
from pfb_imaging.utils.memprof import SectionClock

log = pfb_logging.get_logger("FB")


class ForwardBackward:
    """Forward-backward solver for ``min_x f(x) + lam * R(x)``.

    Each iteration takes a gradient step from ``y``, then applies the
    tight-frame proximal operator with strength ``step * lam``.

    Warning:
        FISTA acceleration is on by default. For the PFB gradient with
        Lipschitz constant ``L = ‖H‖ / gamma``, the standard FISTA step bound
        is ``1 / L``. This solver uses ``step_factor * gamma / hessnorm``, 2 by default, without
        backtracking or restart. An exact user-supplied Hessian norm
        gives ``2 / L``. PFB multiplies its power estimate by 1.05, giving
        approximately ``1.905 / L`` if the estimate is accurate. Both exceed
        the bound and can lead to divergence. Changing ``gamma`` alone also
        rescales the gradient and leaves the ratio unchanged.

    Args:
        tol: Convergence tolerance on relative primal change.
        maxit: Maximum iterations, at least 1.
        report_freq: Log every this many iterations at verbosity > 1.
        verbosity: 0 silent, 1 convergence message, 2 per-iter logging.
        gamma: Positive factor in the gradient step ``step_factor * gamma / hessnorm``.
        step_factor: Positive multiplier of ``gamma / hessnorm`` in the
            gradient step, 2 by default. One is the step ``1 / L``.
        acceleration: Enable FISTA momentum (ISTA when False).
        on_converge: Optional ``cb(x, k, eps) -> bool`` fired when
            ``eps < tol``; return False to continue iterating.
        primal_prox: Optional in-place image-domain prox (e.g. positivity)
            applied after the tight-frame step.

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
        step_factor: float = 2.0,
        acceleration: bool = True,
        on_converge=None,
        primal_prox=None,
    ):
        if maxit < 1:
            # solve() reports on the last iteration, so it needs at least one (#377)
            raise ValueError(f"ForwardBackward needs maxit >= 1, got {maxit}")
        self.tol = tol
        self.maxit = maxit
        self.report_freq = report_freq
        self.verbosity = verbosity
        self.gamma = gamma
        self.step_factor = step_factor
        self.acceleration = acceleration
        self.on_converge = on_converge
        self.primal_prox = primal_prox
        self._grad = None
        self._reg = None

    def setup(self, prox, hessnorm) -> None:
        """Bind the regulariser and size the coefficient buffers.

        Args:
            prox: Regulariser supplying the dictionary, its squared frame bound
                and the coefficient proximal operator.
            hessnorm: Positive spectral norm estimate for the cube Hessian, or
                one per band for a Hessian that does not couple bands. Per-band
                norms give each band its own step, and the prox then receives
                ``lam`` times each band's step, shape ``(nband, 1, 1, 1)``.

        Raises:
            TypeError: If the regulariser or its dictionary fails the protocol check.
        """
        require_protocol(prox, Regulariser, "prox")
        require_protocol(prox.psi, PsiOperator, "prox.psi")
        self._reg = prox
        psi = prox.psi
        self.hessnorm = hessnorm
        if np.ndim(hessnorm):
            hessnorm = np.asarray(hessnorm, dtype=float).reshape(psi.nband, 1, 1)
        # a scalar, or one step per band shaped to broadcast over a band, Y, X cube
        self.step = self.step_factor * self.gamma / hessnorm
        self._alpha = np.zeros((psi.nband, psi.nbasis, psi.nymax, psi.nxmax))
        self._alpha_buf = np.zeros_like(self._alpha)
        self._xout = None  # sized from the first iterate

    def set_grad(self, grad) -> None:
        """Set the gradient for this major cycle.

        Args:
            grad: Callable mapping an image cube to its smooth-term gradient.
                The result may be a buffer reused on the next call.
        """
        self._grad = grad

    def reset(self) -> None:
        """No warm-start state beyond x itself."""

    def _apply_prox(self, x, lam, clock=None):
        """Generic tight-frame prox of ``lam * g(Psi^T x)``, then primal_prox.

        ``clock`` (a ``SectionClock``) is charged per section when given.
        """
        reg = self._reg
        tick = clock.tick if clock is not None else lambda name: None
        reg.psi.dot(x, self._alpha)
        tick("psi_dot")
        # per-band steps are (nband, 1, 1); the coefficients carry a basis axis too
        steplam = self.step * lam if np.isscalar(self.step) else (self.step * lam)[..., None]
        reg.prox(self._alpha, self._alpha_buf, steplam, sigma=1.0)
        self._alpha_buf -= self._alpha
        tick("prox")
        if self._xout is None or self._xout.shape != x.shape:
            self._xout = np.zeros_like(x)
        reg.psi.hdot(self._alpha_buf, self._xout)
        tick("psi_hdot")
        x += self._xout / reg.nu
        if self.primal_prox is not None:
            self.primal_prox(x)
        tick("primal")
        return x

    def solve(self, x, lam: float):
        """Run ISTA or FISTA from a copy of the initial model.

        Args:
            x: Initial image cube in band, Y, X order. Remains unchanged.
            lam: Regularisation strength.

        Returns:
            The final image cube. The loop stops at the iteration limit or when relative
            primal change falls below the tolerance and the optional convergence
            callback accepts the result. A zero iterate has relative change one.

        Raises:
            RuntimeError: If setup or the gradient is missing.
        """
        if self._reg is None:
            raise RuntimeError("regulariser not bound; call setup() before solve()")
        if self._grad is None:
            raise RuntimeError("grad not set; call set_grad() before solve()")

        xp = x.copy()
        y = x.copy()
        t = 1.0
        eps = 1.0
        # always on, as in PrimalDual: separates Ray round trips from driver work
        clock = SectionClock(
            ("grad", "gradient_step", "psi_dot", "prox", "psi_hdot", "primal", "convergence", "reweight", "momentum")
        )
        for k in range(self.maxit):
            clock.start()
            g = self._grad(y)
            clock.tick("grad")
            x = y - self.step * g
            del g
            clock.tick("gradient_step")
            x = self._apply_prox(x, lam, clock)

            eps = relative_change(x, xp) if any_nonzero(x) else 1.0
            clock.tick("convergence")
            if eps < self.tol:
                stop = self.on_converge is None or self.on_converge(x, k, eps)
                clock.tick("reweight")
                if stop:
                    break

            if self.acceleration:
                tp = t
                t = (1.0 + np.sqrt(1.0 + 4.0 * tp**2)) / 2.0
                y = x + (tp - 1.0) / t * (x - xp)
            else:
                np.copyto(y, x)
            np.copyto(xp, x)
            clock.tick("momentum")

            if not k % self.report_freq and self.verbosity > 1:
                log.info(f"At iteration {k} eps = {eps:.3e}")

        self.clock = clock
        if self.verbosity:
            log.info(f"Forward-backward took {clock.summary(k + 1)}")
        if k == self.maxit - 1:
            if self.verbosity:
                log.info(f"Max iters reached. eps = {eps:.3e}")
        elif self.verbosity:
            log.info(f"Success, converged after {k} iterations")
        return x
