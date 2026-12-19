"""Preconditioned forward-backward deconvolution and iterative reweighting."""

import inspect

import numpy as np

from pfb_imaging.deconv import Regulariser
from pfb_imaging.operators import LinearOperator, require_protocol
from pfb_imaging.opt import BackwardSolver, ForwardSolver
from pfb_imaging.opt.power_method import band_power_method
from pfb_imaging.opt.power_method import power_method_numba as power_method
from pfb_imaging.utils import inplace
from pfb_imaging.utils import logging as pfb_logging

log = pfb_logging.get_logger("PFB")


# D56: reuse the cube to avoid first-touch page faults on every iteration.
def reusing_dot(op, like):
    """Return a callable that reuses the output of a linear operator.

    Args:
        op: Operator with a ``dot`` method.
        like: Array supplying the shape and dtype of the output buffer.

    Returns:
        A function that writes into the same buffer on each call if
        ``op.dot`` accepts ``out``, or the original method otherwise.
        Copy any result that must survive the next call.
    """
    if "out" not in inspect.signature(op.dot).parameters:
        return op.dot
    buf = np.empty_like(like)
    return lambda x: op.dot(x, out=buf)


class ReweightOnConverge:
    """Refresh the regulariser's weights when an inner solve converges.

    The backward solver calls this with the current model, iteration number
    and relative change when it reaches tolerance. The callback returns
    False after a weight update to continue the solve. It returns True to
    stop when reweighting is inactive or the counter reaches its limit.

    Args:
        regulariser: Object with ``reweight_active`` and ``update_weights``.
        maxreweight: Maximum consecutive reweighting steps.
        verbosity: Values above one log each weight update.
    """

    def __init__(self, regulariser, maxreweight: int = 20, verbosity: int = 1):
        self.reg = regulariser
        self.maxreweight = maxreweight
        self.verbosity = verbosity
        self._num = 0
        self._last_iter = 0

    def reset(self) -> None:
        """Clear the consecutive-reweight counter (call before each solve)."""
        self._num = 0
        self._last_iter = 0

    def __call__(self, x, k: int, eps: float) -> bool:
        """Return True to stop, or reweight the current solution and continue."""
        if self.reg.reweight_active and self._num < self.maxreweight:
            self.reg.update_weights(x)
            if k - self._last_iter == 1:
                self._num += 1
            else:
                self._num = 0
            self._last_iter = k
            if self.verbosity > 1:
                log.info(f"Reweighted at iteration {k}, eps = {eps:.3e}, consecutive = {self._num}")
            return False
        if self._num >= self.maxreweight and self.verbosity:
            log.info("Maximum reweighting steps reached")
        return True


class PFBSolver:
    """Preconditioned forward-backward solver from four composable pieces.

    Follow the :class:`~pfb_imaging.deconv.DeconvSolver` major cycle.
    The solver takes ownership of the input arrays. Read the current
    ``model`` and ``update`` properties after each step, since an algorithm
    may overwrite or replace its buffers.

    Args:
        hess: Hessian approximation satisfying ``LinearOperator``.
        forward_alg: ``ForwardSolver`` for ``update ≈ hess^{-1} residual``.
        backward_alg: ``BackwardSolver`` for the proximal step.
        prox: Coefficient penalty satisfying ``Regulariser``.
        model: Initial model cube of shape ``(nband, ny, nx)``.
        update: Initial forward estimate of the same shape. Use zeros
            for a cold start.
        gamma: PFB step size for ``xtilde = model + gamma * update``.
        hessnorm: Spectral norm of ``hess``. If omitted, the solver starts the
            power method from a fixed Gaussian vector and multiplies the estimate by 1.05.
            A regulariser with ``calibrate`` instead gets each band's norm from a
            per-band power method, unless ``hess.couples_bands`` is true, and
            ``hessnorm`` is then not used.
        l1_reweight_from: Arm reweighting after this many major cycles
            (negative disables).
        maxreweight: Cap for ``ReweightOnConverge``.
        pm_tol: Relative convergence tolerance for the power method.
        pm_maxit: Maximum number of power iterations.
        pm_verbose: Logging level for the power method.
        pm_report_freq: Power iterations between progress reports.
        verbosity: Logging level for reweighting.

    Raises:
        TypeError: A supplied operator, algorithm or regulariser lacks a
            required protocol member.
    """

    def __init__(
        self,
        hess,
        forward_alg,
        backward_alg,
        prox,
        *,
        model: np.ndarray,
        update: np.ndarray,
        gamma: float = 1.0,
        hessnorm: float | None = None,
        l1_reweight_from: int = 5,
        maxreweight: int = 20,
        pm_tol: float = 1e-3,
        pm_maxit: int = 100,
        pm_verbose: int = 1,
        pm_report_freq: int = 25,
        verbosity: int = 1,
    ):
        require_protocol(hess, LinearOperator, "hess")
        require_protocol(forward_alg, ForwardSolver, "forward_alg")
        require_protocol(backward_alg, BackwardSolver, "backward_alg")
        require_protocol(prox, Regulariser, "prox")
        self.hess = hess
        self.forward_alg = forward_alg
        self.backward_alg = backward_alg
        self.reg = prox
        # owned, not copied: a copy would hold the caller's two cubes twice for
        # the run whenever any frame on the construction path outlives it --
        # and numba's type inference keeps the caller frames of a jitclass
        # compile (the band-summed dictionary is built in here) alive for the
        # life of the process (D58)
        self._model = model
        self._update = update if update is not model else update.copy()
        self._residual = None  # set by first()
        self._xtilde = None  # model + gamma * update, formed by the backward step
        self.model_change = None  # relative model change of the last backward step
        self._gamma = gamma
        self._l1_reweight_from = l1_reweight_from
        self._iter = 0
        # whether the latest backward solve ran with the l1 weights in place:
        # what the driver's convergence test needs, which is not the same as the
        # weights being armed -- last() arms them after the solve (#427)
        self._solved_reweighted = False

        # a regulariser that sets its own strength from the step's inputs (AIRI)
        # needs the backward step size, and a step per band so that each band's
        # calibration sees its own Hessian (D73)
        self._calibrate = getattr(prox, "calibrate", None)
        self._band_norms = None
        if self._calibrate is not None and getattr(backward_alg, "step_factor", None) is None:
            raise TypeError(
                f"prox {type(prox).__name__} calibrates from the backward step size, "
                f"which {type(backward_alg).__name__} does not take as a gradient step (`step_factor`)"
            )
        if self._calibrate is not None and not getattr(hess, "couples_bands", False):
            if hessnorm is not None:
                log.info(f"{type(prox).__name__} needs one Hessian norm per band; hess_norm = {hessnorm} is not used")
            log.info("Finding the spectral norm of each band's Hessian approximation")
            self._band_norms = band_power_method(
                reusing_dot(hess, model),
                model.shape,
                tol=pm_tol,
                maxit=pm_maxit,
                verbosity=pm_verbose,
                report_freq=pm_report_freq,
            )
            if not np.all(self._band_norms > 0):
                raise ValueError(f"every band needs a positive Hessian norm, got {self._band_norms}")
            # inflated like the global estimate: the driver caches it for later runs of any preset
            hessnorm = 1.05 * float(self._band_norms.max())
        elif hessnorm is None:
            log.info("Finding spectral norm of Hessian approximation")
            hessnorm, _ = power_method(
                reusing_dot(hess, model),
                model.shape,
                tol=pm_tol,
                maxit=pm_maxit,
                verbosity=pm_verbose,
                report_freq=pm_report_freq,
            )
            hessnorm *= 1.05
        self.hess_norm = hessnorm
        log.info(f"Using hess_norm = {hessnorm:.3e}")

        backward_alg.setup(prox, hessnorm if self._band_norms is None else self._band_norms)
        if self._band_norms is None:
            self._band_norms = np.full(model.shape[0], hessnorm)

        self._reweight_cb = None
        if hasattr(prox, "update_weights") and hasattr(prox, "reweight_active"):
            self._reweight_cb = ReweightOnConverge(prox, maxreweight=maxreweight, verbosity=verbosity)
            if getattr(backward_alg, "on_converge", None) is None:
                backward_alg.on_converge = self._reweight_cb

    # --- DeconvSolver interface ---

    # D23 explains why the right-hand side uses BRESIDUAL.
    def first(self, residual: np.ndarray) -> None:
        """Cache the gradient by reference until the next forward solve.

        Args:
            residual: Beam-attenuated ``BRESIDUAL`` divided by the total
                weight sum across bands. With ``--eta-in-grad``, subtract
                the prior gradient before calling this method.
        """
        self._residual = residual

    def forward(self, residual: np.ndarray) -> np.ndarray:
        """Solve for the update using the gradient cached by :meth:`first`.

        Args:
            residual: The gradient passed to ``first``. This argument is
                required by the protocol but the solver reads the cache.

        Returns:
            The update cube, also used to initialise the next forward solve.

        Raises:
            RuntimeError: No gradient is cached. Each solve consumes one
                call to ``first``.
        """
        if self._residual is None:
            raise RuntimeError("residual not set; call first() before forward()")
        x0 = self._update if self._update.any() else None
        self._update = self.forward_alg.solve(self.hess, self._residual, x0=x0)
        # consumed: dropping it lets the caller free the gradient's cube
        # while the backward step runs (the next first() supplies a new one)
        self._residual = None
        return self._update

    def _install_grad(self):
        """Give the backward solver ``grad(x) = -hess(xtilde - x) / gamma``.

        Installed by ``backward`` for the length of one solve: its three cubes
        (``xtilde``, the gap and its image under ``hess``) are released when
        the solve returns, so neither the CG of the next forward step nor the
        residual computed in between shares memory with them (D58).
        """
        diff = None
        hdot = reusing_dot(self.hess, self._update)
        gscale = -1.0 / self._gamma

        def grad(x):
            # -hess(xtilde - x) / gamma; the returned cube is reused by the
            # next call, so callers consume it before calling again
            nonlocal diff
            if diff is None:
                diff = np.empty_like(x)
            inplace.axpby(diff, 1.0, self._form_xtilde(), -1.0, x)
            g = hdot(diff)
            inplace.scale(g, gscale)
            return g

        self.backward_alg.set_grad(grad)

    def _form_xtilde(self):
        """``model + gamma * update`` at the start of the backward step.

        Formed on first use, not in ``forward``, so a forward solve that no
        backward step follows (the mop) never allocates it.
        """
        if self._xtilde is None:
            self._xtilde = np.empty_like(self._model)
            inplace.axpby(self._xtilde, 1.0, self._model, self._gamma, self._update)
        return self._xtilde

    def backward(self, lam: float) -> np.ndarray:
        """Apply the proximal step to ``model + gamma * update``.

        A regulariser with ``calibrate`` is calibrated first, from the step's
        target, each band's Hessian norm and each band's backward step in
        units of ``gamma / hessnorm_b``.

        Args:
            lam: Regularisation strength for this major cycle.

        Returns:
            The updated model cube. The solver also records the relative
            change with respect to the new model in ``model_change``.
        """
        if self._reweight_cb is not None:
            self._reweight_cb.reset()
        self._solved_reweighted = self._armed
        self._install_grad()
        xtilde = self._form_xtilde()
        if self._calibrate is not None:
            # each band's step in units of 1/L_b, with L_b = hessnorm_b / gamma its gradient's Lipschitz constant
            step = np.ravel(self.backward_alg.step) * self._band_norms / self._gamma
            self._calibrate(xtilde, self._band_norms, step)
        try:
            self._model = self.backward_alg.solve(self._model, lam)
            self.model_change = inplace.rel_diff(self._model, xtilde, self._update, -self._gamma)
        finally:
            self.backward_alg.set_grad(None)
            self._xtilde = None
        self._iter += 1
        return self._model

    @property
    def model(self) -> np.ndarray:
        """The current model cube, shared with the solver."""
        return self._model

    @property
    def update(self) -> np.ndarray:
        """The latest forward-step update cube."""
        return self._update

    def last(self) -> None:
        """Arm/refresh l1 reweighting once the threshold is reached."""
        if not self._reweightable:
            return
        if self._l1_reweight_from < 0 or self._iter < self._l1_reweight_from:
            return
        self._arm()

    def _arm(self) -> None:
        """Estimate the coefficient rms from the update and weight the current model."""
        log.info("Computing L1 weights")
        self.reg.init_reweighting(self._update)
        self.reg.update_weights(self._model)

    # --- driver sniffing (matches the legacy SARABase extras) ---

    @property
    def reweight_active(self) -> bool:
        """True when the driver should stop at convergence rather than trigger reweighting.

        That is when there is nothing to reweight, or when the latest backward
        solve already ran with the weights. Armed weights that no solve has used
        yet do not count: ``last()`` arms them after the solve, so stopping on
        them would end the run on the un-reweighted model (#427).
        """
        if not self._reweightable or self._l1_reweight_from < 0:
            return True  # no reweighting to trigger (plain regulariser, or disabled)
        return self._solved_reweighted

    @property
    def reweight_pending(self) -> bool:
        """True when weights are armed but no backward solve has used them yet."""
        return self._armed and not self._solved_reweighted

    @property
    def _reweightable(self) -> bool:
        """The regulariser carries the reweighting state the solver drives."""
        return hasattr(self.reg, "init_reweighting") and hasattr(self.reg, "reweight_active")

    @property
    def _armed(self) -> bool:
        """The regulariser holds l1 weights (armed by ``last``/``trigger_reweight``)."""
        return self._reweightable and bool(self.reg.reweight_active)

    def trigger_reweight(self) -> None:
        """Arm reweighting now, so the next backward solve uses the weights.

        Called by the driver at convergence. If ``last()`` has not armed the
        weights yet (convergence before ``l1_reweight_from``), they are computed
        here from this iteration's update and model -- what ``last()`` would have
        used -- instead of waiting for the next ``last()``, which only runs after
        another unweighted solve. Already-armed weights are left alone.
        """
        if not self._reweightable or self._l1_reweight_from < 0:
            return
        if self._iter < self._l1_reweight_from:
            self._l1_reweight_from = self._iter
            self._arm()
