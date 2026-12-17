"""Weighted l21 regulariser over a wavelet dictionary (the SARA prior)."""

from functools import partial

import numpy as np

from pfb_imaging.operators import CoefficientIndex, GroupedCoefficients, PsiOperator, require_protocol
from pfb_imaging.prox.prox_21m import dual_update_numba_fast, l21_dual_scale, prox_21m_numba
from pfb_imaging.utils import logging as pfb_logging

log = pfb_logging.get_logger("L21")

# 1 / Phi^{-1}(3/4): makes the MAD a consistent estimator of a Gaussian's sigma
MAD_TO_SIGMA = 1.4826


def mad_rms(c: np.ndarray) -> float:
    """``1.4826 * median(|c - median(c)|)``, the Gaussian-consistent MAD.

    Unlike ``np.std`` it is not pulled up by the few large values of
    unsubtracted bright structure, so it tracks the noise in the update (#434).
    Holds one temporary the size of ``c`` at a time, as ``np.std`` does.

    Args:
        c: Values (any shape, flattened); not modified.

    Returns:
        The robust scale estimate.
    """
    d = c - np.median(c)
    np.abs(d, out=d)
    return float(MAD_TO_SIGMA * np.median(d, overwrite_input=True))


def _coefficient_rms(values: np.ndarray, robust: bool, label: str) -> float:
    """Estimate the scale on nonzero entries, with finite fallbacks per group."""
    nonzero = values[values != 0]
    if nonzero.size:
        if robust:
            scale = mad_rms(nonzero)
            if np.isfinite(scale) and scale > 0:
                return scale
            log.warning(f"MAD of {label} is {scale}; using its std")
        # The rounded mean can give identical float samples a positive np.std.
        if nonzero.min() != nonzero.max():
            scale = np.std(nonzero)
            if np.isfinite(scale) and scale > 0:
                return float(scale)
    log.warning(f"No positive finite scale for {label}; using rms_comps = 1.0")
    return 1.0


def _l1_weights(csum: np.ndarray, rmsfactor: float, rms_comps: float | np.ndarray, alpha: float) -> np.ndarray:
    """Scale a coefficient group by its rms or a full dictionary by one rms per basis."""
    if np.ndim(rms_comps) == 1:
        rms_comps = rms_comps[:, None, None]
    # Divide before exponentiation so even a tiny scale gives unit SNR at |c| = rms.
    with np.errstate(over="ignore"):
        return (1 + rmsfactor) / (1 + (np.abs(csum) / rms_comps) ** alpha)


def _group_weights(
    csum: np.ndarray, scales: list[tuple[CoefficientIndex, float]], rmsfactor: float, alpha: float
) -> np.ndarray:
    """Apply each scalar scale to its slice. Padding has zero model coefficient."""
    weights = np.full(csum.shape, 1.0 + rmsfactor)
    for index, scale in scales:
        weights[index] = _l1_weights(csum[index], rmsfactor, scale, alpha)
    return weights


class L21:
    """Satisfies the ``Regulariser`` Protocol; owns the l1-reweighting state.

    R(x) = ||W Psi^T x||_{2,1} with the 2-norm over the band axis.

    Args:
        psi: Operator satisfying ``PsiOperator`` (e.g. ``Psi``/``PsiNocopytRay``).
        bases: Wavelet basis names, one per ``psi.nbasis``.
        nu: Squared frame bound ``||Psi Psi^T||`` of ``psi`` (default 1.0;
            ``nbasis`` for a concatenation of orthonormal bases).
        rmsfactor: Threshold factor in the reweighting formula.
        alpha: Exponent in the reweighting formula.
        robust_rms: Use the Gaussian-consistent MAD for each scale estimate.
        coefficient_rms_per: "basis" shares the image scale across bases.
            "level" measures each wavelet level and orientation separately.
        debug: Report the per-group coefficient rms each time it is estimated.
    """

    def __init__(
        self,
        psi,
        bases,
        nu: float = 1.0,
        rmsfactor: float = 1.0,
        alpha: float = 2.0,
        robust_rms: bool = False,
        coefficient_rms_per: str = "basis",
        debug: bool = False,
    ):
        require_protocol(psi, PsiOperator, "psi")
        self.psi = psi
        self.nu = nu
        self.bases = tuple(bases)
        self.rmsfactor = rmsfactor
        self.alpha = alpha
        if coefficient_rms_per not in ("basis", "level"):
            raise ValueError("coefficient_rms_per must be basis or level")
        if coefficient_rms_per == "level":
            require_protocol(psi, GroupedCoefficients, "psi")
        self.coefficient_rms_per = coefficient_rms_per
        self.debug = debug
        self.robust_rms = robust_rms
        self.l1weight = np.ones((psi.nbasis, psi.nymax, psi.nxmax))
        self._reweighter = None
        self._vsum = None

    def prox(self, v, vout, lam, sigma=1.0):
        """vout = prox_{(lam/sigma) ||W .||_{21}}(v/sigma), in-place."""
        prox_21m_numba(v, vout, lam, sigma=sigma, weight=self.l1weight)

    def dual_update(self, vp, v, lam, sigma=1.0):
        """Fused primal-dual dual update (fast path sniffed by PrimalDual)."""
        dual_update_numba_fast(vp, v, lam, sigma=sigma, weight=self.l1weight)

    @property
    def holds_dual(self) -> bool:
        """True when ``psi`` keeps the dual per band in its workers, so ``dual_step`` applies."""
        return hasattr(self.psi, "dual_begin")

    def reset_dual(self):
        """Zero the dual held by ``psi``'s workers and its band sum held here."""
        self.psi.init_dual()
        self._vsum = None

    def sync_dual(self):
        """Re-form the band-summed dual from the workers' held duals.

        A float32 dual (``--single-precision-dual``) rounds each band's ``v_b``
        on every store while the band sum here stays float64, so the two drift
        apart over a warm-started run (~1e-4 relative after 5000 iterations,
        simulated). Re-syncing at each solve bounds the drift to one solve. A
        float64 dual differs only by summation order, so it is skipped.
        """
        if self._vsum is None or getattr(self.psi, "dual_dtype", np.float64) == np.float64:
            return
        self.psi.dual_sum(self._vsum)

    def dual_step(self, xp, xout, lam, sigma=1.0):
        """The whole dual half of a primal-dual iteration, with the dual held in ``psi``'s workers.

        ``xout = Psi(2 v_new - v)`` with ``v_new = dual_update(v, Psi^T xp)``,
        the same iterate as ``psi.dot`` + ``dual_update`` + extrapolation +
        ``psi.hdot``. No per-band coefficient cube reaches the driver: it holds
        only the band-summed dual, which is all the bands share
        (``prox_21m.l21_dual_scale``).
        """
        c = self.psi.dual_begin(xp, sigma)
        if c.shape != self.l1weight.shape:
            raise ValueError(f"coefficients have shape {c.shape}, l1 weights {self.l1weight.shape}")
        if self._vsum is None:
            self._vsum = np.zeros_like(c)
        l21_dual_scale(self._vsum, c, lam, sigma, self.l1weight)
        self.psi.dual_finish(c, xout)

    @property
    def reweight_active(self) -> bool:
        """True once reweighting has been initialised."""
        return self._reweighter is not None

    def _coeff_sum(self, x):
        """``sum_b Psi^T x_b``: all ``update_weights`` needs, and linear in ``x``.

        A ``psi`` with ``dot_sum`` analyses the band sum once, so no
        ``(nband, nbasis, ...)`` coefficient cube is ever allocated (4 cubes at
        4 bases; ~20 GB at 8 bands x 8748^2).
        """
        dot_sum = getattr(self.psi, "dot_sum", None)
        if dot_sum is not None:
            return dot_sum(x)
        out = np.zeros((self.psi.nband, self.psi.nbasis, self.psi.nymax, self.psi.nxmax))
        self.psi.dot(x, out)
        return np.sum(out, axis=0)

    def init_reweighting(self, update):
        """Arm the next solve with scales estimated from this major-cycle update."""
        how = "1.4826 x MAD" if self.robust_rms else "std"
        if self.coefficient_rms_per == "level":
            coeffs = self._coeff_sum(update)
            scales = []
            for index, group in self.psi.coefficient_groups():
                label = f"{self.bases[index[0]]} {group}"
                scale = _coefficient_rms(coeffs[index], self.robust_rms, label)
                scales.append((index, scale))
                if self.debug:
                    log.info(f"rms_comps {label}: {scale:.3e}")
            # dot_sum returns scratch that the next analysis overwrites.
            # Retain just the slices and scalars (1 + 3*nlevels per wavelet).
            self._reweighter = partial(_group_weights, scales=scales, rmsfactor=self.rmsfactor, alpha=self.alpha)
            log.info(f"Estimated {len(scales)} coefficient rms values ({how} per group)")
        else:
            scale = _coefficient_rms(np.sum(update, axis=0), self.robust_rms, "the band-summed update")
            log.info(f"rms_comps for every base is {scale:.3e} ({how} of the band-summed update)")
            self._reweighter = partial(
                _l1_weights, rmsfactor=self.rmsfactor, rms_comps=np.full(self.psi.nbasis, scale), alpha=self.alpha
            )

    def update_weights(self, x):
        """Update the L1 weights using the scales from ``init_reweighting``.

        A band-summed coefficient of magnitude ``c`` receives weight
        ``(1 + rmsfactor) / (1 + (c / rms)**alpha)``. A ratio large enough
        to overflow the power gives zero weight.

        Args:
            x: Current model or iterate with one image per band.
        """
        self.l1weight = self._reweighter(self._coeff_sum(x))
