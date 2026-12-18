"""SARA regularisation using the magnitude of each coefficient's signed band sum."""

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
    """Apply shared shrinkage across bands and manage coefficient reweighting.

    For each coefficient, the magnitude of its signed sum over bands
    determines a common shrinkage factor. This differs from the Euclidean
    norm in the conventional mixed L2,1 penalty. For example, bands
    ``[1, -1]`` cancel, so the primal output is zero and the dual update
    leaves that trial pair unchanged.

    Args:
        psi: Dictionary implementing the analysis and synthesis operations.
        bases: Basis names in dictionary order.
        nu: Squared frame bound. Use the number of concatenated orthonormal bases.
        rmsfactor: Sets the maximum coefficient weight to ``1 + rmsfactor``
            after reweighting. All weights start at one.
        alpha: Exponent governing how weights decrease with coefficient magnitude.
        robust_rms: Estimate coefficient rms using the Gaussian-consistent MAD.
        coefficient_rms_per: Use ``basis`` to share an image estimate across bases
            or ``level`` for separate wavelet levels and orientations.
        debug: Log coefficient rms estimates for each group in level mode.

    Raises:
        TypeError: If the dictionary lacks the required operations, including
            coefficient groups in level mode.
        ValueError: If the coefficient rms mode is unknown.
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
        """Shrink ``v / sigma`` into the output buffer using the current weights.

        A coefficient with zero band sum is set to zero in all bands.

        Args:
            v: Real coefficient cube in band, basis, Y, X order.
            vout: Writable coefficient buffer of the same shape.
            lam: Regularisation strength.
            sigma: Positive divisor for both the coefficients and threshold.
        """
        prox_21m_numba(v, vout, lam, sigma=sigma, weight=self.l1weight)

    def dual_update(self, vp, v, lam, sigma=1.0):
        """Apply a shared shrinkage factor to ``vp + sigma * v`` in place.

        Args:
            vp: Previous dual cube in band, basis, Y, X order.
            v: Analysis coefficients of the same shape, overwritten by the new dual.
            lam: Regularisation strength.
            sigma: Dual step size.
        """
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
        """Update the dual held per band and synthesise its extrapolation.

        Use when ``holds_dual`` is true. The driver keeps only the band sum
        of the dual coefficients to compute the shared shrinkage factor.

        Args:
            xp: Previous image cube in band, Y, X order.
            xout: Image buffer for the synthesis of twice the new dual minus the old dual.
            lam: Regularisation strength.
            sigma: Dual step size.

        Raises:
            ValueError: If the band-summed coefficients and weights differ in shape.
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
        """Estimate coefficient rms values for subsequent calls to ``update_weights``.

        Args:
            update: Forward update in band, Y, X order. The estimate uses the band
                sum, either directly or after dictionary analysis in level mode.
        """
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
