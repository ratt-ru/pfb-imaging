"""Weighted l21 regulariser over a wavelet dictionary (the SARA prior)."""

from functools import partial

import numpy as np

from pfb_imaging.operators import PsiOperator, require_protocol
from pfb_imaging.prox.prox_21m import dual_update_numba_fast, l21_dual_scale, prox_21m_numba
from pfb_imaging.utils import logging as pfb_logging
from pfb_imaging.utils.misc import l1reweight_func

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


def _positive_or_unit(scale: float, what: str) -> float:
    """``scale`` if it is positive, else 1.0 with a warning.

    A zero (or NaN) ``rms_comps`` makes ``l1reweight_func`` return 0/0 = NaN
    weights, which would poison the prox.
    """
    if scale > 0:
        return scale
    log.warning(f"{what} is {scale}; using rms_comps = 1.0")
    return 1.0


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
        robust_rms: Estimate ``rms_comps`` with ``1.4826 * MAD`` of the
            band-summed update's nonzero pixels instead of their standard
            deviation (#434). Either way one value serves every basis, which
            assumes orthonormal bases (coefficient and pixel scales agree).
    """

    def __init__(
        self,
        psi,
        bases,
        nu: float = 1.0,
        rmsfactor: float = 1.0,
        alpha: float = 2.0,
        robust_rms: bool = False,
    ):
        require_protocol(psi, PsiOperator, "psi")
        self.psi = psi
        self.nu = nu
        self.bases = tuple(bases)
        self.rmsfactor = rmsfactor
        self.alpha = alpha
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
        """Estimate the coefficient rms from the band-summed update and arm reweighting.

        One value, from the image (the ``self`` basis's coefficients), serves
        every basis. The bases are orthonormal, so a basis's coefficients carry
        the image's energy, and their std equals the image's except for the
        boundary padding (~1%) and the image mean: approximation coefficients
        keep the mean, so the per-basis std included it while the image's
        subtracts it. Updates have little mean: the per-basis stds logged on
        8748^2 runs matched the image std to 0.1%. A per-basis MAD would be
        wrong: the finest wavelet level holds most of a basis's coefficients
        but little of the PSF-correlated noise, so its median reads the noise
        several times low. Per-level values are a separate proposal (#440).
        """
        usum = np.sum(update, axis=0)
        nonzero = usum[usum != 0]
        del usum
        if nonzero.size == 0:
            # np.std([]) is NaN and would poison the weights via l1reweight_func
            log.warning("No nonzero pixels in the update; using rms_comps = 1.0")
            scale, how = 1.0, "fallback"
        elif self.robust_rms:
            scale, how = mad_rms(nonzero), "1.4826 x MAD"
            if not scale > 0:
                # over half the pixels equal: fall back to the std
                log.warning("MAD of the update is zero; using its std")
                scale, how = np.std(nonzero), "std"
        else:
            scale, how = np.std(nonzero), "std"
        if not scale > 0:
            scale, how = _positive_or_unit(scale, f"{how} of the update"), "fallback"
        log.info(f"rms_comps for every base is {scale:.3e} ({how} of the band-summed update)")
        self._reweighter = partial(
            l1reweight_func,
            rmsfactor=self.rmsfactor,
            rms_comps=np.full(self.psi.nbasis, scale),
            alpha=self.alpha,
        )

    def update_weights(self, x):
        """Recompute l1 weights from the current model/iterate."""
        self.l1weight = self._reweighter(self._coeff_sum(x))
