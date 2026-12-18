"""Weighted l1 regulariser g(alpha) = ||W alpha||_1 (ISTA when psi is IdentityPsi)."""

import numpy as np

from pfb_imaging.operators import PsiOperator, require_protocol


class L1:
    """Satisfies the ``Regulariser`` Protocol.

    Args:
        psi: Operator satisfying ``PsiOperator`` (typically ``IdentityPsi``).
        nu: Squared frame bound ``||Psi Psi^T||`` of ``psi`` (default 1.0).
    """

    def __init__(self, psi, nu: float = 1.0):
        require_protocol(psi, PsiOperator, "psi")
        self.psi = psi
        self.nu = nu
        self.weight = np.ones((psi.nbasis, psi.nymax, psi.nxmax))

    def prox(self, v, vout, lam, sigma=1.0):
        """Soft-threshold each coefficient of ``v / sigma`` independently.

        The threshold is ``lam * weight / sigma``, with weights shared across bands.

        Args:
            v: Real coefficient cube in band, basis, Y, X order.
            vout: Writable coefficient buffer of the same shape.
            lam: Regularisation strength.
            sigma: Positive divisor for both the coefficients and threshold.
        """
        np.divide(v, sigma, out=vout)
        thresh = (lam / sigma) * self.weight  # broadcasts over the band axis
        np.copysign(np.maximum(np.abs(vout) - thresh, 0.0), vout, out=vout)
