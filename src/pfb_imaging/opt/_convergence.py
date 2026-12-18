"""Stopping criteria shared by conjugate-gradient and proximal solvers."""

import numpy as np
from numba import njit, prange


@njit(nogil=True, cache=True, parallel=True, fastmath=True)
def relative_change(x: np.ndarray, xp: np.ndarray) -> float:
    """Return the relative step norm, flooring the squared solution norm at 1e-12."""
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
def any_nonzero(x: np.ndarray) -> bool:
    """Check if any element is nonzero."""
    n = x.size
    x_f = x.ravel()
    for i in range(n):
        if x_f[i] != 0.0:
            return True
    return False
