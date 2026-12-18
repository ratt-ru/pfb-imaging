"""Positivity constraints as stock primal proximal operators.

These are indicator-function proxes applied in-place in the image domain;
backward solvers take one as their optional ``primal_prox`` callable.
"""

from numba import njit, prange

from pfb_imaging.utils.inplace import require_c

_FAST_JIT = {"nogil": True, "cache": True, "parallel": True, "fastmath": True}


@njit(**_FAST_JIT)
def positivity(x):
    """Set negative entries to zero in place.

    Args:
        x: Writable C-contiguous real array.

    Raises:
        ValueError: If the array is not C-contiguous.
    """
    require_c(x)
    n = x.size
    x_f = x.ravel()
    for i in prange(n):
        if x_f[i] < 0.0:
            x_f[i] = 0.0


@njit(**_FAST_JIT)
def positivity_band(x):
    """Clear a pixel in every band if any band has a nonpositive value.

    Args:
        x: Writable real image cube in band, Y, X order, updated in place.
    """
    nband, nx, ny = x.shape
    for i in prange(nx):
        for j in range(ny):
            for b in range(nband):
                if x[b, i, j] <= 0.0:
                    for bb in range(nband):
                        x[bb, i, j] = 0.0
                    break


def positivity_prox(mode: int):
    """Select an image-domain positivity constraint.

    Args:
        mode: Zero disables the constraint, one clips entries independently,
            and two clears a pixel across all bands if any value is nonpositive.

    Returns:
        An in-place callable or None when disabled.

    Raises:
        ValueError: If the mode is unknown.
    """
    if mode == 0:
        return None
    if mode == 1:
        return positivity
    if mode == 2:
        return positivity_band
    raise ValueError(f"Unknown positivity mode {mode}")
