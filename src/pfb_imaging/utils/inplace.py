"""Parallel arithmetic on caller-owned image cubes.

Pass C-contiguous arrays with equal element counts. Kernels iterate in
flattened order without checking lengths or broadcasting. Sources can be
read-only, including Ray results. Destinations must be writable. Reusing
the same buffers avoids allocating a new cube at every solver step.
"""

import numpy as np
from numba import njit, prange

_FAST_JIT = {"nogil": True, "cache": True, "parallel": True, "fastmath": True}


@njit(nogil=True, cache=True)
def require_c(a):
    """Check that flattening a destination will preserve writes to it.

    Args:
        a: Destination array for an in-place operation.

    Raises:
        ValueError: If the array is not C-contiguous.
    """
    # Numba ravel copies non-C layouts. Writes to that copy silently vanish.
    if not a.flags.c_contiguous:
        raise ValueError("in-place kernel destination must be C-contiguous")


@njit(**_FAST_JIT)
def copy(dst, src):
    """Copy the elements of one array into another in C order.

    Args:
        dst: Writable destination array.
        src: Source array of the same size.

    Raises:
        ValueError: If the destination is not C-contiguous.
    """
    require_c(dst)
    d = dst.ravel()
    s = src.ravel()
    for i in prange(d.size):
        d[i] = s[i]


@njit(**_FAST_JIT)
def add(dst, src):
    """Add the source to the destination element by element.

    Args:
        dst: Writable array to update in place.
        src: Array of the same size to add.

    Raises:
        ValueError: If the destination is not C-contiguous.
    """
    require_c(dst)
    d = dst.ravel()
    s = src.ravel()
    for i in prange(d.size):
        d[i] += s[i]


@njit(**_FAST_JIT)
def scale(dst, a):
    """Multiply each element of the destination by a scalar.

    Args:
        dst: Writable array to scale in place.
        a: Scalar multiplier.

    Raises:
        ValueError: If the destination is not C-contiguous.
    """
    require_c(dst)
    d = dst.ravel()
    for i in prange(d.size):
        d[i] *= a


@njit(**_FAST_JIT)
def axpby(dst, a, x, b, y):
    """Write ``a * x + b * y`` into the destination in one pass.

    Args:
        dst: Writable output array. May be the same array as either input.
        a: Scalar multiplier for the first input.
        x: First input array, the same size as the destination.
        b: Scalar multiplier for the second input.
        y: Second input array, the same size as the destination.

    Raises:
        ValueError: If the destination is not C-contiguous.
    """
    require_c(dst)
    d = dst.ravel()
    xf = x.ravel()
    yf = y.ravel()
    for i in prange(d.size):
        d[i] = a * xf[i] + b * yf[i]


@njit(**_FAST_JIT)
def rel_diff(x, y, z, b):
    """Measure the relative change without forming the comparison array.

    Args:
        x: Real reference array.
        y: Real array of the same size as the reference.
        z: Real update array of the same size as the reference.
        b: Scalar multiplier for the update.

    Returns:
        The Euclidean norm of ``x - (y + b * z)`` divided by the norm of
        ``x``, with the squared denominator floored at ``1e-30``.
    """
    xf = x.ravel()
    yf = y.ravel()
    zf = z.ravel()
    num = 0.0
    den = 0.0
    for i in prange(xf.size):
        d = xf[i] - yf[i] - b * zf[i]
        num += d * d
        den += xf[i] * xf[i]
    return np.sqrt(num / max(den, 1e-30))
