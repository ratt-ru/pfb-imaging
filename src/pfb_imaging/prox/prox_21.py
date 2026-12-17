"""Shrink coefficient groups using the Euclidean norm across bands.

The Numba kernels flatten the coefficient plane of each basis into a
single axis. Each coefficient has one weight shared by every band.
"""

import numpy as np
from numba import njit, prange


def prox_21(v, sigma, weight=None, axis=0):
    """Soft-threshold coefficient groups using the Euclidean norm over bands.

    Args:
        v: Real coefficients, typically ``(nband, nbasis, ntot)``.
        sigma: Multiplier for the group thresholds.
        weight: Required scalar or weights broadcastable to the shape with the group axis removed.
        axis: Axis grouping coefficients, defaulting to the leading band axis.

    Returns:
        A new array shaped like ``v``. Groups whose Euclidean norm over bands is
        at or below the weighted threshold become zero.
    """
    l2_norm = np.linalg.norm(v, axis=axis)  # drops axis
    l2_soft = np.maximum(l2_norm - sigma * weight, 0.0)  # norm positive
    mask = l2_norm != 0
    ratio = np.zeros(mask.shape, dtype=v.dtype)
    ratio[mask] = l2_soft[mask] / l2_norm[mask]
    return v * np.expand_dims(ratio, axis=axis)  # restores axis


def dual_update(v, x, psih, lam, sigma=1.0, weight=1.0):
    """Compute a dual update using the Euclidean norm over bands.

    Args:
        v: Previous dual of shape ``(nband, nbasis, ntot)``.
        x: Current image cube.
        psih: Analysis callable that fills a coefficient buffer as ``psih(x, out)``.
        lam: Regularisation strength.
        sigma: Positive dual step size.
        weight: Scalar or coefficient weights shared across bands.

    Returns:
        A new dual array of the same shape as ``v``.
    """
    vp = v.copy()
    vout = np.zeros_like(v)
    psih(x, vout)
    vtilde = vp + sigma * vout
    # return vtilde
    v = vtilde - sigma * prox_21(vtilde / sigma, lam / sigma, weight=weight)
    return v


@njit(nogil=True, cache=True, parallel=True)
def dual_update_numba(vp, v, lam, sigma=1.0, weight=None):
    """Update the dual using the Euclidean norm over bands of ``vp + sigma * v``.

    Args:
        vp: Previous dual of shape ``(nband, nbasis, ntot)``.
        v: Analysis coefficients of the same shape, overwritten by the new dual.
        lam: Regularisation strength.
        sigma: Positive dual step size.
        weight: Required coefficient weights of shape ``(nbasis, ntot)``.
    """
    nband, nbasis, ntot = v.shape
    for b in range(nbasis):
        vtildeb = vp[:, b, :] + sigma * v[:, b, :]
        weightb = weight[b]
        for i in prange(ntot):
            vtildebi = vtildeb[:, i]
            absvbisum = np.linalg.norm(vtildebi) / sigma
            v[:, b, i] = vtildebi
            if absvbisum:
                softvbi = np.maximum(absvbisum - lam * weightb[i] / sigma, 0.0)
                v[:, b, i] *= 1 - softvbi / absvbisum


@njit(nogil=True, cache=True, parallel=True, fastmath=True)
def dual_update_numba_fast(vp, v, lam, sigma=1.0, weight=None):
    """Fuse the dual step and threshold calculation.

    Scale each group of ``vp + sigma * v`` by the threshold divided by its
    Euclidean norm over bands when that value exceeds the threshold. Forming
    the ratio directly avoids cancellation in the soft-threshold calculation.

    Args:
        vp: Previous dual of shape ``(nband, nbasis, ntot)``.
        v: Analysis coefficients of the same shape, overwritten by the new dual.
        lam: Regularisation strength.
        sigma: Positive dual step size.
        weight: Required coefficient weights of shape ``(nbasis, ntot)``.
    """
    nband, nbasis, ntot = v.shape
    for b in range(nbasis):
        weightb = weight[b]
        for i in prange(ntot):
            # compute vtilde and its L2 norm over band axis inline
            norm_sq = 0.0
            for k in range(nband):
                vt = vp[k, b, i] + sigma * v[k, b, i]
                v[k, b, i] = vt
                norm_sq += vt * vt
            norm_vt = np.sqrt(norm_sq)
            threshold = lam * weightb[i]
            if norm_vt > threshold:
                # stable form: threshold / norm_vt is always in (0, 1)
                scale = threshold / norm_vt
                for k in range(nband):
                    v[k, b, i] *= scale
