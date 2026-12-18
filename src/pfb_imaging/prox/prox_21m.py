"""Shrink packed coefficient planes using the magnitude of the sum across bands.

Each coefficient receives the same factor in every band. The split dual
update lets each band retain its dual while sharing only a scale array.
"""

import numpy as np
from numba import njit, prange

from pfb_imaging.utils.inplace import require_c


def prox_21m(v, sigma, weight=1.0, axis=0):
    """Soft-threshold coefficient groups using the absolute band sum.

    Args:
        v: Real coefficients, typically ``(nband, nbasis, nymax, nxmax)``.
        sigma: Multiplier for the group thresholds.
        weight: Scalar or weights broadcastable to the shape with the group axis removed.
        axis: Axis grouping coefficients, defaulting to the leading band axis.

    Returns:
        A new array shaped like ``v``. Groups whose absolute band sum is
        at or below the weighted threshold become zero.
    """
    l2_norm = np.sum(v, axis=axis)  # drops axis
    l2_soft = np.maximum(np.abs(l2_norm) - sigma * weight, 0.0) * np.sign(l2_norm)
    mask = l2_norm != 0
    ratio = np.zeros(mask.shape, dtype=v.dtype)
    ratio[mask] = l2_soft[mask] / l2_norm[mask]
    return v * np.expand_dims(ratio, axis=axis)  # restores axis


@njit(nogil=True, cache=True, parallel=True)
def prox_21m_numba(v, result, lam, sigma=1.0, weight=None):
    """Shrink the band sums of ``v / sigma`` at thresholds ``lam * weight / sigma``.

    Args:
        v: Real coefficient cube of shape ``(nband, nbasis, nymax, nxmax)``.
        result: Writable buffer of the same shape for the shrunk coefficients.
        lam: Regularisation strength.
        sigma: Positive divisor for coefficients and thresholds.
        weight: Required array of shape ``(nbasis, nymax, nxmax)``.
    """
    nband, nbasis, nymax, nxmax = v.shape
    # sum over band axis upfront?
    # vsum = np.sum(v, axis=0)
    # result = np.zeros((nband, nbasis, ntot))
    for b in range(nbasis):
        vb = v[:, b]
        weightb = weight[b]
        resultb = result[:, b]
        for i in prange(nymax):
            for j in range(nxmax):
                vbisum = np.sum(vb[:, i, j]) / sigma
                if not vbisum:
                    resultb[:, i, j] = 0.0
                    continue
                absvbi = np.abs(vbisum)
                softvbi = np.maximum(absvbi - lam * weightb[i, j] / sigma, 0.0)  # * vbisum/absvbi
                resultb[:, i, j] = vb[:, i, j] * softvbi / absvbi / sigma


def dual_update(v, x, psih, lam, sigma=1.0, weight=1.0):
    """Compute a dual update using the absolute band sum.

    Args:
        v: Previous dual of shape ``(nband, nbasis, nymax, nxmax)``.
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
    v = vtilde - sigma * prox_21m(vtilde / sigma, lam / sigma, weight=weight)
    return v


@njit(nogil=True, cache=True, parallel=True)
def dual_update_numba(vp, v, lam, sigma=1.0, weight=None):
    """Update the dual using the absolute band sum of ``vp + sigma * v``.

    Args:
        vp: Previous dual of shape ``(nband, nbasis, nymax, nxmax)``.
        v: Analysis coefficients of the same shape, overwritten by the new dual.
        lam: Regularisation strength.
        sigma: Positive dual step size.
        weight: Required coefficient weights of shape ``(nbasis, nymax, nxmax)``.
    """
    nband, nbasis, nymax, nxmax = v.shape
    for b in range(nbasis):
        # select out basis
        # vtildeb = vp[:, b] + sigma * v[:, b]
        # weightb = weight[b]
        for i in prange(nymax):  # without the prange it segfaults when parallel=True?
            vtildebi = vp[:, b, i] + sigma * v[:, b, i]
            weightbi = weight[b, i]
            for j in range(nxmax):
                vtildebij = vtildebi[:, j]
                absvbijsum = np.abs(np.sum(vtildebij) / sigma)  # sum over band axis
                v[:, b, i, j] = vtildebij
                if absvbijsum:
                    softvbij = np.maximum(absvbijsum - lam * weightbi[j] / sigma, 0.0)
                    v[:, b, i, j] *= 1 - softvbij / absvbijsum


@njit(nogil=True, cache=True, parallel=True, fastmath=True)
def dual_update_numba_fast(vp, v, lam, sigma=1.0, weight=None):
    """Fuse the dual step and threshold calculation.

    Scale each group of ``vp + sigma * v`` by the threshold divided by its
    absolute band sum when that value exceeds the threshold. Forming
    the ratio directly avoids cancellation in the soft-threshold calculation.

    Args:
        vp: Previous dual of shape ``(nband, nbasis, nymax, nxmax)``.
        v: Analysis coefficients of the same shape, overwritten by the new dual.
        lam: Regularisation strength.
        sigma: Positive dual step size.
        weight: Required coefficient weights of shape ``(nbasis, nymax, nxmax)``.
    """
    nband, nbasis, nymax, nxmax = v.shape
    for b in range(nbasis):
        weightbi_base = weight[b]
        for i in prange(nymax):
            weightbi = weightbi_base[i]
            for j in range(nxmax):
                # compute vtilde and band-axis sum inline
                band_sum = 0.0
                for k in range(nband):
                    vt = vp[k, b, i, j] + sigma * v[k, b, i, j]
                    v[k, b, i, j] = vt
                    band_sum += vt
                abs_band_sum = np.abs(band_sum)
                threshold = lam * weightbi[j]
                if abs_band_sum > threshold:
                    # stable form: threshold / abs_band_sum is always in (0, 1)
                    scale = threshold / abs_band_sum
                    for k in range(nband):
                        v[k, b, i, j] *= scale


# The l21 dual update split for a dual held per band in the band workers
# (WaveletDictionaryRay.dual_begin/dual_finish). The bands couple only through the
# band sum of vtilde = vp + sigma * Psi^T x, and Psi is the same linear map for
# every band, so that sum is sum_b vp_b + sigma * Psi^T(sum_b x_b): the driver
# needs one analysis of the band-summed image and the band-summed dual, never a
# per-band coefficient cube. The shrink factor does not depend on the band, so
# applying it per band reproduces dual_update_numba_fast exactly in exact
# arithmetic.


@njit(nogil=True, cache=True, parallel=True, fastmath=True)
def l21_dual_scale(vsum, c, lam, sigma, weight):
    """Compute the shrinkage factors shared by all bands.

    All arrays have shape ``(nbasis, nymax, nxmax)``. For a combined value
    ``s = vsum + sigma * c``, the factor is one up to the threshold and
    ``lam * weight / abs(s)`` above it.

    Args:
        vsum: Band sum of the previous dual, overwritten with the updated sum.
        c: Analysis of the band-summed image, overwritten with shrinkage factors.
        lam: Regularisation strength.
        sigma: Dual step size.
        weight: Per-coefficient weights.
    """
    nbasis, n1, n2 = c.shape
    for b in range(nbasis):
        for i in prange(n1):
            for j in range(n2):
                s = vsum[b, i, j] + sigma * c[b, i, j]
                threshold = lam * weight[b, i, j]
                abs_s = np.abs(s)
                scale = threshold / abs_s if abs_s > threshold else 1.0
                c[b, i, j] = scale
                vsum[b, i, j] = s * scale


@njit(nogil=True, cache=True, parallel=True, fastmath=True)
def l21_dual_begin(c, v, sigma):
    """Form one band's trial dual ``v + sigma * c`` in the analysis buffer.

    Args:
        c: Writable C-contiguous analysis coefficients in basis, Y, X order.
        v: Previous dual of the same shape.
        sigma: Dual step size.

    Raises:
        ValueError: If the analysis buffer is not C-contiguous.
    """
    require_c(c)
    c_f = c.ravel()
    v_f = v.ravel()
    for i in prange(c_f.size):
        c_f[i] = v_f[i] + sigma * c_f[i]


@njit(nogil=True, cache=True, parallel=True, fastmath=True)
def l21_dual_finish(c, v, scale):
    """Shrink and extrapolate one band's dual using two writable buffers.

    Args:
        c: C-contiguous trial dual from ``l21_dual_begin``, overwritten with
            twice the new dual minus the old dual.
        v: C-contiguous previous dual, overwritten with ``c * scale``.
        scale: Shared shrinkage factors of the same shape as both buffers.

    Raises:
        ValueError: If either writable buffer is not C-contiguous.
    """
    require_c(c)
    require_c(v)
    c_f = c.ravel()
    v_f = v.ravel()
    s_f = scale.ravel()
    for i in prange(c_f.size):
        vn = c_f[i] * s_f[i]
        c_f[i] = 2.0 * vn - v_f[i]
        v_f[i] = vn
