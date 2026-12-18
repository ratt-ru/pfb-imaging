"""Two-dimensional wavelet transforms on individual image planes.

Each level packs the approximation and three detail orientations into
quadrants of shape ``(sy, sx)`` in image order. The next level
analyses the approximation. Level arrays run from finest to coarsest,
even when synthesis uses them in reverse. The dictionary operators in
:mod:`pfb_imaging.operators.psi` supply scratch arrays and packing indices.
"""

import numba

from pfb_imaging.wavelets.convolutions import (
    conv_downsample_axis0_polyphase_pair,
    conv_upsample_axis0_polyphase_pair,
    downsampling_convolution,
    upsampling_convolution_valid_sf,
    upsampling_convolution_valid_sf_set,
)


@numba.njit(nogil=True, cache=True)
def coeff_size(nsignal, nfilter):
    """Calculate one axis length after analysis with zero extension.

    Args:
        nsignal: Input length.
        nfilter: Analysis filter length.

    Returns:
        Number of coefficients in each filter output.
    """
    return (nsignal + nfilter - 1) // 2


@numba.njit(nogil=True, cache=True)
def signal_size(ncoeff, nfilter):
    """Calculate one reconstructed axis length for an even-length filter.

    Args:
        ncoeff: Number of coefficients in one filter output.
        nfilter: Synthesis filter length.

    Returns:
        The reconstructed length, rounded up to even for odd original lengths.
    """
    return 2 * ncoeff - nfilter + 2


@numba.njit(cache=True)
def _check_synthesis_shape(image, sy, sx, filter_length):
    """Each coefficient pair emits an even number of samples per axis."""
    if image.shape != (signal_size(sy, filter_length), signal_size(sx, filter_length)):
        raise ValueError("Wavelet synthesis requires even image dimensions matching the coefficient grid")


@numba.njit(nogil=True, cache=True, parallel=True)
def dwt2d_level_nocopyt(image, coeffs, cbuff, dec_lo, dec_hi):
    """Analyse one wavelet level in image axis order.

    Args:
        image: Input plane of shape ``(ny, nx)``.
        coeffs: Output of shape ``(2 * sy, 2 * sx)``.
        cbuff: Scratch of shape ``(ny, 2 * sx)``.
        dec_lo: Low-pass analysis filter.
        dec_hi: High-pass analysis filter.
    """
    ny = image.shape[0]
    nay, nax = coeffs.shape
    sy = nay // 2
    sx = nax // 2

    # Phase 1: downsample-convolve along axis 1 (contiguous rows)
    for i in numba.prange(ny):
        downsampling_convolution(image[i, :], cbuff[i, 0:sx], dec_lo, 2)
        downsampling_convolution(image[i, :], cbuff[i, sx:nax], dec_hi, 2)

    # Phase 2: downsample-convolve along axis 0 via polyphase
    # Low-pass rows (LL|LH) precede high-pass rows (HL|HH).
    conv_downsample_axis0_polyphase_pair(cbuff, dec_lo, dec_hi, coeffs[0:sy, :], coeffs[sy:nay, :])


@numba.njit(nogil=True, cache=True)
def dwt2d_nocopyt(image, coeffs, cbuff, iy, ix, sy, sx, dec_lo, dec_hi, nlevel):
    """Analyse an image over several wavelet levels in image axis order.

    Args:
        image: Input plane of shape ``(ny, nx)``.
        coeffs: Zero-initialised output in image axis order.
        cbuff: Scratch with room for all image rows and twice the largest ``sx``.
        iy: Start and stop indices of first-axis details at each level.
        ix: Start and stop indices of second-axis details at each level.
        sy: First-axis coefficient counts per level and orientation.
        sx: Second-axis coefficient counts per level and orientation.
        dec_lo: Low-pass analysis filter.
        dec_hi: High-pass analysis filter.
        nlevel: Number of wavelet levels.
    """
    approx_in = image
    for i in range(nlevel):
        nay = 2 * sy[i]
        nax = 2 * sx[i]
        highy = iy[i, 1]
        lowy = highy - nay
        highx = ix[i, 1]
        lowx = highx - nax
        ny_in = approx_in.shape[0]
        dwt2d_level_nocopyt(
            approx_in,
            coeffs[lowy:highy, lowx:highx],
            cbuff[0:ny_in, 0:nax],
            dec_lo,
            dec_hi,
        )
        # LL subband is at top-left of the block — use directly as
        # input for the next level (view, no copy or transpose)
        approx_in = coeffs[lowy : lowy + sy[i], lowx : lowx + sx[i]]


@numba.njit(nogil=True, cache=True, parallel=True)
def idwt2d_level_nocopyt(coeffs, image, cbuff, rec_lo, rec_hi):
    """Reconstruct one wavelet level in image axis order.

    Args:
        coeffs: Packed input of shape ``(2 * sy, 2 * sx)``.
        image: Output of shape ``(ny, nx)`` with both dimensions even.
        cbuff: Scratch of shape ``(ny, 2 * sx)``.
        rec_lo: Low-pass synthesis filter.
        rec_hi: High-pass synthesis filter.
    """
    nay, nax = coeffs.shape
    ny = image.shape[0]
    sy = nay // 2
    sx = nax // 2

    _check_synthesis_shape(image, sy, sx, rec_lo.size)

    # Phase 1: upsample+convolve along axis 0 via polyphase
    # Combine the low-pass rows (LL|LH) and high-pass rows (HL|HH).
    conv_upsample_axis0_polyphase_pair(coeffs[0:sy, :], coeffs[sy:nay, :], rec_lo, rec_hi, cbuff)

    # Phase 2: upsample+convolve along axis 1 (contiguous rows)
    for i in numba.prange(ny):
        upsampling_convolution_valid_sf_set(cbuff[i, 0:sx], rec_lo, image[i, :])
        upsampling_convolution_valid_sf(cbuff[i, sx:nax], rec_hi, image[i, :])


@numba.njit(nogil=True, cache=True)
def idwt2d_nocopyt(coeffs, image, alpha, cbuff, iy, ix, sy, sx, spy, spx, rec_lo, rec_hi, nlevel):
    """Reconstruct an image over several wavelet levels in image axis order.

    Args:
        coeffs: Packed input in image axis order.
        image: Output with both dimensions even, also used for intermediate reconstructions.
        alpha: Scratch with the same shape as ``coeffs``. The input is preserved.
        cbuff: Scratch with room for all image rows and twice the largest ``sx``.
        iy: Start and stop indices of first-axis details at each level.
        ix: Start and stop indices of second-axis details at each level.
        sy: First-axis coefficient counts per level and orientation.
        sx: Second-axis coefficient counts per level and orientation.
        spy: First-axis reconstruction lengths per level.
        spx: Second-axis reconstruction lengths per level.
        rec_lo: Low-pass synthesis filter.
        rec_hi: High-pass synthesis filter.
        nlevel: Number of wavelet levels.
    """
    alpha[...] = coeffs
    idwt2d_nocopyt_inplace(alpha, image, cbuff, iy, ix, sy, sx, spy, spx, rec_lo, rec_hi, nlevel)


@numba.njit(nogil=True, cache=True)
def idwt2d_nocopyt_inplace(alpha, image, cbuff, iy, ix, sy, sx, spy, spx, rec_lo, rec_hi, nlevel):
    """Reconstruct an image over several wavelet levels in image axis order.

    Args:
        alpha: Writable coefficients from ``dwt2d_nocopyt``. Reconstruction overwrites approximation blocks.
        image: Output with both dimensions even, also used for intermediate reconstructions.
        cbuff: Scratch with room for all image rows and twice the largest ``sx``.
        iy: Start and stop indices of first-axis details at each level.
        ix: Start and stop indices of second-axis details at each level.
        sy: First-axis coefficient counts per level and orientation.
        sx: Second-axis coefficient counts per level and orientation.
        spy: First-axis reconstruction lengths per level.
        spx: Second-axis reconstruction lengths per level.
        rec_lo: Low-pass synthesis filter.
        rec_hi: High-pass synthesis filter.
        nlevel: Number of wavelet levels.
    """
    for i in range(nlevel - 1, -1, -1):
        nay = sy[i]
        nax = sx[i]
        highy = iy[i, 1]
        lowy = highy - 2 * nay
        highx = ix[i, 1]
        lowx = highx - 2 * nax
        nyo = spy[i]
        nxo = spx[i]

        if i < nlevel - 1:
            # Copy inner reconstruction into LL slot (plain copy, no transpose)
            alpha[lowy : lowy + nay, lowx : lowx + nax] = image[0:nay, 0:nax]

        idwt2d_level_nocopyt(
            alpha[lowy : lowy + 2 * nay, lowx : lowx + 2 * nax],
            image[0:nyo, 0:nxo],
            cbuff[0:nyo, 0 : 2 * nax],
            rec_lo,
            rec_hi,
        )
