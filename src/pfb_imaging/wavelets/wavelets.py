"""Two-dimensional wavelet transforms on individual image planes.

Each level packs the approximation and three detail orientations into
quadrants of shape ``(sx, sy)`` before any transpose. The next level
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


# from the answer given here
# https://stackoverflow.com/questions/67431966/how-to-avoid-huge-overhead-of-single-threaded-numpys-transpose
@numba.njit(nogil=True, cache=True, parallel=True, inline="always")
def copyt(mat, out):
    """Copy a matrix into a transposed output using tiles.

    Args:
        mat: Source matrix.
        out: Separate destination matrix with the two dimensions reversed.
    """
    block_size, tile_size = 256, 32  # To be tuned
    n, m = mat.shape
    for tmp in numba.prange((m + block_size - 1) // block_size):
        i = tmp * block_size
        for j in range(0, n, block_size):
            timin, timax = i, min(i + block_size, m)
            tjmin, tjmax = j, min(j + block_size, n)
            for ti in range(timin, timax, tile_size):
                for tj in range(tjmin, tjmax, tile_size):
                    out[ti : ti + tile_size, tj : tj + tile_size] = mat[tj : tj + tile_size, ti : ti + tile_size].T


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


@numba.njit(nogil=True, cache=True, parallel=True)
def dwt2d_level(image, coeffs, cbuff, cbufft, dec_lo, dec_hi, approx):
    """Analyse one wavelet level into transposed coefficients.

    Args:
        image: Input plane of shape ``(nx, ny)``.
        coeffs: Output of shape ``(2 * sy, 2 * sx)``.
        cbuff: Scratch of shape ``(2 * sx, 2 * sy)``.
        cbufft: Scratch with the axes of ``cbuff`` reversed.
        dec_lo: Low-pass analysis filter.
        dec_hi: High-pass analysis filter.
        approx: Scratch for the approximation in input axis order.
    """
    nx, ny = image.shape
    nay, nax = coeffs.shape

    midy = nay // 2
    for i in numba.prange(nx):
        # approx
        downsampling_convolution(image[i, :], cbuff[i, 0:midy], dec_lo, 2)
        # detail
        downsampling_convolution(image[i, :], cbuff[i, midy:], dec_hi, 2)

    # prefer over repeatedly convolving the non-contiguous array
    copyt(cbuff, cbufft)

    midx = nax // 2
    for i in numba.prange(nay):
        # approx
        downsampling_convolution(cbufft[i, 0:nx], coeffs[i, 0:midx], dec_lo, 2)
        # detail
        downsampling_convolution(cbufft[i, 0:nx], coeffs[i, midx:], dec_hi, 2)

    # approx coeffs are in the top left corner of out
    # transpose into pre-allocated buffer to avoid allocation
    copyt(coeffs[0:midy, 0:midx], approx[0:midx, 0:midy])


@numba.njit(nogil=True, cache=True)
def dwt2d(image, coeffs, cbuff, cbufft, ix, iy, sx, sy, dec_lo, dec_hi, nlevel, approx):
    """Analyse an image over several wavelet levels into transposed coefficients.

    Args:
        image: Input plane of shape ``(nx, ny)``.
        coeffs: Zero-initialised output with the two image axes reversed.
        cbuff: Scratch large enough for the largest level in image axis order.
        cbufft: Scratch with the axes of ``cbuff`` reversed.
        ix: Start and stop indices of first-axis details at each level.
        iy: Start and stop indices of second-axis details at each level.
        sx: First-axis coefficient counts per level and orientation.
        sy: Second-axis coefficient counts per level and orientation.
        dec_lo: Low-pass analysis filter.
        dec_hi: High-pass analysis filter.
        nlevel: Number of wavelet levels.
        approx: Scratch for the approximation in input axis order.
    """
    approx_in = image
    for i in range(nlevel):
        nax = 2 * sx[i]
        nay = 2 * sy[i]
        highy = iy[i, 1]
        lowy = highy - nay
        highx = ix[i, 1]
        lowx = highx - nax
        dwt2d_level(
            approx_in,
            coeffs[lowy:highy, lowx:highx],
            cbuff[0:nax, 0:nay],
            cbufft[0:nay, 0:nax],
            dec_lo,
            dec_hi,
            approx,
        )
        approx_in = approx[0 : sx[i], 0 : sy[i]]


@numba.njit(cache=True)
def _check_synthesis_shape(image, sx, sy, filter_length):
    """Each coefficient pair emits an even number of samples per axis."""
    if image.shape != (signal_size(sx, filter_length), signal_size(sy, filter_length)):
        raise ValueError("Wavelet synthesis requires even image dimensions matching the coefficient grid")


@numba.njit(nogil=True, cache=True, parallel=True)
def idwt2d_level(coeffs, image, cbuff, cbufft, rec_lo, rec_hi):
    """Reconstruct one wavelet level from transposed coefficients.

    Args:
        coeffs: Packed input of shape ``(2 * sy, 2 * sx)``.
        image: Output of shape ``(nx, ny)`` with both dimensions even.
        cbuff: Scratch of shape ``(2 * sx, 2 * sy)``.
        cbufft: Scratch with the axes of ``cbuff`` reversed.
        rec_lo: Low-pass synthesis filter.
        rec_hi: High-pass synthesis filter.
    """
    nay, nax = coeffs.shape
    nx, ny = image.shape

    midx = nax // 2
    _check_synthesis_shape(image, midx, nay // 2, rec_lo.size)
    for i in numba.prange(nay):
        # _set writes (=) instead of accumulating, so no zeroing needed
        upsampling_convolution_valid_sf_set(coeffs[i, 0:midx], rec_lo, cbufft[i, :])
        upsampling_convolution_valid_sf(coeffs[i, midx:], rec_hi, cbufft[i, :])

    copyt(cbufft, cbuff)

    midy = nay // 2
    for i in numba.prange(nx):
        upsampling_convolution_valid_sf_set(cbuff[i, 0:midy], rec_lo, image[i, :])
        upsampling_convolution_valid_sf(cbuff[i, midy:], rec_hi, image[i, :])


@numba.njit(nogil=True, cache=True)
def idwt2d(coeffs, image, alpha, cbuff, cbufft, ix, iy, sx, sy, spx, spy, rec_lo, rec_hi, nlevel):
    """Reconstruct an image over several wavelet levels from transposed coefficients.

    Args:
        coeffs: Packed input with the two image axes reversed.
        image: Output with both dimensions even, also used for intermediate reconstructions.
        alpha: Scratch with the same shape as ``coeffs``. The input is preserved.
        cbuff: Scratch large enough for the largest level in image axis order.
        cbufft: Scratch with the axes of ``cbuff`` reversed.
        ix: Start and stop indices of first-axis details at each level.
        iy: Start and stop indices of second-axis details at each level.
        sx: First-axis coefficient counts per level and orientation.
        sy: Second-axis coefficient counts per level and orientation.
        spx: First-axis reconstruction lengths per level.
        spy: Second-axis reconstruction lengths per level.
        rec_lo: Low-pass synthesis filter.
        rec_hi: High-pass synthesis filter.
        nlevel: Number of wavelet levels.
    """
    nx, ny = image.shape
    alpha[...] = coeffs  # to avoid overwriting coeffs
    for i in range(nlevel - 1, -1, -1):
        nax = sx[i]
        nay = sy[i]

        highx = ix[i, 1]
        lowx = highx - 2 * nax
        highy = iy[i, 1]
        lowy = highy - 2 * nay

        nxo = spx[i]
        nyo = spy[i]

        if i < nlevel - 1:
            copyt(image[0:nax, 0:nay], alpha[lowy : lowy + nay, lowx : lowx + nax])

        idwt2d_level(
            alpha[lowy:highy, lowx:highx],
            image[0:nxo, 0:nyo],
            cbuff[0 : 2 * nax, 0 : 2 * nay],
            cbufft[0 : 2 * nay, 0 : 2 * nax],
            rec_lo,
            rec_hi,
        )


# ── No-copyt versions using polyphase axis-0 convolutions ─────────────
#
# These eliminate ALL copyt transpositions by performing axis-0
# convolutions directly via the polyphase decomposition from
# pfb_imaging.wavelets.convolutions.


@numba.njit(nogil=True, cache=True, parallel=True)
def dwt2d_level_nocopyt(image, coeffs, cbuff, dec_lo, dec_hi):
    """Analyse one wavelet level in image axis order.

    Args:
        image: Input plane of shape ``(nx, ny)``.
        coeffs: Output of shape ``(2 * sx, 2 * sy)``.
        cbuff: Scratch of shape ``(nx, 2 * sy)``.
        dec_lo: Low-pass analysis filter.
        dec_hi: High-pass analysis filter.
    """
    nx = image.shape[0]
    nax, nay = coeffs.shape
    sx = nax // 2
    sy = nay // 2

    # Phase 1: downsample-convolve along axis 1 (contiguous rows)
    for i in numba.prange(nx):
        downsampling_convolution(image[i, :], cbuff[i, 0:sy], dec_lo, 2)
        downsampling_convolution(image[i, :], cbuff[i, sy:nay], dec_hi, 2)

    # Phase 2: downsample-convolve along axis 0 via polyphase
    # Y0 = lo_x rows (LL|LH), Y1 = hi_x rows (HL|HH)
    conv_downsample_axis0_polyphase_pair(cbuff, dec_lo, dec_hi, coeffs[0:sx, :], coeffs[sx:nax, :])


@numba.njit(nogil=True, cache=True)
def dwt2d_nocopyt(image, coeffs, cbuff, ix, iy, sx, sy, dec_lo, dec_hi, nlevel):
    """Analyse an image over several wavelet levels in image axis order.

    Args:
        image: Input plane of shape ``(nx, ny)``.
        coeffs: Zero-initialised output in image axis order.
        cbuff: Scratch with room for all image rows and twice the largest ``sy``.
        ix: Start and stop indices of first-axis details at each level.
        iy: Start and stop indices of second-axis details at each level.
        sx: First-axis coefficient counts per level and orientation.
        sy: Second-axis coefficient counts per level and orientation.
        dec_lo: Low-pass analysis filter.
        dec_hi: High-pass analysis filter.
        nlevel: Number of wavelet levels.
    """
    approx_in = image
    for i in range(nlevel):
        nax = 2 * sx[i]
        nay = 2 * sy[i]
        highx = ix[i, 1]
        lowx = highx - nax
        highy = iy[i, 1]
        lowy = highy - nay
        nx_in = approx_in.shape[0]
        dwt2d_level_nocopyt(
            approx_in,
            coeffs[lowx:highx, lowy:highy],
            cbuff[0:nx_in, 0:nay],
            dec_lo,
            dec_hi,
        )
        # LL subband is at top-left of the block — use directly as
        # input for the next level (view, no copy or transpose)
        approx_in = coeffs[lowx : lowx + sx[i], lowy : lowy + sy[i]]


@numba.njit(nogil=True, cache=True, parallel=True)
def idwt2d_level_nocopyt(coeffs, image, cbuff, rec_lo, rec_hi):
    """Reconstruct one wavelet level in image axis order.

    Args:
        coeffs: Packed input of shape ``(2 * sx, 2 * sy)``.
        image: Output of shape ``(nx, ny)`` with both dimensions even.
        cbuff: Scratch of shape ``(nx, 2 * sy)``.
        rec_lo: Low-pass synthesis filter.
        rec_hi: High-pass synthesis filter.
    """
    nax, nay = coeffs.shape
    nx, ny = image.shape
    sx = nax // 2
    sy = nay // 2

    _check_synthesis_shape(image, sx, sy, rec_lo.size)

    # Phase 1: upsample+convolve along axis 0 via polyphase
    # X0 = lo_x rows (LL|LH), X1 = hi_x rows (HL|HH)
    conv_upsample_axis0_polyphase_pair(coeffs[0:sx, :], coeffs[sx:nax, :], rec_lo, rec_hi, cbuff)

    # Phase 2: upsample+convolve along axis 1 (contiguous rows)
    for i in numba.prange(nx):
        upsampling_convolution_valid_sf_set(cbuff[i, 0:sy], rec_lo, image[i, :])
        upsampling_convolution_valid_sf(cbuff[i, sy:nay], rec_hi, image[i, :])


@numba.njit(nogil=True, cache=True)
def idwt2d_nocopyt(coeffs, image, alpha, cbuff, ix, iy, sx, sy, spx, spy, rec_lo, rec_hi, nlevel):
    """Reconstruct an image over several wavelet levels in image axis order.

    Args:
        coeffs: Packed input in image axis order.
        image: Output with both dimensions even, also used for intermediate reconstructions.
        alpha: Scratch with the same shape as ``coeffs``. The input is preserved.
        cbuff: Scratch with room for all image rows and twice the largest ``sy``.
        ix: Start and stop indices of first-axis details at each level.
        iy: Start and stop indices of second-axis details at each level.
        sx: First-axis coefficient counts per level and orientation.
        sy: Second-axis coefficient counts per level and orientation.
        spx: First-axis reconstruction lengths per level.
        spy: Second-axis reconstruction lengths per level.
        rec_lo: Low-pass synthesis filter.
        rec_hi: High-pass synthesis filter.
        nlevel: Number of wavelet levels.
    """
    alpha[...] = coeffs
    idwt2d_nocopyt_inplace(alpha, image, cbuff, ix, iy, sx, sy, spx, spy, rec_lo, rec_hi, nlevel)


@numba.njit(nogil=True, cache=True)
def idwt2d_nocopyt_inplace(alpha, image, cbuff, ix, iy, sx, sy, spx, spy, rec_lo, rec_hi, nlevel):
    """Reconstruct an image over several wavelet levels in image axis order.

    Args:
        alpha: Writable coefficients from ``dwt2d_nocopyt``. Reconstruction overwrites approximation blocks.
        image: Output with both dimensions even, also used for intermediate reconstructions.
        cbuff: Scratch with room for all image rows and twice the largest ``sy``.
        ix: Start and stop indices of first-axis details at each level.
        iy: Start and stop indices of second-axis details at each level.
        sx: First-axis coefficient counts per level and orientation.
        sy: Second-axis coefficient counts per level and orientation.
        spx: First-axis reconstruction lengths per level.
        spy: Second-axis reconstruction lengths per level.
        rec_lo: Low-pass synthesis filter.
        rec_hi: High-pass synthesis filter.
        nlevel: Number of wavelet levels.
    """
    for i in range(nlevel - 1, -1, -1):
        nax = sx[i]
        nay = sy[i]
        highx = ix[i, 1]
        lowx = highx - 2 * nax
        highy = iy[i, 1]
        lowy = highy - 2 * nay
        nxo = spx[i]
        nyo = spy[i]

        if i < nlevel - 1:
            # Copy inner reconstruction into LL slot (plain copy, no transpose)
            alpha[lowx : lowx + nax, lowy : lowy + nay] = image[0:nax, 0:nay]

        idwt2d_level_nocopyt(
            alpha[lowx : lowx + 2 * nax, lowy : lowy + 2 * nay],
            image[0:nxo, 0:nyo],
            cbuff[0:nxo, 0 : 2 * nay],
            rec_lo,
            rec_hi,
        )
