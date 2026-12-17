"""Convolve individual image planes with a PSF in Fourier space."""

from functools import partial

import jax
import jax.numpy as jnp
from ducc0.fft import c2r, r2c


def psf_convolve_slice(
    xpad,  # preallocated array to store padded image
    xhat,  # preallocated array to store FTd image
    xout,  # preallocated array to store output image
    psfhat,
    lastsize,
    x,  # input image, not overwritten
    nthreads=1,
):
    """Convolve one image with a PSF using reusable FFT buffers.

    Args:
        xpad: Real scratch array on the padded PSF grid.
        xhat: Complex scratch array for its real FFT.
        xout: Output buffer with the image shape.
        psfhat: Fourier transform of the PSF in real FFT layout.
        lastsize: Final axis length of the padded real grid.
        x: Input image plane.
        nthreads: Number of FFT threads.

    Returns:
        The cropped convolution in ``xout``. Both scratch arrays are overwritten.
    """
    nx, ny = x.shape
    xpad[...] = 0.0
    xpad[0:nx, 0:ny] = x
    r2c(xpad, axes=(0, 1), nthreads=nthreads, forward=True, inorm=0, out=xhat)
    xhat *= psfhat
    c2r(
        xhat,
        axes=(0, 1),
        forward=False,
        out=xpad,
        lastsize=lastsize,
        inorm=2,
        nthreads=nthreads,
        allow_overwriting_input=True,
    )
    xout[...] = xpad[0:nx, 0:ny]
    return xout


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def psf_convolve_slice_jax(nx, ny, nx_psf, ny_psf, psfhat, x):
    """Convolve a JAX image with a fixed PSF.

    Args:
        nx: First image dimension in pixels.
        ny: Second image dimension in pixels.
        nx_psf: First padded dimension in pixels.
        ny_psf: Second padded dimension in pixels.
        psfhat: PSF transform in real FFT layout, held fixed during differentiation.
        x: Input image plane.

    Returns:
        The convolution cropped to the image shape.
    """
    psfh = jax.lax.stop_gradient(psfhat)
    xhat = jnp.fft.rfft2(x, s=(nx_psf, ny_psf), norm="backward")
    xout = jnp.fft.irfft2(xhat * psfh, s=(nx_psf, ny_psf), norm="backward")[0:nx, 0:ny]
    return xout
