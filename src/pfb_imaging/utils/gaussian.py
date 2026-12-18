"""Fit elliptical Gaussians to PSFs and change image resolution.

Each Gaussian is a triple of major and minor full widths at half maximum
(FWHM) and a position angle in radians, counterclockwise from positive Y.
Use the same length unit for both widths and the coordinate grids.
"""

import jax
import jax.numpy as jnp
import numpy as np
from ducc0.fft import c2r, good_size, r2c
from jax import value_and_grad
from numpy.fft import fftshift, ifftshift
from numpy.typing import ArrayLike
from scipy.optimize import fmin_l_bfgs_b
from skimage.morphology import label

from pfb_imaging.utils import logging as pfb_logging

log = pfb_logging.get_logger("MISC")


def _get_padding_info(size: int, pfrac: float) -> tuple[tuple[int, int], slice]:
    """Return the FFT padding and the slice restoring the original axis."""
    extra = good_size(size + int(pfrac * size), True) - size
    left = extra // 2
    return (left, extra - left), slice(left, left + size)


def gauss_cov(gausspar: ArrayLike) -> np.ndarray:
    """Convert an elliptical Gaussian to a spatial covariance matrix.

    Args:
        gausspar (:data:`~numpy.typing.ArrayLike`): Major and minor FWHM in grid units, followed by the
            position angle in radians counterclockwise from positive Y.

    Returns:
        A symmetric 2 by 2 matrix in X, Y order and squared grid units.
    """
    smaj, smin, pa = gausspar
    fwhm_conv = 2 * np.sqrt(2 * np.log(2))
    rmat = np.array([[-np.sin(pa), -np.cos(pa)], [np.cos(pa), -np.sin(pa)]])
    sigmas = np.diag([(smaj / fwhm_conv) ** 2, (smin / fwhm_conv) ** 2])
    return rmat @ sigmas @ rmat.T


def _gauss_ratio_hat(
    gausspari: ArrayLike, gaussparf: ArrayLike, shape: tuple[int, int], dx: float, dy: float, normalise: bool
) -> np.ndarray:
    """Transform of the kernel taking resolution gausspari to gaussparf.

    The ratio of two Gaussian transforms is itself a Gaussian, so it is written
    down rather than obtained by dividing two sampled kernels' FFTs:

        Kf(k) / Ki(k) = sqrt(|Sf| / |Si|) exp(-2 pi^2 k^T (Sf - Si) k)

    That division is the failure mode of issue #312. A sampled Gaussian's DFT
    sinks into round-off well before Nyquist, so beyond some |k| the quotient is
    noise over noise -- unbounded, since nothing masks it -- and the resulting
    ringing displaces sources. Widening gaussian2d's support fixes the
    truncation half of that, but not the round-off half, which grows with
    --super-resolution-factor. Evaluating the ratio directly has neither
    problem, conserves flux exactly, and costs two FFTs less per plane.

    Args:
        gausspari: (emaj, emin, pa) initial resolution, FWHM in grid units.
        gaussparf: (emaj, emin, pa) target resolution, FWHM in grid units.
        shape: (nx, ny) real-space shape of the padded grid.
        dx: Grid spacing along the first axis, in the units of gausspar.
        dy: Grid spacing along the second axis, in the units of gausspar.
        normalise: Match norm_kernel=True, where both kernels carry unit volume
            and the ratio therefore has unit DC gain.

    Returns:
        (nx, ny // 2 + 1) real array matching the layout of an r2c transform of
        the padded grid.

    Raises:
        ValueError: If gaussparf is not at least as wide as gausspari in every
            direction. The operation is then a deconvolution, which this
            amplifies without bound rather than performing.
    """
    covi = gauss_cov(gausspari)
    covf = gauss_cov(gaussparf)
    dcov = covf - covi
    # a positive semi-definite difference is exactly the condition for the
    # ratio to be a convolution rather than a deconvolution. A rotation between
    # the two position angles can make it indefinite even when both axes grow.
    evals = np.linalg.eigvalsh(dcov)
    tol = 1e-8 * max(np.trace(covi), np.trace(covf))
    if evals.min() < -tol:
        raise ValueError(
            f"Cannot convolve from {tuple(np.asarray(gausspari, dtype=float))} to "
            f"{tuple(np.asarray(gaussparf, dtype=float))}: the target resolution is sharper than the "
            f"initial one along some direction (smallest eigenvalue of the covariance difference is "
            f"{evals.min():.3e}). This is a deconvolution, not a convolution."
        )
    nx, ny = shape
    kx = np.fft.fftfreq(nx, d=dx)[:, None]
    ky = np.fft.rfftfreq(ny, d=dy)[None, :]
    quad = dcov[0, 0] * kx**2 + 2 * dcov[0, 1] * kx * ky + dcov[1, 1] * ky**2
    amp = 1.0 if normalise else np.sqrt(np.linalg.det(covf) / np.linalg.det(covi))
    return amp * np.exp(-2 * np.pi**2 * quad)


def convolve2gaussres(
    image: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    gaussparf: ArrayLike,
    nthreads: int = 1,
    gausspari: ArrayLike | None = None,
    pfrac: float = 0.5,
    norm_kernel: bool = False,
    yx_order: bool = False,
) -> np.ndarray:
    """Convolve image planes to a Gaussian resolution.

    For a component image, the convolution uses a sampled Gaussian. For an
    already restored image, provide its initial resolution to apply the
    analytic ratio of Gaussian transforms. The target must be at least as
    wide as the initial Gaussian in every direction.

    Args:
        image: Real image cube in ``(plane, X, Y)`` order by default.
        xx: Centred X coordinates from ``np.meshgrid(x, y, indexing="ij")``.
        yy: Matching Y coordinates. Both grids stay in X, Y order even
            when the image uses Y, X order.
        gaussparf (:data:`~numpy.typing.ArrayLike`): Target major and minor FWHM in grid units, then position
            angle in radians. Supply one triple or one per plane.
        nthreads: Threads for the Fourier transforms.
        gausspari (:data:`~numpy.typing.ArrayLike` or None): Initial resolution in the same format as the target.
            Omit for an unconvolved component image.
        pfrac: Fraction of each axis to add as zero padding, split across
            both ends and rounded to an efficient FFT size. Without padding,
            the convolution wraps around the image edges.
        norm_kernel: Use a unit-sum kernel or unit DC gain for a resolution
            change. By default the Gaussians have unit peak.
        yx_order: Use ``(plane, Y, X)`` input and output as in FITS.

    Returns:
        Convolved image with the original shape and axis order.

    Raises:
        ValueError: If the initial resolution count differs from the plane
            count, the target requires sharpening or the grid spacing is
            zero when changing resolution.
        AssertionError: If the target resolution count differs from the plane count.
    """
    if yx_order:
        image = image.transpose(0, 2, 1)
    nband, nx, ny = image.shape
    if gausspari is not None and np.ndim(gausspari) > 1 and np.shape(gausspari)[0] != nband:
        raise ValueError("gausspari must be of length nband")
    xpad, unpad_x = _get_padding_info(nx, pfrac)
    ypad, unpad_y = _get_padding_info(ny, pfrac)
    ax = (1, 2)  # axes over which to perform fft
    image = np.pad(image, ((0, 0), xpad, ypad), mode="constant")
    imhat = r2c(ifftshift(image, axes=ax), axes=ax, forward=True, nthreads=nthreads, inorm=0)

    if np.ndim(gaussparf) > 1:
        assert np.shape(gaussparf)[0] == nband

    if gausspari is None:

        def kernel_hat(params: ArrayLike) -> np.ndarray:
            kernel = gaussian2d(xx, yy, params, normalise=norm_kernel)
            padded = np.pad(kernel, (xpad, ypad), mode="constant")
            return r2c(ifftshift(padded), axes=(0, 1), forward=True, nthreads=nthreads, inorm=0)

        if np.ndim(gaussparf) == 1:
            imhat *= kernel_hat(gaussparf)
        else:
            for b in range(nband):
                imhat[b] *= kernel_hat(gaussparf[b])
    else:
        # resolution change: use the closed-form ratio of the two transforms
        # rather than dividing sampled kernels (issue #312, _gauss_ratio_hat)
        gausspari = np.asarray(gausspari)
        shape = image.shape[1:]
        # gausspar is in the units of the grids, so the frequency axes need
        # their spacing; every caller passes pixels, but do not assume it
        xs, ys = np.squeeze(xx), np.squeeze(yy)
        dx = float(xs[1, 0] - xs[0, 0]) if xs.ndim == 2 and nx > 1 else 1.0
        dy = float(ys[0, 1] - ys[0, 0]) if ys.ndim == 2 and ny > 1 else 1.0
        if dx == 0.0 or dy == 0.0:
            # np.meshgrid's default indexing="xy" transposes the grids, which
            # makes both differences zero and every frequency infinite. Say so:
            # the resulting all-NaN image is otherwise silent.
            raise ValueError(
                f"xx/yy must be (X, Y)-ordered grids, i.e. np.meshgrid(x, y, indexing='ij'); "
                f"the inferred grid spacing is ({dx}, {dy})"
            )
        for b in range(nband):
            gpi = gausspari if gausspari.ndim == 1 else gausspari[b]
            gpf = gaussparf if np.ndim(gaussparf) == 1 else gaussparf[b]
            imhat[b] *= _gauss_ratio_hat(gpi, gpf, shape, dx=dx, dy=dy, normalise=norm_kernel)

    image = fftshift(c2r(imhat, axes=ax, forward=False, lastsize=image.shape[-1], inorm=2, nthreads=nthreads), axes=ax)[
        :, unpad_x, unpad_y
    ]

    if yx_order:
        image = image.transpose(0, 2, 1)

    return image


def gaussian2d(
    xin: np.ndarray,
    yin: np.ndarray,
    gausspar: ArrayLike = (1.0, 1.0, 0.0),
    normalise: bool = True,
    nfwhm: float = 5,
) -> np.ndarray:
    """Sample an elliptical Gaussian centred at the coordinate origin.

    Args:
        xin: Two-dimensional grid of X coordinates.
        yin: Matching grid of Y coordinates.
        gausspar (:data:`~numpy.typing.ArrayLike`): Major and minor FWHM in grid units, followed by the
            position angle in radians counterclockwise from positive Y.
        normalise: Scale samples to sum to one. Otherwise the Gaussian
            has unit amplitude at the origin.
        nfwhm: Radius of the sampling disc in major-axis FWHMs. The default
            extends to about 11.8 standard deviations to limit spectral ripple.

    Returns:
        A contiguous float64 array with the shape of the coordinate grids
        and zeros outside the sampling disc.
    """
    smaj, smin, pa = gausspar
    fwhm_conv = 2 * np.sqrt(2 * np.log(2))
    amat = np.array([[1.0 / smaj**2, 0], [0, 1.0 / smin**2]])
    # FITS position angles rotate the major axis from +Y towards -X.
    rmat = np.array([[-np.sin(pa), -np.cos(pa)], [np.cos(pa), -np.sin(pa)]])
    amat = np.dot(np.dot(rmat, amat), rmat.T)
    sout = xin.shape
    # only compute the result out to nfwhm major-axis FWHMs (see the docstring)
    extent = (nfwhm * smaj) ** 2
    xflat = xin.squeeze()
    yflat = yin.squeeze()
    idx, idy = np.where(xflat**2 + yflat**2 <= extent)
    x = np.array([xflat[idx, idy].ravel(), yflat[idx, idy].ravel()])
    rmat = np.einsum("nb,bc,cn->n", x.T, amat, x)
    # adjust for the fact that gausspar corresponds to FWHM
    tmp = np.exp(-0.5 * fwhm_conv**2 * rmat)
    gausskern = np.zeros(xflat.shape, dtype=np.float64)
    gausskern[idx, idy] = tmp

    if normalise:
        gausskern /= np.sum(gausskern)
    return np.ascontiguousarray(gausskern.reshape(sout), dtype=np.float64)


@jax.jit
def _psf_errorsq(x: jax.Array, data: jax.Array, xy: jax.Array) -> jax.Array:
    """Compute the squared residual norm of a unit-peak Gaussian fit."""
    emaj, emin, pa = x
    amat = jnp.array([[1.0 / emaj**2, 0], [0, 1.0 / emin**2]])

    # FITS position angles rotate the major axis from +Y towards -X.
    rmat = jnp.array([[-jnp.sin(pa), -jnp.cos(pa)], [jnp.cos(pa), -jnp.sin(pa)]])
    bmat = jnp.dot(jnp.dot(rmat, amat), rmat.T)
    qvec = jnp.einsum("nb,bc,cn->n", xy.T, bmat, xy)
    fwhm_conv = 2 * jnp.sqrt(2 * jnp.log(2))
    model = jnp.exp(-0.5 * fwhm_conv**2 * qvec)
    res = data - model
    return jnp.vdot(res, res)


def fitcleanbeam(
    psf: np.ndarray, level: float = 0.5, pixsize: float = 1.0, nsigma: float = 10.0, yx_order: bool = False
) -> np.ndarray:
    """Fit a restoring Gaussian to the central lobe of each PSF.

    The connected region above the threshold seeds the ellipse. The fit
    minimizes squared residuals within a disc around the image centre.

    Args:
        psf: Centred PSFs in ``(band, X, Y)`` order by default. Each nonzero
            plane is normalized by its peak before fitting.
        level: Fraction of the peak used to identify the central lobe.
        pixsize: Pixel size in the desired unit for the fitted widths.
        nsigma: Fit radius in estimated major-axis standard deviations.
        yx_order: Interpret the input as ``(band, Y, X)`` as in FITS.

    Returns:
        An array of shape ``(nband, 3)`` containing major and minor FWHM in
        units of ``pixsize`` and position angle in radians counterclockwise
        from positive Y. The fit bounds the angle between zero and π.
        Swapping reversed axes adds π/2 without wrapping the result.
        An all-zero plane yields three NaNs.
    """
    if yx_order:
        psf = psf.transpose(0, 2, 1)
    nband, nx, ny = psf.shape
    fwhm_conv = 2 * np.sqrt(2 * np.log(2))

    gausspars = []
    for v in range(nband):
        # make sure psf is normalised
        if not psf[v].any():
            gausspars.append([np.nan, np.nan, np.nan])
            continue
        peak = psf[v].max()

        # Work on a centred window instead of the whole grid: every temporary
        # below would otherwise be grid-sized (~7 PSF copies, #339). The window
        # doubles until it holds the whole main lobe and the full nsigma fit
        # disc, so the fit sees exactly the points the full grid would give,
        # in the same order; it falls back to the full grid when it must.
        hw = 64
        while True:
            x0, x1 = max(nx // 2 - hw, 0), min(nx // 2 + hw, nx)
            y0, y1 = max(ny // 2 - hw, 0), min(ny // 2 + hw, ny)
            full = x0 == 0 and y0 == 0 and x1 == nx and y1 == ny
            # pixel coordinates of the window (full-grid offsets from centre)
            xx, yy = np.meshgrid(-(nx // 2) + np.arange(x0, x1), -(ny // 2) + np.arange(y0, y1), indexing="ij")
            psfv = psf[v, x0:x1, y0:y1] / peak

            # find regions where psf is above level
            mask = np.where(psfv > level, 1.0, 0)

            # label all islands and find center
            islands = label(mask)
            ncenter = islands[nx // 2 - x0, ny // 2 - y0]
            lobe = islands == ncenter

            # get extent of main lobe
            x = xx[lobe]
            y = yy[lobe]

            # initial guess for pa via weighted second moments
            psftmp = psfv[lobe]
            wsum = psftmp.sum()
            dx = x - np.sum(psftmp * x) / wsum
            dy = y - np.sum(psftmp * y) / wsum
            mxx = np.sum(psftmp * dx**2) / wsum
            myy = np.sum(psftmp * dy**2) / wsum
            mxy = np.sum(psftmp * dx * dy) / wsum
            pa0 = np.pi / 2 + 0.5 * np.arctan2(2 * mxy, mxx - myy)
            # ensure pa is in (0, pi)
            pa0 = float(np.clip(pa0, 0.0, np.pi))

            # rotate main lobe coordinates to estimate axis extents.
            # PA is anticlockwise from the positive y-axis so the major axis
            # is at angle (pi/2 + pa0) from the positive x-axis. Rotating
            # by -(pi/2 + pa0) aligns the major axis with the x-axis.
            t = np.pi / 2 + pa0
            ct, st = np.cos(t), np.sin(t)
            dx_rot = ct * dx + st * dy
            dy_rot = -st * dx + ct * dy
            # bounding box in the rotated frame gives FWHM estimates
            emaj0 = np.maximum(dx_rot.max() - dx_rot.min(), 1.0)
            emin0 = np.maximum(dy_rot.max() - dy_rot.min(), 1.0)

            # the fit region extends nsigma standard deviations from the
            # center; the main lobe above level extends to ~FWHM/2, so use
            # emaj0 as a proxy for the FWHM of the major axis
            sigma_est = emaj0 / fwhm_conv
            if full:
                break
            # a window edge that is not a grid edge must not cut the main lobe
            # (a cut lobe would be a different island) or the fit disc (whose
            # pixels satisfy |x|, |y| < nsigma * sigma_est <= hw). A centre
            # below level (ncenter == 0, the background) only the full grid
            # reproduces.
            cut = (
                (x0 > 0 and lobe[0].any())
                or (x1 < nx and lobe[-1].any())
                or (y0 > 0 and lobe[:, 0].any())
                or (y1 < ny and lobe[:, -1].any())
            )
            if ncenter != 0 and not cut and nsigma * sigma_est <= hw:
                break
            hw *= 2

        # select psf in fit region out to nsigma standard deviations
        idxs = xx**2 + yy**2 < (nsigma * sigma_est) ** 2
        psfv = psfv[idxs]
        x = xx[idxs]
        y = yy[idxs]
        xy = np.vstack((x, y))
        dfunc = value_and_grad(_psf_errorsq)
        p, f, d = fmin_l_bfgs_b(
            dfunc,
            np.array((emaj0, emin0, pa0)),
            args=(psfv, xy),
            bounds=((0, None), (0, None), (0, np.pi)),
            factr=1e7,
        )
        if d["warnflag"] != 0:
            log.warning(f"Clean beam fit did not converge cleanly: {d['task']}")

        if p[0] >= p[1]:  # major and minor axes correct
            emaj = p[0]
            emin = p[1]
            pa = p[2]
        else:
            # Optimiser converged with the axes in reversed order: un-swap and
            # rotate the PA by 90 deg. This is an expected, correctly-handled
            # outcome (not an error) — for a marginally-resolved beam the level
            # 0.5 main lobe spans ~1 px, the bounding-box emaj0/emin0 seed
            # collapses to the 1 px floor (circular, no preferred major axis),
            # and l_bfgs_b lands on either axis with equal likelihood. The swap
            # recovers the correct emaj >= emin every time, so we do not warn.
            emaj = p[1]
            emin = p[0]
            pa = p[2] + np.pi / 2

        gausspars.append([emaj * pixsize, emin * pixsize, pa])

    return np.array(gausspars)
