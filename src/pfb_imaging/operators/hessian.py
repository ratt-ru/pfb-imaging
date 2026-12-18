"""Apply visibility-space Hessians and their PSF-convolution approximations.

Use :class:`HessianTree` for a single output image and :class:`HessTreeRay`
for a cube with optional frequency coupling. Both reuse the PSFs and beams
stored by the imager.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from ducc0.fft import c2c, c2r, r2c
from ducc0.misc import empty_noncritical
from ducc0.wgridder.experimental import dirty2vis, vis2dirty
from numba import njit, prange

from pfb_imaging.operators.gauss import eta_freq_mul
from pfb_imaging.opt.pcg import cg_inplace, log_cg_summary
from pfb_imaging.opt.pcg import pcg_numba as pcg
from pfb_imaging.utils import inplace


def hessian_slice(
    x,
    xout=None,
    uvw=None,
    weight=None,
    vis_mask=None,
    freq=None,
    beam=None,
    cell=None,
    x0=0.0,
    y0=0.0,
    flip_u=False,
    flip_v=True,
    flip_w=False,
    do_wgridding=True,
    epsilon=1e-7,
    double_accum=True,
    nthreads=1,
    eta=None,
    wsum=None,
):
    """Apply the weighted visibility-space normal operator to one image.

    Use consistent offsets and signs from
    :func:`pfb_imaging.operators.gridder.wgridder_conventions` for both transforms.

    Args:
        x: Input plane in ducc's X, Y order.
        xout: Optional result buffer. An all-zero input bypasses this buffer.
        uvw: Baseline coordinates in metres, one triple per row.
        weight: Visibility weights in row, channel order.
        vis_mask: Unsigned byte mask, nonzero for valid samples.
        freq: Channel frequencies in Hz.
        beam: Optional beam applied before prediction and after gridding.
        cell: Pixel size in radians.
        x0: Gridder X centre offset.
        y0: Gridder Y centre offset.
        flip_u: Reverse U.
        flip_v: Reverse V.
        flip_w: Reverse W.
        do_wgridding: Include the non-coplanar baseline correction.
        epsilon: Requested relative gridder accuracy.
        double_accum: Accumulate gridded values in double precision.
        nthreads: Number of gridder threads.
        eta: Optional diagonal regularisation.
        wsum: Optional divisor for the gridded image before regularisation.

    Returns:
        The regularised result in the input image order.
    """
    if not x.any():
        return np.zeros_like(x)
    nx, ny = x.shape
    mvis = dirty2vis(
        uvw=uvw,
        freq=freq,
        mask=vis_mask,
        dirty=x if beam is None else x * beam,
        pixsize_x=cell,
        pixsize_y=cell,
        center_x=x0,
        center_y=y0,
        flip_u=flip_u,
        flip_v=flip_v,
        flip_w=flip_w,
        epsilon=epsilon,
        nthreads=nthreads,
        do_wgridding=do_wgridding,
        divide_by_n=False,
    )

    convim = vis2dirty(
        uvw=uvw,
        freq=freq,
        vis=mvis,
        wgt=weight,
        mask=vis_mask,
        dirty=xout,  # return in case xout is None
        npix_x=nx,
        npix_y=ny,
        pixsize_x=cell,
        pixsize_y=cell,
        center_x=x0,
        center_y=y0,
        flip_u=flip_u,
        flip_v=flip_v,
        flip_w=flip_w,
        epsilon=epsilon,
        nthreads=nthreads,
        do_wgridding=do_wgridding,
        double_precision_accumulation=double_accum,
        divide_by_n=False,
    )

    if wsum is not None:
        convim /= wsum

    if beam is not None:
        convim *= beam

    if eta is not None:
        convim += eta * x

    return convim


def hessian_psf_slice(
    x,  # input image, not overwritten
    xpad=None,  # preallocated array to store padded image
    xhat=None,  # preallocated array to store FTd image
    xout=None,  # preallocated array to store output image
    abspsf=None,
    beam=None,
    lastsize=None,
    nthreads=1,
    eta=None,
):
    """Apply a beam-weighted PSF convolution with diagonal regularisation.

    Args:
        x: Input image plane.
        xpad: Real scratch array on the padded PSF grid.
        xhat: Complex scratch array for its real FFT.
        xout: Output buffer with the image shape.
        abspsf: Magnitude of the PSF transform in real FFT layout.
        beam: Optional beam applied on both sides of the convolution.
        lastsize: Final axis length of the padded real grid.
        nthreads: Number of FFT threads.
        eta: Optional scalar coefficient multiplying the input image.

    Returns:
        The transformed image in ``xout``.
    """
    nx, ny = x.shape
    xpad.fill(0.0)
    if beam is None:
        np.copyto(xpad[0:nx, 0:ny], x)
    else:
        xpad[0:nx, 0:ny] = x * beam
    r2c(xpad, axes=(0, 1), nthreads=nthreads, forward=True, inorm=0, out=xhat)
    xhat *= abspsf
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
    np.copyto(xout, xpad[0:nx, 0:ny])

    if beam is not None:
        xout *= beam

    if eta:
        xout += x * eta

    return xout


def hess_direct_slice(
    x,  # input image, not overwritten
    xpad=None,  # preallocated array to store padded image
    xhat=None,  # preallocated array to store FTd image
    xout=None,  # preallocated array to store output image
    abspsf=None,
    taperxy=None,
    lastsize=None,
    nthreads=1,
    eta=1,
    mode="forward",
):
    """Apply a tapered Fourier multiplier or its reciprocal.

    Args:
        x: Input image plane.
        xpad: Real scratch array on the padded PSF grid.
        xhat: Complex scratch array for its real FFT.
        xout: Output buffer with the image shape.
        abspsf: Magnitude of the PSF transform in real FFT layout.
        taperxy: Image taper applied before and after the transforms.
        lastsize: Final axis length of the padded real grid.
        nthreads: Number of FFT threads.
        eta: Regularisation in the same units as the PSF transform.
        mode: ``forward`` multiplies by ``abspsf + eta``. Any other value divides.

    Returns:
        The transformed image in ``xout``.
    """
    nx, ny = x.shape
    xpad.fill(0.0)
    xpad[0:nx, 0:ny] = x * taperxy
    r2c(xpad, out=xhat, axes=(0, 1), forward=True, inorm=0, nthreads=nthreads)
    if mode == "forward":
        xhat *= abspsf + eta
    else:
        xhat /= abspsf + eta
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
    np.copyto(xout, xpad[0:nx, 0:ny])
    xout *= taperxy
    return xout


def _edge_taper(shape: tuple[int, int], taper_width: int) -> np.ndarray:
    """Return the separable cosine taper used by the direct inverse."""
    tapers1d = ()
    for npix in shape:
        taper = np.ones(npix)
        taper[:taper_width] = 0.5 * (1 + np.cos(np.linspace(1.1 * np.pi, 2 * np.pi, taper_width)))
        taper[-taper_width:] = 0.5 * (1 + np.cos(np.linspace(0, 0.9 * np.pi, taper_width)))
        tapers1d += (taper,)
    return np.outer(*tapers1d)


class HessPSF(object):
    """Apply a PSF-convolution Hessian or its approximate inverse per band.

    The direct inverse tapers each image before and after Fourier division.
    This also affects the default initial estimate for conjugate gradients.

    Args:
        nx: Image size along X in pixels.
        ny: Image size along Y in pixels.
        abspsf: Magnitudes of the PSF transforms, one real FFT grid per band.
        beam: Optional beam cube of shape ``(nband, nx, ny)``.
        eta: Scalar or per-band diagonal regularisation.
        nthreads: FFT thread count.
        cgtol: Conjugate gradient convergence tolerance.
        cgmaxit: Maximum conjugate gradient iterations.
        cgverbose: Logging level for conjugate gradients.
        cgrf: Iterations between progress reports.
        taper_width: Cosine taper width in pixels at each image edge.
            Use a positive width no larger than the shorter image axis.
        min_beam: Minimum beam value for correcting positive direct estimates.
    """

    def __init__(
        self,
        nx,
        ny,
        abspsf,
        beam=None,
        eta=1.0,
        nthreads=1,
        cgtol=1e-3,
        cgmaxit=300,
        cgverbose=2,
        cgrf=25,
        taper_width=32,
        min_beam=5e-3,
    ):
        self.nx = nx
        self.ny = ny
        self.abspsf = abspsf
        self.nband, self.nx_psf, self.nyo2 = abspsf.shape
        if beam is not None and not (beam == 1).all():
            assert self.nband == beam.shape[0]
            assert self.nx == beam.shape[1]
            assert self.ny == beam.shape[2]
            self.beam = beam
        else:
            # self.beam = None
            self.beam = (None,) * self.nband
        self.ny_psf = 2 * (self.nyo2 - 1)
        self.nx_pad = self.nx_psf - self.nx
        self.ny_pad = self.ny_psf - self.ny
        self.nthreads = nthreads
        if isinstance(eta, float):
            self.eta = np.tile(eta, self.nband)
        else:
            try:
                self.eta = np.array(eta)
                assert self.eta.size == self.nband
            except Exception as e:
                raise e

        # per band tmp arrays
        self.xhat = empty_noncritical((self.nx_psf, self.nyo2), dtype="c16")
        self.xpad = empty_noncritical((self.nx_psf, self.ny_psf), dtype="f8")
        self.xout = empty_noncritical((self.nband, self.nx, self.ny), dtype="f8")

        # conjugate gradient params
        self.cgtol = cgtol
        self.cgmaxit = cgmaxit
        self.cgverbose = cgverbose
        self.cgrf = cgrf

        # taper for direct mode
        self.taperxy = _edge_taper((nx, ny), taper_width)

        # for beam application in direct mode
        self.min_beam = min_beam

    def set_beam(self, beam):
        """Replace the beam used for each band.

        Args:
            beam: Array of shape ``(nband, nx, ny)``, retained by reference.

        Raises:
            AssertionError: If the cube shape differs from the operator geometry.
        """
        assert beam.shape == (self.nband, self.nx, self.ny)
        self.beam = beam

    def dot(self, x):
        """Apply the regularised PSF operator to each band.

        Args:
            x: Cube in band, X, Y order or a single plane for one band.

        Returns:
            The internal output cube. Copy it before another call reuses the buffer.

        Raises:
            ValueError: If the input has fewer than two or more than three axes.
            AssertionError: If the input shape differs from the operator geometry.
        """
        if len(x.shape) == 3:
            xtmp = x
        elif len(x.shape) == 2:
            xtmp = x[None, :, :]
        else:
            raise ValueError("Unsupported number of input dimensions")

        nband, nx, ny = xtmp.shape
        assert nband == self.nband
        assert nx == self.nx
        assert ny == self.ny

        for b in range(nband):
            self.xpad.fill(0.0)
            if self.beam[b] is None:
                np.copyto(self.xpad[0:nx, 0:ny], xtmp[b])
            else:
                self.xpad[0:nx, 0:ny] = xtmp[b] * self.beam[b]
            r2c(self.xpad, axes=(0, 1), nthreads=self.nthreads, forward=True, inorm=0, out=self.xhat)
            self.xhat *= self.abspsf[b]
            c2r(
                self.xhat,
                axes=(0, 1),
                forward=False,
                out=self.xpad,
                lastsize=self.ny_psf,
                inorm=2,
                nthreads=self.nthreads,
                allow_overwriting_input=True,
            )
            if self.beam[b] is None:
                np.copyto(self.xout[b], self.xpad[0:nx, 0:ny])
            else:
                self.xout[b] = self.xpad[0:nx, 0:ny] * self.beam[b]
        self.xout += xtmp * self.eta[:, None, None]
        return self.xout

    def hdot(self, x):
        # Hermitian operator
        """Apply the adjoint of the Hermitian PSF operator.

        Args:
            x: Cube in band, X, Y order or a single plane for one band.

        Returns:
            The same reusable output cube as :meth:`dot`.
        """
        return self.dot(x)

    def idot(self, x, mode="psf", x0=None, init_x0=True):
        """Approximate the inverse of the regularised operator.

        Args:
            x: Right-hand side in band, X, Y order or a single plane for one band.
            mode: ``psf`` runs conjugate gradients. ``direct`` uses tapered Fourier division.
            x0: Supplying a value disables the direct initial estimate. The current
                implementation then starts from zero and ignores the supplied values.
            init_x0: Initialize conjugate gradients by Fourier division if ``x0`` is absent.

        Returns:
            A new cube in band, X, Y order.

        Raises:
            ValueError: If the mode or number of input dimensions is unsupported.
            AssertionError: If the input shape differs from the operator geometry.
        """
        if len(x.shape) == 3:
            xtmp = x
        elif len(x.shape) == 2:
            xtmp = x[None, :, :]
        else:
            raise ValueError("Unsupported number of dimensions")

        nband, nx, ny = xtmp.shape
        assert nband == self.nband
        assert nx == self.nx
        assert ny == self.ny

        if x0 is None and init_x0:
            # initialise with direct estimate
            x0 = np.zeros_like(xtmp)
            for b in range(self.nband):
                x0[b] = hess_direct_slice(
                    xtmp[b],
                    xpad=self.xpad,
                    xhat=self.xhat,
                    xout=self.xout[b],
                    abspsf=self.abspsf[b],
                    taperxy=self.taperxy,
                    lastsize=self.ny_psf,
                    nthreads=self.nthreads,
                    eta=self.eta[b] * np.sqrt(nx * ny),
                    mode="backward",
                )
                if self.beam[b] is not None:
                    mask = (self.xout[b] > 0) & (self.beam[b] > self.min_beam)
                    self.xout[b, mask] /= self.beam[b, mask] ** 2
        else:
            x0 = np.zeros_like(xtmp)

        if mode == "direct":
            for b in range(self.nband):
                self.xout[b] = hess_direct_slice(
                    xtmp[b],
                    xpad=self.xpad,
                    xhat=self.xhat,
                    xout=self.xout[b],
                    abspsf=self.abspsf[b],
                    taperxy=self.taperxy,
                    lastsize=self.ny_psf,
                    nthreads=self.nthreads,
                    eta=self.eta[b] * np.sqrt(nx * ny),
                    mode="backward",
                )
                if self.beam[b] is not None:
                    mask = (self.xout[b] > 0) & (self.beam[b] > self.min_beam)
                    self.xout[b, mask] /= self.beam[b, mask] ** 2

        elif mode == "psf":
            for b in range(self.nband):
                hess = partial(
                    hessian_psf_slice,
                    xpad=self.xpad,
                    xhat=self.xhat,
                    xout=self.xout[b],
                    abspsf=self.abspsf[b],
                    beam=self.beam[b],
                    lastsize=self.ny_psf,
                    nthreads=self.nthreads,
                    eta=self.eta[b],
                )
                self.xout[b] = pcg(
                    hess,
                    xtmp[b],
                    x0=x0[b],
                    tol=self.cgtol,
                    maxit=self.cgmaxit,
                    minit=3,
                    verbosity=self.cgverbose,
                    report_freq=self.cgrf,
                    backtrack=False,
                    return_resid=False,
                )
        else:
            raise ValueError(f"Unknown mode {mode}")

        return self.xout.copy()


ETA_MODES = ("invbeam", "invbeam2", "radial", "radial-invbeam")


# D26 explains the profile anchors and D4 the weight normalisation.
def eta_profile(partitions, eta, mode, ny, nx, cap=1e2):
    """Build the diagonal regularisation profile for a PSF preconditioner.

    Raising the coefficient away from the centre damps updates where
    the PSF approximation is less reliable. This profile does not enter
    the exact residual. A solver using the prior in its gradient applies
    that contribution separately.

    The beam modes use the square root of the weighted mean squared beam,
    normalized to its peak per correlation. The radial term uses the
    image centre even when the tangent point is offset. Each factor is
    anchored at one at its reference point (beam peak or image centre),
    preserving the scale of ``eta`` across modes.

    Args:
        partitions: :class:`HessianTree` mappings containing beams and weight sums.
        eta: Baseline regularisation coefficient.
        mode: ``invbeam`` or ``invbeam2`` for the reciprocal effective beam
            or its square, ``radial`` for quadratic growth in units of the
            field half-widths, or ``radial-invbeam`` for the product of
            radial and inverse beam factors. Omit the profile with ``None``.
        ny: Image height in pixels.
        nx: Image width in pixels.
        cap: Maximum multiplier, also used to limit the inverse beam.

    Returns:
        The scalar ``eta`` for uniform regularisation, otherwise an array of
        shape ``(ncorr, ny, nx)`` with coefficients from ``eta`` to ``eta * cap``.

    Raises:
        ValueError: If the mode is unknown or a spatial profile has a cap below one.
    """
    if mode is None:
        return eta
    if mode not in ETA_MODES:
        raise ValueError(f"unknown eta_mode '{mode}'; choose from {ETA_MODES}")
    if cap < 1.0:
        raise ValueError(f"eta_cap must be >= 1 (got {cap}); the profile floor is eta itself")
    ncorr = partitions[0]["wsum"].size
    f = np.ones((ncorr, ny, nx))
    if "invbeam" in mode:
        # The mosaic response the operator actually carries is the wsum-weighted
        # mean of B_p^2: both M and H_exact apply the beam on BOTH sides (wiki
        # D23), so B^2 -- not the band node's first-power BEAM -- is what
        # multiplies the curvature.
        b2 = np.zeros((ncorr, ny, nx))
        wsum = np.zeros(ncorr)
        for p in partitions:
            b2 += p["wsum"][:, None, None] * p["beam"].astype(np.float64) ** 2
            wsum += p["wsum"]
        b2 /= wsum[:, None, None]
        b2 /= b2.max(axis=(1, 2), keepdims=True)  # peak 1 per correlation
        b = b2 if mode.endswith("2") else np.sqrt(b2)
        f *= np.clip(1.0 / np.maximum(b, 1.0 / cap), 1.0, cap)
    if mode.startswith("radial"):
        yy, xx = np.mgrid[0:ny, 0:nx]
        r2 = ((xx - nx / 2) / (nx / 2)) ** 2 + ((yy - ny / 2) / (ny / 2)) ** 2
        f *= 1.0 + (cap - 1.0) * r2[None]
    return eta * np.minimum(f, cap)


def freq_correlation(freq_out, length_scale):
    """Squared-exponential correlation matrix over the imaged band.

    Evaluated at the given frequencies, which need not be evenly spaced --
    ``freq_out`` is the wsum-weighted effective frequency and is data-dependent
    (wiki D28). The metric is linear in frequency with the length scale given as
    a fraction of the band span, so the knob reads directly ("correlated over
    half the band") and transfers between UHF and L-band runs. A log-frequency
    metric is the same thing to 4% over a full 2:1 band, so the extra
    parameterisation is not worth carrying.

    Args:
        freq_out: ``(nband,)`` band frequencies in Hz.
        length_scale: Correlation length as a fraction of the ``freq_out`` span.

    Returns:
        ``(nband, nband)`` unit-diagonal correlation matrix.
    """
    freq_out = np.asarray(freq_out, dtype=np.float64)
    span = float(freq_out.max() - freq_out.min())
    d = (freq_out[:, None] - freq_out[None, :]) / (length_scale * span)
    return np.exp(-0.5 * d**2)


def freq_precision(freq_out, length_scale, cap=10.0):
    """Normalised frequency precision for the preconditioner's GP prior (issue #307).

    Generalises ``--eta`` from a scalar to an ``nband x nband`` matrix: today's
    preconditioner carries ``K_nu^-1 = eta * I``, and this returns the ``C^-1_n``
    that replaces the identity. The prior enters ``M`` **only** -- it is absent
    from ``gridder.residual_from_partitions`` -- so the fixed point and the flux
    scale are untouched and it only reshapes each forward update (wiki D22/D26).

    The spectrum is normalised so ``eta`` is the precision on the **roughest
    frequency mode present** and smoother modes are damped up to ``cap`` times
    less. This is the "relax" convention: it makes the field-edge update *grow*
    along the frequency-smooth direction that borrows from bands where the beam
    is still open, which is the symptom issue #307 reports. Anchoring at the
    rough end (dividing by ``prec.max()``, not by ``cap``) is load-bearing:
    dividing by ``cap`` would make a white kernel return ``I/cap``, silently
    weakening ``eta`` everywhere instead of degrading to today's behaviour.

    Args:
        freq_out: ``(nband,)`` band frequencies in Hz.
        length_scale: Correlation length as a fraction of the band span, or None
            to disable the prior.
        cap: Ceiling on how far the smoothest mode may be relaxed. Bounds the
            drop in ``lambda_min(M)`` and hence the erosion of the stable gamma.

    Returns:
        ``(nband, nband)`` symmetric positive-definite matrix whose largest
        eigenvalue is exactly 1 and whose smallest is at least ``1/cap``, or
        None when the prior is disabled (no length scale, fewer than two bands,
        or every band at one frequency).

    Raises:
        ValueError: non-positive ``length_scale``, or ``cap < 1``.
    """
    if length_scale is None:
        return None
    if length_scale <= 0.0:
        raise ValueError(f"gp_length_scale must be > 0 (got {length_scale}); use None to disable the prior")
    if cap < 1.0:
        raise ValueError(f"gp_cap must be >= 1 (got {cap}); cap=1 is the uniform-eta limit")
    freq_out = np.asarray(freq_out, dtype=np.float64)
    if freq_out.size < 2 or freq_out.max() == freq_out.min():
        return None
    corr = freq_correlation(freq_out, length_scale)
    lam, evec = np.linalg.eigh(corr)
    # roundoff can push the smallest eigenvalues slightly negative; they are the
    # roughest modes and belong at the cap, so floor them rather than divide by them
    ratio = lam.max() / np.maximum(lam, lam.max() * 1e-12)
    prec = np.minimum(ratio, cap)
    prec /= prec.max()  # roughest mode present -> exactly 1 (see the docstring)
    return (evec * prec) @ evec.T


_FAST_JIT = {"nogil": True, "cache": True, "parallel": True, "fastmath": True}


@njit(**_FAST_JIT)
def _pad_product(xpad, x, beam):
    """``xpad[:, :nx] = x * beam`` and ``xpad[:, nx:] = 0``.

    The padding is rewritten every call because the inverse transform's
    output lands in ``xpad`` too.
    """
    ny, nx = x.shape
    ncol = xpad.shape[1]
    for i in prange(ny):
        for j in range(nx):
            xpad[i, j] = x[i, j] * beam[i, j]
        for j in range(nx, ncol):
            xpad[i, j] = 0.0


@njit(**_FAST_JIT)
def _zero_rows(a, start):
    """``a[start:] = 0``."""
    n1, n2 = a.shape
    for i in prange(start, n1):
        for j in range(n2):
            a[i, j] = 0.0


@njit(**_FAST_JIT)
def _multiply(xhat, psfhat):
    """``xhat *= psfhat`` (complex or real ``psfhat``)."""
    n1, n2 = xhat.shape
    for i in prange(n1):
        for j in range(n2):
            xhat[i, j] *= psfhat[i, j]


@njit(**_FAST_JIT)
def _accumulate(out, beam, ypad, scale):
    """``out += scale * beam * ypad[:, :nx]``."""
    ny, nx = out.shape
    for i in prange(ny):
        for j in range(nx):
            out[i, j] += scale * beam[i, j] * ypad[i, j]


@njit(**_FAST_JIT)
def _scaled(out, eta, x):
    """``out = eta * x`` for a scalar ``eta``."""
    inplace.require_c(out)
    o = out.ravel()
    xf = x.ravel()
    for i in prange(o.size):
        o[i] = eta * xf[i]


class HessianTree(object):
    """Approximate the Hessian of one output image by summing PSF convolutions.

    Each partition contributes the convolution of its beam-weighted image
    with its PSF, multiplied by the same beam again. The sum is divided by
    the weight sum before adding diagonal regularisation. For exact major-cycle
    residuals use :func:`pfb_imaging.operators.gridder.residual_from_partitions`.

    Args:
        partitions: Nonempty sequence of mappings. Supply the magnitude of
            ``PSFHAT`` as ``psfhat`` with shape ``(corr, ny_psf, nx_psf // 2 + 1)``,
            ``beam`` with shape ``(corr, ny, nx)`` and ``wsum`` per correlation.
        nx: Image width in pixels.
        ny: Image height in pixels.
        nx_psf: PSF width in pixels.
        ny_psf: PSF height in pixels.
        eta: Tikhonov coefficient after normalisation by the total weight
            sum. Pass the command's ``--eta`` unchanged. In raw units the
            coefficient would be ``eta * wsum_tot``.
        nthreads: Number of FFT threads.
        wsum: Normalisation override. Defaults to the partition weight sum
            per correlation. Deconvolution passes the total across all bands.
        eta_mode: Optional spatial profile from :func:`eta_profile`.
        eta_cap: Upper bound on the profile multiplier.

    Raises:
        ValueError: If there are no partitions or the profile is invalid.
    """

    def __init__(self, partitions, nx, ny, nx_psf, ny_psf, eta=0.0, nthreads=1, wsum=None, eta_mode=None, eta_cap=1e2):
        if not partitions:
            raise ValueError("HessianTree requires at least one partition")
        self.parts = partitions
        self.nx = nx
        self.ny = ny
        self.nx_psf = nx_psf
        self.ny_psf = ny_psf
        self.nthreads = nthreads
        self.ncorr = partitions[0]["wsum"].size
        # built here (not driver-side) so the profile follows this band's own
        # beams and never crosses Ray: the (ncorr, ny, nx) array stays in the
        # worker that owns the band
        self.eta = eta_profile(partitions, eta, eta_mode, ny, nx, cap=eta_cap)
        self.eta_mode = eta_mode
        if wsum is None:
            self.wsum = np.zeros(self.ncorr)
            for p in partitions:
                self.wsum += p["wsum"]
        else:
            # explicit normalisation (e.g. TOTAL wsum across all bands so the
            # per-band operator matches the legacy total-normalised convention)
            self.wsum = np.broadcast_to(np.asarray(wsum, dtype=float), (self.ncorr,)).copy()
        # preallocated FFT scratch, reused by every dot() (actor calls are
        # single-threaded). Only the first ny rows of the padded raster can be
        # nonzero, so the real buffer holds just those rows. The inverse
        # transform writes back into it too (one (ny, nx_psf) raster per band
        # instead of two), so _pad_product re-zeroes its padding every call.
        self.xpad = empty_noncritical((self.ny, self.nx_psf), dtype="f8")
        self.xhat = empty_noncritical((self.ny_psf, self.nx_psf // 2 + 1), dtype="c16")

    def dot(self, x, out=None):
        """Apply the approximate Hessian to one output image.

        The split FFT skips rows known to contain only zero padding.

        Args:
            x: Image in correlation, Y, X order. A single correlation can
                also be supplied as a two-dimensional plane.
            out: Optional C-contiguous output of shape ``(ncorr, ny, nx)``
                with storage separate from ``x``.

        Returns:
            The transformed image with a leading correlation axis, in ``out``
            if supplied.

        Raises:
            AssertionError: If the image geometry or correlation count differs.
        """
        # leading axis is the correlation axis (HessianTree acts per output image)
        xtmp = x if x.ndim == 3 else x[None, :, :]
        ncorr, ny, nx = xtmp.shape
        assert ncorr == self.ncorr, f"expected {self.ncorr} correlations on axis 0, got {ncorr}"
        assert ny == self.ny and nx == self.nx
        if out is None:
            # not empty_like: that keeps an F-ordered input's layout, and the
            # kernels below write through ravel(), a copy for non-C arrays
            out = np.empty(xtmp.shape, dtype=xtmp.dtype)
        if np.ndim(self.eta) == 0:
            _scaled(out, float(self.eta), xtmp)
        else:
            np.multiply(self.eta, xtmp, out=out)
        xpad, xhat = self.xpad, self.xhat
        nt = self.nthreads
        for p in self.parts:
            beam = p["beam"]
            psfhat = p["psfhat"]
            for c in range(self.ncorr):
                _pad_product(xpad, xtmp[c], beam[c])
                r2c(xpad, axes=(1,), forward=True, inorm=0, out=xhat[:ny], nthreads=nt)
                _zero_rows(xhat, ny)
                c2c(xhat, axes=(0,), forward=True, inorm=0, out=xhat, nthreads=nt)
                _multiply(xhat, psfhat[c])
                # inorm=2 on each axis: 1/(ny_psf * nx_psf) overall
                c2c(xhat, axes=(0,), forward=False, inorm=2, out=xhat, nthreads=nt)
                c2r(
                    xhat[:ny],
                    axes=(1,),
                    forward=False,
                    out=xpad,
                    lastsize=self.nx_psf,
                    inorm=2,
                    nthreads=nt,
                    allow_overwriting_input=True,
                )
                _accumulate(out[c], beam[c], xpad, 1.0 / self.wsum[c])
        return out

    def hdot(self, x):
        # Hermitian operator
        """Apply the adjoint of the Hermitian partition sum.

        Args:
            x: Image accepted by :meth:`dot`.

        Returns:
            A new image in correlation, Y, X order.
        """
        return self.dot(x)


class HessTreeRay:
    """Apply the PSF approximation to a single-correlation image cube.

    One band runs in process. Multiple bands use one Ray actor each.
    A shared pool can also hold the wavelet transform and exact residual
    inputs. Constructing another Hessian on the same pool replaces its
    per-band operators.

    Args:
        partitions_per_band: Partition lists as for :class:`HessianTree`, or
            ``None`` to use bands already loaded in the supplied pool.
        nx: Image width in pixels.
        ny: Image height in pixels.
        nx_psf: PSF width in pixels.
        ny_psf: PSF height in pixels.
        etas: Scalar or per-band Tikhonov coefficients.
        eta_mode: Optional spatial profile from :func:`eta_profile`.
        eta_cap: Upper bound on the profile multiplier.
        freq_prec: Optional square precision matrix from :func:`freq_precision`.
            Couples the bands during operator application and solves.
        nthreads: FFT threads per band for a new pool and parallelism
            for the frequency term on the driver.
        wsums: Scalar or per-band normalisation override. Pass the total
            weight sum for a common normalisation across bands.
        cg_tol: Default conjugate gradient tolerance.
        cg_maxit: Default maximum iterations.
        cg_minit: Default minimum iterations.
        cg_verbose: Conjugate gradient logging verbosity.
        workers: Optional shared band pool with its own thread settings.

    Raises:
        ValueError: If the pool is missing for preloaded bands or the pool
            size or precision matrix shape conflicts with the band count.
    """

    def __init__(
        self,
        partitions_per_band,
        nx,
        ny,
        nx_psf,
        ny_psf,
        etas=0.0,
        eta_mode=None,
        eta_cap=1e2,
        freq_prec=None,
        nthreads=1,
        wsums=None,
        cg_tol=1e-3,
        cg_maxit=150,
        cg_minit=1,
        cg_verbose=0,
        workers=None,
    ):
        # deferred to break the import cycle (band_worker imports HessianTree)
        # deferred: band_worker imports operators.hessian (import cycle)
        from pfb_imaging.operators.band_worker import BandWorkerPool

        if partitions_per_band is None:
            if workers is None:
                raise ValueError("partitions_per_band=None requires a workers pool with loaded bands")
            self.nband = workers.nband
        else:
            self.nband = len(partitions_per_band)
        self.nx = nx
        self.ny = ny
        self.cg_tol = cg_tol
        self.cg_maxit = cg_maxit
        self.cg_minit = cg_minit
        self.cg_verbose = cg_verbose
        etas = np.broadcast_to(np.asarray(etas, dtype=float), (self.nband,))
        if wsums is None:
            wsums = [None] * self.nband
        else:
            wsums = np.broadcast_to(np.asarray(wsums, dtype=float), (self.nband,))

        if workers is None:
            workers = BandWorkerPool(self.nband, nthreads)
        elif workers.nband != self.nband:
            raise ValueError(f"workers pool has {workers.nband} bands, expected {self.nband}")
        self._pool = workers
        self._pool.init_hess(partitions_per_band, nx, ny, nx_psf, ny_psf, etas, wsums, eta_mode, eta_cap)

        # GP prior over frequency (issue #307). Applied through the identity
        #   D^.5 Cinv D^.5 = D + D^.5 (Cinv - I) D^.5
        # so the workers keep applying their own eta/eta_mode term (the D) and
        # the driver adds only the remainder. That remainder is NEGATIVE
        # semi-definite (Cinv's eigenvalues are in (0, 1]); the total operator
        # is still symmetric positive definite, so CG applies -- but nothing may
        # assume this term alone is PSD.
        self._etas = etas
        self._eta_mode = eta_mode
        self._dC = None
        self._s = None
        if freq_prec is not None:
            freq_prec = np.asarray(freq_prec, dtype=np.float64)
            if freq_prec.shape != (self.nband, self.nband):
                raise ValueError(f"freq_prec has shape {freq_prec.shape}, expected {(self.nband, self.nband)}")
            self._dC = freq_prec - np.eye(self.nband)
            # pixel chunks for the fused kernel: sets its fan-out without
            # touching the process-wide numba thread count
            self._nchunk = max(1, int(nthreads))

    def dot(self, x, out=None):
        """Apply the band operators and any frequency coupling.

        Args:
            x: Image cube of shape ``(nband, ny, nx)``.
            out: Optional separate result cube to reuse across calls.
                Frequency coupling requires both arrays to be C-contiguous.

        Returns:
            The transformed cube in ``out`` if supplied.
        """
        # D56: callers in an iteration should reuse out to avoid first-touch faults.
        out = self._pool.hess_dot(x, out=out)
        if self._dC is not None:
            s = self._prior_s()
            # One fused numba pass instead of four numpy ones, and no scratch
            # cubes: at 8 bands x 8000^2 the numpy form held 7.6 GB of them in
            # the driver, on top of the ~27 GB the cube-level CG already needs.
            # numpy's matmul is also the wrong tool here -- k=nband is tiny and
            # n=npix huge, so it is memory-bound, yet OpenBLAS spreads it over
            # every core and those threads busy-poll for ~100 ms afterwards,
            # straight through the next ray.get while the workers need the
            # cores. See gauss.eta_freq_mul for the measurements.
            eta_freq_mul(out, self._dC, s, x, nchunk=self._nchunk)
        return out

    def hdot(self, x):
        """Apply the adjoint of the Hermitian cube operator.

        Args:
            x: Image cube in band, Y, X order.

        Returns:
            A new cube with the same values as :meth:`dot`.
        """
        return self.dot(x)

    @property
    def couples_bands(self) -> bool:
        """Whether a frequency prior couples the bands, so no band has a Hessian of its own."""
        return self._dC is not None

    def prior_dot(self, x):
        """Apply the prior term of ``M`` alone: ``D^half Cinv D^half x``.

        ``M x = M_data x + prior_dot(x)``, so this is what ``--eta-in-grad``
        adds to the gradient (issue #310) -- the term that makes the prior part
        of the objective rather than only of the preconditioner. Built from the
        same ``etas``/``eta_mode``/``freq_prec`` the operator was constructed
        with, never from a re-derived ``eta * x``, so it cannot drift from
        ``M``.

        Driver-local: ``_s`` and ``_dC`` live here, so no Ray round trip --
        except the first call under ``eta_mode``, which fetches the profile
        cube once and caches it.

        Args:
            x: ``(nband, ny, nx)`` cube. Not modified.

        Returns:
            A new ``(nband, ny, nx)`` cube.
        """
        s = self._prior_s()
        x = np.ascontiguousarray(x)
        # D x is the whole term without a prior; with one, the identity
        # D^half Cinv D^half = D + D^half (Cinv - I) D^half applies, exactly as
        # in dot -- the workers supply the D there, and it is written out here.
        #
        # s twice into the output buffer rather than (s**2) * x: under
        # --eta-mode s is a full (nband, ny, nx) cube, so s**2 would be a whole
        # extra temporary alongside out -- ~1 GB of f8 at 4096^2 x 8 bands.
        out = s * x
        out *= s
        if self._dC is not None:
            eta_freq_mul(out, self._dC, s, x, nchunk=self._nchunk)
        return out

    def _prior_s(self):
        """``D^half``, per-band when eta is uniform and a cube under eta_mode.

        Cached: under ``eta_mode`` the cube is an ``(nband, ny, nx)`` fetch from
        the workers (~1 GB of f8 at 4096^2 x 8 bands), so it is pulled at most
        once and only if something actually asks for the prior term.
        """
        if self._s is None:
            if self._eta_mode is None:
                # per-band scalars, kept as (nband, 1, 1) so they broadcast down
                # the BAND axis: a bare (nband,) would broadcast along nx.
                # No (nband, ny, nx) cube is fetched or held either way -- that
                # is ~1 GB of f8 at 4096^2 x 8 bands.
                self._s = np.sqrt(np.asarray(self._etas, dtype=float)).reshape(self.nband, 1, 1)
            else:
                # in place: get_eta returns a fresh cube, so this avoids a
                # second (nband, ny, nx) allocation on the way to sqrt(D)
                self._s = self._pool.get_eta(self.ny, self.nx)
                np.sqrt(self._s, out=self._s)
        return self._s

    # PCG selects the distributed solve by checking for this method.
    def cg(self, rhs, x0=None, tol=None, maxit=None, minit=None):
        """Solve for the image update by conjugate gradients.

        Independent bands finish their solves in one dispatch per band.
        With frequency coupling the driver dispatches each iteration to
        all bands and combines their results. Omitted convergence settings
        use the constructor defaults.

        Args:
            rhs: Right-hand side in band, Y, X order.
            x0: Optional initial iterate. The coupled solve updates it
                **in place**. Independent solves copy their respective planes.
            tol: Convergence tolerance.
            maxit: Maximum iteration count.
            minit: Minimum iteration count.

        Returns:
            The solution cube. With frequency coupling and a supplied initial
            iterate, the result is ``x0`` itself.
        """
        tol = self.cg_tol if tol is None else tol
        maxit = self.cg_maxit if maxit is None else maxit
        minit = self.cg_minit if minit is None else minit
        if self._dC is None:
            out, infos = self._pool.hess_cg(rhs, x0, tol, maxit, minit, self.cg_verbose)
        else:
            buf = np.empty_like(rhs)
            infos = [{}]
            out = cg_inplace(
                lambda p: self.dot(p, out=buf),
                rhs,
                x0=x0,
                tol=tol,
                maxit=maxit,
                minit=minit,
                verbosity=self.cg_verbose,
                info=infos[0],
            )
        if self.cg_verbose:
            log_cg_summary(infos, coupled=self._dC is not None)
        return out

    def get_eta(self):
        """Tikhonov coefficient per band as an ``(nband, ny, nx)`` cube."""
        return self._pool.get_eta(self.ny, self.nx)

    def get_freq_prior_stats(self):
        """Spectrum of the frequency prior, or None when it is disabled.

        Returns:
            dict with ``prec_min``/``prec_max`` (the normalised precision
            spectrum, whose maximum is exactly 1 by construction) and
            ``eta_max``/``lam_min``/``lam_max`` (the same scaled by the largest
            eta, i.e. the prior's actual contribution to ``M``'s spectrum).
            ``lam_max == eta_max`` is the invariant that bounds ``lambda_max(M)``
            by its pre-prior value. Because ``Cinv <= I`` in the Loewner order,
            ``M_gp <= M`` and ``lambda_max`` can only fall -- not stay equal, as
            the eigenvectors do not align, and the top mode is frequency-flat,
            i.e. exactly the one relaxed to ``1/cap``. The drop is at most
            ``eta * (1 - 1/cap)``, ~9e-4 at the default ``eta=1e-3``, and
            reusing the larger pre-prior ``hess_norm`` errs toward smaller
            primal-dual steps. The cache still keys on the prior's options
            (``core.deconv._M_OPTS``) rather than relying on that.
        """
        if self._dC is None:
            return None
        lam = np.linalg.eigvalsh(self._dC + np.eye(self.nband))
        eta_max = float(np.max(self._prior_s())) ** 2
        return {
            "prec_min": float(lam.min()),
            "prec_max": float(lam.max()),
            "eta_max": eta_max,
            "lam_min": float(lam.min()) * eta_max,
            "lam_max": float(lam.max()) * eta_max,
        }

    def get_mem(self):
        """Per-worker post-gc memory telemetry (empty for the local path)."""
        return self._pool.get_mem()


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4))
def hessian_slice_jax(nx, ny, nx_psf, ny_psf, eta, psfhat, x):
    """Apply a fixed PSF convolution plus diagonal regularisation in JAX.

    Args:
        nx: First image dimension in pixels.
        ny: Second image dimension in pixels.
        nx_psf: First padded dimension in pixels.
        ny_psf: Second padded dimension in pixels.
        eta: Scalar coefficient of the diagonal term.
        psfhat: PSF transform in real FFT layout, held fixed during differentiation.
        x: Input image plane.

    Returns:
        Convolution cropped to the image shape plus ``eta * x``.
    """
    psfh = jax.lax.stop_gradient(psfhat)
    xhat = jnp.fft.rfft2(x, s=(nx_psf, ny_psf), norm="backward")
    xout = jnp.fft.irfft2(xhat * psfh, s=(nx_psf, ny_psf), norm="backward")[0:nx, 0:ny]
    return xout + eta * x
