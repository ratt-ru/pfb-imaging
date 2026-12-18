"""Wavelet and identity dictionaries for image cubes.

Use ``dot`` for analysis and ``hdot`` for synthesis. Both write to
caller-owned buffers. For the cube operators allocate coefficients
with shape ``(nband, nbasis, nymax, nxmax)`` using the dimensions on the
operator. Synthesis adds the basis images without normalisation, so
reconstructing a complete analysis yields ``nbasis`` times the input.

Wavelet synthesis reconstructs pairs of samples. Both image dimensions
must be even for any wavelet basis. An identity-only dictionary accepts
odd dimensions. An intermediate approximation can have an odd length.
Synthesis crops its padded reconstruction before placing it back into
the next level.

Each constructor takes the width ``nx`` and height ``ny``. Image cubes
have shape ``(nband, ny, nx)``. All bases preserve the image axis order.

.. list-table:: Dictionary layouts
   :header-rows: 1

   * - Dictionary
     - Execution
     - Coefficients per basis
   * - :class:`WaveletDictionaryRay`
     - Deconvolution, with a worker pool shared with the Hessian
     - Packed wavelet planes or the identity image
   * - :class:`WaveletDictionary`
     - Local transforms with a Numba thread budget per band
     - Same packing as the worker pool
   * - :class:`IdentityPsi`
     - Image-domain regularisation
     - One image plane per band

To migrate from the removed transposing ``Psi`` dictionary, use
:class:`WaveletDictionary` and swap the last two axes of saved coefficients
once, even for square images. Coefficients from the previous
``PsiNocopyt`` and ``PsiNocopytRay`` already have the current layout.
"""

from __future__ import annotations

import concurrent.futures as cf
from collections.abc import Sequence

import numba
import numpy as np
import pywt
from numba import typed, types
from numba.experimental import jitclass

from pfb_imaging import scoped_numba_threads, set_numba_threads
from pfb_imaging.operators import CoefficientGroups, PsiOperator
from pfb_imaging.wavelets import (
    coeff_size,
    dwt2d,
    idwt2d,
    idwt2d_inplace,
    signal_size,
)

_FILTER_TYPE = types.Array(numba.float64, 1, "C")


def _build_wavelet_bookkeeping(nxi, nyi, bases, nlevel):
    """Build the filters, packing offsets and scratch sizes for one band."""
    nbasis = len(bases)
    wavelet_bases = [b for b in bases if b != "self"]
    if wavelet_bases and (nxi % 2 or nyi % 2):
        raise ValueError(f"Wavelet synthesis requires even image dimensions, got {nxi} x {nyi}")
    if wavelet_bases and nlevel < 1:
        raise ValueError("Wavelet bases require at least one decomposition level")
    nwavelet = len(wavelet_bases)

    is_self = np.zeros(nbasis, dtype=np.bool_)
    wavelet_map = np.full(nbasis, -1, dtype=np.int64)
    wi = 0
    for i, b in enumerate(bases):
        if b == "self":
            is_self[i] = True
        else:
            wavelet_map[i] = wi
            wi += 1

    dec_lo_list = typed.List.empty_list(_FILTER_TYPE)
    dec_hi_list = typed.List.empty_list(_FILTER_TYPE)
    rec_lo_list = typed.List.empty_list(_FILTER_TYPE)
    rec_hi_list = typed.List.empty_list(_FILTER_TYPE)

    ix_arr = np.zeros((nwavelet, nlevel, 2), dtype=np.int64)
    iy_arr = np.zeros((nwavelet, nlevel, 2), dtype=np.int64)
    sx_arr = np.zeros((nwavelet, nlevel), dtype=np.int64)
    sy_arr = np.zeros((nwavelet, nlevel), dtype=np.int64)
    spx_arr = np.zeros((nwavelet, nlevel), dtype=np.int64)
    spy_arr = np.zeros((nwavelet, nlevel), dtype=np.int64)
    ntotx_arr = np.zeros(nwavelet, dtype=np.int64)
    ntoty_arr = np.zeros(nwavelet, dtype=np.int64)

    nxmax = 0
    nymax = 0
    for wi_idx, wavelet in enumerate(wavelet_bases):
        wvlt = pywt.Wavelet(wavelet)
        dec_lo_list.append(np.ascontiguousarray(wvlt.filter_bank[0]))
        dec_hi_list.append(np.ascontiguousarray(wvlt.filter_bank[1]))
        rec_lo_list.append(np.ascontiguousarray(wvlt.filter_bank[2]))
        rec_hi_list.append(np.ascontiguousarray(wvlt.filter_bank[3]))

        max_level = pywt.dwt_max_level(np.minimum(nxi, nyi), wavelet)
        if nlevel > max_level:
            raise ValueError(f"The requested decomposition level {nlevel} is not possible")

        nx = nxi
        ny = nyi
        nxm = 0
        nym = 0
        filter_length = wvlt.dec_len
        for k in range(nlevel):
            cx = coeff_size(nx, filter_length)
            cy = coeff_size(ny, filter_length)
            nxm += cx
            nym += cy
            sx_arr[wi_idx, k] = cx
            sy_arr[wi_idx, k] = cy
            nx = cx + cx % 2
            ny = cy + cy % 2
            spx_arr[wi_idx, k] = signal_size(cx, filter_length)
            spy_arr[wi_idx, k] = signal_size(cy, filter_length)
        nxm += cx
        nym += cy
        ntotx_arr[wi_idx] = nxm
        ntoty_arr[wi_idx] = nym
        nxmax = max(nxmax, nxm)
        nymax = max(nymax, nym)

        lowx = sx_arr[wi_idx, -1]
        lowy = sy_arr[wi_idx, -1]
        ix_arr[wi_idx, nlevel - 1, 0] = lowx
        ix_arr[wi_idx, nlevel - 1, 1] = 2 * lowx
        iy_arr[wi_idx, nlevel - 1, 0] = lowy
        iy_arr[wi_idx, nlevel - 1, 1] = 2 * lowy
        lowx *= 2
        lowy *= 2
        for k in reversed(range(nlevel - 1)):
            highx = sx_arr[wi_idx, k]
            highy = sy_arr[wi_idx, k]
            ix_arr[wi_idx, k, 0] = lowx
            ix_arr[wi_idx, k, 1] = lowx + highx
            iy_arr[wi_idx, k, 0] = lowy
            iy_arr[wi_idx, k, 1] = lowy + highy
            lowx += highx
            lowy += highy

    nxmax = max(nxmax, nxi)
    nymax = max(nymax, nyi)

    return {
        "nbasis": nbasis,
        "is_self": is_self,
        "wavelet_map": wavelet_map,
        "dec_lo": dec_lo_list,
        "dec_hi": dec_hi_list,
        "rec_lo": rec_lo_list,
        "rec_hi": rec_hi_list,
        "ix": ix_arr,
        "iy": iy_arr,
        "sx": sx_arr,
        "sy": sy_arr,
        "spx": spx_arr,
        "spy": spy_arr,
        "ntotx": ntotx_arr,
        "ntoty": ntoty_arr,
        "nxmax": nxmax,
        "nymax": nymax,
    }


def _coefficient_groups(band: _BandDictionary) -> CoefficientGroups:
    """Yield (basis/row/column index, group name) from the analysis buffer layout.

    The low-pass quadrant feeds the next level. Only its final approximation
    survives. Longer filters offset the detail blocks and leave padding.
    """
    for i in range(band.nbasis):
        if band.is_self[i]:
            yield (i, slice(0, band.ny), slice(0, band.nx)), "image"
            continue
        w = band.wavelet_map[i]
        for k in range(band.nlevel):
            xm, xe = band.ix[w, k]
            ym, ye = band.iy[w, k]
            xl, xh = slice(xm - band.sx[w, k], xm), slice(xm, xe)
            yl, yh = slice(ym - band.sy[w, k], ym), slice(ym, ye)
            groups = [("horizontal", yh, xl), ("vertical", yl, xh), ("diagonal", yh, xh)]
            if k == band.nlevel - 1:
                groups.append(("approximation", yl, xl))
            for name, rows, cols in groups:
                yield (i, rows, cols), f"L{k + 1} {name}"


def compile_band_dictionary() -> None:
    """Compile the single-band dictionary and its transforms on a small image.

    Call this before allocating large image cubes. Numba may retain the
    caller frames of the first compilation, including any arrays they
    reference, for the lifetime of the process.
    """
    band = make_band_dictionary(64, 64, ("self", "db1"), 1)
    alpha = np.zeros((band.nbasis, band.nymax, band.nxmax))
    image = np.zeros((64, 64))
    band.dot(image, alpha)
    band.hdot(alpha, image)
    band.hdot_inplace(alpha, image)


def make_band_dictionary(
    nx: int, ny: int, bases: Sequence[str], nlevel: int, synthesis_scratch: bool = True
) -> _BandDictionary:
    """Build a single-band dictionary with coefficients in image axis order.

    Args:
        nx: Number of columns, even for wavelet bases.
        ny: Number of rows, even for wavelet bases.
        bases: Ordered basis names, including ``self`` for the identity if desired.
        nlevel: Number of levels per wavelet basis.
        synthesis_scratch: Allocate the coefficient copy used by ``hdot``.
            Disable for analysis alone or synthesis with ``hdot_inplace``.

    Returns:
        ``Single-band dictionary``: Allocate ``image`` with shape
        ``(ny, nx)`` and ``coeffs`` with shape ``(nbasis, nymax, nxmax)`` using
        the dictionary's attributes. Each method returns its output buffer.

        * ``dot(image, coeffs)`` writes the coefficients and clears unused slots.
        * ``hdot(coeffs, image)`` sums the basis reconstructions into ``image``
          and preserves ``coeffs``. It requires ``synthesis_scratch=True``.
        * ``hdot_inplace(coeffs, image)`` produces the same image but may
          overwrite approximation blocks in ``coeffs``.

    Raises:
        ValueError: A wavelet basis has an odd image dimension or a requested
            level is outside the valid range for the image and wavelet.
    """
    bk = _build_wavelet_bookkeeping(nx, ny, bases, nlevel)

    sxmax = int(np.max(bk["sx"])) if bk["sx"].size else nx
    cbuff = np.zeros((bk["nymax"], 2 * sxmax))
    # alpha working copy for idwt2d
    alpha = np.zeros((bk["nymax"], bk["nxmax"]) if synthesis_scratch else (0, 0))
    image = np.zeros((ny, nx))

    return _BandDictionary(
        cbuff,
        alpha,
        image,
        bk["ix"],
        bk["iy"],
        bk["sx"],
        bk["sy"],
        bk["spx"],
        bk["spy"],
        bk["dec_lo"],
        bk["dec_hi"],
        bk["rec_lo"],
        bk["rec_hi"],
        bk["ntotx"],
        bk["ntoty"],
        bk["nxmax"],
        bk["nymax"],
        bk["nbasis"],
        bk["is_self"],
        bk["wavelet_map"],
        nlevel,
        nx,
        ny,
    )


_spec = {}
_spec["cbuff"] = numba.float64[:, :]
_spec["alpha"] = numba.float64[:, :]
_spec["image"] = numba.float64[:, :]
_spec["ix"] = numba.int64[:, :, :]
_spec["iy"] = numba.int64[:, :, :]
_spec["sx"] = numba.int64[:, :]
_spec["sy"] = numba.int64[:, :]
_spec["spx"] = numba.int64[:, :]
_spec["spy"] = numba.int64[:, :]
_spec["dec_lo"] = types.ListType(_FILTER_TYPE)
_spec["dec_hi"] = types.ListType(_FILTER_TYPE)
_spec["rec_lo"] = types.ListType(_FILTER_TYPE)
_spec["rec_hi"] = types.ListType(_FILTER_TYPE)
_spec["ntotx"] = numba.int64[:]
_spec["ntoty"] = numba.int64[:]
_spec["nxmax"] = numba.int64
_spec["nymax"] = numba.int64
_spec["nbasis"] = numba.int64
_spec["is_self"] = numba.boolean[:]
_spec["wavelet_map"] = numba.int64[:]
_spec["nlevel"] = numba.int64
_spec["nx"] = numba.int64
_spec["ny"] = numba.int64


@jitclass(_spec)
class _BandDictionary(object):
    """Single-band dictionary with coefficients in image axis order.

    Wavelet bases require both image dimensions to be even.
    Use :func:`make_band_dictionary` to allocate the filters and scratch buffers.
    """

    def __init__(
        self,
        cbuff,
        alpha,
        image,
        ix,
        iy,
        sx,
        sy,
        spx,
        spy,
        dec_lo,
        dec_hi,
        rec_lo,
        rec_hi,
        ntotx,
        ntoty,
        nxmax,
        nymax,
        nbasis,
        is_self,
        wavelet_map,
        nlevel,
        nx,
        ny,
    ):
        self.cbuff = cbuff
        self.alpha = alpha
        self.image = image
        self.ix = ix
        self.iy = iy
        self.sx = sx
        self.sy = sy
        self.spx = spx
        self.spy = spy
        self.dec_lo = dec_lo
        self.dec_hi = dec_hi
        self.rec_lo = rec_lo
        self.rec_hi = rec_hi
        self.ntotx = ntotx
        self.ntoty = ntoty
        self.nxmax = nxmax
        self.nymax = nymax
        self.nbasis = nbasis
        self.is_self = is_self
        self.wavelet_map = wavelet_map
        self.nlevel = nlevel
        self.nx = nx
        self.ny = ny

    def _check_buffers(self, image: np.ndarray, coeffs: np.ndarray) -> None:
        if image.shape != (self.ny, self.nx):
            raise ValueError("Expected image shape (ny, nx)")
        if coeffs.shape != (self.nbasis, self.nymax, self.nxmax):
            raise ValueError("Expected coefficient shape (nbasis, nymax, nxmax)")

    def dot(self, x, alphao):
        """Analyse an image and clear unused coefficient slots.

        Args:
            x: Input plane of shape ``(ny, nx)``.
            alphao: Writable coefficient array of shape ``(nbasis, nymax, nxmax)``.

        Returns:
            The populated ``alphao`` array.
        """
        self._check_buffers(x, alphao)
        alphao[...] = 0.0

        for i in range(self.nbasis):
            if self.is_self[i]:
                alphao[i, 0 : self.ny, 0 : self.nx] = x
                continue
            wi = self.wavelet_map[i]
            ntoty = self.ntoty[wi]
            ntotx = self.ntotx[wi]

            dwt2d(
                x,
                alphao[i, 0:ntoty, 0:ntotx],
                self.cbuff,
                self.iy[wi],
                self.ix[wi],
                self.sy[wi],
                self.sx[wi],
                self.dec_lo[wi],
                self.dec_hi[wi],
                self.nlevel,
            )

        return alphao

    def hdot(self, alpha, xo):
        """Sum the basis reconstructions while preserving the input coefficients.

        Args:
            alpha: Packed coefficients of shape ``(nbasis, nymax, nxmax)``.
            xo: Image buffer of shape ``(ny, nx)`` to overwrite.

        Returns:
            The reconstructed image in ``xo``.

        Raises:
            ValueError: The dictionary was built without synthesis scratch.
        """
        if self.alpha.shape[0] < self.nymax:
            raise ValueError("made without synthesis scratch: use hdot_inplace")
        self._check_buffers(xo, alpha)
        xo[...] = 0.0
        for i in range(self.nbasis):
            if self.is_self[i]:
                xo += alpha[i, 0 : self.ny, 0 : self.nx]
                continue
            wi = self.wavelet_map[i]
            ntoty = self.ntoty[wi]
            ntotx = self.ntotx[wi]

            idwt2d(
                alpha[i, 0:ntoty, 0:ntotx],
                self.image,
                self.alpha[0:ntoty, 0:ntotx],
                self.cbuff,
                self.iy[wi],
                self.ix[wi],
                self.sy[wi],
                self.sx[wi],
                self.spy[wi],
                self.spx[wi],
                self.rec_lo[wi],
                self.rec_hi[wi],
                self.nlevel,
            )

            xo += self.image

        return xo

    def hdot_inplace(self, alpha, xo):
        """Sum the basis reconstructions using the coefficients as scratch.

        Args:
            alpha: Writable coefficients of shape ``(nbasis, nymax, nxmax)``.
                Synthesis may overwrite the approximation blocks.
            xo: Image buffer of shape ``(ny, nx)`` to overwrite.

        Returns:
            The reconstructed image in ``xo``.
        """
        self._check_buffers(xo, alpha)
        xo[...] = 0.0
        for i in range(self.nbasis):
            if self.is_self[i]:
                xo += alpha[i, 0 : self.ny, 0 : self.nx]
                continue
            wi = self.wavelet_map[i]
            ntoty = self.ntoty[wi]
            ntotx = self.ntotx[wi]

            idwt2d_inplace(
                alpha[i, 0:ntoty, 0:ntotx],
                self.image,
                self.cbuff,
                self.iy[wi],
                self.ix[wi],
                self.sy[wi],
                self.sx[wi],
                self.spy[wi],
                self.spx[wi],
                self.rec_lo[wi],
                self.rec_hi[wi],
                self.nlevel,
            )

            xo += self.image

        return xo


def _check_buffers(psi: PsiOperator, image: np.ndarray, coeffs: np.ndarray | None = None) -> None:
    """Reject crossed axes before passing unchecked buffers to Numba."""
    image_shape = (psi.nband, psi.ny, psi.nx)
    coeff_shape = (psi.nband, psi.nbasis, psi.nymax, psi.nxmax)
    if image.shape != image_shape:
        raise ValueError(f"Expected image shape {image_shape}, got {image.shape}")
    if coeffs is not None and coeffs.shape != coeff_shape:
        raise ValueError(f"Expected coefficient shape {coeff_shape}, got {coeffs.shape}")


class WaveletDictionary:
    """Threaded wavelet dictionary preserving the image axis order.

    Use as a context manager or call :meth:`close` after the last transform
    to join the band threads. Reuse the dictionary across iterations.

    Args:
        nband: Number of image bands.
        nx: Number of columns, even for wavelet bases.
        ny: Number of rows, even for wavelet bases.
        bases: Ordered basis names, optionally including ``self`` for the identity.
        nlevel: Number of wavelet levels.
        nthreads: Positive Numba thread count per band, capped by ``NUMBA_NUM_THREADS``.
            A single band runs on the calling thread and restores its thread count.
    """

    def __init__(self, nband: int, nx: int, ny: int, bases: Sequence[str], nlevel: int, nthreads: int) -> None:
        if nthreads < 1:
            raise ValueError("nthreads must be positive")
        self.nband = nband
        self.nx = nx
        self.ny = ny
        self.nbasis = len(bases)
        self.nthreads = nthreads
        self.psib = [make_band_dictionary(nx, ny, bases, nlevel) for _ in range(nband)]
        band = self.psib[0]
        self.nymax, self.nxmax = band.nymax, band.nxmax
        self._closed = False
        self._executor = None
        if nband > 1:
            self._executor = cf.ThreadPoolExecutor(
                max_workers=nband, initializer=set_numba_threads, initargs=(nthreads,)
            )

    def __enter__(self) -> WaveletDictionary:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        """Finish pending work and release worker threads. Further transforms raise RuntimeError."""
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown()

    def _apply(self, source: np.ndarray, out: np.ndarray, *, adjoint: bool) -> None:
        if self._closed:
            raise RuntimeError("WaveletDictionary is closed")

        def transform(b: int) -> None:
            band = self.psib[b]
            method = band.hdot if adjoint else band.dot
            method(source[b], out[b])

        if self._executor is None:
            with scoped_numba_threads(self.nthreads):
                transform(0)
            return

        futures = [self._executor.submit(transform, b) for b in range(self.nband)]
        for future in cf.as_completed(futures):
            future.result()

    def coefficient_groups(self) -> CoefficientGroups:
        """Locate coefficient groups for rms estimation, excluding padding.

        Returns:
            An iterator of ``(index, label)`` pairs. Each index selects one
            group from a single band's packed coefficients.
        """
        return _coefficient_groups(self.psib[0])

    def dot(self, x, alphao):
        """Analyse each band into the supplied coefficient buffer.

        Args:
            x: Input image cube of shape ``(nband, ny, nx)``.
            alphao: Output array of shape ``(nband, nbasis, nymax, nxmax)``.
        """
        _check_buffers(self, x, alphao)
        self._apply(x, alphao, adjoint=False)

    def hdot(self, alpha, xo):
        """Sum the basis reconstructions separately for each band.

        Args:
            alpha: Input coefficients of shape ``(nband, nbasis, nymax, nxmax)``.
            xo: Image cube of shape ``(nband, ny, nx)`` to overwrite.
        """
        _check_buffers(self, xo, alpha)
        self._apply(alpha, xo, adjoint=True)


class WaveletDictionaryRay:
    """Distribute analysis and synthesis over a band worker pool.

    The pool runs a single band in process. With multiple bands, the driver
    can analyse the band sum locally while each actor updates its own dual.
    The pool owns the actors and can serve several operators. For explicit
    cleanup, pass a pool as ``workers`` and call its ``shutdown()`` once all
    operators have finished with it.

    Args:
        nband: Number of image bands.
        nx: Number of columns, even for wavelet bases.
        ny: Number of rows, even for wavelet bases.
        bases: Ordered basis names, optionally including ``self`` for the identity.
        nlevel: Number of wavelet levels.
        nthreads: Compute threads per band when creating a pool. A shared
            pool keeps its own thread budget.
        workers: Existing ``BandWorkerPool`` to share with other operators.
        dual_dtype: Storage dtype for each persistent dual. Updates use float64.

    Raises:
        ValueError: The shared pool has a different number of bands.
    """

    def __init__(self, nband, nx, ny, bases, nlevel, nthreads, workers=None, dual_dtype=np.float64):
        # deferred: band_worker imports operators.psi (import cycle)
        from pfb_imaging.operators.band_worker import BandWorkerPool

        self.nband = nband
        self.nx = nx
        self.ny = ny
        self.nbasis = len(bases)
        self.nthreads = nthreads

        if workers is None:
            workers = BandWorkerPool(nband, nthreads)
        elif workers.nband != nband:
            raise ValueError(f"workers pool has {workers.nband} bands, expected {nband}")
        self._pool = workers
        self.nymax, self.nxmax = self._pool.init_psi(nx, ny, bases, nlevel)
        self._bases = tuple(bases)
        self._nlevel = nlevel
        self._psib_sum = None
        # float32 halves the worker-held dual (L21.dual_step); its update stays float64
        self.dual_dtype = np.dtype(dual_dtype)

    def coefficient_groups(self) -> CoefficientGroups:
        """Locate coefficient groups for rms estimation, excluding padding.

        Returns:
            An iterator of ``(index, label)`` pairs. Each index selects one
            group from a single band's packed coefficients.
        """
        self._init_sum()
        return _coefficient_groups(self._psib_sum)

    def dot(self, x, alphao):
        """Analyse each band into the supplied coefficient buffer.

        Args:
            x: Input image cube of shape ``(nband, ny, nx)``.
            alphao: Output array of shape ``(nband, nbasis, nymax, nxmax)``.
        """
        _check_buffers(self, x, alphao)
        self._pool.psi_dot(x, alphao)

    def hdot(self, alpha, xo):
        """Sum the basis reconstructions separately for each band.

        Args:
            alpha: Input coefficients of shape ``(nband, nbasis, nymax, nxmax)``.
            xo: Image cube of shape ``(nband, ny, nx)`` to overwrite.
        """
        _check_buffers(self, xo, alpha)
        self._pool.psi_hdot(alpha, xo)

    # --- a dual held per band in the workers (L21.dual_step) ---

    def _init_sum(self):
        """The driver's own dictionary, for the band-summed analysis."""
        if self._psib_sum is None:
            # analysis only: no synthesis scratch (one coefficient plane, ~0.6 GB at 8748^2)
            self._psib_sum = make_band_dictionary(self.nx, self.ny, self._bases, self._nlevel, synthesis_scratch=False)
            self._csum = np.empty((self.nbasis, self.nymax, self.nxmax))
            self._xsum = np.empty((self.ny, self.nx))
            self._psib_sum.dot(np.zeros((self.ny, self.nx)), self._csum)  # JIT warm-up

    def dot_sum(self, x):
        """Analyse the sum of the image bands in one transform.

        Args:
            x: Image cube of shape ``(nband, ny, nx)``.

        Returns:
            Driver scratch of shape ``(nbasis, nymax, nxmax)``. Copy the result
            before the next ``dot_sum`` or multiband ``dual_begin`` call.
        """
        _check_buffers(self, x)
        self._init_sum()
        self._psib_sum.dot(np.sum(x, axis=0, out=self._xsum), self._csum)
        return self._csum

    def init_dual(self):
        """Zero every band's worker-held dual."""
        self._pool.init_dual(self.dual_dtype)
        if self._pool.actors is not None:
            self._init_sum()

    def dual_sum(self, out):
        """Sum the persistent duals across bands after ``init_dual``.

        Args:
            out: Array of shape ``(nbasis, nymax, nxmax)`` to overwrite.
        """
        self._pool.dual_sum(out)

    def dual_begin(self, x, sigma):
        """Start the per-band update ``v + sigma * Psi^T x`` after ``init_dual``.

        Call ``dual_finish`` before reusing the band's coefficient buffers.

        Args:
            x: Current image cube of shape ``(nband, ny, nx)``.
            sigma: Dual step size.

        Returns:
            Analysis of the band-summed image. The caller can replace these
            coefficients with the shrink factors for ``dual_finish``.
        """
        _check_buffers(self, x)
        pending = self._pool.dual_begin(x, sigma)
        if self._pool.actors is None:
            # one band: its own coefficients are the band sum
            self._pending = None
            return pending
        self._pending = pending
        self._psib_sum.dot(np.sum(x, axis=0, out=self._xsum), self._csum)
        return self._csum

    def dual_finish(self, scale, xo):
        """Shrink the pending update and synthesise ``Psi(2 * v_new - v)``.

        Args:
            scale: Shrink factors of shape ``(nbasis, nymax, nxmax)`` shared across bands.
            xo: Output image cube of shape ``(nband, ny, nx)``.
        """
        _check_buffers(self, xo)
        pending, self._pending = self._pending, None
        self._pool.dual_finish(pending, scale, xo)


class IdentityPsi:
    """Identity dictionary for image-domain regularisation.

    Args:
        nband: Number of image bands.
        nx: Number of columns.
        ny: Number of rows.
    """

    def __init__(self, nband, nx, ny):
        self.nband = nband
        self.nx = nx
        self.ny = ny
        self.nbasis = 1
        self.nymax = ny
        self.nxmax = nx

    def coefficient_groups(self) -> CoefficientGroups:
        """Yield the single group covering the full image."""
        yield (0, slice(None), slice(None)), "image"

    def dot(self, x, alphao):
        """Copy each band into its sole coefficient plane.

        Args:
            x: Input image cube of shape ``(nband, ny, nx)``.
            alphao: Output array of shape ``(nband, 1, ny, nx)``.
        """
        _check_buffers(self, x, alphao)
        alphao[:, 0, :, :] = x

    def hdot(self, alpha, xo):
        """Copy each coefficient plane back into its image band.

        Args:
            alpha: Input coefficients of shape ``(nband, 1, ny, nx)``.
            xo: Image cube of shape ``(nband, ny, nx)`` to overwrite.
        """
        _check_buffers(self, xo, alpha)
        xo[...] = alpha[:, 0, :, :]
