"""AIRI: a shelf of learned denoisers as the image-domain regulariser.

AIRI (Terris et al. 2023) replaces the proximal operator of a forward-backward
iteration with a denoiser trained on radio images. Here the denoiser is the prox
of the forward-backward solve of the PFB backward step, so the denoised iterate
still sees the Hessian metric. The shelf is a CSV of ``sigma,/path/to/net.onnx``
rows. Each network was trained on images with peak at most one, corrupted by
white Gaussian noise of standard deviation ``sigma``.

Ported from ``ProxOpAIRI`` (#174, Tariq Blecher), which followed
github.com/basp-group/Small-scale-RI-imaging.
"""

import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort

from pfb_imaging.operators import PsiOperator, require_protocol
from pfb_imaging.prox.l21 import mad_rms
from pfb_imaging.utils import logging as pfb_logging

log = pfb_logging.get_logger("AIRI")


def read_shelf(path: str | Path) -> list[tuple[float, Path]]:
    """Read a denoiser shelf.

    Relative network paths resolve against the directory holding the CSV.
    Rows with fewer than two fields are skipped.

    Args:
        path: CSV file with one ``sigma,network`` row per denoiser.

    Returns:
        ``(sigma, network)`` pairs sorted by increasing ``sigma``.

    Raises:
        FileNotFoundError: The CSV or one of its networks does not exist.
        ValueError: The shelf is empty, a sigma is not positive or two rows share a sigma.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"AIRI shelf not found: {path}")
    shelf = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            sigma = float(row[0])
            net = Path(row[1].strip())
            net = net if net.is_absolute() else path.parent / net
            if sigma <= 0:
                raise ValueError(f"AIRI shelf {path}: sigma must be positive, got {sigma}")
            if sigma in shelf:
                raise ValueError(f"AIRI shelf {path}: sigma {sigma} appears twice")
            if not net.is_file():
                raise FileNotFoundError(f"AIRI denoiser not found: {net}")
            shelf[sigma] = net
    if not shelf:
        raise ValueError(f"AIRI shelf is empty: {path}")
    return sorted(shelf.items())


def select_denoiser(shelf_sigmas: list[float], sigma: float, peak: float) -> float:
    """Pick the shelf entry for an image's inverse dynamic range.

    The image is divided by ``sigma / sigma_s`` before denoising, so its noise
    matches the training noise ``sigma_s``. The largest ``sigma_s`` not above
    ``sigma / peak`` keeps the scaled peak at or below one, as in training. A
    dynamic range beyond the shelf gets its smallest ``sigma_s``.

    Args:
        shelf_sigmas: Training noise levels, sorted increasing.
        sigma: Noise standard deviation of the image.
        peak: Estimated peak of the image.

    Returns:
        The selected training noise level.
    """
    if peak <= 0:
        return shelf_sigmas[-1]
    fits = [s for s in shelf_sigmas if s <= sigma / peak]
    return fits[-1] if fits else shelf_sigmas[0]


class AIRI:
    """A denoiser shelf satisfying the ``Regulariser`` Protocol.

    The denoiser stands in for ``prox_{lam g}``, so ``prox`` ignores ``lam``.
    Its strength comes from the noise level that ``calibrate`` sets before each
    backward solve, and stays fixed during that solve.

    Args:
        psi: An ``IdentityPsi`` over the image cube. Each band is denoised on its own.
        shelf: Path to the shelf CSV, see :func:`read_shelf`.
        rmsfactor: Multiplies the noise level handed to the denoiser.
        gamma: The PFB step ``gamma`` in ``xtilde = model + gamma * update``.
        device: ``cpu`` or ``cuda``. CUDA needs the ``onnxruntime-gpu`` build
            and falls back to the CPU with a warning when it is missing.
        tile_size: Denoise in tiles with this many kept pixels a side.
            None denoises the whole image at once.
        tile_margin: Pixels of overlap on each side of a tile, discarded after denoising.
        nthreads: Threads for CPU inference.

    Raises:
        TypeError: ``psi`` does not satisfy ``PsiOperator``.
        ValueError: ``psi`` has more than one basis, or the tiling is invalid.
    """

    def __init__(
        self,
        psi,
        shelf: str | Path,
        rmsfactor: float = 1.0,
        gamma: float = 1.0,
        device: str = "cpu",
        tile_size: int | None = None,
        tile_margin: int = 16,
        nthreads: int = 1,
    ):
        require_protocol(psi, PsiOperator, "psi")
        if psi.nbasis != 1:
            raise ValueError(f"AIRI denoises images, so psi must have one basis, got {psi.nbasis}")
        if tile_size is not None and tile_size < 1:
            raise ValueError(f"tile_size must be positive, got {tile_size}")
        if tile_margin < 0:
            raise ValueError(f"tile_margin must be non-negative, got {tile_margin}")
        self.psi = psi
        self.nu = 1.0
        self.rmsfactor = rmsfactor
        self.gamma = gamma
        self.tile_size = tile_size
        self.tile_margin = tile_margin
        self._shelf = dict(read_shelf(shelf))
        self._sigmas = list(self._shelf)
        log.info(f"Loaded {len(self._sigmas)} AIRI denoisers from {shelf}, sigma = {self._sigmas}")

        self._providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if "CUDAExecutionProvider" in ort.get_available_providers():
                self._providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                log.warning("CUDA requested but this onnxruntime has no CUDA provider; denoising on the CPU")
        elif device != "cpu":
            raise ValueError(f"Unknown AIRI device '{device}'")
        self._session_options = ort.SessionOptions()
        self._session_options.intra_op_num_threads = nthreads
        self._sessions = {}
        # per band: the selected training sigma and the scale applied around the network
        self.shelf_sigma = None
        self.scale = None

    def _session(self, shelf_sigma: float) -> ort.InferenceSession:
        """Load a denoiser once and cache it."""
        if shelf_sigma not in self._sessions:
            self._sessions[shelf_sigma] = ort.InferenceSession(
                str(self._shelf[shelf_sigma]), sess_options=self._session_options, providers=self._providers
            )
        return self._sessions[shelf_sigma]

    def calibrate(self, xtilde: np.ndarray, update: np.ndarray, step: float) -> None:
        """Set each band's noise level and denoiser for the next backward solve.

        The noise in ``xtilde = model + gamma * update`` is that of
        ``gamma * update``: the model holds little noise, and the update tends to
        the residual in Jy/pixel. So band ``b`` gets

        ``sigma_b = rmsfactor * gamma * mad_rms(update_b) * sqrt(step)``

        where ``step`` is the forward-backward step times the gradient's
        Lipschitz constant ``hessnorm / gamma``. If the Hessian were
        ``hessnorm * I`` and ``step`` one, a single forward-backward iteration
        would land on ``xtilde`` and the solve would be one denoise of
        ``xtilde``. That fixes the noise level. A denoiser at ``sigma``
        approximates the prox of ``sigma**2`` times its implicit prior, so
        ``sigma`` scales with ``sqrt(step)`` to keep the fixed point of the
        solve when the step changes.

        Args:
            xtilde: The backward step's target ``model + gamma * update``, band, Y, X.
            update: The forward step's update, same shape.
            step: Forward-backward step in units of ``gamma / hessnorm``.
        """
        nband = xtilde.shape[0]
        self.shelf_sigma = np.zeros(nband)
        self.scale = np.zeros(nband)
        for b in range(nband):
            u = update[b]
            u = u[u != 0]
            rms = mad_rms(u) if u.size else 0.0
            if not (np.isfinite(rms) and rms > 0):
                rms = float(np.std(u)) if u.size else 0.0
            sigma = self.rmsfactor * self.gamma * rms * np.sqrt(step)
            peak = float(np.abs(xtilde[b]).max())
            if not (np.isfinite(sigma) and sigma > 0):
                # an empty or constant update: nothing to denoise
                self.shelf_sigma[b] = np.nan
                self.scale[b] = 0.0
                log.info(f"AIRI band {b}: no noise in the update, the denoiser is skipped")
                continue
            self.shelf_sigma[b] = select_denoiser(self._sigmas, sigma, peak)
            self.scale[b] = sigma / self.shelf_sigma[b]
            log.info(
                f"AIRI band {b}: sigma = {sigma:.3e}, peak = {peak:.3e}, "
                f"denoiser sigma = {self.shelf_sigma[b]:.3e}, scale = {self.scale[b]:.3e}"
            )

    def denoise(self, image: np.ndarray, band: int) -> np.ndarray:
        """Apply band ``band``'s denoiser to one image.

        Args:
            image: Real image in Y, X order.
            band: Band whose calibration to use.

        Returns:
            The denoised image in float64.

        Raises:
            RuntimeError: ``calibrate`` has not been called.
        """
        if self.scale is None:
            raise RuntimeError("AIRI is not calibrated; call calibrate() before prox()")
        scale = self.scale[band]
        if scale == 0:
            return image.astype(np.float64, copy=True)
        session = self._session(self.shelf_sigma[band])
        name = session.get_inputs()[0].name
        x = (image / scale).astype(np.float32)

        def run(tile):
            return session.run(None, {name: tile[None, None]})[0][0, 0]

        if self.tile_size is None:
            out = run(x)
        else:
            out = _tiled(run, x, self.tile_size, self.tile_margin)
        return out.astype(np.float64) * scale

    def prox(self, v, vout, lam, sigma=1.0):
        """Denoise ``v / sigma`` band by band into ``vout``.

        Args:
            v: Coefficients of shape ``(nband, 1, ny, nx)``.
            vout: Writable output of the same shape.
            lam: Ignored. The denoiser's strength is set by ``calibrate``.
            sigma: Positive divisor applied to ``v``.
        """
        for b in range(v.shape[0]):
            vout[b, 0] = self.denoise(v[b, 0] / sigma, b)


def _tiled(run, x: np.ndarray, tile_size: int, margin: int) -> np.ndarray:
    """Apply ``run`` to overlapping tiles of ``x`` and keep each tile's interior.

    The image is zero-padded by ``margin`` and up to a whole number of tiles on
    each axis. Each tile is ``tile_size + 2 * margin`` a side, and its margins
    are dropped, so seams sit at least ``margin`` pixels from a tile edge.
    """
    ny, nx = x.shape
    nty = -(-ny // tile_size)
    ntx = -(-nx // tile_size)
    padded = np.pad(x, ((margin, nty * tile_size - ny + margin), (margin, ntx * tile_size - nx + margin)))
    out = np.empty((nty * tile_size, ntx * tile_size), dtype=x.dtype)
    full = tile_size + 2 * margin
    for i in range(nty):
        for j in range(ntx):
            y0, x0 = i * tile_size, j * tile_size
            tile = run(np.ascontiguousarray(padded[y0 : y0 + full, x0 : x0 + full]))
            out[y0 : y0 + tile_size, x0 : x0 + tile_size] = tile[
                margin : margin + tile_size, margin : margin + tile_size
            ]
    return out[:ny, :nx]
