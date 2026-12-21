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
from pfb_imaging.utils import logging as pfb_logging

log = pfb_logging.get_logger("AIRI")

# rmsfactor 1 runs at this fraction of the BASP noise heuristic 1/sqrt(2 L). On a
# synthetic MeerKAT-like observation (2 bands, natural weights, 512^2 pixels) it
# left residuals at the noise level (rms 1.05 and 1.04 times a noise-only image),
# while the full heuristic left 1.7 to 2 times the noise and half of it 1.2 to 1.4
# times. A noise level matched to one gradient step (32 times smaller there)
# fitted the noise: residuals at 0.3 times the noise and 3 to 5 times the flux (D73).
NOISE_SCALE = 0.25

# CUDA provider options. NHWC lets cuDNN use its tensor-core convolutions without
# transposes: on a GB10 one 512^2 DnCNN denoise took 47 ms against 58 ms in NCHW,
# with outputs equal to 4e-4 relative.
CUDA_OPTIONS = {"prefer_nhwc": "1"}


def read_shelf(path: str | Path) -> list[tuple[float, Path]]:
    """Read a denoiser shelf.

    Relative network paths resolve against the directory holding the CSV.
    Blank rows, rows starting with ``#`` and a header row (one whose first
    field is not a number) are skipped. In a container only the CSV's
    directory is mounted, so keep the networks under it.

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
        for i, row in enumerate(csv.reader(f)):
            if not row or not row[0].strip() or row[0].lstrip().startswith("#"):
                continue
            if len(row) < 2:
                raise ValueError(f"AIRI shelf {path} line {i + 1}: expected 'sigma,network', got {row}")
            try:
                sigma = float(row[0])
            except ValueError:
                if shelf:
                    raise ValueError(f"AIRI shelf {path} line {i + 1}: sigma '{row[0]}' is not a number") from None
                continue  # a header row
            net = Path(row[1].strip())
            net = net if net.is_absolute() else path.parent / net
            if sigma <= 0:
                raise ValueError(f"AIRI shelf {path}: sigma must be positive, got {sigma}")
            if sigma in shelf:
                raise ValueError(f"AIRI shelf {path}: sigma {sigma} appears twice")
            if not net.is_file():
                raise FileNotFoundError(
                    f"AIRI denoiser not found: {net}. In a container only the shelf's directory "
                    f"{path.parent} is mounted, so networks must sit under it."
                )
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
        wsum: The weight sum that normalises the Hessian (the total over bands),
            so that a band's Hessian norm times ``wsum`` is the Lipschitz
            constant of its data term with whitened visibilities.
        device: ``cpu`` or ``cuda``. CUDA needs the ``onnxruntime-gpu`` build
            and falls back to the CPU with a warning when it is missing.
        tile_size: Denoise in tiles with this many kept pixels a side.
            None denoises the whole image at once.
        tile_margin: Pixels of overlap on each side of a tile, discarded after denoising.
        nthreads: Threads for CPU inference.

    Raises:
        TypeError: ``psi`` does not satisfy ``PsiOperator``.
        ValueError: ``psi`` has more than one basis, the tiling is invalid, or
            a network does not take one float32 image of the image or tile size.
    """

    def __init__(
        self,
        psi,
        shelf: str | Path,
        rmsfactor: float = 1.0,
        wsum: float = 1.0,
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
        if not (np.isfinite(wsum) and wsum > 0):
            raise ValueError(f"wsum must be positive, got {wsum}")
        self.psi = psi
        self.nu = 1.0
        self.rmsfactor = rmsfactor
        self.wsum = float(wsum)
        self.tile_size = tile_size
        self.tile_margin = tile_margin
        self._shelf = dict(read_shelf(shelf))
        self._sigmas = list(self._shelf)
        log.info(f"Loaded {len(self._sigmas)} AIRI denoisers from {shelf}, sigma = {self._sigmas}")

        self._providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if "CUDAExecutionProvider" in ort.get_available_providers():
                self._providers = [("CUDAExecutionProvider", CUDA_OPTIONS), "CPUExecutionProvider"]
                if hasattr(ort, "preload_dlls"):
                    # find CUDA and cuDNN in the nvidia-* wheels when the host has no system CUDA
                    ort.preload_dlls()
            else:
                log.warning("CUDA requested but this onnxruntime has no CUDA provider; denoising on the CPU")
        elif device != "cpu":
            raise ValueError(f"Unknown AIRI device '{device}'")
        self._session_options = ort.SessionOptions()
        self._session_options.intra_op_num_threads = nthreads
        # idle inference threads would otherwise spin through the next Hessian call
        self._session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        # load every network now, so a bad one fails before the first major cycle
        if tile_size is None:
            shape = (psi.nymax, psi.nxmax)
        else:
            shape = (tile_size + 2 * tile_margin,) * 2
        self._sessions = {}
        for sigma in self._sigmas:
            try:
                self._sessions[sigma] = ort.InferenceSession(
                    str(self._shelf[sigma]), sess_options=self._session_options, providers=self._providers
                )
            except Exception as err:
                if not isinstance(self._providers[0], tuple):
                    raise
                # a build without these options: retry with the defaults (a bad network fails again)
                log.info(f"onnxruntime refused CUDA options {CUDA_OPTIONS} ({err}); using its defaults")
                self._providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self._sessions[sigma] = ort.InferenceSession(
                    str(self._shelf[sigma]), sess_options=self._session_options, providers=self._providers
                )
            _check_network(self._sessions[sigma], self._shelf[sigma], shape)
        if device == "cuda" and len(self._providers) > 1:
            used = self._sessions[self._sigmas[0]].get_providers()
            if "CUDAExecutionProvider" not in used:
                log.warning(f"onnxruntime could not start CUDA (see its log above); denoising with {used}")
            else:
                log.info("AIRI denoising on the GPU")
        # per band: the selected training sigma and the scale applied around the network
        self.shelf_sigma = None
        self.scale = None

    def calibrate(self, xtilde: np.ndarray, hessnorm, step) -> None:
        """Set each band's noise level and denoiser for the next backward solve.

        The backward solve is AIRI's forward-backward iteration on band ``b``'s
        data, whose gradient has Lipschitz constant ``L_b = hessnorm_b * wsum``
        once the visibilities are whitened. BASP's heuristic gives the denoiser
        the noise level of the least-squares image of a perfectly conditioned
        operator with that norm, ``1 / sqrt(2 L_b)``. So band ``b`` gets

        ``sigma_b = rmsfactor * NOISE_SCALE * sqrt(step_b / (2 * hessnorm_b * wsum))``

        This assumes natural weights, ``1 / sigma**2`` per visibility. The noise
        added by a single gradient step is smaller by ``sqrt(L_b / psf_peak_b)``,
        which is large for sparse uv coverage, and a denoiser at that level
        fits the noise. ``step_b`` is band ``b``'s forward-backward step in
        units of ``gamma / hessnorm_b``; ``make_airi`` runs at one. A denoiser
        at ``sigma`` stands in for the prox of ``sigma**2`` times its implicit
        prior, so ``sigma`` scales with ``sqrt(step)``.

        Args:
            xtilde: The backward step's target ``model + gamma * update``, band, Y, X.
                Its peak sets each band's dynamic range.
            hessnorm: Each band's Hessian norm, shape ``(nband,)``, or one for all bands.
            step: Each band's forward-backward step in units of
                ``gamma / hessnorm_b``, shape ``(nband,)``, or one for all bands.

        Raises:
            ValueError: A Hessian norm or step is not positive.
        """
        nband = xtilde.shape[0]
        hessnorm = np.broadcast_to(np.asarray(hessnorm, dtype=float), (nband,))
        step = np.broadcast_to(np.asarray(step, dtype=float), (nband,))
        if not (np.all(np.isfinite(hessnorm)) and np.all(hessnorm > 0)):
            raise ValueError(f"every band needs a positive Hessian norm, got {hessnorm}")
        if not (np.all(np.isfinite(step)) and np.all(step > 0)):
            raise ValueError(f"every band needs a positive step, got {step}")
        sigma = self.rmsfactor * NOISE_SCALE * np.sqrt(step / (2.0 * hessnorm * self.wsum))
        self.shelf_sigma = np.zeros(nband)
        self.scale = np.zeros(nband)
        for b in range(nband):
            peak = float(np.abs(xtilde[b]).max())
            self.shelf_sigma[b] = select_denoiser(self._sigmas, sigma[b], peak)
            self.scale[b] = sigma[b] / self.shelf_sigma[b]
            log.info(
                f"AIRI band {b}: sigma = {sigma[b]:.3e}, peak = {peak:.3e}, "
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
        session = self._sessions[self.shelf_sigma[band]]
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


def _check_network(session: ort.InferenceSession, path: Path, shape: tuple[int, int]) -> None:
    """Check that a network maps one float32 ``(1, 1, ny, nx)`` image to one image.

    Raises:
        ValueError: The network has other inputs or outputs, a non-float32
            input, or a fixed spatial size other than ``shape``.
    """
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) < 1:
        raise ValueError(f"AIRI denoiser {path} must take one input, it takes {len(inputs)}")
    inp = inputs[0]
    if inp.type != "tensor(float)":
        raise ValueError(f"AIRI denoiser {path} must take float32 input, it takes {inp.type}")
    if len(inp.shape) != 4:
        raise ValueError(f"AIRI denoiser {path} must take a (1, 1, ny, nx) input, its input is {inp.shape}")
    for dim, want in zip(inp.shape[2:], shape):
        if isinstance(dim, int) and dim != want:
            raise ValueError(
                f"AIRI denoiser {path} has fixed input size {tuple(inp.shape[2:])} but receives {shape}; "
                "make --airi-tile-size plus twice --airi-tile-margin match it"
            )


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
