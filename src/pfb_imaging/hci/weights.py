"""Size and label the folded uv grid and export HCI imaging weight factors."""

import numpy as np

from pfb_imaging.operators.gridder import wgridder_conventions
from pfb_imaging.utils.grid import even_good_size


def padded_axis_size(size: int, min_padding: float) -> int:
    """Return the even FFT-friendly size of an HCI weighting grid axis.

    Args:
        size: Number of image pixels along this axis.
        min_padding: Grid to image size ratio before integer truncation.
    """
    return even_good_size(int(min_padding * size))


def weight_grid_signs() -> tuple[float, float]:
    """Return the signs ``(usign, vsign)`` the HCI Briggs kernels apply to u and v.

    The kernels bin ``usign * u`` and ``vsign * v`` after folding each sample onto
    ``vsign * v >= 0``. They follow pfb's wgridder conventions, so the kernel's u
    axis runs against the image's descending RA axis (D19).
    """
    flip_u, flip_v, *_ = wgridder_conventions(0, 0)
    return (1.0 if flip_u else -1.0), (1.0 if flip_v else -1.0)


def weight_grid_axes(ny_pad: int, nx_pad: int, cell_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre v and u, in wavelengths, of the stored half of a padded HCI weight grid.

    Folding fills only the ``ny_pad // 2`` cells with ``vsign * v >= 0``, so only that half
    is stored. A sample at ``(u, v)`` lands in the cell labelled ``(u, v)`` or ``(-u, -v)``.

    Args:
        ny_pad: Padded grid size along v (even).
        nx_pad: Padded grid size along u (even).
        cell_rad: Image cell size in radians.

    Returns:
        ``(v, u)`` cell centres; ``v`` has ``ny_pad // 2`` entries and ``u`` has ``nx_pad``.
    """
    usign, vsign = weight_grid_signs()
    u = usign * (np.arange(nx_pad) - nx_pad // 2 + 0.5) / (nx_pad * cell_rad)
    v = vsign * (np.arange(ny_pad // 2) + 0.5) / (ny_pad * cell_rad)
    return v, u


def weight_grid_factors(divisor: np.ndarray, sampled: np.ndarray) -> np.ndarray:
    """Applied Briggs factors on the occupied half of the padded grid.

    Args:
        divisor: ``(plane, u, v)`` Briggs divisor from ``counts_to_weights``.
        sampled: ``(plane, u, v)`` cells that held a weighted sample.

    Returns:
        ``(plane, v, u)`` float32 factors on the ``v >= 0`` half
        (``weight_grid_axes``). Sampled cells get ``1 / divisor`` when
        the divisor is positive, or 1 when the kernel retains the natural weight.
        Unsampled cells get 0.
    """
    half = divisor.shape[-1] // 2
    divisor = divisor[..., half:].swapaxes(-2, -1)
    sampled = sampled[..., half:].swapaxes(-2, -1)
    factors = sampled.astype(np.float32, order="C")
    np.divide(1.0, divisor, out=factors, where=sampled & (divisor > 0))
    return factors
