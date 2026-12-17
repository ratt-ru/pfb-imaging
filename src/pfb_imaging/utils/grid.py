"""Gridder precision limits and image, PSF and weighting grid sizes."""

import logging

import numpy as np
from ducc0.fft import good_size
from scipy.constants import c as lightspeed

# Smallest --epsilon ducc0's wgridder has a kernel for, keyed on the two things
# its kernel table is indexed by: the data type (--precision) and the kernel
# dimension, which is 3 when w-gridding is on and 2 when it is off.
#
# These are EXACT boundaries, not safe round numbers: each value is accepted and
# the next representable double below it is refused, bisected over vis2dirty
# against ducc0 0.41.0 and pinned in both directions by
# tests/test_imager_precision.py::test_gridder_epsilon_floor_is_duccs_boundary,
# which fails if a ducc upgrade moves them. An earlier version of this table
# used the first known-good probe point (1e-6 / 1e-12) as the floor, which
# refused requests ducc would have served.
#
# Below the floor ducc raises a bare C++ assertion ("No appropriate kernel
# found") which reaches the user through a RayTaskError naming neither
# --epsilon nor --precision -- and, in the imager, only in pass 2, after pass 1
# has written the whole scratch store (#340). Hence the up-front check.
GRIDDER_EPSILON_FLOOR = {
    ("single", True): 8.0898294e-07,
    ("single", False): 4.4514883e-07,
    ("double", True): 1.6277483e-14,
    ("double", False): 7.1866641e-15,
}

GRIDDER_PRECISIONS = ("single", "double")


def check_gridder_epsilon(precision: str, epsilon: float, do_wgridding: bool = True) -> None:
    """Check the requested gridder accuracy against the ducc0 kernel limits.

    Args:
        precision: Data precision, either ``single`` or ``double``.
        epsilon: Requested gridder accuracy.
        do_wgridding: Select the 3-D kernel when enabled and the 2-D kernel
            otherwise. Each has its own minimum achievable error.

    Raises:
        ValueError: Unknown precision, non-finite accuracy or a request
            below the minimum for this precision and kernel.
    """
    if precision not in GRIDDER_PRECISIONS:
        raise ValueError(f"Unknown --precision {precision!r}; expected one of {list(GRIDDER_PRECISIONS)}.")
    # Before the comparison, because every comparison against NaN is False: a
    # NaN epsilon would sail through the floor check and fail late inside ducc,
    # which is the exact failure this guard exists to replace. inf is refused
    # for the same reason it is meaningless.
    if not np.isfinite(epsilon):
        raise ValueError(f"--epsilon must be a finite positive number, got {epsilon!r}.")
    floor = GRIDDER_EPSILON_FLOOR[(precision, bool(do_wgridding))]
    if epsilon < floor:
        kernel = "3-D (w-gridding on)" if do_wgridding else "2-D (w-gridding off)"
        # Only single precision has somewhere to escape to; telling a double
        # run to "use --precision double" is advice it has already taken.
        escape = " or use --precision double" if precision == "single" else ""
        raise ValueError(
            f"--epsilon {epsilon:g} is unreachable at --precision {precision}: ducc0's "
            f"wgridder has no {precision}-precision {kernel} kernel below {floor:.6g}. "
            f"Raise --epsilon to at least {floor:.6g}{escape}."
        )


def even_good_size(size: int) -> int:
    """Return the first even FFT-friendly length at or above the requested size.

    Args:
        size: Minimum number of pixels along one axis.
    """
    size = good_size(size)
    while size % 2:
        size = good_size(size + 1)
    return size


def set_image_size(
    max_blength: float,
    max_freq: float,
    field_of_view: float,
    super_resolution_factor: float,
    cell_size: float | None = None,
    nx: int | None = None,
    ny: int | None = None,
    psf_oversize: float = 2.0,
    log: logging.Logger | None = None,
) -> tuple[int, int, int, int, float, float, float]:
    """Plan the image and PSF grids for the longest sampled baseline.

    Args:
        max_blength: Maximum baseline length in metres.
        max_freq: Highest observing frequency in Hz.
        field_of_view: Requested image diameter in degrees for automatic sizing.
            Allow at least one pixel. Smaller diameters round down to a zero-sized grid.
        super_resolution_factor: Divide the Nyquist interval by this factor
            when the caller supplies no pixel size.
        cell_size: Explicit pixel width in arcseconds.
        nx: Even image width in pixels. Omit for an automatic square grid.
        ny: Even image height, defaulting to the explicit width.
        psf_oversize: PSF to image size ratio. Zero selects a 128-pixel square.
        log: Logger for the grid choice and sampling warnings.

    Returns:
        Image width and height, PSF width and height, Nyquist interval in
        radians, pixel width in radians and pixel width in degrees.

    Raises:
        NotImplementedError: An explicit image dimension is odd.
    """
    if log is None:
        log = logging.getLogger(__name__)

    # max cell size
    cell_n = 1.0 / (2 * max_blength * max_freq / lightspeed)

    if cell_size is not None:
        cell_rad = cell_size * np.pi / 60 / 60 / 180
        if cell_n / cell_rad < 1 and log is not None:
            log.info(f"Warning - requested cell size of {cell_size} arcseconds could be sub-Nyquist.")
        log.info(f"Super resolution factor = {cell_n / cell_rad}")

    else:
        cell_rad = cell_n / super_resolution_factor
        cell_size = cell_rad * 60 * 60 * 180 / np.pi
        log.info(f"Cell size set to {cell_size} arcseconds")

    cell_deg = np.rad2deg(cell_rad)

    if nx is None:
        fov = field_of_view * 3600
        nx = ny = even_good_size(int(fov / cell_size))
    else:
        ny = ny if ny is not None else nx
        if nx % 2 or ny % 2:
            log.error("Only even number of pixels currently supported")
            raise NotImplementedError("Only even number of pixels currently supported")
        fovx = nx * cell_deg
        fovy = ny * cell_deg
        log.info(f"Field of view is ({fovx:.3e},{fovy:.3e}) degrees")

    nx_psf = even_good_size(int(psf_oversize * nx)) if psf_oversize else 128
    ny_psf = even_good_size(int(psf_oversize * ny)) if psf_oversize else 128
    return nx, ny, nx_psf, ny_psf, cell_n, cell_rad, cell_deg
