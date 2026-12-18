"""Select MeerKAT receiver bands and place primary beams on output image grids."""

from collections.abc import Iterable

import numpy as np
import xarray as xr
from astropy import units as u
from astropy.coordinates import SkyCoord
from meerkat_beams.bands import identify_band
from meerkat_beams.utils import beam_on_grid
from pfb_model_spec.utils.degrid import pixel_lm
from scipy.constants import c as lightspeed

from pfb_imaging.operators.gridder import wgridder_conventions
from pfb_imaging.utils.baselines import MEERKAT_TELESCOPE_NAMES
from pfb_imaging.utils.msv4 import channel_widths

# meerkat-beams merges parallactic angles that agree to within this many degrees
# before rotation-averaging (landmanbester/meerkat-beams#39). Within 1 deg of the
# pointing centre merging at up to 1 deg moves the map by ~1e-7 of the peak, so
# 0.1 deg costs nothing measurable and cuts a 37-integration piece to ~9 angles.
BEAM_PA_TOLERANCE_DEG = 0.1

# Every BeamWizard pfb builds may evaluate up to one BDS channel past the beam
# cube's frequency range, by lambda/D scaling of the edge plane (meerkat-beams
# D19). The MdV-2026 products stop one channel short of each receiver band
# edge, so band-edge chunks and pieces would otherwise raise (D55, D59).
BEAM_FREQ_EXTRAPOLATION = "scale"

# Pass 1 evaluates the beam on a small field-centred grid and pass 2 places it on
# the image grid bilinearly (#365). The placement's worst error, in the main lobe,
# measured (h / (lambda_min / D))^2 for a cell h on the meerkat-beams L cube, so
# a tolerance tol gives h = sqrt(tol) * lambda_min / D
# (docs/experiments/beam_time_gradient.md). 1e-4 is ~10x below the smallest
# beam effect measured there.
BEAM_CELL_TOL = 1e-4
# dish diameter (m) behind each meerkat-beams product: the largest dish in the
# group, which bounds the error from above for every group
BEAM_DISH_DIAMETER = {None: 13.5, "MM": 13.5, "MPM": 15.0, "MPMP": 15.0}


def detect_beam_band(node: xr.DataTree) -> str:
    """Select the MeerKAT beam from a node's telescope and full, uncut spectral window.

    The passbands and matching rules are meerkat-beams' (``meerkat_beams.bands``,
    its D23). This reads what they need from the MSv4 node: the window's frequency
    extent, the receiver labels in its spectral-window and frequency-group names,
    and the widths of its two edge channels.

    Args:
        node: MSv4 partition before frequency selection.

    Returns:
        Receiver band name for the beam model.

    Raises:
        ValueError: Telescope, frequencies or receiver metadata prevent identification.
    """
    telescope = node["antenna_xds"].attrs.get("overall_telescope_name")
    if str(telescope).strip().lower() not in MEERKAT_TELESCOPE_NAMES:
        raise ValueError(f"--beam-model auto needs a MeerKAT telescope; {node.path} reports {telescope!r}")
    freq = node.ds.frequency
    values = freq.values
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"--beam-model auto requires finite channel frequencies in {node.path}")
    # descending windows reverse which channel is the low edge
    edges = [int(values.argmin()), int(values.argmax())]
    widths = channel_widths(node.ds).isel(frequency=edges).values
    labels = [freq.attrs.get(key) for key in ("spectral_window_name", "frequency_group_name")]
    try:
        return identify_band(values[edges[0]], values[edges[1]], labels=labels, edge_widths=tuple(widths))
    except ValueError as e:
        raise ValueError(f"--beam-model auto, {node.path}: {e}. Select an explicit --beam-model.") from e


def beam_frequency_ranges(nodes: Iterable[tuple[str, np.ndarray]]) -> dict[str, tuple[float, float]]:
    """Bound the selected frequencies per receiver without concatenating scans' channel arrays.

    Automatic detection already checked that each full spectral window is finite.
    The beam wizard checks a continuous interval, so its two extrema suffice.

    Args:
        nodes: Receiver names paired with nonempty arrays of selected frequencies in Hz.

    Returns:
        Lowest and highest selected frequency in Hz for each receiver.
    """
    ranges = {}
    for band, freq in nodes:
        lo, hi = ranges.get(band, (np.inf, -np.inf))
        ranges[band] = (min(lo, float(freq.min())), max(hi, float(freq.max())))
    return ranges


def beam_wizard_options(band: str, group: str | None = None) -> dict[str, str]:
    """Build a detached wizard recipe for the requested band and baseline group.

    Args:
        band: Receiver band name.
        group: Dish-pair class, or None or ``"all"`` for the default beam.

    Returns:
        BeamWizard keyword arguments, including the band-edge extrapolation policy.
    """
    options = {"band": band, "freq_extrapolation": BEAM_FREQ_EXTRAPOLATION}
    if group not in (None, "all"):
        options["group"] = group
    return options


def beam_grid(max_freq: float, dish_diameter: float, radius_deg: float, tol: float = BEAM_CELL_TOL) -> np.ndarray:
    """The field-centred beam axis (deg) for bilinear placement onto an image.

    The cell is ``sqrt(tol) * lambda_min / D``, so bilinear interpolation errs by
    at most ~``tol`` of the peak in the main lobe. The axis is symmetric about the
    pointing, with a node on it, and reaches at least ``radius_deg`` plus one
    cell; pass 1 uses it for both l and m.

    Args:
        max_freq: Highest frequency gridded (Hz).
        dish_diameter: Largest dish diameter the beam describes (m).
        radius_deg: Distance from the pointing to the farthest image pixel (deg).
        tol: Maximum main-lobe placement error, as a fraction of the peak.

    Returns:
        1D axis in degrees.
    """
    cell = np.rad2deg(np.sqrt(tol) * lightspeed / max_freq / dish_diameter)
    half = int(np.ceil(radius_deg / cell)) + 1
    return np.arange(-half, half + 1) * cell


def beam_on_image_grid(
    beam_small: np.ndarray,
    l_beam: np.ndarray,
    m_beam: np.ndarray,
    radec: np.ndarray,
    radec_grid: np.ndarray,
    cell_rad: float,
    nx: int,
    ny: int,
    l0: float = 0.0,
    m0: float = 0.0,
    nthreads: int = 1,
) -> np.ndarray:
    """Place a pointing-centred beam onto the (Y, X) output image grid.

    One path for every imager partition and every hci image: each pixel's sky ``(l, m)`` under the
    wgridder conventions (East at low x, North at high y; the same ``pixel_lm``
    degrid evaluates its beam on, #355) is rotated from the image tangent point
    to the field's pointing and bilinearly interpolated in ``beam_small``
    (meerkat-beams ``beam_on_grid``). A pixel outside the small grid is 0; the
    imager driver sizes the grid to cover every image within ``--max-field-of-view``,
    less what the beam cube cannot reach (``field_beam_axis``, D66), and hci uses
    the BDS's own grid.

    Args:
        beam_small: `(ncorr, m_beam.size, l_beam.size)` (Y, X)-ordered maps
            centred on the field's pointing.
        l_beam: 1D l of the beam columns (deg, East positive), uniform.
        m_beam: 1D m of the beam rows (deg, North positive), uniform.
        radec: The field's pointing centre (rad).
        radec_grid: The image tangent point (rad).
        cell_rad: Image cell size (rad).
        nx: Image pixels along x.
        ny: Image pixels along y.
        l0: Image-centre offset from the tangent point (rad).
        m0: Image-centre offset from the tangent point (rad).
        nthreads: Threads over output rows.

    Returns:
        `(ncorr, ny, nx)` float64 beam on the image grid, without the n-term.
    """
    flip_u, flip_v, _, x0, y0 = wgridder_conventions(l0, m0)
    geom = {"nx": nx, "ny": ny, "cell_rad": cell_rad, "x0": x0, "y0": y0, "flip_u": flip_u, "flip_v": flip_v}
    l_px, m_px = pixel_lm(geom)
    return beam_on_grid(
        np.asarray(beam_small, dtype=np.float64),
        l_beam,
        m_beam,
        SkyCoord(ra=radec[0] * u.rad, dec=radec[1] * u.rad),
        SkyCoord(ra=radec_grid[0] * u.rad, dec=radec_grid[1] * u.rad),
        np.rad2deg(l_px),
        np.rad2deg(m_px),
        nthreads=nthreads,
    )
