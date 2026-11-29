import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from meerkat_beams.utils import beam_on_grid
from pfb_model_spec.utils.degrid import pixel_lm
from reproject.array_utils import map_coordinates
from reproject.wcs_utils import pixel_to_pixel_with_roundtrip
from scipy.constants import c as lightspeed

from pfb_imaging.operators.gridder import wgridder_conventions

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


class BeamReprojection:
    """``reproject_interp`` from a beam grid to an hci image grid, with the coordinate map kept.

    ``reproject_interp`` spends nearly all its time mapping every output pixel to
    an input pixel through astropy's WCS (``pixel_to_pixel_with_roundtrip``),
    and only a fraction interpolating. The map depends on the two grids and the
    two directions, not on the beam values, so an hci worker that images many
    integrations of one field computes it once (#358: 18 s of a 28 s 3840^2
    image). Calling the object reproduces ``reproject_interp(..., order=1)``
    followed by zeroing outside the footprint exactly: the same map, the same
    ``reproject.array_utils.map_coordinates`` and the same float64 output.

    Args:
        l_beam: 1D l coordinates of the beam columns (deg, East positive), uniform.
        m_beam: 1D m coordinates of the beam rows (deg, North positive), uniform.
        radec0: original pointing direction (rad).
        radecf: output image phase centre to project to (rad).
        cell_deg_out: output cell size (deg).
        nxo: number of output X pixels.
        nyo: number of output Y pixels.
        l0: image-centre offset from the tangent point in radians (--target).
        m0: as ``l0``, for m.
    """

    def __init__(self, l_beam, m_beam, radec0, radecf, cell_deg_out, nxo, nyo, l0=0.0, m0=0.0):
        dl = l_beam[1] - l_beam[0]
        dm = m_beam[1] - m_beam[0]

        # WCS describing the beam grid around the pointing direction
        wcs_ref = WCS(naxis=2)
        wcs_ref.wcs.ctype = ["RA---SIN", "DEC--SIN"]
        wcs_ref.wcs.cdelt = np.array((dl, dm))
        wcs_ref.wcs.cunit = ["deg", "deg"]
        wcs_ref.wcs.crval = np.array((np.rad2deg(radec0[0]), np.rad2deg(radec0[1])))
        # 1-based crpix of the zero-offset pixel
        wcs_ref.wcs.crpix = [1.0 - l_beam[0] / dl, 1.0 - m_beam[0] / dm]

        # target WCS = the hci output header (hci_common.build_scaffold)
        wcs_target = WCS(naxis=2)
        wcs_target.wcs.ctype = ["RA---SIN", "DEC--SIN"]
        wcs_target.wcs.cdelt = np.array((-cell_deg_out, cell_deg_out))
        wcs_target.wcs.cunit = ["deg", "deg"]
        wcs_target.wcs.crval = np.array((np.rad2deg(radecf[0]), np.rad2deg(radecf[1])))
        # facet convention (see utils.fits.set_wcs): RA axis has cdelt = -cell, so
        # centring the image on the target shifts crpix by +l0/cell; Dec by -m0/cell
        wcs_target.wcs.crpix = [
            1 + nxo // 2 + np.rad2deg(l0) / cell_deg_out,
            1 + nyo // 2 - np.rad2deg(m0) / cell_deg_out,
        ]

        # as reproject.interpolation.core._reproject_full: output pixel (row, col) -> input pixel
        rows, cols = np.meshgrid(np.arange(nyo, dtype=float), np.arange(nxo, dtype=float), indexing="ij")
        pixel_in = pixel_to_pixel_with_roundtrip(wcs_target, wcs_ref, cols.ravel(), rows.ravel())[::-1]
        self.pixel_in = np.array(pixel_in)
        self.shape_in = (m_beam.size, l_beam.size)
        self.shape_out = (nyo, nxo)

    def __call__(self, beam: np.ndarray) -> np.ndarray:
        """Reproject ``(nstokes, m, l)`` (Y, X) beam maps; zero outside their coverage.

        Returns:
            ``(nstokes, nyo, nxo)`` maps in cube (Y, X) order, in ``beam``'s dtype.
        """
        assert beam.shape[1:] == self.shape_in, "Beam maps must be (Y, X)-ordered on the l/m grid"
        pbeam = np.zeros((beam.shape[0],) + self.shape_out, dtype=beam.dtype)
        values = np.empty(self.pixel_in.shape[1])
        for i in range(beam.shape[0]):
            map_coordinates(
                beam[i],
                self.pixel_in,
                order=1,
                cval=np.nan,
                mode="constant",
                output=values,
                max_chunk_size=256 * 1024**2,
            )
            # set beam to zero where it is not defined
            pbeam[i] = np.where(np.isnan(values), 0.0, values).reshape(self.shape_out)
        return pbeam
