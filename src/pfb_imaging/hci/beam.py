"""Evaluate the primary beam for an HCI image or injected source."""

import numpy as np
from astropy import units
from astropy.coordinates import SkyCoord
from astropy.time import Time
from meerkat_beams.cache import SUPPORTED_BANDS
from meerkat_beams.utils import BeamWizard

from pfb_imaging.utils.beam import BEAM_PA_TOLERANCE_DEG, beam_on_image_grid, beam_wizard_options

# meerkat-beams band names --beam-model accepts (D25)
MEERKAT_BEAM_BANDS = SUPPORTED_BANDS


def hci_beam_band(beam_model: str | None) -> str | None:
    """Validate ``--beam-model`` as a meerkat-beams band name, as imager and degrid take it.

    Args:
        beam_model: a band name or auto (case-insensitive), or None for no beam correction.

    Returns:
        The upper-cased band, AUTO, or None.

    Raises:
        ValueError: if beam_model is not one of ``MEERKAT_BEAM_BANDS``. katbeam is refused
            because the hci beam paths need a BeamWizard.
    """
    if beam_model is None:
        return None
    band = str(beam_model).upper()
    if band != "AUTO" and band not in MEERKAT_BEAM_BANDS:
        raise ValueError(
            f"--beam-model must be a meerkat-beams band ({', '.join(MEERKAT_BEAM_BANDS)}) or auto; got {beam_model!r}"
        )
    return band


def hci_beam_wizard(band: str) -> BeamWizard:
    """The BeamWizard hci images with: BDS-only, as imager and degrid build theirs.

    No image is attached, so the wizard has no default pointing and every call
    must say where the dishes point: a forgotten pointing raises instead of
    silently falling back to the cube centre, which is wrong for every image
    whose pointing is not the cube centre (OTF, mosaics; #402, #417). Built with
    the same lambda/D frequency extrapolation as imager and degrid
    (``BEAM_FREQ_EXTRAPOLATION``), so band-edge channels do not raise.

    Args:
        band: Resolved receiver band name.

    Returns:
        A wizard for evaluating the primary beam at explicit pointings.
    """
    return BeamWizard(**beam_wizard_options(band))


def beam_gain_for_source(beam_model, ra_deg, dec_deg, product, utime, time, freq, pointing):
    """Return the Stokes power beam at a fixed sky position on the (row, chan) grid.

    Used to attenuate injected transients by the primary beam in the original
    (un-rephased) frame, so the gain must be evaluated on the same grid as the
    dynamic spectrum it multiplies.

    Args:
        beam_model: BeamWizard instance.
        ra_deg: Source right ascension in degrees.
        dec_deg: Source declination in degrees.
        product: Stokes product string. Transients are injected into the first
            (I, Q, U, V ordered) Stokes plane only, so that product's beam is used.
        utime: unique times of this chunk (MJD seconds).
        time: per-row times of this chunk (MJD seconds).
        freq: channel frequencies (Hz).
        pointing: this chunk's pointing, the field's original phase centre (rad).
            In OTF data every snapshot has its own (#417).

    Returns:
        (time.size, freq.size) power beam gain.
    """
    assert isinstance(beam_model, BeamWizard), "Only BeamWizard instances currently supported as beam_model."
    prod = sorted(set(product))[0]
    # returns (nchan, ntime) on this chunk's own grid, so no interpolation is needed
    gain = beam_model.get_time_variable_beamgain(
        SkyCoord(ra_deg * units.deg, dec_deg * units.deg, frame="fk5"),
        times=Time(utime / (24 * 3600), format="mjd"),
        freq=freq,
        var="nstokes",
        i=prod,
        j=prod,
        pointing_centre=SkyCoord(pointing[0] * units.rad, pointing[1] * units.rad),
    )
    # rows are grouped by time so expand the unique time axis onto rows
    return gain.T[np.searchsorted(utime, time)]


def beam_for_band(
    beam_model,
    utime,
    product,
    real_type,
    freq_out,
    radec,
    radec_new,
    cell_rad,
    nx,
    ny,
    l0=0.0,
    m0=0.0,
    nthreads=1,
):
    """Return the Stokes power beam on the output image grid.

    The rotation-averaged beam is evaluated on the BDS grid about the pointing
    ``radec``, whose parallactic angles it takes, then placed on the image grid
    about ``radec_new`` by ``utils.beam.beam_on_image_grid``, the imager's own
    placement. Passing ``phase_centre=pointing`` keeps the BDS grid about the
    pointing: the placement already maps pointing to tangent point, and
    mapping in the wizard too would apply the offset twice.

    Contract: (len(product), ny, nx) in cube/FITS (Y, X) order, matching the
    image-space arrays in stokes2im.image_item (docs/wiki/image-and-beam-orientation.md).

    Args:
        beam_model: BeamWizard instance, or None for a unit beam.
        utime: unique times of this chunk (MJD seconds).
        product: Stokes product string.
        real_type: dtype of the returned maps.
        freq_out: frequency to evaluate the beam at (Hz).
        radec: the field's pointing, its original phase centre (rad).
        radec_new: the image tangent point (rad).
        cell_rad: image cell size (rad).
        nx: image pixels along x.
        ny: image pixels along y.
        l0: image-centre offset from the tangent point (rad), from ``--target``.
        m0: as ``l0``, for m.
        nthreads: threads for the rotation average and the placement.

    Returns:
        (len(product), ny, nx) power beam.
    """
    if beam_model is None:
        return np.ones((len(product), ny, nx), dtype=real_type)
    assert isinstance(beam_model, BeamWizard), "Only BeamWizard instances currently supported as beam_model."
    # should we compute a weighted mean over freq instead of interpolating here?
    bds = beam_model.bds
    l_beam = bds.X.values
    m_beam = bds.Y.values
    t_beam = Time(utime / (24 * 3600), format="mjd")
    pointing = SkyCoord(radec[0] * units.rad, radec[1] * units.rad)
    # get_rotation_averaged_beam returns (Y, X)-ordered maps
    # (see docs/wiki/image-and-beam-orientation.md)
    beam = np.zeros((len(product), m_beam.size, l_beam.size), dtype=np.float64)
    freq_out = float(np.asarray(freq_out).item())
    # sorted to match the I, Q, U, V Stokes axis of the data (stokes_expr_funcs)
    for i, p in enumerate(sorted(set(product))):
        beam[i], _ = beam_model.get_rotation_averaged_beam(
            l=l_beam,
            m=m_beam,
            times=t_beam,
            freq=np.array([freq_out]),  # TODO - can we fold in the variance due to finite bandwidth?
            time_stepping=1,
            pixel_stepping=1,
            var="nstokes",
            i=p,
            j=p,
            verbose=0,
            pointing_centre=pointing,
            phase_centre=pointing,
            nthreads=nthreads,
            pa_tolerance=BEAM_PA_TOLERANCE_DEG,
        )
    pbeam = beam_on_image_grid(beam, l_beam, m_beam, radec, radec_new, cell_rad, nx, ny, l0, m0, nthreads)
    return pbeam.astype(real_type)
