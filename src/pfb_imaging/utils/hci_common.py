"""Cube scaffold, beams and transients for pfb hci. Must not import dask-ms or pyrap.

The FITS header and export helpers live in :mod:`pfb_imaging.utils.fits`.
"""

import dask.array as da
import numpy as np
import xarray as xr
import yaml
from astropy import units
from astropy.coordinates import SkyCoord
from astropy.time import Time
from ducc0.fft import good_size
from meerkat_beams.cache import SUPPORTED_BANDS
from meerkat_beams.utils import BeamWizard

from pfb_imaging import pfb_version
from pfb_imaging.operators.gridder import wgridder_conventions
from pfb_imaging.utils import logging as pfb_logging
from pfb_imaging.utils.beam import BEAM_PA_TOLERANCE_DEG, beam_on_image_grid, beam_wizard_options
from pfb_imaging.utils.fits import hci_fits_header, hci_uv_header
from pfb_imaging.utils.misc import radec_barycentre
from pfb_imaging.utils.transients import generate_transient_spectra

log = pfb_logging.get_logger("HCI")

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
    """
    return BeamWizard(**beam_wizard_options(band))


def default_phase_dir(out_ra: np.ndarray, out_dec: np.ndarray) -> str | None:
    """Barycentre of the distinct pointings, or None when there is only one.

    Pointings are de-duplicated as (ra, dec) pairs: fields sharing an RA or a
    Dec would otherwise leave the two arrays different lengths (#320).

    Args:
        out_ra: RA of every selected partition, radians.
        out_dec: Dec of every selected partition, radians.

    Returns:
        ``'HH:MM:SS,DD:MM:SS'`` for the workers to rephase to, or None for a
        single pointing, which keeps the MS phase centre.
    """
    radecs = np.unique(np.column_stack((out_ra, out_dec)), axis=0)
    if radecs.shape[0] == 1:
        return None
    # propagated as phase_dir so the workers rephase to the same reference;
    # otherwise the scaffold and the images would be centred on different skies
    log.info("Using barycenter as phase center since no phase-dir was specified")
    ra0, dec0 = radec_barycentre(radecs)
    bary = SkyCoord(ra=ra0 * units.rad, dec=dec0 * units.rad, frame="fk5")
    return f"{bary.ra.to_string(unit=units.hourangle, sep=':')},{bary.dec.to_string(unit=units.deg, sep=':')}"


def image_centre_deg(
    out_ra: np.ndarray,
    out_dec: np.ndarray,
    phase_dir: str | None,
    target: str | None,
    out_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Image-centre (ra, dec) in degrees from the phase direction and ``--target``.

    Args:
        out_ra: RA of every selected partition, radians.
        out_dec: Dec of every selected partition, radians.
        phase_dir: ``'HH:MM:SS,DD:MM:SS'`` or None to use the first partition's centre.
        target: ``--target`` string or None.
        out_times: Sorted unique output image times (MJD seconds).

    Returns:
        Length-1 (ra, dec) arrays in degrees.

    Raises:
        ValueError: If ``target`` is a moving body and there is more than one time bin.
    """
    if phase_dir is None:
        # single-field / single radec — use the MS phase centre directly
        out_ra_deg = np.rad2deg(out_ra[:1])
        out_dec_deg = np.rad2deg(out_dec[:1])
    else:
        ra_str, dec_str = phase_dir.split(",")
        coord = SkyCoord(ra_str, dec_str, frame="fk5", unit=(units.hourangle, units.deg))
        # deg->rad->deg, as the retired dask hci's workers labelled their slabs (D36):
        # kept so the stored Y/X coords stay bit-identical to cubes it produced.
        out_ra_deg = np.array([np.rad2deg(np.deg2rad(coord.ra.value))])
        out_dec_deg = np.array([np.rad2deg(np.deg2rad(coord.dec.value))])

    # remove duplicates
    out_times = np.unique(out_times)

    # --target moves the image centre off the tangent point, so the scaffold's
    # X/Y coords (and the header's CRVAL) must move with it: the workers centre
    # their grid on the target through the same resolver, so the two agree.
    if target is not None:
        from pfb_imaging.utils.astrometry import (
            resolve_target_radec,
        )  # deferred: utils.astrometry imports pyrap (python-casacore); only --target runs pay it

        ra_t, dec_t, moving = resolve_target_radec(target, float(out_times[0]))
        if moving and out_times.size > 1:
            # an ephemeris target moves between images, but X/Y is one axis shared
            # across TIME, so no single labelling is correct for the whole cube
            refs = np.rad2deg([resolve_target_radec(target, float(t))[:2] for t in out_times])
            if not np.all(refs == refs[0]):
                raise ValueError(
                    f"target '{target}' is a solar-system body, so its position differs across the "
                    f"{out_times.size} output time bins ({np.ptp(refs[:, 0]):.4f} deg in RA, "
                    f"{np.ptp(refs[:, 1]):.4f} deg in Dec) and the cube's shared X/Y axis cannot "
                    "label all of them. Either ask for a single time bin "
                    "(--integrations-per-image >= the number of integrations in the scan), or pass "
                    "the position explicitly as --target 'HH:MM:SS,DD:MM:SS'."
                )
        out_ra_deg = np.array([np.rad2deg(ra_t)])
        out_dec_deg = np.array([np.rad2deg(dec_t)])

    return out_ra_deg, out_dec_deg


def padded_axis_size(size: int, min_padding: float) -> int:
    """Return the even FFT-friendly size of an HCI weighting grid axis."""
    padded = good_size(int(min_padding * size))
    while padded % 2:
        padded = good_size(padded + 1)
    return padded


def weight_grid_signs() -> tuple[float, float]:
    """Signs ``(usign, vsign)`` the HCI Briggs kernels apply to u and v.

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


def build_scaffold(
    out_times: np.ndarray,
    out_freqs: np.ndarray,
    out_ra_deg: np.ndarray,
    out_dec_deg: np.ndarray,
    product: str,
    beam: bool,
    psf_out: bool,
    nx: int,
    ny: int,
    nx_psf: int,
    ny_psf: int,
    cell_deg: float,
    spatial_chunk: int = 128,
    images_per_chunk: int = 16,
    obs_label: str | None = None,
    dirty_out: bool = False,
    weight_grid_shape: tuple[int, int] | None = None,
) -> tuple[xr.Dataset, dict]:
    """Lazy scaffold of the hci output cube and its attrs (no I/O).

    Args:
        out_times: Sorted unique output image times (MJD seconds).
        out_freqs: Sorted unique output band frequencies (Hz).
        out_ra_deg: Length-1 array, image-centre RA in degrees.
        out_dec_deg: Length-1 array, image-centre Dec in degrees.
        product: Stokes product string.
        beam: Whether a beam model is applied (adds ``beam_weight``).
        psf_out: Whether PSFs are written (adds ``psf``/``psf2`` and PSF coords).
        nx, ny, nx_psf, ny_psf: Image and PSF sizes.
        cell_deg: Cell size in degrees.
        spatial_chunk: Requested spatial chunk. Image variables clip it to the image, PSF
            variables to the PSF; a 128-pixel PSF must not cap a 3840-pixel cube's chunks.
        images_per_chunk: TIME chunk.
        obs_label: Optional OBSLABEL header card.
        dirty_out: Add a per-image dirty cube.
        weight_grid_shape: Optional padded ``(ny, nx)`` Briggs grid. Its occupied half is stored
            (:func:`weight_grid_axes`).

    Returns:
        (dataset, attrs). The dataset is dask-backed and empty; the caller writes it
        with ``to_zarr(..., compute=False)``.
    """
    stokes = sorted(set(product))
    n_stokes = len(stokes)
    n_times = out_times.size
    n_freqs = out_freqs.size

    # guard against chunk sizes larger than the image (or PSF) size
    grid_chunks = (1, 1, images_per_chunk, spatial_chunk, spatial_chunk)
    psf_chunk = int(min(spatial_chunk, nx_psf, ny_psf))
    spatial_chunk = int(min(spatial_chunk, nx, ny))

    cube_dims = (n_stokes, n_freqs, n_times, ny, nx)
    cube_chunks = (1, 1, images_per_chunk, spatial_chunk, spatial_chunk)
    psf_chunks = (1, 1, images_per_chunk, psf_chunk, psf_chunk)

    mean_dims = (n_stokes, n_freqs, ny, nx)
    mean_chunks = (1, 1, spatial_chunk, spatial_chunk)

    rms_dims = (n_stokes, n_freqs, n_times)
    rms_chunks = (1, 1, images_per_chunk)

    ra_dim = "RA--SIN"
    dec_dim = "DEC--SIN"
    hdr = hci_fits_header(out_times, out_freqs, out_ra_deg[0], out_dec_deg[0], stokes, nx, ny, cell_deg, obs_label)

    # if we don't pass these into stokes2im they get overwritten
    attrs = {
        "pfb-imaging-version": pfb_version,
        # Store dicts as list since zarr doesn't maintain dict order.
        "fits_header": list(dict(hdr).items()),
        "radec_dims": (ra_dim, dec_dim),
        "fits_dims": (("X", ra_dim), ("Y", dec_dim), ("TIME", "TIME"), ("FREQ", "FREQ"), ("STOKES", "STOKES")),
    }

    # Quantise to 1e-12 deg (3.6 nanoarcsec) so the workers' independently computed
    # X/Y coords agree bitwise with this scaffold: they write back with
    # to_zarr(region="auto"), which looks the values up in the stored coords and
    # raises KeyError on a 1-ulp difference. Redundant with the deg->rad->deg
    # symmetry above -- either alone suffices; keep both.
    # See wiki design-decisions D36 (#155).
    out_ras = out_ra_deg + np.arange(nx // 2, -(nx // 2), -1) * cell_deg
    out_decs = out_dec_deg + np.arange(-(ny // 2), ny // 2) * cell_deg
    out_ras = np.round(out_ras, decimals=12)
    out_decs = np.round(out_decs, decimals=12)

    dummy_ds = xr.Dataset(
        data_vars={
            "cube": (
                ("STOKES", "FREQ", "TIME", "Y", "X"),
                da.empty(cube_dims, chunks=cube_chunks, dtype=np.float32),
            ),
            "cube_mean": (("STOKES", "FREQ", "Y", "X"), da.empty(mean_dims, chunks=mean_chunks, dtype=np.float32)),
            "rms": (
                ("STOKES", "FREQ", "TIME"),
                da.empty(rms_dims, chunks=rms_chunks, dtype=np.float32),
            ),
            "weight": (
                ("STOKES", "FREQ", "TIME"),
                da.empty(rms_dims, chunks=rms_chunks, dtype=np.float32),
            ),
            "nonzero": (
                ("STOKES", "FREQ", "TIME"),
                da.empty(rms_dims, chunks=rms_chunks, dtype=np.bool_),
            ),
            "flag": (
                ("STOKES", "FREQ", "TIME"),
                da.empty(rms_dims, chunks=rms_chunks, dtype=np.bool_),
            ),
            "psf_maj": (
                ("STOKES", "FREQ", "TIME"),
                da.empty(rms_dims, chunks=rms_chunks, dtype=np.float32),
            ),
            "psf_min": (
                ("STOKES", "FREQ", "TIME"),
                da.empty(rms_dims, chunks=rms_chunks, dtype=np.float32),
            ),
            "psf_pa": (
                ("STOKES", "FREQ", "TIME"),
                da.empty(rms_dims, chunks=rms_chunks, dtype=np.float32),
            ),
            "channel_width": (
                ("FREQ",),
                da.empty((n_freqs), chunks=(1), dtype=np.float32),
            ),
            # we can't add these as coordinates as they are not necessarily unique
            # simplest to set them inside stokes2im
            "orig_phase_dir_ra": (
                ("TIME",),
                da.empty((n_times), chunks=(images_per_chunk,), dtype=np.float64),
            ),
            "orig_phase_dir_dec": (
                ("TIME",),
                da.empty((n_times), chunks=(images_per_chunk,), dtype=np.float64),
            ),
        },
        coords={
            "TIME": (("TIME",), out_times),
            "STOKES": (("STOKES",), stokes),
            "FREQ": (("FREQ",), out_freqs),
            "X": (("X",), out_ras),
            "Y": (("Y",), out_decs),
        },
        attrs=attrs,
    )

    if dirty_out:
        dummy_ds["dirty"] = xr.zeros_like(dummy_ds.cube)

    if beam:
        dummy_ds["beam_weight"] = (
            ("STOKES", "FREQ", "TIME", "Y", "X"),
            da.empty(cube_dims, chunks=cube_chunks, dtype=np.float32),
        )

    if psf_out:
        psf_dims = (n_stokes, n_freqs, n_times, ny_psf, nx_psf)
        dummy_ds = dummy_ds.assign_coords(
            {
                "Y_PSF": (("Y_PSF",), out_dec_deg + np.arange(-(ny_psf // 2), ny_psf // 2) * cell_deg),
                "X_PSF": (("X_PSF",), out_ra_deg + np.arange(nx_psf // 2, -(nx_psf // 2), -1) * cell_deg),
            }
        )
        dummy_ds["psf"] = (
            ("STOKES", "FREQ", "TIME", "Y_PSF", "X_PSF"),
            da.empty(psf_dims, chunks=psf_chunks, dtype=np.float32),
        )
        dummy_ds["psf2"] = (
            ("STOKES", "Y_PSF", "X_PSF"),
            da.empty((n_stokes, ny_psf, nx_psf), chunks=(1, psf_chunk, psf_chunk), dtype=np.float32),
        )

    if weight_grid_shape is not None:
        v, u = weight_grid_axes(*weight_grid_shape, np.deg2rad(cell_deg))
        for dim, coords in (("U", u), ("V", v)):
            dummy_ds.coords[dim] = (dim, coords, {"units": "wavelengths", "long_name": f"Folded {dim} cell centre"})
        grid_hdr = hci_uv_header(hdr, u, v)
        dummy_ds["weight_grid"] = (
            ("STOKES", "FREQ", "TIME", "V", "U"),
            da.empty((n_stokes, n_freqs, n_times, v.size, u.size), chunks=grid_chunks, dtype=np.float32),
            {"fits_header": list(grid_hdr.items())},
        )

    return dummy_ds, attrs


def write_transient_spectra(inject_transients: str, all_times: np.ndarray, all_freqs: np.ndarray) -> None:
    """Compute transient time/frequency profiles over the full domain and write them to zarr.

    Args:
        inject_transients: Path to the transients YAML; output goes to ``<stem>.zarr``.
        all_times: Sorted unique times of the full domain.
        all_freqs: Sorted unique frequencies of the full domain.
    """
    with open(inject_transients, "r") as f:
        config = yaml.safe_load(f)
    transients = config["transients"]
    coords = {
        "TIME": (("TIME",), all_times),
        "FREQ": (("FREQ",), all_freqs),
    }
    names = []
    ras = []
    decs = []
    transient_ds = xr.Dataset(coords=coords)
    for transient in transients:
        tprofile, fprofile = generate_transient_spectra(all_times, all_freqs, transient)
        name = transient["name"]
        transient_ds[f"{name}_time_profile"] = (("TIME",), tprofile)
        transient_ds[f"{name}_freq_profile"] = (("FREQ",), fprofile)
        names.append(name)
        ras.append(transient["position"]["ra"])
        decs.append(transient["position"]["dec"])
    transient_ds = transient_ds.assign_attrs({"names": names, "ras": ras, "decs": decs})
    transient_baseoname = inject_transients.removesuffix("yaml")
    transient_ds.to_zarr(f"{transient_baseoname}zarr", mode="a")


def beam_gain_for_source(beam_model, ra_deg, dec_deg, product, utime, time, freq, pointing):
    """Return the Stokes power beam at a fixed sky position on the (row, chan) grid.

    Used to attenuate injected transients by the primary beam in the original
    (un-rephased) frame, so the gain must be evaluated on the same grid as the
    dynamic spectrum it multiplies.

    Args:
        beam_model: BeamWizard instance.
        ra_deg, dec_deg: source position in degrees, as given in the transient config.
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
