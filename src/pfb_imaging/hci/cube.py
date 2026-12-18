"""Plan the common sky coordinates and allocate the lazy HCI cube scaffold."""

import dask.array as da
import numpy as np
import xarray as xr
from astropy import units
from astropy.coordinates import SkyCoord

from pfb_imaging import pfb_version
from pfb_imaging.hci.weights import weight_grid_axes
from pfb_imaging.utils import logging as pfb_logging
from pfb_imaging.utils.coordinates import parse_sky_coords, radec_barycentre, resolve_target_radec
from pfb_imaging.utils.fits import hci_fits_header, hci_uv_header

log = pfb_logging.get_logger("HCI")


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
        # Keep the deg -> rad -> deg round trip for bit-identical legacy cube labels (D36).
        ra_rad, dec_rad = parse_sky_coords(phase_dir)
        out_ra_deg = np.array([np.rad2deg(ra_rad)])
        out_dec_deg = np.array([np.rad2deg(dec_rad)])

    # remove duplicates
    out_times = np.unique(out_times)

    # --target moves the image centre off the tangent point, so the scaffold's
    # X/Y coords (and the header's CRVAL) must move with it: the workers centre
    # their grid on the target through the same resolver, so the two agree.
    if target is not None:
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
        nx: Image width in pixels.
        ny: Image height in pixels.
        nx_psf: PSF width in pixels.
        ny_psf: PSF height in pixels.
        cell_deg: Cell size in degrees.
        spatial_chunk: Requested spatial chunk. Image variables clip it to the image, PSF
            variables to the PSF; a 128-pixel PSF must not cap a 3840-pixel cube's chunks.
        images_per_chunk: TIME chunk.
        obs_label: Optional OBSLABEL header card.
        dirty_out: Add a per-image dirty cube.
        weight_grid_shape: Optional padded ``(ny, nx)`` Briggs grid. Its occupied half is stored
            (:func:`~pfb_imaging.hci.weights.weight_grid_axes`).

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
