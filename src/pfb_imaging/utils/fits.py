"""Export imager DataTrees, restored images and high-cadence cubes to FITS.

Use :func:`dt2fits` for a stored band variable, :func:`write_fits` for an
in-memory image and :func:`write_fits_vars` for a high-cadence Zarr cube.
"""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import ray
import xarray as xr
import zarr
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from pfb_imaging import pfb_version
from pfb_imaging.hci.xradio import NATIVE_DIMS, HciArray
from pfb_imaging.utils.coordinates import to_unix_time
from pfb_imaging.utils.gaussian import fitcleanbeam

# FITS axis keywords that must be removed/renumbered when changing dimensionality
FITS_AXIS_KEYWORDS = ("CTYPE", "CRVAL", "CRPIX", "CDELT", "CUNIT", "NAXIS")

# FITS Stokes parameter indices (FITS standard)
STOKES_FITS_INDEX = {"I": 1, "Q": 2, "U": 3, "V": 4}


def image_header(wcs, fits_shape, unit):
    """Build a float32 primary header in the card order required by StreamingHDU.

    Args:
        wcs: Astropy world coordinate system for the image.
        fits_shape: Axis lengths in FITS order, starting with X and Y.
        unit: Brightness unit for the BUNIT card.

    Returns:
        An Astropy FITS header with the image dimensions and WCS cards.
    """
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = len(fits_shape)
    for axis, size in enumerate(fits_shape, 1):
        hdr[f"NAXIS{axis}"] = size
    hdr["EXTEND"] = True
    hdr["BSCALE"] = 1.0
    hdr["BZERO"] = 0.0
    hdr["BUNIT"] = unit
    hdr["BTYPE"] = "Intensity"
    hdr.update(wcs.to_header())
    return hdr


# Comment of the POLAXIS card, which names each plane when the STOKES axis cannot
POLAXIS_COMMENT = "Stokes of each plane; the STOKES axis is not linear"


def fits_stokes_axis(stokes):
    """CRVAL and CDELT of the FITS STOKES axis for planes stored in IQUV order.

    A linear axis labels evenly spaced selections exactly. For example,
    IV has CDELT 3. IQV and IUV keep their planes unpadded and use
    CDELT 1 from the first plane, which mislabels later planes.
    Callers then record the true labels in the POLAXIS card.

    Args:
        stokes: Ordered Stokes labels of the image planes, e.g. ``["I", "V"]``.

    Returns:
        ``(crval, cdelt, exact)``; ``exact`` is False when the axis mislabels planes.
    """
    codes = [STOKES_FITS_INDEX[s] for s in stokes]
    step = codes[1] - codes[0] if len(codes) > 1 else 1
    exact = all(code == codes[0] + i * step for i, code in enumerate(codes))
    return codes[0], step if exact else 1, exact


def stokes_axis_warning(stokes):
    """Explain any discrepancy between the requested and displayed Stokes labels.

    Args:
        stokes: Ordered Stokes labels of the image planes.

    Returns:
        A warning message or None if the FITS axis labels every plane correctly.
    """
    crval, cdelt, exact = fits_stokes_axis(stokes)
    if exact:
        return None
    labels = "IQUV"
    shown = [labels[crval - 1 + i * cdelt] for i in range(len(stokes))]
    return (
        f"Stokes {','.join(stokes)} are not evenly spaced, so a FITS STOKES axis cannot label them. "
        f"FITS viewers will show the planes as {','.join(shown)}. The planes are written in IQUV order "
        "and the POLAXIS card and the stored coordinates carry the true labels."
    )


def hci_fits_header(out_times, out_freqs, ra, dec, stokes, nx, ny, cell_deg, obs_label):
    """Describe a high-cadence cube in FITS axis order.

    Time and frequency use the smallest adjacent spacing on each axis,
    or a step of one for a singleton axis.

    Args:
        out_times: Integration times in MJD seconds.
        out_freqs: Band frequencies in Hz.
        ra: Right ascension at the reference pixel in degrees.
        dec: Declination at the reference pixel in degrees.
        stokes: Ordered plane labels from I, Q, U and V.
        nx: Width in pixels.
        ny: Height in pixels.
        cell_deg: Pixel size in degrees. Right ascension decreases with X.
        obs_label: Observation label for OBSLABEL, or None to omit it.

    Returns:
        A FITS header with sky, integration, frequency and Stokes axes.
    """
    if out_freqs.size > 1:
        delta_freq = np.diff(out_freqs).min()
    else:
        delta_freq = 1
    if out_times.size > 1:
        delta_time = np.diff(out_times).min()
    else:
        delta_time = 1

    # construct reference header
    w = WCS(naxis=5)
    w.wcs.ctype = ["RA---SIN", "DEC--SIN", "INTEGRATION", "FREQ", "STOKES"]
    w.wcs.cdelt = [-cell_deg, cell_deg, delta_time, delta_freq, 1]
    w.wcs.cunit = ["deg", "deg", "s", "Hz", ""]
    w.wcs.crval = [ra, dec, out_times[0], out_freqs[0], 1]
    w.wcs.crpix = [1 + nx // 2, 1 + ny // 2, 1, 1, 1]
    w.wcs.equinox = 2000.0
    first, step, exact = fits_stokes_axis(stokes)
    w.wcs.crval[4] = first
    w.wcs.cdelt[4] = step

    hdr = image_header(w, (nx, ny, out_times.size, out_freqs.size, len(stokes)), "Jy/beam")
    if not exact:
        hdr["POLAXIS"] = (",".join(stokes), POLAXIS_COMMENT)
    hdr["TIMESCAL"] = delta_time
    if obs_label is not None:
        hdr["OBSLABEL"] = obs_label

    return hdr


def hci_uv_header(base: fits.Header, u: np.ndarray, v: np.ndarray) -> dict:
    """Header of a padded HCI weight grid: linear UU and VV axes through its cell centres.

    Args:
        base: Five-axis HCI reference header.
        u: Cell centres along the grid's first FITS axis, in wavelengths (linear).
        v: Cell centres along its second FITS axis, in wavelengths (linear).

    Returns:
        The header as a dict, with zero frequency at the reference pixel of each axis.
    """
    header = dict(base)
    for key in ("RADESYS", "EQUINOX", "LONPOLE", "LATPOLE"):
        header.pop(key, None)
    header.update(BTYPE="Briggs weight factor", BUNIT="1")
    for axis, name, centres in ((1, "UU", u), (2, "VV", v)):
        delta = float(centres[1] - centres[0])
        header.update(
            {
                f"CTYPE{axis}": name,
                f"NAXIS{axis}": centres.size,
                f"CUNIT{axis}": "",
                f"CRVAL{axis}": 0.0,
                f"CRPIX{axis}": 1.0 - float(centres[0]) / delta,
                f"CDELT{axis}": delta,
            }
        )
    return header


def make_fits_header(base_hdr, data_shape, stokes_params, drop_axes):
    """Build an ordered FITS header from the stored 5-axis header.

    Drops the specified axes, renumbers the remaining ones, explicitly sets
    the STOKES axis from the coordinate values, and ensures mandatory
    keywords appear first (required by StreamingHDU).

    Args:
        base_hdr: dict of FITS header keyword-value pairs (from attrs["fits_header"]).
        data_shape: tuple of the target array shape in numpy order
            e.g. (STOKES, TIME, Y, X) or (STOKES, FREQ, Y, X).
        stokes_params: list of Stokes parameter strings e.g. ["I"] or ["I", "Q"].
        drop_axes: set of 1-based FITS axis numbers to drop from the 5-axis header.

    Returns:
        astropy.io.fits.Header with correct ordering and keywords.
    """
    hdr = base_hdr.copy()
    orig_naxis = hdr["NAXIS"]
    ndim = len(data_shape)
    # FITS shape is reversed from numpy shape
    fits_shape = data_shape[::-1]

    # remove WCSAXES early — we'll set it at the end
    hdr.pop("WCSAXES", None)

    # collect which original axes survive (1-based, in order)
    kept_axes = [ax for ax in range(1, orig_naxis + 1) if ax not in drop_axes]

    # build the new axis keywords: new axis i gets old axis kept_axes[i-1]
    # first, collect the new values
    new_axis_kws = {}
    for new_ax, old_ax in enumerate(kept_axes, 1):
        for kw in FITS_AXIS_KEYWORDS:
            old_key = f"{kw}{old_ax}"
            if old_key in hdr:
                new_axis_kws[f"{kw}{new_ax}"] = hdr[old_key]

    # A cropped or padded PSF has the same sky centre on its own pixel grid.
    # Preserve any subpixel offset in the input WCS (including a Fourier grid).
    for axis in (1, 2):
        new_axis_kws[f"CRPIX{axis}"] += fits_shape[axis - 1] // 2 - hdr[f"NAXIS{axis}"] // 2

    # remove all old axis keywords
    for ax in range(1, orig_naxis + 1):
        for kw in FITS_AXIS_KEYWORDS:
            hdr.pop(f"{kw}{ax}", None)

    # set NAXIS and NAXISn
    hdr["NAXIS"] = ndim
    for i, size in enumerate(fits_shape, 1):
        new_axis_kws[f"NAXIS{i}"] = size

    # find which new axis is STOKES and set it explicitly
    stokes_value, stokes_delta, exact = fits_stokes_axis(stokes_params)
    stokes_ax = ndim  # STOKES is always the last (slowest) FITS axis
    new_axis_kws[f"CTYPE{stokes_ax}"] = "STOKES"
    new_axis_kws[f"CRPIX{stokes_ax}"] = 1
    new_axis_kws[f"CRVAL{stokes_ax}"] = stokes_value
    new_axis_kws[f"CDELT{stokes_ax}"] = stokes_delta
    new_axis_kws[f"CUNIT{stokes_ax}"] = ""

    # build ordered header: mandatory keywords first
    mandatory = ["SIMPLE", "BITPIX", "NAXIS"] + [f"NAXIS{i}" for i in range(1, ndim + 1)]
    ordered = {}
    for kw in mandatory:
        if kw in hdr:
            ordered[kw] = hdr.pop(kw)
        elif kw in new_axis_kws:
            ordered[kw] = new_axis_kws.pop(kw)

    # then the rest of the original header (EXTEND, BSCALE, BZERO, etc.)
    ordered.update(hdr)

    # then the WCS axis keywords
    ordered.update(new_axis_kws)

    # set WCSAXES at the end
    ordered["WCSAXES"] = ndim
    # a POLAXIS card stored with the 5-axis header is replaced by this selection's
    ordered.pop("POLAXIS", None)
    if not exact:
        ordered["POLAXIS"] = ",".join(stokes_params)

    hdr = fits.Header(ordered)
    if "POLAXIS" in hdr:
        hdr.comments["POLAXIS"] = POLAXIS_COMMENT
    return hdr


def hci_beams_table(bmaj, bmin, bpa, axis_name):
    """BEAMS table for an HCI FITS export, one beam per plane.

    The layout follows CASA's multi-beam table: rows run over CHAN, then POL,
    and both are 0-based plane indices. In HCI exports CHAN indexes FITS axis 3,
    which is INTEGRATION in a per-band time cube and FREQ in ``cube_mean``.

    Args:
        bmaj: ``(nchan, npol)`` FWHM major axes in degrees.
        bmin: ``(nchan, npol)`` FWHM minor axes in degrees.
        bpa: ``(nchan, npol)`` position angles in degrees.
        axis_name: CTYPE of FITS axis 3, recorded in the table header.

    Returns:
        An astropy ``BinTableHDU`` named BEAMS. A plane without a beam (a
        zero-weight image fits to NaN) gets the null beam 0, 0, 0.
    """
    bmaj, bmin, bpa = (np.asarray(a, dtype=np.float64) for a in (bmaj, bmin, bpa))
    null = ~(np.isfinite(bmaj) & np.isfinite(bmin) & np.isfinite(bpa))
    bmaj, bmin, bpa = (np.where(null, 0.0, a) for a in (bmaj, bmin, bpa))
    nchan, npol = bmaj.shape
    chan, pol = np.meshgrid(np.arange(nchan), np.arange(npol), indexing="ij")
    cols = fits.ColDefs(
        [
            fits.Column(name="BMAJ", format="1E", array=bmaj.ravel(), unit="deg"),
            fits.Column(name="BMIN", format="1E", array=bmin.ravel(), unit="deg"),
            fits.Column(name="BPA", format="1E", array=bpa.ravel(), unit="deg"),
            fits.Column(name="CHAN", format="1J", array=chan.ravel()),
            fits.Column(name="POL", format="1J", array=pol.ravel()),
        ]
    )
    hdu = fits.BinTableHDU.from_columns(cols, name="BEAMS")
    hdu.header["EXTVER"] = 1
    hdu.header["NCHAN"] = nchan
    hdu.header["NPOL"] = npol
    hdu.header["COMMENT"] = f"CHAN indexes FITS axis 3 ({axis_name}); POL indexes the STOKES planes"
    return hdu


def _image_beams(cds, f):
    """Per-image beams of band ``f`` as ``(ntime, nstokes)`` arrays in degrees."""
    return [cds[v].isel(FREQ=f).values.T for v in ("psf_maj", "psf_min", "psf_pa")]


def _fit_mean_psf(psf: HciArray, stokes: int, band: int, weight: np.ndarray, cell_deg: float) -> np.ndarray:
    """Fit one Stokes/band mean PSF, reading each contributing native chunk once.

    Args:
        psf: Stored PSF array in (Stokes, band, time, Y, X) order.
        stokes: Stokes plane index.
        band: Frequency band index.
        weight: Per-integration weights, with excluded integrations set to zero.
        cell_deg: Pixel size in degrees.

    Returns:
        Major and minor FWHM in degrees and position angle in radians, all NaN for an empty plane.
    """
    total = weight.sum()
    if total == 0:
        return np.full(3, np.nan)

    ntime, ny, nx = psf.shape[-3:]
    nt_chunk, ny_chunk, nx_chunk = psf.chunks[-3:]
    mean = np.zeros((ny, nx), dtype=np.float64)
    for t in range(0, ntime, nt_chunk):
        times = slice(t, min(t + nt_chunk, ntime))
        w = weight[times]
        use = w > 0
        if not use.any():
            continue
        if not use.all():
            # Unreceived images can contain NaN fill. Select contributing times before multiplying.
            times = t + np.flatnonzero(use)
            w = w[use]
        for y in range(0, ny, ny_chunk):
            ys = slice(y, y + ny_chunk)
            for x in range(0, nx, nx_chunk):
                xs = slice(x, x + nx_chunk)
                mean[ys, xs] += np.einsum("t,tyx->yx", w, psf.read((stokes, band, times, ys, xs)))
    mean /= total
    return fitcleanbeam(mean[None], level=0.5, pixsize=cell_deg, yx_order=True)[0]


def _mean_beams(cds: xr.Dataset, store: str, cell_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beams of ``cube_mean`` as ``(nband, nstokes)`` arrays in degrees.

    ``cube_mean`` is the weight-averaged cube over the unflagged images, so its
    PSF is the same average of their PSFs. With stored PSFs, fit that PSF
    exactly as each image's PSF is fitted. Without them, use the same weighted
    average of the per-image beam parameters (see :func:`_mean_beam_params`).

    Args:
        cds: Open HCI cube dataset with per-integration flags and weights.
        store: Zarr store backing the dataset.
        cell_deg: Pixel size in degrees.

    Returns:
        Major FWHM, minor FWHM, and position angle in degrees, each shaped (band, Stokes).
    """
    weight = cds.weight.values.astype(np.float64)  # (STOKES, FREQ, TIME)
    weight[np.asarray(cds.flag.values, dtype=bool) | ~(weight > 0)] = 0
    if "psf" not in cds:
        return _mean_beam_params(cds, weight)
    root = zarr.open_group(store, mode="r")
    psf = HciArray(root["psf"], root.attrs.get("type") == "image_dataset")
    pars = np.empty((*weight.shape[:2], 3))
    for s, b in np.ndindex(weight.shape[:2]):
        pars[s, b] = _fit_mean_psf(psf, s, b, weight[s, b], cell_deg)
    return pars[..., 0].T, pars[..., 1].T, np.rad2deg(pars[..., 2]).T


def _mean_beam_params(cds, weight):
    """Weighted mean of the per-image beams, as ``(nband, nstokes)`` arrays in degrees.

    The fallback for a cube that stores no PSFs. It approximates the fit to the
    mean PSF, which is wider when the PSF rotates across the track. The position
    angle is an axial mean modulo 180 degrees. For example, 10 and 170 degrees
    average to 0 degrees. Images without a beam (NaN) carry no weight.

    Args:
        cds: HCI dataset with ``psf_maj``, ``psf_min`` and ``psf_pa`` in degrees.
        weight: ``(STOKES, FREQ, TIME)`` image weights, zero for flagged images.
    """
    bmaj, bmin, bpa = (cds[v].values.astype(np.float64) for v in ("psf_maj", "psf_min", "psf_pa"))
    w = np.where(np.isfinite(bmaj) & np.isfinite(bmin) & np.isfinite(bpa), weight, 0.0)
    wsum = w.sum(axis=2)

    def wmean(x):
        num = np.multiply(w, x, out=np.zeros_like(w), where=w > 0).sum(axis=2)
        return np.divide(num, wsum, out=np.full_like(wsum, np.nan), where=wsum > 0)

    two_pa = np.deg2rad(2 * bpa)
    pa = np.mod(0.5 * np.rad2deg(np.arctan2(wmean(np.sin(two_pa)), wmean(np.cos(two_pa)))), 180.0)
    return wmean(bmaj).T, wmean(bmin).T, pa.T


def _append_hdu(filename, hdu):
    with fits.open(filename, mode="append") as hdul:
        hdul.append(hdu)


def _hci_fits_view(ds: xr.Dataset) -> tuple[xr.Dataset, dict]:
    """Present either stored HCI layout lazily in the exporter's (Stokes, band, time, Y, X) order."""
    if ds.attrs.get("type") != "image_dataset":
        return ds, dict(ds.attrs["fits_header"])
    csi = ds.attrs["coordinate_system_info"]
    ra, dec = np.rad2deg(csi["reference_direction"]["data"])
    hdr = hci_fits_header(
        ds.time.values,
        ds.frequency.values,
        ra,
        dec,
        ds.polarization.values,
        ds.sizes["l"],
        ds.sizes["m"],
        np.rad2deg(ds.m.values[1] - ds.m.values[0]),
        ds.attrs["breifast"].get("obs_label"),
    )
    ds = ds.rename({new: old for old, new in NATIVE_DIMS.items() if new in ds.dims})
    ds = ds.transpose("STOKES", "FREQ", "TIME", "Y", "X", "Y_PSF", "X_PSF", ..., missing_dims="ignore")
    return ds, dict(hdr)


def write_fits_vars(store: str, fits_vars: list[str], fits_output_folder: Path, images_per_chunk: int, log) -> None:
    """Stream the requested cube variables to FITS files.

    Args:
        store: Output zarr store.
        fits_vars: Variables to export (``cube``, ``dirty``, ``psf``, ``psf2``, ``beam_weight``,
            ``weight_grid``, ``cube_mean``). ``cube``, ``dirty``, ``psf`` and ``cube_mean`` carry a
            BEAMS table when per-image fits are available (see :func:`hci_beams_table`).
        fits_output_folder: Destination directory (must exist).
        images_per_chunk: TIME read granularity.
        log: Logger.
    """
    # reopen with chunking aligned to zarr layout for efficient streaming
    cds, base_hdr = _hci_fits_view(xr.open_zarr(store, chunks={}))
    stokes_params = list(cds.coords["STOKES"].values)
    cell_deg = abs(float(base_hdr["CDELT2"]))
    has_beams = all(v in cds for v in ("psf_maj", "psf_min", "psf_pa"))
    for var in fits_vars:
        match var:
            case "cube" | "dirty" | "psf" | "beam_weight" | "weight_grid":
                if cds.get(var, None) is None:
                    log.warning(f"{var} not found in dataset, skipping FITS export")
                    continue
                cube = cds.get(var).data  # (STOKES, FREQ, TIME, Y, X)
                n_stokes, n_freqs, n_time, ny, nx = cube.shape

                # --- per-band time cubes via StreamingHDU ---
                # target shape per band: (STOKES, TIME, Y, X)
                # FITS axes: NAXIS1=X, NAXIS2=Y, NAXIS3=TIME, NAXIS4=STOKES
                # drop FITS axis 4 (FREQ) from the 5-axis header
                band_shape = (n_stokes, n_time, ny, nx)
                var_hdr = dict(cds[var].attrs.get("fits_header", base_hdr))
                # the per-image beam belongs to the images that share the PSF, not to the beam
                # pattern or the uv weight grid
                beams = has_beams and var in ("cube", "dirty", "psf")
                for f in range(n_freqs):
                    band_hdr = make_fits_header(var_hdr, band_shape, stokes_params, drop_axes={4})
                    if beams:
                        band_hdr["CASAMBM"] = (True, "per-plane beams in the BEAMS table")

                    filename = fits_output_folder / f"{var}.band{f:04d}.fits"
                    if Path(filename).exists():
                        Path(filename).unlink()
                    log.info(f"Streaming {var} band {f} to {filename}")

                    shdu = fits.StreamingHDU(str(filename), band_hdr)
                    for s in range(n_stokes):
                        for t in range(0, n_time, images_per_chunk):
                            tend = min(t + images_per_chunk, n_time)
                            shdu.write(cube[s, f, t:tend, :, :].compute())
                    shdu.close()
                    if beams:
                        _append_hdu(filename, hci_beams_table(*_image_beams(cds, f), band_hdr["CTYPE3"]))
            case "psf2":
                if var not in cds:
                    log.warning(f"{var} not found in dataset, skipping FITS export")
                    continue
                data = cds[var]
                hdr = make_fits_header(base_hdr, data.shape, stokes_params, drop_axes={3, 4})
                hdr["BUNIT"] = "1"
                fits.PrimaryHDU(data.values, hdr).writeto(fits_output_folder / "psf2.fits", overwrite=True)
            case "cube_mean":
                # --- mean image (small enough to write at once) ---
                # target shape: (STOKES, FREQ, Y, X)
                # drop FITS axis 3 (TIME/INTEGRATION) from the 5-axis header
                cube_mean = cds.cube_mean.data  # (STOKES, FREQ, Y, X)
                mean_hdr = make_fits_header(base_hdr, cube_mean.shape, stokes_params, drop_axes={3})

                mean_filename = fits_output_folder / "cube_mean.fits"
                log.info(f"Writing mean image to {mean_filename}")
                extra = []
                if has_beams:
                    if "psf" not in cds:
                        log.info(
                            "cube_mean beams are weighted means of the per-image beams: this cube stores no PSFs "
                            "to fit (--psf-out)."
                        )
                    mean_hdr["CASAMBM"] = (True, "per-plane beams in the BEAMS table")
                    extra = [hci_beams_table(*_mean_beams(cds, store, cell_deg), mean_hdr["CTYPE3"])]
                fits.HDUList([fits.PrimaryHDU(cube_mean.compute(), mean_hdr), *extra]).writeto(
                    str(mean_filename), overwrite=True
                )

        log.info("FITS export complete")


def to4d(data):
    """Prepend singleton axes until an array has four dimensions.

    Args:
        data: Array with one to four dimensions.

    Returns:
        The original four-dimensional array or a view with leading singleton axes.

    Raises:
        ValueError: If the input has zero or more than four dimensions.
    """
    if data.ndim == 4:
        return data
    elif data.ndim == 2:
        return data[None, None]
    elif data.ndim == 3:
        return data[None]
    elif data.ndim == 1:
        return data[None, None, None]
    else:
        raise ValueError("Only arrays with ndim <= 4 can be broadcast to 4D.")


def save_fits(data, name, hdr, overwrite=True, dtype=np.float32, beams_hdu=None, yx_order=False):
    """Write an image or cube in FITS order, optionally with a BEAMS extension.

    Args:
        data: Image array with spatial axes last. A cube has leading axes
            ``(band, corr)``. For a single band, these may be reduced to
            ``(corr,)`` or omitted for a single plane.
        name: Output file path.
        hdr: Primary FITS header, typically from :func:`set_wcs`.
        overwrite: Replace an existing file at the destination.
        dtype: Numeric dtype for the output pixels.
        beams_hdu: Optional binary table of per-plane restoring resolutions.
        yx_order: Set True for ``(..., ny, nx)`` arrays from the imager.
            The default expects ``(..., nx, ny)``.

    Raises:
        ValueError: If the array has zero or more than four dimensions.
        OSError: If the destination exists and overwrite is False.
    """
    hdu = fits.PrimaryHDU(header=hdr)
    if yx_order:
        # data is already (..., ny, nx) = FITS row-major layout (wiki D19);
        # only move band/corr onto the FITS STOKES/FREQ axis order
        data = np.transpose(to4d(data), axes=(1, 0, 2, 3))
    else:
        # legacy x-major (..., nx, ny) input
        data = np.transpose(to4d(data), axes=(1, 0, 3, 2))
    # C order: (corr, band, ny, nx) is already C-contiguous for one correlation,
    # so a cube built in the output dtype is written without a copy
    hdu.data = np.require(data, dtype=dtype, requirements="C")
    if beams_hdu is not None:
        hdul = fits.HDUList([hdu, beams_hdu])
        hdul.writeto(name, overwrite=overwrite)
    else:
        hdu.writeto(name, overwrite=overwrite)
    return


def set_wcs(
    cell_x,
    cell_y,
    nx,
    ny,
    radec,
    freq,
    unit="Jy/beam",
    gausspar=None,
    gausspars=None,
    ms_time=None,
    time_is_unix=False,
    header=True,
    casambm=True,
    ncorr=None,
    l0=0.0,
    m0=0.0,
    stokes=None,
):
    """Build a four-axis SIN projection for an image or frequency cube.

    Offsets move the reference pixel while keeping the tangent point fixed.
    For a Stokes selection that cannot be represented by a linear axis, the
    header records the true labels in POLAXIS.

    Args:
        cell_x: Pixel width in degrees. Right ascension decreases with X.
        cell_y: Pixel height in degrees. Declination increases with Y.
        nx: Width in pixels.
        ny: Height in pixels.
        radec: Right ascension and declination of the tangent point in radians.
        freq: Frequency in Hz, or an array of channel frequencies in Hz.
            The linear axis uses the first spacing and the middle channel as reference.
        unit: Brightness unit for the BUNIT card.
        gausspar: Restoring Gaussian as major and minor FWHM in pixels and
            position angle in radians. The header uses the first Stokes plane.
        gausspars: Per-band Gaussian parameters of shape ``(nband, 3)`` in the same units.
        ms_time: Observation time in MJD seconds by default, used for DATE-OBS and UTC_TIME.
        time_is_unix: Set True for Unix seconds from the imager's ``.dt`` store.
        header: Return a FITS header when True, or the WCS alone when False.
        casambm: Include the CASAMBM card for a multi-resolution BEAMS table.
        ncorr: Number of Stokes planes. Defaults to the number of labels or one.
        l0: Eastward direction cosine of the image centre relative to the tangent point.
        m0: Northward direction cosine of the image centre relative to the tangent point.
        stokes: Ordered Stokes labels. The default starts at I with unit steps.

    Returns:
        An Astropy FITS header or WCS for RA, Dec, frequency and Stokes.

    Raises:
        ValueError: If ``ncorr`` disagrees with the number of Stokes labels or
            :func:`add_beampars` rejects the Gaussian parameters.
    """

    w = WCS(naxis=4)
    w.wcs.ctype = ["RA---SIN", "DEC--SIN", "FREQ", "STOKES"]
    w.wcs.cdelt[0] = -cell_x
    w.wcs.cdelt[1] = cell_y
    stokes_value, step, exact = 1, 1, True
    if stokes is not None:
        stokes_value, step, exact = fits_stokes_axis(stokes)
        if ncorr is not None and ncorr != len(stokes):
            raise ValueError(f"ncorr={ncorr} disagrees with the {len(stokes)} Stokes labels {','.join(stokes)}")
        ncorr = len(stokes)
    elif ncorr is None:
        ncorr = 1
    w.wcs.cdelt[3] = step
    w.wcs.cunit[0] = "deg"
    w.wcs.cunit[1] = "deg"
    w.wcs.cunit[2] = "Hz"
    w.wcs.cunit[3] = ""
    if np.size(freq) > 1:
        nchan = freq.size
        crpix3 = nchan // 2 + 1
        ref_freq = freq[crpix3 - 1]  # zero-based indexing
        df = freq[1] - freq[0]
        w.wcs.cdelt[2] = df
    else:
        if isinstance(freq, np.ndarray) and freq.size == 1:
            ref_freq = freq[0]
        else:
            ref_freq = freq
        nchan = 1
        crpix3 = 1
    w.wcs.crval = [radec[0] * 180.0 / np.pi, radec[1] * 180.0 / np.pi, ref_freq, stokes_value]
    # CRVAL stays the gridding tangent point; a --target offset shifts CRPIX
    # so the image-centre pixel lands on the target. RA axis: cdelt = -cell_x,
    # so l(p) = -cell*(p - crpix) and centre-at-l0 gives crpix = 1 + nx//2 +
    # l0/cell; Dec axis has +cdelt, hence the opposite sign.
    crpix_x = 1 + nx // 2 + np.rad2deg(l0) / cell_x
    crpix_y = 1 + ny // 2 - np.rad2deg(m0) / cell_y
    w.wcs.crpix = [crpix_x, crpix_y, crpix3, 1]
    w.wcs.equinox = 2000.0

    if header:
        header = image_header(w, (nx, ny, nchan, ncorr), unit)
        if not exact:
            header["POLAXIS"] = (",".join(stokes), POLAXIS_COMMENT)
        header["RESTFRQ"] = ref_freq
        header["ORIGIN"] = f"pfb-imaging: v{pfb_version}"
        header["SPECSYS"] = "TOPOCENT"
        if ms_time is not None:
            # MSv2 times are MJD seconds; MSv4 (.dt) already carries unix
            unix_time = ms_time if time_is_unix else to_unix_time(ms_time)
            utc_iso = datetime.fromtimestamp(unix_time, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            header["UTC_TIME"] = utc_iso
            t = Time(utc_iso)
            t.format = "fits"
            header["DATE-OBS"] = t.value

        # What are these used for?
        # if 'LONPOLE' in header:
        #     header.pop('LONPOLE')
        # if 'LATPOLE' in header:
        #     header.pop('LATPOLE')
        # if 'RADESYS' in header:
        #     header.pop('RADESYS')
        # if 'MJDREF' in header:
        #     header.pop('MJDREF')

        #

        if casambm:
            header["CASAMBM"] = casambm  # we need this to pick up the beams table

        if gausspar is not None or gausspars is not None:
            header = add_beampars(header, gausspar, gausspars=gausspars, unit2deg=cell_x)

        return header
    else:
        return w


def add_beampars(hdr, gausspar, gausspars=None, unit2deg=1.0):
    """Add restoring resolutions to a FITS header in place.

    Each triple contains the major and minor FWHM followed by the position
    angle in radians. The header stores all three in degrees. Rows containing
    NaN are skipped.

    Args:
        hdr: FITS header to update.
        gausspar: Triple for BMAJ, BMIN and BPA, or None. For a two-dimensional
            array only its first row is used.
        gausspars: Optional ``(nband, 3)`` array for numbered cards starting at 1.
        unit2deg: Factor converting each FWHM to degrees.

    Returns:
        The updated header.

    Raises:
        ValueError: If a one-dimensional ``gausspar`` has length other than three
            or ``gausspars`` is supplied with other than two dimensions.
    """
    if gausspar is not None:
        if not isinstance(gausspar, np.ndarray):
            gausspar = np.asarray(gausspar)
        if len(gausspar.shape) == 2:
            gausspar = gausspar[0]
        elif gausspar.shape[0] != 3:
            raise ValueError("Invalid value for gausspar")

        if not np.isnan(gausspar).any():
            hdr["BMAJ"] = gausspar[0] * unit2deg
            hdr["BMIN"] = gausspar[1] * unit2deg
            hdr["BPA"] = gausspar[2] * 180 / np.pi

    if gausspars is not None:
        gausspars = np.asarray(gausspars)
        if len(gausspars.shape) != 2:
            raise ValueError("gausspars should have shape (nband, 3)")
        nband = gausspars.shape[0]
        for i in range(nband):
            if not np.isnan(gausspars[i]).any():
                hdr["BMAJ" + str(i + 1)] = gausspars[i, 0] * unit2deg
                hdr["BMIN" + str(i + 1)] = gausspars[i, 1] * unit2deg
                hdr["BPA" + str(i + 1)] = gausspars[i, 2] * 180 / np.pi

    return hdr


def create_beams_table(beams_data, cell2deg):
    """Build a FITS BEAMS extension from labelled restoring Gaussian parameters.

    Args:
        beams_data: xarray DataArray with dimensions ``(band, corr, bpar)``.
            The BMAJ and BMIN labels select FWHM axes in pixels. BPA selects
            the position angle in radians.
        cell2deg: Pixel size in degrees.

    Returns:
        An Astropy binary table with axes and angles in degrees and zero-based
        CHAN and POL indices.
    """
    # Create the columns for the BEAMS table
    nband = beams_data.band.size
    npol = beams_data.corr.size
    band_id = []
    pol_id = []
    for b in range(nband):
        for p in range(npol):
            band_id.append(b)
            pol_id.append(p)

    # we need the transpose for C -> F ordering
    bmaj = beams_data.sel({"bpar": "BMAJ"}).values.ravel() * cell2deg
    bmin = beams_data.sel({"bpar": "BMIN"}).values.ravel() * cell2deg
    bpa = beams_data.sel({"bpar": "BPA"}).values.ravel() * 180 / np.pi
    col1 = fits.Column(name="BMAJ", format="1E", array=bmaj, unit="deg")
    col2 = fits.Column(name="BMIN", format="1E", array=bmin, unit="deg")
    col3 = fits.Column(name="BPA", format="1E", array=bpa, unit="deg")
    col4 = fits.Column(name="CHAN", format="1J", array=np.array(band_id))
    col5 = fits.Column(name="POL", format="1J", array=np.array(pol_id))

    # Create the BEAMS table HDU
    cols = fits.ColDefs([col1, col2, col3, col4, col5])
    beams_hdu = fits.BinTableHDU.from_columns(cols)
    beams_hdu.name = "BEAMS"
    beams_hdu.header["EXTNAME"] = "BEAMS"
    beams_hdu.header["EXTVER"] = 1
    beams_hdu.header["XTENSION"] = "BINTABLE"
    beams_hdu.header.comments["XTENSION"] = "Binary extension"
    beams_hdu.header["NCHAN"] = nband
    beams_hdu.header["NPOL"] = npol

    return beams_hdu


@ray.remote
def rdt2fits(*args, **kwargs):
    """Run :func:`dt2fits` as a Ray task using ``rdt2fits.remote(...)``.

    Args:
        *args: Positional arguments to :func:`dt2fits`.
        **kwargs: Keyword arguments to :func:`dt2fits`.

    Returns:
        A Ray object reference that resolves to the column name.
    """
    return dt2fits(*args, **kwargs)


def dt2fits(
    store_url,
    column,
    outname,
    norm_wsum=True,
    otype=np.float32,
    nthreads=1,
    do_mfs=True,
    do_cube=True,
    psfpars_mfs=None,
    force_unit=None,
    extra_hdr=None,
    drop_bands=None,
    psfpars_var="PSFPARSN",
):
    """Export a variable from the imager DataTree to FITS for each output time.

    Bands are ordered by band ID. Each multi-frequency synthesis (MFS)
    image combines the retained bands using their weight sums. Files use the
    lowercase column name in ``<outname>_<column>_time<t>[_mfs].fits``.
    Existing files are replaced.

    Args:
        store_url: Path or URL of the ``.dt`` store.
        column: Band variable to export, such as ``DIRTY``.
        outname: Output path prefix.
        norm_wsum: Divide each band by its weight sum for Jy/beam. Set False
            for already normalised images, which default to Jy/pixel.
        otype: Numeric dtype for FITS pixels.
        nthreads: Accepted for compatibility. This function does not set thread counts.
        do_mfs: Write an MFS image per output time.
        do_cube: Write a frequency cube per output time.
        psfpars_mfs: Optional mapping from time ID to ``(ncorr, 3)`` restoring
            parameters in pixels, pixels and radians.
        force_unit: Override BUNIT. An empty string denotes dimensionless data.
        extra_hdr: Additional header cards for each image and cube.
        drop_bands: Band IDs to omit from cubes and MFS reductions. Interior
            gaps cannot be represented exactly on a linear FITS frequency axis.
        psfpars_var: Band variable for the cube's per-plane BEAMS table and
            numbered header cards. Use ``PSFPARSF`` for the final restored resolution.

    Returns:
        The requested column name, even if no band contains that variable.

    Raises:
        AssertionError: If an MFS parameter array has shape other than ``(ncorr, 3)``.
    """
    basename = outname + "_" + column.lower()
    # explicit None check: force_unit="" (dimensionless, e.g. BEAM) is a valid override
    unit = force_unit if force_unit is not None else ("Jy/beam" if norm_wsum else "Jy/pixel")

    # cache=False: the tree would otherwise keep a float64 copy of the column
    dt = xr.open_datatree(store_url, engine="zarr", chunks=None, cache=False)
    nodes = [dt[name].ds for name in dt.children if name.startswith("band")]
    nodes = [ds for ds in nodes if column in ds]
    if not nodes:
        return column

    timeids = np.unique([int(ds.attrs["timeid"]) for ds in nodes])
    for timeid in timeids:
        # bands for this time chunk, ordered by bandid, not freq_out: effective
        # frequencies are data-dependent
        # (issue #296) and severe asymmetric flagging could invert two bands,
        # silently reordering cube planes. bandid is monotonic in frequency by
        # construction (the band_edges grid in core.imager).
        dst = sorted((ds for ds in nodes if int(ds.attrs["timeid"]) == timeid), key=lambda d: int(d.attrs["bandid"]))
        if drop_bands:
            dst = [ds for ds in dst if int(ds.attrs["bandid"]) not in set(drop_bands)]
            if not dst:
                continue
        drop_card = {"DROPBAND": ",".join(str(b) for b in sorted(drop_bands))} if drop_bands else {}
        ref = dst[0]
        nband = len(dst)
        freqs = np.array([ds.attrs["freq_out"] for ds in dst])
        wsums = np.stack([ds.WSUM.values for ds in dst], axis=0)  # (band, corr)
        wsum = wsums.sum(axis=0)  # (corr,)
        # one band at a time: the cube is built in the output dtype, already
        # normalised, and the MFS image accumulates in float64 alongside --
        # stacking the float64 column and then normalising and casting it held
        # three copies of the cube (D58)
        ncorr, ny, nx = dst[0][column].shape
        cube = np.empty((nband, ncorr, ny, nx), dtype=otype) if do_cube else None
        cube_mfs = np.zeros((ncorr, ny, nx)) if do_mfs else None
        for b, ds in enumerate(dst):
            band = ds[column].values
            if do_mfs:
                cube_mfs += band if norm_wsum else band * wsums[b][:, None, None]
            if do_cube:
                cube[b] = band / wsums[b][:, None, None] if norm_wsum else band
            del band
        radec = (ref.attrs["ra"], ref.attrs["dec"])
        l0 = float(ref.attrs.get("l0", 0.0))
        m0 = float(ref.attrs.get("m0", 0.0))
        cell_deg = np.rad2deg(ref.attrs["cell_rad"])
        time_out = ref.attrs["time_out"]

        beams_hdu = None
        psfpars_mfs_timeid = None
        if psfpars_mfs is not None:
            pp = np.asarray(psfpars_mfs[timeid])
            assert pp.shape == (ncorr, 3), "psfpars_mfs should have shape (ncorr, 3)"
            beams_hdu = beams_table(pp[None], ref.corr.values, cell_deg)
            psfpars_mfs_timeid = pp[0]  # first polarization in the primary header

        if do_mfs:
            freq_mfs = np.sum(freqs[:, None] * wsums) / wsum.sum()
            hdr = set_wcs(
                cell_deg,
                cell_deg,
                nx,
                ny,
                radec,
                freq_mfs,
                unit=unit,
                stokes=ref.corr.values,
                ms_time=time_out,
                time_is_unix=True,
                gausspar=psfpars_mfs_timeid,
                l0=l0,
                m0=m0,
            )
            if extra_hdr:
                for k, v in extra_hdr.items():
                    hdr[k] = v
            for k, v in drop_card.items():
                hdr[k] = v
            hdr["WSUM"] = float(wsum[0])
            cube_mfs /= wsum[:, None, None]
            save_fits(
                cube_mfs,
                basename + f"_time{timeid}_mfs.fits",
                hdr,
                overwrite=True,
                dtype=otype,
                beams_hdu=beams_hdu,
                yx_order=True,
            )

        if do_cube:
            cube_beams = None
            psfparsf_timeid = None
            if all(psfpars_var in ds for ds in dst):
                pp = np.stack([ds[psfpars_var].values for ds in dst], axis=0)  # (band, corr, 3)
                psfparsf_timeid = pp[:, 0]  # first polarization in the primary header
                cube_beams = beams_table(pp, ref.corr.values, cell_deg)
            hdr = set_wcs(
                cell_deg,
                cell_deg,
                nx,
                ny,
                radec,
                freqs,
                unit=unit,
                stokes=ref.corr.values,
                ms_time=time_out,
                time_is_unix=True,
                gausspar=psfpars_mfs_timeid,
                gausspars=psfparsf_timeid,
                l0=l0,
                m0=m0,
            )
            if extra_hdr:
                for k, v in extra_hdr.items():
                    hdr[k] = v
            for k, v in drop_card.items():
                hdr[k] = v
            for i in range(nband):
                hdr[f"WSUM{i + 1}"] = float(wsums[i, 0])
            save_fits(
                cube,
                basename + f"_time{timeid}.fits",
                hdr,
                overwrite=True,
                dtype=otype,
                beams_hdu=cube_beams,
                yx_order=True,
            )

    return column


def beams_table(gausspars, corr, cell_deg):
    """Build a BEAMS BinTableHDU from resolutions in pixel units.

    Args:
        gausspars: ``(nband, ncorr, 3)`` in pixels, pixels, radians.
        corr: correlation labels, length ``ncorr``.
        cell_deg: cell size in degrees, converting the axes to degrees.

    Returns:
        An astropy ``BinTableHDU`` named BEAMS.
    """
    gausspars = np.asarray(gausspars, dtype=float)
    da = xr.DataArray(
        gausspars,
        dims=("band", "corr", "bpar"),
        coords={
            "band": np.arange(gausspars.shape[0]),
            "corr": list(corr),
            "bpar": ["BMAJ", "BMIN", "BPA"],
        },
    )
    return create_beams_table(da, cell2deg=cell_deg)


def write_fits(
    data, name, meta, unit="Jy/beam", gausspar=None, gausspars=None, beams_hdu=None, extra_hdr=None, otype=np.float32
):
    """Render a (Y, X)-ordered array to FITS with the ``.dt``'s WCS conventions.

    Used for the products the driver computes itself, which :func:`dt2fits`
    cannot source from a stored band variable -- principally the MFS restored
    images, which are not weighted sums of the per-band restored images.

    Args:
        data: ``(ncorr, ny, nx)`` or ``(nband, ncorr, ny, nx)``, (Y, X)-ordered.
        name: output path.
        meta: Mapping with ``cell_deg``, ``nx``, ``ny``, ``radec`` in radians,
            ``freq`` in Hz, ``time_out`` in Unix seconds and direction cosines
            ``l0`` and ``m0``. Supply a scalar frequency for an MFS image or
            an array for a cube. Optional ``stokes`` gives the ordered plane labels.
        unit: BUNIT value.
        gausspar: Major and minor FWHM in pixels and position angle in radians for the MFS image.
        gausspars: Per-band resolutions of shape ``(nband, 3)`` in the same units.
        beams_hdu: optional BEAMS table from :func:`beams_table`.
        extra_hdr: extra header cards.
        otype: output dtype.
    """
    hdr = set_wcs(
        meta["cell_deg"],
        meta["cell_deg"],
        meta["nx"],
        meta["ny"],
        meta["radec"],
        meta["freq"],
        unit=unit,
        ms_time=meta["time_out"],
        stokes=meta.get("stokes"),
        time_is_unix=True,  # the .dt carries unix seconds (wiki D13)
        gausspar=gausspar,
        gausspars=gausspars,
        l0=meta["l0"],
        m0=meta["m0"],
    )
    for key, value in (extra_hdr or {}).items():
        hdr[key] = value
    save_fits(data, name, hdr, overwrite=True, dtype=otype, beams_hdu=beams_hdu, yx_order=True)
