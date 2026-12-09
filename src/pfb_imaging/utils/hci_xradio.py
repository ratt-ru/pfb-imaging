"""The XRadio 0.0.2 layout of the HCI image cube (ratt-ru/pfb-imaging#412)."""

import numpy as np
import xarray as xr
from astropy.io import fits
from astropy.wcs import WCS

NATIVE_DIMS = {
    "TIME": "time",
    "FREQ": "frequency",
    "STOKES": "polarization",
    "X": "l",
    "Y": "m",
    "X_PSF": "l_psf",
    "Y_PSF": "m_psf",
}
# Beyond the schema's sky axes, retain a separate PSF grid when requested.
STORED_ORDER = tuple(NATIVE_DIMS.values())
# Workers hand the writer images in (Stokes, Y, X) order in both formats.
WRITER_ORDER = ("polarization", "frequency", "time", "m", "l", "m_psf", "l_psf", "Y_PAD", "X_PAD")


def _measure(value: float | np.ndarray, attrs: dict, dim: str | None = None, labels: tuple = ()) -> dict:
    """A scalar or labelled direction measure in XRadio's DataArray-dictionary representation."""
    coords = {dim: list(labels)} if dim else None
    return xr.DataArray(value, dims=(dim,) if dim else (), coords=coords, attrs=attrs).to_dict()


def xradio_scaffold(ds: xr.Dataset, channel_width: float) -> xr.Dataset:
    """Describe the lazy HCI arrays in XRadio order before creating any zarr chunks.

    Match breifast's conform(from_legacy) contract, including its MJD seconds
    and the first band's actual channel width. The worker continues to image
    in (Y, X), and the writer transposes views only at each storage boundary.
    """
    hdr = fits.Header(dict(ds.attrs["fits_header"]))
    wcs = WCS(hdr).celestial.wcs
    same_psf = "psf" in ds and ds.psf.shape[-2:] == ds.cube.shape[-2:]
    names = dict(NATIVE_DIMS)
    if same_psf:
        names.update(X_PSF="l", Y_PSF="m")

    coords = {}
    for name, coord in ds.coords.items():
        dim = names.get(name, name)
        if same_psf and name in ("X_PSF", "Y_PSF"):
            continue
        if dim in ("l", "m", "l_psf", "m_psf"):
            axis = 0 if dim.startswith("l") else 1
            coords[dim] = (dim, np.deg2rad((np.arange(coord.size) - coord.size // 2) * wcs.cdelt[axis]))
        else:
            coords[dim] = (dim, coord.data, dict(coord.attrs))

    variables = {}
    for name, var in ds.data_vars.items():
        dims = tuple(names.get(dim, dim) for dim in var.dims)
        arr = xr.Variable(dims, var.data, attrs=var.attrs)
        order = [dim for dim in STORED_ORDER if dim in dims] + [dim for dim in dims if dim not in STORED_ORDER]
        variables[name] = arr.transpose(*order)
    sky_attrs = {"type": "sky_coord", "frame": "fk5", "equinox": "j2000.0", "units": "rad"}
    pole_attrs = {"type": "location", "frame": "NATIVE_PROJECTION", "units": "rad"}
    csi = {
        "reference_direction": _measure(np.deg2rad(wcs.crval), sky_attrs, "sky_dir_label", ("ra", "dec")),
        "native_pole_direction": _measure(
            np.deg2rad([wcs.lonpole, wcs.latpole]), pole_attrs, "ellipsoid_dir_label", ("lon", "lat")
        ),
        "projection": "SIN",
        "projection_parameters": [0.0, 0.0],
        "pixel_coordinate_transformation_matrix": np.eye(2).tolist(),
    }
    group = {"description": "Breifast time cube", "sky": "cube", "visibility_normalization": "weight"}
    if same_psf:
        group["point_spread_function"] = "psf"
    metadata = {"timescale": hdr["TIMESCAL"]}
    if "OBSLABEL" in hdr:
        metadata["obs_label"] = hdr["OBSLABEL"]
    out = xr.Dataset(
        variables,
        coords=coords,
        attrs={
            "pfb-imaging-version": ds.attrs["pfb-imaging-version"],
            "schema_version": "0.0.2",
            "type": "image_dataset",
            "data_groups": {"base": group},
            "breifast": metadata,
            "coordinate_system_info": csi,
        },
    )
    out.time.attrs = {"type": "time", "units": "s", "scale": "utc", "format": "mjd"}
    hz = {"type": "quantity", "units": "Hz"}
    spectral = {"type": "spectral_coord", "units": "Hz", "observer": "TOPO"}
    out.frequency.attrs = {
        **spectral,
        "frame": "TOPO",
        "rest_frequency": _measure(0.0, hz),
        "reference_frequency": _measure(float(out.frequency[0]), spectral),
        "channel_width": _measure(float(ds.channel_width.dtype.type(channel_width)), hz),
    }
    for name in ("cube", "cube_mean", "rms"):
        out[name].attrs["units"] = hdr["BUNIT"]
    for name, role in (
        ("cube", "sky"),
        ("weight", "visibility_normalization"),
        ("flag", "flag"),
        ("psf", "point_spread_function"),
    ):
        if name in out:
            out[name].attrs["type"] = role
    return out
