"""Exercise native chunk writes, reductions, and FITS on a non-square HCI cube."""

import logging

import numpy as np
import pytest
import xarray as xr
from astropy.io import fits
from numpy.testing import assert_allclose, assert_array_equal

from pfb_imaging.utils.fits import write_fits_vars
from pfb_imaging.utils.hci_actors import CubeWriterImpl
from pfb_imaging.utils.hci_common import build_scaffold
from pfb_imaging.utils.hci_xradio import xradio_scaffold


def _write_cubes(path, padded):
    """Write identical planes into the two layouts, including a gap and an RMS outlier."""
    ny, nx = 8, 12
    py, px = (4, 6) if padded else (ny, nx)
    widths = np.array([3e6, 5e6])
    ds, _ = build_scaffold(
        5e9 + np.arange(4) * 8,
        np.array([1e9, 1.1e9]),
        np.array([10.0]),
        np.array([-30.0]),
        "IV",
        True,
        True,
        nx,
        ny,
        px,
        py,
        0.01,
        spatial_chunk=4,
        images_per_chunk=2,
        obs_label="tracking",
        dirty_out=True,
        weight_grid_shape=(16, 20) if padded else None,
    )

    def plane(ny, nx):
        return np.arange(2 * ny * nx, dtype=np.float32).reshape(2, ny, nx)

    y, x = np.mgrid[:py, :px]
    x, y = x - px // 2, y - py // 2

    for layout, scaffold in (("legacy", ds), ("native", xradio_scaffold(ds, widths[0]))):
        store = str(path / layout)
        scaffold.to_zarr(store, mode="w", compute=False)
        w = CubeWriterImpl(store, {(0, 0): 2, (0, 1): 2, (1, 0): 1, (1, 1): 2}, 2, widths, 1.5)
        for t in (2, 0, 3, 1):
            for b in range(2):
                if b == 1 and t == 1:
                    continue
                offset = np.float32(b * 10 + t)
                r = dict(
                    time_index=t,
                    band_index=b,
                    cube=plane(ny, nx) + offset,
                    dirty=-plane(ny, nx) - offset,
                    psf=np.stack(
                        [
                            np.exp(-0.5 * ((x + 0.3 * y) ** 2 / width**2 + y**2 / 1.5**2))
                            for width in (2 + t / 8, 2 + b / 4)
                        ]
                    ).astype(np.float32),
                    beam_weight=plane(ny, nx) / (1 + offset),
                    weight=np.array([1, 2], np.float32),
                    rms=np.array([10 if t == 2 else 1, 1], np.float32),
                    nonzero=np.ones(2, bool),
                    orig_phase_dir_ra=10.0,
                    orig_phase_dir_dec=-30.0,
                )
                for key in ("psf_maj", "psf_min", "psf_pa"):
                    r[key] = np.array([t, b], np.float32)
                if padded:
                    r["weight_grid"] = plane(8, 20) + offset
                w.add(r)
        assert w.finalise()["nflagged"] == 2


@pytest.fixture(scope="module", params=[False, True], ids=["shared-psf", "padded-grid"])
def cubes(tmp_path_factory, request):
    path = tmp_path_factory.mktemp("xradio")
    _write_cubes(path, request.param)
    return path, request.param


def test_xradio_direct_writes_match_legacy_planes_and_fits(cubes):
    tmp_path, padded = cubes
    legacy, native = (xr.open_zarr(tmp_path / layout) for layout in ("legacy", "native"))
    assert native.attrs["schema_version"] == "0.0.2"
    group = native.attrs["data_groups"]["base"]
    assert group["sky"] == "cube" and group["visibility_normalization"] == "weight"
    assert ("point_spread_function" in group) == (not padded)
    assert native.cube.dims == ("time", "frequency", "polarization", "l", "m")
    assert native.cube.encoding["chunks"] == (2, 1, 1, 4, 4)
    assert native.frequency.attrs["channel_width"]["data"] == 3e6
    assert native.attrs["breifast"] == {"obs_label": "tracking", "timescale": 8}
    assert native.time.attrs == {"format": "mjd", "units": "s", "type": "time", "scale": "utc"}
    assert_allclose(native.l, np.deg2rad((np.arange(12) - 6) * -0.01))
    assert_allclose(native.m, np.deg2rad((np.arange(8) - 4) * 0.01))
    dims = {
        "TIME": "time",
        "FREQ": "frequency",
        "STOKES": "polarization",
        "X": "l",
        "Y": "m",
        "X_PSF": "l_psf" if padded else "l",
        "Y_PSF": "m_psf" if padded else "m",
    }
    if padded:
        assert native.weight_grid.dims == ("time", "frequency", "polarization", "V", "U")
        xr.testing.assert_identical(native.U, legacy.U)
        xr.testing.assert_identical(native.V, legacy.V)
    assert set(legacy.data_vars) == set(native.data_vars)
    for v in legacy.data_vars:
        as_written = native[v].transpose(*(dims.get(d, d) for d in legacy[v].dims))
        assert_array_equal(as_written.values, legacy[v].values, err_msg=v)
    assert native.flag[2, 0, 0] and native.flag[1, 1].all()
    assert not native.flag[0, 0].any()
    vars = ["cube", "dirty", "cube_mean", "psf", "psf2", "beam_weight"] + (["weight_grid"] if padded else [])
    for layout in ("legacy", "native"):
        target = tmp_path / (layout + "-fits")
        target.mkdir()
        write_fits_vars(str(tmp_path / layout), vars, target, 2, logging.getLogger(__name__))
    for f in (tmp_path / "legacy-fits").glob("*.fits"):
        v, h = fits.getdata(f, header=True)
        v2, h2 = fits.getdata(tmp_path / "native-fits" / f.name, header=True)
        assert_array_equal(v, v2)
        for k in ("CTYPE1", "CTYPE2", "CTYPE3", "CTYPE4", "OBSLABEL", "BUNIT"):
            assert h.get(k) == h2.get(k)
        if f.name.split(".")[0] in {"cube", "dirty", "psf", "cube_mean"}:
            with fits.open(f) as legacy_fits, fits.open(tmp_path / "native-fits" / f.name) as native_fits:
                ref, got = legacy_fits["BEAMS"], native_fits["BEAMS"]
                assert h["CASAMBM"] and h2["CASAMBM"]
                assert (got.header["NCHAN"], got.header["NPOL"]) == (ref.header["NCHAN"], ref.header["NPOL"])
                for col in ref.columns.names:
                    assert_array_equal(got.data[col], ref.data[col])
                if f.name == "cube_mean.fits":
                    assert (got.data["BMAJ"] > 0).all()  # the missing timestamp leaves valid beams in both bands
        if f.name.startswith("psf"):
            assert (h2["CRPIX1"], h2["CRPIX2"]) == ((4, 3) if padded else (7, 5))
        if f.name.startswith("weight_grid"):
            assert (h2["CRPIX1"], h2["CRPIX2"]) == pytest.approx((10.5, 0.5))
        for k in ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CDELT1", "CDELT2", "TIMESCAL"):
            assert h[k] == pytest.approx(h2[k])


def test_xradio_store_matches_breifast_and_the_schema(cubes):
    """Run in the joint environment with breifast and its XRadio 0.0.2 reader."""
    ic = pytest.importorskip("breifast.image_cube")
    image = pytest.importorskip("xradio.image")
    schema = pytest.importorskip("xradio.image.schema")
    path, padded = cubes
    legacy = xr.open_zarr(path / "legacy", chunks=None).load()
    reference = ic.conform(ic.from_legacy(legacy))
    native = ic.open_cube(str(path / "native"), chunks=None).load()
    xr.testing.assert_identical(native, reference)
    issues = schema.check_image(image.open_image(str(path / "native")))
    assert sorted(map(str, issues)) == sorted(map(str, schema.check_image(reference)))
    if not padded:
        assert not issues
