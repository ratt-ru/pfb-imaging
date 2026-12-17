"""HCI FITS headers, beams, scaffold layout, and an import path free of dask-ms and pyrap."""

import logging
import subprocess
import sys
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from astropy import units
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from meerkat_beams.cache import bds_path, input_zarr_path
from meerkat_beams.utils import BeamWizard
from numpy.testing import assert_allclose

from pfb_imaging.hci.beam import beam_for_band, beam_gain_for_source, hci_beam_band, hci_beam_wizard
from pfb_imaging.hci.cube import build_scaffold, default_phase_dir
from pfb_imaging.utils.coordinates import radec_barycentre
from pfb_imaging.utils.fits import (
    FITS_AXIS_KEYWORDS,
    STOKES_FITS_INDEX,
    make_fits_header,
    stokes_axis_warning,
    write_fits_vars,
)
from pfb_imaging.utils.gaussian import fitcleanbeam


@pytest.mark.slow  # a fresh interpreter importing the scientific stack: ~14-18 s (D45)
def test_hci_imports_without_daskms_or_pyrap():
    code = (
        "import sys\n"
        "sys.modules['daskms'] = None\n"
        "sys.modules['pyrap'] = None\n"
        "sys.modules['casacore'] = None\n"
        "import pfb_imaging.core.hci\n"
        "import pfb_imaging.cli.hci\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_build_scaffold_layout():
    out_times = np.array([5.0e9, 5.0e9 + 8.0, 5.0e9 + 16.0])
    out_freqs = np.array([1.2e9])
    ds, attrs = build_scaffold(
        out_times,
        out_freqs,
        np.array([10.0]),
        np.array([-30.0]),
        product="I",
        beam=True,
        psf_out=True,
        nx=64,
        ny=64,
        nx_psf=128,
        ny_psf=128,
        cell_deg=1e-3,
        spatial_chunk=128,
        images_per_chunk=2,
        obs_label=None,
    )
    assert ds.cube.dims == ("STOKES", "FREQ", "TIME", "Y", "X")
    assert ds.cube.shape == (1, 1, 3, 64, 64)
    # spatial chunk clipped to the smallest image dimension
    assert ds.cube.data.chunksize == (1, 1, 2, 64, 64)
    assert ds.rms.data.chunksize == (1, 1, 2)
    assert "beam_weight" in ds and "psf" in ds and "psf2" in ds
    assert attrs["fits_dims"][2] == ("TIME", "TIME")
    assert default_phase_dir(np.zeros(2), np.zeros(2)) is None


def test_build_scaffold_does_not_let_a_small_psf_cap_the_cube_chunks():
    """A 128-pixel PSF once clipped a 3840-pixel cube's spatial chunk to 128 (#358)."""
    ds, _ = build_scaffold(
        np.array([5.0e9, 5.0e9 + 8.0]),
        np.array([1.2e9]),
        np.array([10.0]),
        np.array([-30.0]),
        product="I",
        beam=True,
        psf_out=True,
        nx=640,
        ny=640,
        nx_psf=128,
        ny_psf=128,
        cell_deg=1e-3,
        spatial_chunk=320,
        images_per_chunk=2,
        obs_label=None,
    )
    assert ds.cube.data.chunksize == ds.beam_weight.data.chunksize == (1, 1, 2, 320, 320)
    assert ds.cube_mean.data.chunksize == (1, 1, 320, 320)
    assert ds.psf.data.chunksize == (1, 1, 2, 128, 128)
    assert ds.psf2.data.chunksize == (1, 128, 128)


def test_default_phase_dir_with_fields_sharing_a_coordinate():
    """#320: fields sharing an RA or a Dec must not desynchronise the dedup."""
    # three distinct pointings on one Dec strip, the first one seen twice (one
    # per scan) -- unique-ing RA and Dec separately gives 3 RAs and 1 Dec
    ra = np.deg2rad([10.0, 10.0, 11.0, 12.0])
    dec = np.deg2rad([-30.0, -30.0, -30.0, -30.0])

    phase_dir = default_phase_dir(ra, dec)

    ra_str, dec_str = phase_dir.split(",")
    coord = SkyCoord(ra_str, dec_str, frame="fk5", unit=(units.hourangle, units.deg))
    expected = np.rad2deg(radec_barycentre(np.deg2rad([[10.0, -30.0], [11.0, -30.0], [12.0, -30.0]])))
    assert_allclose([coord.ra.deg, coord.dec.deg], expected, atol=1e-6)


def test_default_phase_dir_single_pointing_is_none():
    """One pointing over many scans keeps the MS phase centre."""
    ra = np.deg2rad([10.0, 10.0, 10.0])
    dec = np.deg2rad([-30.0, -30.0, -30.0])
    assert default_phase_dir(ra, dec) is None


@pytest.mark.parametrize("given, band", [(None, None), ("L", "L"), ("l", "L"), ("s0", "S0"), ("U", "U")])
def test_hci_beam_band_takes_a_meerkat_band_name(given, band):
    """--beam-model names the band, as imager and degrid take it (D25)."""
    assert hci_beam_band(given) == band


@pytest.mark.parametrize("given", ["meerkat-beams", "katbeam", "UHF", ""])
def test_hci_beam_band_refuses_anything_else(given):
    with pytest.raises(ValueError, match="meerkat-beams band"):
        hci_beam_band(given)


def _make_base_fits_header():
    """Build a 5-axis FITS header mirroring the layout stored by hci.

    FITS axis order: (X, Y, TIME/INTEGRATION, FREQ, STOKES).
    """
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 5
    hdr["NAXIS1"] = 64
    hdr["NAXIS2"] = 64
    hdr["NAXIS3"] = 5
    hdr["NAXIS4"] = 3
    hdr["NAXIS5"] = 1
    hdr["EXTEND"] = True
    hdr["BSCALE"] = 1.0
    hdr["BZERO"] = 0.0
    hdr["BUNIT"] = "Jy/beam"
    hdr["EQUINOX"] = 2000.0
    hdr["BTYPE"] = "Intensity"
    hdr["CTYPE1"] = "RA---SIN"
    hdr["CTYPE2"] = "DEC--SIN"
    hdr["CTYPE3"] = "INTEGRATION"
    hdr["CTYPE4"] = "FREQ"
    hdr["CTYPE5"] = "STOKES"
    hdr["CRVAL1"] = 10.0
    hdr["CRVAL2"] = -30.0
    hdr["CRVAL3"] = 0.0
    hdr["CRVAL4"] = 1.0e9
    hdr["CRVAL5"] = 1
    hdr["CRPIX1"] = 33
    hdr["CRPIX2"] = 33
    hdr["CRPIX3"] = 1
    hdr["CRPIX4"] = 1
    hdr["CRPIX5"] = 1
    hdr["CDELT1"] = -1e-5
    hdr["CDELT2"] = 1e-5
    hdr["CDELT3"] = 60.0
    hdr["CDELT4"] = 1e6
    hdr["CDELT5"] = 1
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["CUNIT3"] = "s"
    hdr["CUNIT4"] = "Hz"
    hdr["CUNIT5"] = ""
    hdr["WCSAXES"] = 5
    return dict(hdr)


def test_stokes_fits_index_codes():
    """The module-level Stokes -> FITS code mapping must match the FITS standard."""
    assert STOKES_FITS_INDEX == {"I": 1, "Q": 2, "U": 3, "V": 4}


def test_fits_axis_keywords_complete():
    """All axis-numbered FITS keywords we care about are present in the rewrite set."""
    for kw in ("CTYPE", "CRVAL", "CRPIX", "CDELT", "CUNIT", "NAXIS"):
        assert kw in FITS_AXIS_KEYWORDS


def test_make_fits_header_drop_time_axis():
    """Dropping the TIME axis (FITS axis 3) yields a 4-axis (X, Y, FREQ, STOKES) header.

    The FREQ axis must be renumbered to axis 3 and STOKES to axis 4, with
    mandatory keywords appearing first as required by StreamingHDU.
    """
    base = _make_base_fits_header()
    stokes = ["I"]
    # numpy shape (STOKES, FREQ, Y, X) -> FITS axes (X=1, Y=2, FREQ=3, STOKES=4)
    shape = (1, 3, 64, 64)
    hdr = make_fits_header(base, shape, stokes, drop_axes={3})

    assert hdr["NAXIS"] == 4
    assert hdr["NAXIS1"] == 64
    assert hdr["NAXIS2"] == 64
    assert hdr["NAXIS3"] == 3
    assert hdr["NAXIS4"] == 1
    assert hdr["CTYPE1"] == "RA---SIN"
    assert hdr["CTYPE2"] == "DEC--SIN"
    assert hdr["CTYPE3"] == "FREQ"
    assert hdr["CTYPE4"] == "STOKES"
    assert hdr["CRVAL3"] == 1.0e9
    assert hdr["CDELT3"] == 1e6
    # Stokes axis values come from the FITS code table, not the base header
    assert hdr["CRVAL4"] == 1
    assert hdr["CDELT4"] == 1
    assert hdr["CUNIT4"] == ""
    # mandatory keywords appear first in key order (StreamingHDU requirement)
    keys = list(hdr.keys())
    expected_prefix = ["SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "NAXIS4"]
    assert keys[: len(expected_prefix)] == expected_prefix
    assert hdr["WCSAXES"] == 4
    # the old axis-5 (STOKES) keywords must not leak through
    for kw in ("CTYPE5", "CRVAL5", "CRPIX5", "CDELT5", "CUNIT5", "NAXIS5"):
        assert kw not in hdr


def test_make_fits_header_drop_freq_axis(tmp_path):
    """Dropping the FREQ axis (FITS axis 4) yields a 4-axis (X, Y, TIME, STOKES) header."""
    base = _make_base_fits_header()
    # numpy shape (STOKES, TIME, Y, X)
    shape = (1, 5, 64, 64)
    hdr = make_fits_header(base, shape, ["I"], drop_axes={4})

    assert hdr["NAXIS"] == 4
    assert hdr["NAXIS3"] == 5
    assert hdr["CTYPE3"] == "INTEGRATION"
    assert hdr["CRVAL3"] == 0.0
    assert hdr["CDELT3"] == 60.0
    assert hdr["CTYPE4"] == "STOKES"

    # Products with a different grid retain the same celestial phase centre.
    ds, _ = build_scaffold(
        np.array([5e9]),
        np.array([1e9]),
        np.array([10.0]),
        np.array([-30.0]),
        "IV",
        False,
        True,
        12,
        8,
        6,
        4,
        0.01,
        spatial_chunk=4,
        images_per_chunk=1,
        obs_label=None,
    )
    store = str(tmp_path / "cube.zarr")
    ds.to_zarr(store, mode="w")
    write_fits_vars(store, ["psf", "psf2", "cube"], tmp_path, 1, logging.getLogger(__name__))
    for name, pixel in [("psf.band0000", (4, 3)), ("psf2", (4, 3)), ("cube.band0000", (7, 5))]:
        header = fits.getheader(tmp_path / f"{name}.fits")
        assert (header["CRPIX1"], header["CRPIX2"]) == pixel
        wcs = WCS(header).celestial
        assert_allclose(wcs.all_pix2world([pixel], 1)[0], [10, -30], atol=1e-10)
        assert header[f"CTYPE{header['NAXIS']}"] == "STOKES"


@pytest.mark.parametrize(
    "stokes,expected_crval,expected_cdelt",
    [
        (["I"], 1, 1),
        (["I", "V"], 1, 3),
        (["Q", "U"], 2, 1),
        (["I", "Q", "U", "V"], 1, 1),
    ],
)
def test_make_fits_header_stokes_axis(stokes, expected_crval, expected_cdelt):
    """The STOKES axis CRVAL/CDELT are derived from the Stokes code table."""
    base = _make_base_fits_header()
    n_stokes = len(stokes)
    shape = (n_stokes, 3, 64, 64)
    hdr = make_fits_header(base, shape, stokes, drop_axes={3})

    assert hdr["NAXIS4"] == n_stokes
    assert hdr["CTYPE4"] == "STOKES"
    assert hdr["CRVAL4"] == expected_crval
    assert hdr["CDELT4"] == expected_cdelt


def test_make_fits_header_does_not_mutate_input():
    """make_fits_header must not mutate the caller's dict."""
    base = _make_base_fits_header()
    snapshot = dict(base)
    make_fits_header(base, (1, 3, 64, 64), ["I"], drop_axes={3})
    assert base == snapshot


def _mock_beam_wizard(**attrs):
    """A BeamWizard stand-in that passes the isinstance checks in hci.beam."""
    mock = MagicMock(spec=BeamWizard)
    for name, value in attrs.items():
        setattr(mock, name, value)
    return mock


def test_transient_beam_gain_grid():
    """The beam applied to an injected transient must be evaluated at the source's
    true sky position, on the chunk's own (row, chan) grid.

    get_time_variable_beamgain takes an astropy Time and returns (nchan, ntime),
    while the dynamic spectrum it multiplies is (nrow, nchan) on the MS grid.
    """
    utime = np.array([5.0e9, 5.0e9 + 8.0, 5.0e9 + 16.0])  # MJD seconds
    nbl = 3
    time = np.repeat(utime, nbl)
    freq = np.array([1.0e9, 1.1e9])
    ra_deg, dec_deg = 45.0, -30.0

    gain = 1.0 + np.arange(freq.size * utime.size, dtype=float).reshape(freq.size, utime.size)
    bw = _mock_beam_wizard()
    bw.get_time_variable_beamgain.return_value = gain

    pointing = np.deg2rad([44.0, -29.5])
    out = beam_gain_for_source(bw, ra_deg, dec_deg, "I", utime, time, freq, pointing)

    # (nrow, nchan), each row carrying the gain of its own integration
    assert out.shape == (time.size, freq.size)
    assert_allclose(out, np.repeat(gain.T, nbl, axis=0))

    (coord,), kwargs = bw.get_time_variable_beamgain.call_args
    assert_allclose(coord.ra.deg, ra_deg)
    assert_allclose(coord.dec.deg, dec_deg)
    assert isinstance(kwargs["times"], Time)
    assert_allclose(kwargs["times"].mjd, utime / (24 * 3600))
    assert_allclose(kwargs["freq"], freq)
    # the chunk's own pointing, never the wizard's default (#417)
    assert_allclose([kwargs["pointing_centre"].ra.rad, kwargs["pointing_centre"].dec.rad], pointing)


@pytest.mark.parametrize("product", ("I", "QI", "IQUV"))
def test_transient_beam_gain_stokes(product):
    """Transients are injected into the first (IQUV-ordered) Stokes plane only,
    so the gain must be the beam of that product, whatever order product is given in."""
    utime = np.array([5.0e9])
    freq = np.array([1.0e9])
    bw = _mock_beam_wizard()
    bw.get_time_variable_beamgain.return_value = np.ones((1, 1))

    beam_gain_for_source(bw, 45.0, -30.0, product, utime, utime.copy(), freq, np.deg2rad([45.0, -30.0]))

    kwargs = bw.get_time_variable_beamgain.call_args.kwargs
    assert kwargs["i"] == "I"
    assert kwargs["j"] == "I"


def test_beam_for_band_stokes_order():
    """beam_for_band must fill the Stokes axis in I, Q, U, V order to match the
    Stokes axis of the data (stokes_expr_funcs always emits I, Q, U, V) and the
    sorted corr coordinate written to the output dataset."""
    product = "IQUV"
    nx = ny = 32
    cell_deg = 1e-2
    l_beam = (np.arange(64) - 32) * cell_deg
    m_beam = (np.arange(64) - 32) * cell_deg
    # a distinct constant per Stokes plane so a permutation is detectable
    levels = {"I": 1.0, "Q": 2.0, "U": 3.0, "V": 4.0}

    bw = _mock_beam_wizard(bds=SimpleNamespace(X=SimpleNamespace(values=l_beam), Y=SimpleNamespace(values=m_beam)))
    bw.get_rotation_averaged_beam.side_effect = lambda **kw: (
        np.full((m_beam.size, l_beam.size), levels[kw["i"]]),
        None,
    )

    radec = np.array([0.5, -0.5])
    pbeam = beam_for_band(
        bw,
        np.array([5.0e9]),
        product,
        np.float64,
        np.array([1.0e9]),
        radec,
        radec,
        np.deg2rad(cell_deg),
        nx,
        ny,
    )

    calls = bw.get_rotation_averaged_beam.call_args_list
    assert [kw["i"] for _, kw in calls] == ["I", "Q", "U", "V"]
    for _, kw in calls:
        # parallactic angles from the pointing, and the BDS grid kept about it (#402)
        for centre in (kw["pointing_centre"], kw["phase_centre"]):
            assert_allclose([centre.ra.rad, centre.dec.rad], radec)
    for index, prod in enumerate("IQUV"):
        assert_allclose(pbeam[index], levels[prod], rtol=1e-6)


def _sin_lm(ra, dec, ra0, dec0):
    """SIN direction cosines of (ra, dec) about (ra0, dec0), all radians; East and North positive."""
    ell = np.cos(dec) * np.sin(ra - ra0)
    em = np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(ra - ra0)
    return ell, em


def _sin_radec(ell, em, ra0, dec0):
    """Inverse of ``_sin_lm``."""
    n = np.sqrt(1 - ell**2 - em**2)
    dec = np.arcsin(em * np.cos(dec0) + n * np.sin(dec0))
    ra = ra0 + np.arctan2(ell, n * np.cos(dec0) - em * np.sin(dec0))
    return ra, dec


@pytest.mark.parametrize("grid_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("target", [False, True], ids=["centred", "target"])
def test_beam_for_band_places_the_beam_about_pointing_and_target(grid_dtype, target):
    """The beam lands where the cube's pixels look, rephased and with a --target offset.

    The reference is independent of pixel_lm and beam_on_grid: each cube pixel's
    (l, m) about the tangent point (East at low x, cdelt1 = -cell; centre pixel
    nx//2 at the --target offset) is taken to the sky, then to (l, m) about the
    pointing, where a linear beam is evaluated -- which bilinear interpolation
    reproduces exactly. Before #402 the offset was dropped and the beam stayed
    centred on the tangent point.
    """
    nx, ny, cell_deg = 40, 36, 1.5e-2
    # wide enough that every pixel, offsets included, is inside the beam grid
    l_beam = ((np.arange(161) - 80) * 1e-2).astype(grid_dtype)
    m_beam = ((np.arange(121) - 60) * 1.2e-2).astype(grid_dtype)
    a, b, c = 2.0, 3.0, -1.5

    def linear(l_deg, m_deg):
        return a + b * l_deg + c * m_deg

    plane = linear(*np.meshgrid(l_beam.astype(float), m_beam.astype(float)))
    bw = _mock_beam_wizard(bds=SimpleNamespace(X=SimpleNamespace(values=l_beam), Y=SimpleNamespace(values=m_beam)))
    bw.get_rotation_averaged_beam.side_effect = lambda **kw: (plane, None)
    radec, radec_new = np.array([0.5, -0.5]), np.array([0.502, -0.499])
    l0, m0 = (np.deg2rad(0.12), np.deg2rad(-0.07)) if target else (0.0, 0.0)
    cell = np.deg2rad(cell_deg)

    got = beam_for_band(
        bw, np.array([5.0e9]), "I", np.float64, 1e9, radec, radec_new, cell, nx, ny, l0=l0, m0=m0, nthreads=2
    )

    l_px = l0 - (np.arange(nx) - nx // 2) * cell
    m_px = m0 + (np.arange(ny) - ny // 2) * cell
    ll, mm = np.meshgrid(l_px, m_px)
    ra, dec = _sin_radec(ll, mm, *radec_new)
    lp, mp = _sin_lm(ra, dec, *radec)
    want = linear(np.rad2deg(lp), np.rad2deg(mp))
    assert got.shape == (1, ny, nx)
    # a float32 axis carries its own rounding into the bilinear weights
    assert_allclose(got[0], want, rtol=0, atol=1e-9 if grid_dtype == np.float64 else 1e-6)


@pytest.fixture
def l_band_wizard():
    """The hci wizard on the real L-band cube, or a skip where it cannot be fetched.

    The cube downloads through gdown, which comes with pfb's full extra (through
    meerkat-beams[full]); a hand-built environment may still lack it.
    """
    staged = bds_path("L").exists() or input_zarr_path("L").exists()
    if not staged and find_spec("gdown") is None:
        pytest.skip("the L-band beam is not staged and gdown (meerkat-beams[full]) is not installed")
    return hci_beam_wizard("L")


def test_hci_wizard_has_no_default_pointing(l_band_wizard):
    """The hci wizard is BDS-only, so a call that forgets the pointing raises (#402, #417)."""
    bw = l_band_wizard
    with pytest.raises(RuntimeError, match="pointing_centre"):
        bw.pointing_centre


def test_injection_gain_follows_the_snapshot_pointing(l_band_wizard):
    """On the real L-band beam, the injection gain is taken about the chunk's pointing (#417).

    A source on the pointing sees the peak of the power beam; the same source
    half a degree off a moved pointing sees less, by the beam's own value there.
    """
    bw = l_band_wizard
    utime = Time("2024-01-01T00:00:00").mjd * 86400 + np.array([0.0, 600.0])
    freq = np.array([1.2e9])
    ra, dec = 45.0, -30.0
    on_axis = beam_gain_for_source(bw, ra, dec, "I", utime, utime, freq, np.deg2rad([ra, dec]))
    moved = np.deg2rad([ra, dec + 0.5])
    off_axis = beam_gain_for_source(bw, ra, dec, "I", utime, utime, freq, moved)
    assert_allclose(on_axis, on_axis.max(), rtol=1e-3)
    assert (off_axis < 0.95 * on_axis).all()
    want = bw.get_time_variable_beamgain(
        SkyCoord(ra * units.deg, dec * units.deg, frame="fk5"),
        times=Time(utime / 86400, format="mjd"),
        freq=freq,
        pointing_centre=SkyCoord(moved[0] * units.rad, moved[1] * units.rad),
    ).T
    assert_allclose(off_axis, want)


def test_fits_keeps_unevenly_spaced_stokes_and_names_the_planes():
    """IUV is written as three planes; POLAXIS names them where the axis cannot."""
    hdr = make_fits_header(_make_base_fits_header(), (3, 1, 64, 64), ["I", "U", "V"], drop_axes={3})
    assert (hdr["NAXIS4"], hdr["CTYPE4"], hdr["CRVAL4"], hdr["CDELT4"]) == (3, "STOKES", 1, 1)
    assert hdr["POLAXIS"] == "I,U,V"
    assert "POLAXIS" not in make_fits_header(_make_base_fits_header(), (2, 1, 64, 64), ["I", "V"], drop_axes={3})
    assert stokes_axis_warning(["I", "V"]) is None
    assert "show the planes as I,Q,U" in stokes_axis_warning(["I", "U", "V"])


def test_hci_header_keeps_the_stokes_axis_for_unevenly_spaced_planes():
    ds, attrs = build_scaffold(
        np.array([5e9]),
        np.array([1e9]),
        np.array([10.0]),
        np.array([-30.0]),
        "VQI",
        False,
        False,
        8,
        8,
        8,
        8,
        0.01,
        spatial_chunk=4,
        images_per_chunk=1,
        obs_label=None,
    )
    hdr = dict(attrs["fits_header"])
    assert list(ds.STOKES.values) == ["I", "Q", "V"]
    assert (hdr["CTYPE5"], hdr["CRVAL5"], hdr["CDELT5"], hdr["POLAXIS"]) == ("STOKES", 1, 1, "I,Q,V")


def _beam_store(tmp_path, psf_out):
    """An IV cube: 2 bands, 3 images, known per-image beams; the third image is flagged."""
    ds, _ = build_scaffold(
        np.array([5e9, 5.1e9, 5.2e9]),
        np.array([1e9, 1.1e9]),
        np.array([10.0]),
        np.array([-30.0]),
        "IV",
        False,
        psf_out,
        16,
        16,
        16,
        16,
        0.01,
        spatial_chunk=16,
        images_per_chunk=1,
        obs_label=None,
    )
    dims, shape = ds.psf_maj.dims, ds.psf_maj.shape  # (STOKES, FREQ, TIME)
    bmaj = 0.05 + 0.001 * np.arange(np.prod(shape)).reshape(shape)
    bmaj[0, 0, 1] = np.nan  # a zero-weight image fits to NaN
    bpa = np.broadcast_to([10.0, 170.0, 30.0], shape)
    flag = np.zeros(shape, dtype=bool)
    flag[:, :, 2] = True
    ds = ds.assign(
        psf_maj=(dims, bmaj.astype(np.float32)),
        psf_min=(dims, (bmaj / 2).astype(np.float32)),
        psf_pa=(dims, bpa.astype(np.float32)),
        weight=(dims, np.broadcast_to(np.float32([1.0, 3.0, 5.0]), shape)),
        flag=(dims, flag),
        cube=(ds.cube.dims, np.zeros(ds.cube.shape, np.float32)),
        dirty=(ds.cube.dims, np.ones(ds.cube.shape, np.float32)),
        cube_mean=(ds.cube_mean.dims, np.zeros(ds.cube_mean.shape, np.float32)),
    )
    if psf_out:
        # unflagged images share a narrow PSF; the flagged one is wide and must not reach cube_mean
        y, x = np.mgrid[-8:8, -8:8]
        narrow = np.exp(-(x**2 / (2 * 2.0**2) + y**2 / (2 * 1.5**2)))
        psf = np.broadcast_to(narrow, ds.psf.shape).copy()
        psf[:, :, 2] = np.exp(-(x**2 + y**2) / (2 * 4.0**2))
        ds = ds.assign(psf=(ds.psf.dims, psf.astype(np.float32)))
    store = str(tmp_path / "cube.zarr")
    ds.to_zarr(store, mode="w")
    return store, bmaj, narrow if psf_out else None


@pytest.mark.parametrize("psf_out", [True, False])
def test_hci_fits_exports_carry_beams(tmp_path, psf_out):
    store, bmaj, narrow = _beam_store(tmp_path, psf_out)
    write_fits_vars(
        store, ["cube", "dirty", "psf", "cube_mean", "beam_weight"], tmp_path, 1, logging.getLogger(__name__)
    )

    # the dirty images share the residual's PSF, so they share its beams
    names = ["cube", "dirty"] + (["psf"] if psf_out else [])
    for name, f in [(n, f) for n in names for f in range(2)]:
        with fits.open(tmp_path / f"{name}.band{f:04d}.fits") as hdul:
            assert hdul[0].header["CASAMBM"]
            beams = hdul["BEAMS"]
            assert (beams.header["NCHAN"], beams.header["NPOL"]) == (3, 2)  # INTEGRATION x STOKES
            for row in beams.data:
                t, s = int(row["CHAN"]), int(row["POL"])
                want = 0.0 if np.isnan(bmaj[s, f, t]) else bmaj[s, f, t]  # NaN is the null beam
                assert_allclose(row["BMAJ"], want, rtol=1e-6)
                assert_allclose(row["BMIN"], want / 2, rtol=1e-6)

    with fits.open(tmp_path / "cube_mean.fits") as hdul:
        assert hdul[0].header["CASAMBM"]
        beams = hdul["BEAMS"]
        assert (beams.header["NCHAN"], beams.header["NPOL"]) == (2, 2)  # FREQ x STOKES
        got = {(int(r["CHAN"]), int(r["POL"])): (r["BMAJ"], r["BMIN"], r["BPA"]) for r in beams.data}
    if psf_out:
        # the fit to the weighted mean of the unflagged PSFs, which are all `narrow`
        want = fitcleanbeam(narrow[None], level=0.5, pixsize=0.01, yx_order=True)[0]
        for f, s in got:
            assert_allclose(got[f, s], [want[0], want[1], np.rad2deg(want[2])], rtol=1e-5, atol=1e-6)
    else:
        # weights 1 and 3 over the two unflagged images; BPA 10 and 170 average near 180, not 130
        two_pa = np.deg2rad([20.0, 340.0])
        pa = np.mod(0.5 * np.rad2deg(np.arctan2(np.sin(two_pa) @ [1, 3], np.cos(two_pa) @ [1, 3])), 180.0)
        for f, s in got:
            if (f, s) == (0, 0):  # the NaN image carries no weight: only the first remains
                assert_allclose(got[f, s], [bmaj[0, 0, 0], bmaj[0, 0, 0] / 2, 10.0], rtol=1e-5)
                continue
            maj = (bmaj[s, f, 0] + 3 * bmaj[s, f, 1]) / 4
            assert_allclose(got[f, s], [maj, maj / 2, pa], rtol=1e-5)
            assert 170 < pa < 180
