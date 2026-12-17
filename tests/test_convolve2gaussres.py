import numpy as np
import pytest
from africanus.model.spi import fit_spi_components
from astropy.modeling.functional_models import Gaussian2D
from astropy.stats import gaussian_fwhm_to_sigma
from numpy.testing import assert_allclose

from pfb_imaging.utils.gaussian import convolve2gaussres, fitcleanbeam, gaussian2d

pmp = pytest.mark.parametrize


def _grid(nx, ny):
    return np.meshgrid(np.arange(nx) - nx // 2, np.arange(ny) - ny // 2, indexing="ij")


@pmp("ny,nband,alpha", [(80, 4, -0.5), (220, 8, 0.0), (220, 4, 0.5)])
def test_common_resolution_preserves_spectral_index_and_reference_flux(ny, nband, alpha):
    freq = np.linspace(0.5e9, 1.5e9, nband)
    xx, yy = _grid(128, ny)
    beams = [(width, width, 0.0) for width in np.linspace(15, 5, nband)]
    restored = np.stack(
        [gaussian2d(xx, yy, beam, normalise=False) * (nu / freq[0]) ** alpha for beam, nu in zip(beams, freq)]
    )
    common = convolve2gaussres(restored, xx, yy, beams[0], nthreads=2, gausspari=beams)

    mask = common[-1] > 0.05
    assert mask.any()
    fit = fit_spi_components(common[:, mask].T, np.ones(nband), freq, freq[0], tol=1e-7, maxiter=250)
    assert_allclose(1 + alpha, 1 + fit[0], atol=5e-4, rtol=5e-4)
    assert_allclose(fit[2], restored[0, mask], atol=5e-4, rtol=5e-4)


def _astropy_gaussian(xx, yy, major, minor, pa):
    # FITS measures the position angle from +Y, Astropy from +X.
    return Gaussian2D(
        x_stddev=major * gaussian_fwhm_to_sigma,
        y_stddev=minor * gaussian_fwhm_to_sigma,
        theta=np.pi / 2 + pa,
    )(xx, yy)


def _assert_fit(fitted, expected):
    assert_allclose(fitted[:2], expected[:2], atol=1e-4, rtol=0)
    # The ellipse is invariant under a half turn.
    assert abs(np.sin(fitted[2] - expected[2])) < 1e-4


@pmp(
    "nx,ny,gpars",
    [
        (128, 128, (10.0, 5.0, 0.0)),
        (128, 220, (7.0, 4.0, 1.0)),
        (256, 80, (7.5, 3.0, 2.0)),
        (256, 256, (7.0, 1.1, 3.0)),
    ],
)
def test_gaussian_synthesis_and_fit_match_astropy(nx, ny, gpars):
    xx, yy = _grid(nx, ny)
    reference = _astropy_gaussian(xx, yy, *gpars)
    assert_allclose(gaussian2d(xx, yy, gpars, normalise=False), reference, atol=1e-12, rtol=1e-12)
    _assert_fit(fitcleanbeam(reference[None])[0], gpars)


def test_fitcleanbeam_recovers_rotated_main_lobe_with_bright_sidelobes():
    xx, yy = _grid(128, 128)
    gpars = (10.0, 2.0, 0.8)
    psf = _astropy_gaussian(xx, yy, *gpars)
    # Detached peaks above the half-power threshold must stay outside the fit.
    for offset in (-12, 12):
        psf += Gaussian2D(amplitude=0.75, x_mean=offset, y_mean=-offset)(xx, yy)
    _assert_fit(fitcleanbeam(psf[None], nsigma=3.0)[0], gpars)


def test_convolve2gaussres_yx_order_matches_manual_transpose():
    """yx_order=True must equal transposing to x-major, convolving, and
    transposing back. gaussian2d's PA is not transpose-invariant, so the
    .dt's (corr, y, x) arrays (wiki D19/D20) cannot be fed in directly.
    """
    nx, ny = 64, 48
    img_xy = np.zeros((1, nx, ny))
    img_xy[0, nx // 2 + 5, ny // 2 - 3] = 1.0
    xx, yy = _grid(nx, ny)
    gpar = np.array([[6.0, 3.0, 0.7]])

    ref = convolve2gaussres(img_xy, xx, yy, gpar, nthreads=1, pfrac=0.2)
    got = convolve2gaussres(img_xy.transpose(0, 2, 1), xx, yy, gpar, nthreads=1, pfrac=0.2, yx_order=True)

    assert got.shape == (1, ny, nx)
    assert_allclose(got, ref.transpose(0, 2, 1), rtol=0, atol=1e-10)


def test_convolve2gaussres_yx_order_is_not_a_noop():
    """On a square image the missing transpose does not raise, it silently
    mirrors the position angle. Guard that the flag actually does something.
    """
    n = 64
    img = np.zeros((1, n, n))
    img[0, n // 2 + 5, n // 2 - 3] = 1.0
    xx, yy = _grid(n, n)
    gpar = np.array([[8.0, 3.0, 0.6]])  # elongated, PA off the axes

    naive = convolve2gaussres(img, xx, yy, gpar, nthreads=1, pfrac=0.2)
    yx = convolve2gaussres(img, xx, yy, gpar, nthreads=1, pfrac=0.2, yx_order=True)

    assert not np.allclose(naive, yx)


def test_convolve2gaussres_per_plane_gausspar_for_three_planes():
    """A (3, 3) gaussparf is three per-plane triples, not one triple.
    The old `len(gaussparf) == 3` test took the single-resolution branch for
    any 3-plane input -- reachable via restore with 3 correlations.
    """
    n = 48
    img = np.zeros((3, n, n))
    img[:, n // 2, n // 2] = 1.0
    xx, yy = _grid(n, n)
    gpars = np.array([[4.0, 4.0, 0.0], [8.0, 8.0, 0.0], [12.0, 12.0, 0.0]])

    out = convolve2gaussres(img, xx, yy, gpars, nthreads=1, pfrac=0.2)

    # peak-normalised kernels: total flux scales with emaj*emin, so wider
    # planes must integrate to more. Equal sums would mean one shared kernel.
    sums = [float(out[i].sum()) for i in range(3)]
    assert sums[0] < sums[1] < sums[2]


def test_convolve2gaussres_single_triple_still_shared():
    """A 1-D gaussparf stays the single-shared-resolution branch."""
    n = 48
    img = np.zeros((3, n, n))
    img[:, n // 2, n // 2] = 1.0
    xx, yy = _grid(n, n)

    out = convolve2gaussres(img, xx, yy, np.array([6.0, 3.0, 0.3]), nthreads=1, pfrac=0.2)

    assert_allclose(out[0], out[1], rtol=0, atol=1e-12)
    assert_allclose(out[0], out[2], rtol=0, atol=1e-12)


def test_convolve2gaussres_gausspari_shared_triple_matches_per_plane():
    """A shared (3,) gausspari must give the same result as passing the
    equivalent (nplane, 3) per-plane array with identical rows -- this is
    the `gpi = gausspari if gausspari.ndim == 1 else gausspari[b]` branch.
    """
    n = 48
    img = np.zeros((3, n, n))
    img[:, n // 2 + 3, n // 2 - 2] = 1.0
    xx, yy = _grid(n, n)
    gaussparf = np.array([6.0, 3.0, 0.3])
    gausspari_shared = np.array([2.0, 2.0, 0.0])
    gausspari_per_plane = np.tile(gausspari_shared, (3, 1))

    shared = convolve2gaussres(img, xx, yy, gaussparf, nthreads=1, pfrac=0.2, gausspari=gausspari_shared)
    per_plane = convolve2gaussres(img, xx, yy, gaussparf, nthreads=1, pfrac=0.2, gausspari=gausspari_per_plane)

    assert_allclose(shared, per_plane, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Resolution changes (gausspari given). Issue #312: these all passed vacuously
# before, because every test above uses gausspari None, equal to gaussparf, or
# a smooth centred Gaussian whose spectrum dies exactly where the old sampled
# division went wrong.
# ---------------------------------------------------------------------------


@pmp("npix", [128, 512])
def test_convolve2gaussres_preserves_position_when_deconvolving(npix):
    """A delta must land where it started after a resolution change.

    The old sampled division put it elsewhere entirely -- at npix=512 a source
    at (170, 260) came out at (146, 260), displaced by twice its offset from
    the image centre, with -0.81 of peak in ringing (issue #312).
    """
    y0, x0 = npix // 3, npix // 2 + 4
    image = np.zeros((1, npix, npix))
    image[0, y0, x0] = 1.0
    xx, yy = _grid(npix, npix)

    out = convolve2gaussres(
        image,
        xx,
        yy,
        np.array([[6.3, 4.2, 0.0]]),
        nthreads=1,
        gausspari=np.array([[6.0, 4.0, 0.0]]),
        norm_kernel=False,
        yx_order=True,
    )[0]

    assert np.unravel_index(np.argmax(out), out.shape) == (y0, x0)
    # a small broadening of a delta is a near-identity: no deep negatives
    assert out.min() > -0.05 * out.max()


@pmp("norm_kernel", [False, True])
def test_convolve2gaussres_conserves_flux_through_a_resolution_change(norm_kernel):
    """Total flux scales by the ratio of the kernels' volumes, exactly.

    With norm_kernel both kernels carry unit volume, so the gain is 1; without
    it the gain is (emaj_f * emin_f) / (emaj_i * emin_i). The old sampled
    division missed this by +6 percent at a 6 px beam and -25 percent at 12 px.
    """
    npix = 256
    xx, yy = _grid(npix, npix)
    image = np.zeros((1, npix, npix))
    image[0, npix // 3, npix // 2 + 4] = 1.0
    gausspari = np.array([5.0, 3.0, 0.4])
    gaussparf = np.array([11.0, 7.0, 0.4])

    out = convolve2gaussres(image, xx, yy, gaussparf, nthreads=1, gausspari=gausspari, norm_kernel=norm_kernel)

    expected = 1.0 if norm_kernel else (gaussparf[0] * gaussparf[1]) / (gausspari[0] * gausspari[1])
    assert out.sum() == pytest.approx(expected, rel=1e-6)


@pmp("srf", [2.0, 3.0, 4.0])
def test_convolve2gaussres_two_step_matches_direct_across_srf(srf):
    """Going to gf via gi must equal going to gf directly.

    The beam is 2 * srf pixels across and the sky is band limited to the uv
    coverage that implies, so this is the invariant a restore run actually
    depends on. The old sampled division broke it by 1.8e-3 and 1.4e-4 of peak
    at srf 3 and 4, where the beam is well enough sampled that its transform
    sinks into round-off before Nyquist and the quotient is noise over noise.
    srf 2 is the one case it survived (4.0e-10): a 4 px FWHM aliases enough
    that the transform never gets that small. The closed-form ratio is exact
    at every srf, leaving only that aliasing floor (8.1e-10 at srf 2, 6e-16
    above it).

    The sky is windowed away from the frame edge and only the interior is
    compared: the two-step path pads and unpads twice, and the flux that spills
    into the pad is dropped at the first unpad. That edge artefact is real but
    is not what this test is about, and it swamps everything at ~1e-1.
    """
    npix = 256
    rng = np.random.default_rng(42)
    # band limited to |k| <= 1 / (2 * srf) cycles/pixel, then tapered
    k = np.fft.fftfreq(npix)
    kr = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    hat = np.fft.fft2(rng.standard_normal((npix, npix)))
    hat[kr > 1.0 / (2 * srf)] = 0.0
    sky = np.real(np.fft.ifft2(hat))
    coord = -(npix // 2) + np.arange(npix)
    radius = np.sqrt(coord[:, None] ** 2 + coord[None, :] ** 2)
    sky = sky * np.exp(-0.5 * (radius / (npix / 8.0)) ** 2)
    sky = (sky / np.abs(sky).max())[None]

    xx, yy = np.meshgrid(coord, coord, indexing="ij")
    fwhm = 2 * srf
    gausspari = np.array([fwhm, 0.7 * fwhm, 0.0])
    gaussparf = np.array([2 * fwhm, 1.4 * fwhm, 0.0])

    im_i = convolve2gaussres(sky, xx, yy, gausspari, nthreads=1)
    two_step = convolve2gaussres(im_i, xx, yy, gaussparf, nthreads=1, gausspari=gausspari)
    direct = convolve2gaussres(sky, xx, yy, gaussparf, nthreads=1)

    interior = slice(npix // 4, 3 * npix // 4)
    err = np.abs(two_step[:, interior, interior] - direct[:, interior, interior]).max()
    assert err < 1e-8 * np.abs(direct).max()


@pmp(
    "gausspari, gaussparf",
    [
        ((6.0, 4.0, 0.0), (5.0, 3.0, 0.0)),  # sharper on both axes
        ((6.0, 4.0, 0.0), (7.0, 3.5, 0.0)),  # minor axis shrinks
        ((10.0, 5.0, 0.0), (10.0, 5.0, 0.3)),  # same axes, rotated
    ],
)
def test_convolve2gaussres_refuses_to_sharpen(gausspari, gaussparf):
    """Sharpening is a deconvolution; say so instead of amplifying noise.

    The rotated case is the one that catches callers by surprise, and it is
    what forced restoration.lowest_resolution to become a Loewner envelope
    (D32): its old max-of-each-axis, mean-of-the-position-angles target landed
    here routinely, with both axes grown.
    """
    npix = 64
    xx, yy = _grid(npix, npix)
    image = np.zeros((1, npix, npix))
    image[0, npix // 2, npix // 2] = 1.0

    with pytest.raises(ValueError, match="deconvolution"):
        convolve2gaussres(image, xx, yy, np.array(gaussparf), nthreads=1, gausspari=np.array(gausspari))


def test_convolve2gaussres_rejects_xy_ordered_grids():
    """The closed-form ratio reads the pixel size off xx/yy, so order matters.

    np.meshgrid's *default* indexing is "xy", which transposes both grids and
    makes the inferred spacings zero -- every frequency infinite and the whole
    image NaN. Fail instead of returning that.
    """
    npix = 64
    coord = -(npix // 2) + np.arange(npix)
    xx, yy = np.meshgrid(coord, coord)  # note: no indexing="ij"
    image = np.zeros((1, npix, npix))
    image[0, npix // 2, npix // 2] = 1.0

    with pytest.raises(ValueError, match="indexing='ij'"):
        convolve2gaussres(image, xx, yy, np.array([6.3, 4.2, 0.0]), nthreads=1, gausspari=np.array([6.0, 4.0, 0.0]))


def test_convolve2gaussres_allows_an_unchanged_resolution():
    """Equal resolutions preserve the image even when neither FFT axis needs padding."""
    xx, yy = _grid(32, 48)
    image = np.zeros((1, *xx.shape))
    image[0, 19, 22] = 1.0
    gausspar = np.array([6.0, 4.0, 0.7])

    out = convolve2gaussres(image, xx, yy, gausspar, nthreads=1, gausspari=gausspar, pfrac=0.0)

    assert out.shape == image.shape
    assert_allclose(out, image, rtol=0, atol=1e-10)
