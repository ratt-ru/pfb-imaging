import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

from pfb_imaging.operators.psi import Psi, psi_band_maker_nocopyt
from pfb_imaging.prox.prox_21 import prox_21
from pfb_imaging.prox.prox_21m import (
    dual_update,
    dual_update_numba,
    dual_update_numba_fast,
    prox_21m,
    prox_21m_numba,
)

pmp = pytest.mark.parametrize


BASES = ("self", "db1", "db2", "db3", "db4", "db5")
# Single-band direct dispatch and a threaded dictionary with multilevel padding.
DICTIONARIES = [(64, 78, 1, 1), (90, 64, 6, 2)]


def _analysis(rng, nx, ny, nband, nlevels):
    psi = Psi(nband, nx, ny, BASES, nlevels, nthreads=1)
    spectrum = (1.0 + 0.1 * np.arange(nband)) ** (-0.7)
    image = rng.standard_normal((nx, ny)) * spectrum[:, None, None]
    coeffs = rng.standard_normal((nband, psi.nbasis, psi.nymax, psi.nxmax))
    psi.dot(image, coeffs)
    return psi, image, coeffs


@pmp("nx,ny,nband,nlevels", [*DICTIONARIES, (128, 64, 1, 2), (250, 78, 3, 1)])
def test_psi(nx, ny, nband, nlevels):
    """Both transforms overwrite their output buffers. Each basis contributes one image."""
    rng = np.random.default_rng(420)
    psi, image, coeffs = _analysis(rng, nx, ny, nband, nlevels)
    recovered = rng.standard_normal(image.shape)
    psi.hdot(coeffs, recovered)
    assert_array_almost_equal(psi.nbasis * image, recovered, decimal=12)


@pmp("prox", [prox_21, prox_21m])
@pmp("nx,ny,nband,nlevels", DICTIONARIES)
def test_zero_step_preserves_reconstruction(prox, nx, ny, nband, nlevels):
    rng = np.random.default_rng(420)
    psi, image, coeffs = _analysis(rng, nx, ny, nband, nlevels)
    weights = rng.random(coeffs.shape[1:])
    recovered = np.empty_like(image)
    psi.hdot(prox(coeffs, 0.0, weights), recovered)
    assert_array_almost_equal(psi.nbasis * image, recovered, decimal=12)


@pmp("nband,nbasis,nymax,nxmax", [(1, 1, 37, 16), (6, 5, 37, 16), (6, 1, 16, 37), (3, 5, 16, 37)])
@pmp("lam", [1.0, 1e-3])
@pmp("sigma", [75.0, 1e-3])
def test_prox21m_numba(nband, nbasis, nymax, nxmax, lam, sigma):
    """Zero and exactly cancelling bands both require an explicit zero in the output."""
    rng = np.random.default_rng(420)
    v = rng.standard_normal((nband, nbasis, nymax, nxmax))
    v[:, 0, 0, :2] = 0
    if nband > 1:
        v[:2, 0, 0, 1] = [1, -1]
    weights = rng.random(v.shape[1:])
    out = rng.standard_normal(v.shape)
    prox_21m_numba(v, out, lam, weight=weights)
    assert_array_almost_equal(out, prox_21m(v, lam, weight=weights), decimal=12)
    out.fill(1.0)
    prox_21m_numba(v, out, lam, sigma=sigma, weight=weights)
    assert_array_almost_equal(out, prox_21m(v / sigma, lam / sigma, weight=weights), decimal=8)


@pmp("kernel", [dual_update_numba, dual_update_numba_fast])
@pmp("nx,ny,nband,nlevels", DICTIONARIES)
@pmp("lam", [1.0, 1e-3])
@pmp("sigma", [75.0, 1e-3])
def test_dual_update(kernel, nx, ny, nband, nlevels, lam, sigma):
    """Compare the in-place update with the NumPy expression on a distinct prior dual."""
    rng = np.random.default_rng(420)
    psi, image, coeffs = _analysis(rng, nx, ny, nband, nlevels)
    weights = rng.random(coeffs.shape[1:])
    previous = np.zeros_like(coeffs)
    psi.dot(rng.standard_normal(image.shape), previous)
    expected = dual_update(previous, image, psi.dot, lam, sigma=sigma, weight=weights)
    kernel(previous, coeffs, lam, sigma=sigma, weight=weights)
    assert_array_almost_equal(coeffs, expected, decimal=9)


def test_hdot_inplace_matches_hdot_without_a_working_copy():
    """The consuming synthesis equals the copying one, and a scratch-free band refuses hdot."""
    nx, ny, bases, nlevel = 48, 40, ("self", "db1", "db2", "db3"), 2
    rng = np.random.default_rng(13)
    full = psi_band_maker_nocopyt(nx, ny, bases, nlevel)
    lean = psi_band_maker_nocopyt(nx, ny, bases, nlevel, synthesis_scratch=False)
    alpha = np.zeros((full.nbasis, full.nxmax, full.nymax))
    full.dot(rng.standard_normal((nx, ny)), alpha)
    want = np.zeros((nx, ny))
    full.hdot(alpha, want)
    got = np.zeros((nx, ny))
    lean.hdot_inplace(alpha.copy(), got)
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError, match="hdot_inplace"):
        lean.hdot(alpha, got)
