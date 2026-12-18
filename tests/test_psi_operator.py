from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import numba
import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal

from pfb_imaging.operators.psi import WaveletDictionary, make_band_dictionary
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


@contextmanager
def _analysis(
    rng: np.random.Generator, nx: int, ny: int, nband: int, nlevels: int
) -> Iterator[tuple[WaveletDictionary, np.ndarray, np.ndarray]]:
    with WaveletDictionary(nband, nx, ny, BASES, nlevels, nthreads=1) as psi:
        spectrum = (1.0 + 0.1 * np.arange(nband)) ** (-0.7)
        image = rng.standard_normal((ny, nx)) * spectrum[:, None, None]
        coeffs = rng.standard_normal((nband, psi.nbasis, psi.nymax, psi.nxmax))
        psi.dot(image, coeffs)
        yield psi, image, coeffs


@pmp("nband", [1, 2])
def test_psi_threads_are_local_to_each_transform(nband: int) -> None:
    """Read the actual Numba mask where each band runs, without timing kernels."""

    def record_mask(source: np.ndarray, out: np.ndarray) -> None:
        out.fill(numba.get_num_threads())

    original = numba.get_num_threads()
    caller = min(2, numba.config.NUMBA_NUM_THREADS)
    try:
        numba.set_num_threads(caller)
        with WaveletDictionary(nband, 6, 4, ("self",), 1, nthreads=1) as psi:
            assert numba.get_num_threads() == caller
            psi.psib = [SimpleNamespace(dot=record_mask, hdot=record_mask) for _ in range(nband)]
            image = np.zeros((nband, 4, 6))
            coeffs = np.zeros((nband, 1, psi.nymax, psi.nxmax))
            psi.dot(image, coeffs)
            np.testing.assert_array_equal(coeffs, 1)
            psi.hdot(coeffs, image)
            np.testing.assert_array_equal(image, 1)
            assert numba.get_num_threads() == caller
        with pytest.raises(RuntimeError, match="closed"):
            psi.dot(image, coeffs)
    finally:
        numba.set_num_threads(original)


@pmp("nx,ny,nband,nlevels", [*DICTIONARIES, (128, 64, 1, 2), (250, 78, 3, 1)])
def test_psi(nx, ny, nband, nlevels):
    """Both transforms overwrite their output buffers. Each basis contributes one image."""
    rng = np.random.default_rng(420)
    with _analysis(rng, nx, ny, nband, nlevels) as (psi, image, coeffs):
        recovered = rng.standard_normal(image.shape)
        psi.hdot(coeffs, recovered)
        assert_array_almost_equal(psi.nbasis * image, recovered, decimal=12)


@pmp("nx,ny,nband,nlevels", DICTIONARIES)
def test_zero_step_preserves_reconstruction(nx: int, ny: int, nband: int, nlevels: int) -> None:
    """Without band cancellation, a zero threshold preserves every coefficient."""
    rng = np.random.default_rng(420)
    with _analysis(rng, nx, ny, nband, nlevels) as (psi, image, coeffs):
        weights = rng.random(coeffs.shape[1:])
        shrunk = np.empty_like(coeffs)
        prox_21m_numba(coeffs, shrunk, 0.0, weight=weights)
        recovered = np.empty_like(image)
        psi.hdot(shrunk, recovered)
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
    with _analysis(rng, nx, ny, nband, nlevels) as (psi, image, coeffs):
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
    full = make_band_dictionary(nx, ny, bases, nlevel)
    lean = make_band_dictionary(nx, ny, bases, nlevel, synthesis_scratch=False)
    assert (full.nx, full.ny) == (nx, ny)
    alpha = np.zeros((full.nbasis, full.nymax, full.nxmax))
    full.dot(rng.standard_normal((ny, nx)), alpha)
    want = np.zeros((ny, nx))
    full.hdot(alpha, want)
    got = np.zeros((ny, nx))
    lean.hdot_inplace(alpha.copy(), got)
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError, match="hdot_inplace"):
        lean.hdot(alpha, got)
