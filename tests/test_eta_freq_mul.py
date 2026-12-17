"""Check the fused frequency prior used by HessTreeRay against dense multiplication."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pfb_imaging.operators.gauss import _ETA_FREQ_TILE, eta_freq_mul

pmp = pytest.mark.parametrize


def _setup(nband, ny, nx, profile=False):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((nband, ny, nx))
    out = rng.standard_normal((nband, ny, nx))
    # a symmetric coupling with the shape freq_precision produces
    q = np.linalg.qr(rng.standard_normal((nband, nband)))[0]
    dcinv = q @ np.diag(rng.uniform(0.1, 1.0, nband)) @ q.T - np.eye(nband)
    s = rng.uniform(0.5, 2.0, (nband, ny, nx)) if profile else rng.uniform(0.5, 2.0, (nband, 1, 1))
    return out, dcinv, s, x


@pmp("profile", [False, True], ids=["uniform", "spatial"])
@pmp("nband", [1, 8])
def test_frequency_prior_accumulates_in_place_across_ragged_tiles(nband, profile):
    # Each half crosses a tile boundary and ends with a different tail.
    out, dcinv, s, x = _setup(nband, 3, _ETA_FREQ_TILE + 5, profile=profile)
    expected = out + s * (dcinv @ (s * x).reshape(nband, -1)).reshape(x.shape)
    serial = eta_freq_mul(out.copy(), dcinv, s, x, nchunk=1)
    assert_allclose(serial, expected, rtol=1e-12, atol=1e-14)
    assert eta_freq_mul(out, dcinv, s, x, nchunk=2) is out
    # Chunking splits pixels only, so each pixel gets the same arithmetic.
    assert_allclose(out, serial, rtol=0, atol=0)


def test_per_band_s_accepts_either_shape():
    """(nband,) and (nband, 1, 1) are the same thing to the caller."""
    out, dcinv, s, x = _setup(3, 12, 10)
    flat = eta_freq_mul(out.copy(), dcinv, s.reshape(3), x)
    cube = eta_freq_mul(out.copy(), dcinv, s, x)
    assert_allclose(flat, cube, rtol=0, atol=0)


def test_zero_coupling_is_a_no_op():
    out, dcinv, s, x = _setup(3, 12, 10)
    got = eta_freq_mul(out.copy(), np.zeros_like(dcinv), s, x)
    assert_allclose(got, out, rtol=0, atol=0)


def test_bad_shapes_are_rejected():
    out, dcinv, s, x = _setup(3, 12, 10)
    with pytest.raises(ValueError, match="square"):
        eta_freq_mul(out.copy(), dcinv[:, :2], s, x)
    with pytest.raises(ValueError, match="shape"):
        eta_freq_mul(out[:2].copy(), dcinv, s, x)
    with pytest.raises(ValueError, match="s must have"):
        eta_freq_mul(out.copy(), dcinv, np.ones((2, 2)), x)


def test_non_contiguous_arrays_are_rejected():
    """reshape would silently copy, so the accumulation would be thrown away."""
    out, dcinv, s, x = _setup(3, 12, 20)
    with pytest.raises(ValueError, match="C-contiguous"):
        eta_freq_mul(np.asfortranarray(out), dcinv, s, x)
    with pytest.raises(ValueError, match="C-contiguous"):
        eta_freq_mul(out.copy(), dcinv, s, np.asfortranarray(x))
    with pytest.raises(ValueError, match="C-contiguous"):
        eta_freq_mul(out, dcinv, np.asfortranarray(x), x)
