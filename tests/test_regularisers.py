"""Regulariser implementations against the Regulariser Protocol contract."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pfb_imaging.deconv import Regulariser
from pfb_imaging.operators.psi import IdentityPsi


def test_l1_is_soft_threshold():
    from pfb_imaging.prox.l1 import L1

    nband, nx, ny = 2, 6, 5
    reg = L1(IdentityPsi(nband, nx, ny))
    assert isinstance(reg, Regulariser)

    rng = np.random.default_rng(1)
    v = rng.standard_normal((nband, 1, nx, ny))
    vout = np.zeros_like(v)
    lam, sigma = 0.3, 2.0
    reg.prox(v, vout, lam, sigma=sigma)

    # prox_{(lam/sigma) l1}(v/sigma) elementwise
    vs = v / sigma
    expected = np.sign(vs) * np.maximum(np.abs(vs) - lam / sigma, 0.0)
    assert_allclose(vout, expected, rtol=1e-14)


def test_l1_weighting():
    from pfb_imaging.prox.l1 import L1

    reg = L1(IdentityPsi(1, 2, 2))
    reg.weight[...] = 10.0  # threshold everything
    v = np.ones((1, 1, 2, 2))
    vout = np.zeros_like(v)
    reg.prox(v, vout, 1.0)
    assert_allclose(vout, 0.0)


class SlicePsi:
    """Embeds the image into a larger coefficient grid (test helper)."""

    def __init__(self, nband, nx, ny, nbasis, nymax, nxmax):
        self.nband = nband
        self.nx = nx
        self.ny = ny
        self.nbasis = nbasis
        self.nymax = nymax
        self.nxmax = nxmax

    def dot(self, x, v):
        v[:] = 0.0
        for b in range(self.nbasis):
            v[:, b, : self.nx, : self.ny] = x

    def hdot(self, v, xout):
        xout[:] = v[:, :, : self.nx, : self.ny].sum(axis=1)


def _l21_reg(nband=2, nx=8, ny=8, nbasis=2, npad=4, **kwargs):
    from pfb_imaging.prox.l21 import L21

    psi = SlicePsi(nband, nx, ny, nbasis, nx + npad, ny + npad)
    return L21(psi, bases=("self", "db1"), rmsfactor=1.0, alpha=2.0, **kwargs), psi


def test_l21_prox_matches_kernel():
    from pfb_imaging.prox.prox_21m import prox_21m_numba

    reg, psi = _l21_reg()
    rng = np.random.default_rng(2)
    v = rng.standard_normal((psi.nband, psi.nbasis, psi.nymax, psi.nxmax))
    got = np.zeros_like(v)
    want = np.zeros_like(v)
    reg.prox(v, got, 0.7, sigma=1.5)
    prox_21m_numba(v, want, 0.7, sigma=1.5, weight=reg.l1weight)
    assert_allclose(got, want, rtol=1e-14)


def test_l21_dual_update_matches_kernel():
    from pfb_imaging.prox.prox_21m import dual_update_numba_fast

    reg, psi = _l21_reg()
    rng = np.random.default_rng(3)
    shape = (psi.nband, psi.nbasis, psi.nymax, psi.nxmax)
    vp, v = rng.standard_normal(shape), rng.standard_normal(shape)
    vp2, v2 = vp.copy(), v.copy()
    reg.dual_update(vp, v, 0.4, sigma=2.0)
    dual_update_numba_fast(vp2, v2, 0.4, sigma=2.0, weight=reg.l1weight)
    assert_allclose(v, v2, rtol=1e-14)


def test_l21_reweighting_lifecycle():
    reg, psi = _l21_reg()
    assert not reg.reweight_active
    w0 = reg.l1weight.copy()

    rng = np.random.default_rng(4)
    update = rng.standard_normal((psi.nband, psi.nx, psi.ny))
    model = np.abs(rng.standard_normal((psi.nband, psi.nx, psi.ny)))

    reg.init_reweighting(update)
    assert reg.reweight_active
    reg.update_weights(model)
    assert reg.l1weight.shape == w0.shape
    assert not np.array_equal(reg.l1weight, w0)
    # high-SNR coefficients get weights near (1+rmsfactor)/large, i.e. weights in (0, 1+rmsfactor]
    assert (reg.l1weight > 0).all() and (reg.l1weight <= 1.0 + reg.rmsfactor).all()


def test_l21_reweighting_survives_zero_update():
    """All-zero update (empty per-basis coefficients) must not poison the weights with NaN."""
    reg, psi = _l21_reg()
    reg.init_reweighting(np.zeros((psi.nband, psi.nx, psi.ny)))
    assert reg.reweight_active

    rng = np.random.default_rng(7)
    model = np.abs(rng.standard_normal((psi.nband, psi.nx, psi.ny)))
    reg.update_weights(model)
    assert np.isfinite(reg.l1weight).all()


def test_mad_rms_is_gaussian_consistent_and_ignores_bright_outliers():
    from pfb_imaging.prox.l21 import mad_rms

    rng = np.random.default_rng(11)
    c = 3.0 * rng.standard_normal(200_000)
    assert_allclose(mad_rms(c), 3.0, rtol=0.01)
    # 5% bright structure inflates the std several-fold but barely moves the MAD
    c[: c.size // 20] = 300.0
    assert np.std(c) > 20.0
    assert_allclose(mad_rms(c), 3.0, rtol=0.1)


def _rms_comps(reg):
    return reg._reweighter.keywords["rms_comps"]


def _noisy_update_with_bright_source(psi, seed=12):
    rng = np.random.default_rng(seed)
    update = rng.standard_normal((psi.nband, psi.nx, psi.ny))
    update[:, :4, :4] += 200.0  # unsubtracted bright structure
    return update


def test_l21_rms_comps_default_is_the_std_of_the_band_sum():
    """Default behaviour is unchanged by the robust option (#434)."""
    reg, psi = _l21_reg(nx=32, ny=32)
    update = _noisy_update_with_bright_source(psi)
    reg.init_reweighting(update)
    assert_allclose(_rms_comps(reg), np.std(update.sum(axis=0)), rtol=1e-12)


def test_l21_robust_rms_comps_tracks_the_noise_not_the_bright_structure():
    from pfb_imaging.prox.l21 import mad_rms

    reg, psi = _l21_reg(nx=32, ny=32, robust_rms=True)
    update = _noisy_update_with_bright_source(psi)
    reg.init_reweighting(update)
    csum = update.sum(axis=0)
    # one image-domain scale shared by every basis
    assert_allclose(_rms_comps(reg), np.full(psi.nbasis, mad_rms(csum)), rtol=1e-12)
    # band-summed noise has sigma sqrt(nband); the std is pulled far above it
    assert_allclose(_rms_comps(reg), np.sqrt(psi.nband), rtol=0.15)
    assert np.std(csum) > 5 * np.sqrt(psi.nband)


def test_l21_robust_rms_falls_back_to_the_std_when_the_mad_is_zero(monkeypatch):
    from pfb_imaging.prox import l21 as l21_mod

    warnings = []
    monkeypatch.setattr(l21_mod.log, "warning", lambda msg, *a, **k: warnings.append(msg))
    reg, psi = _l21_reg(robust_rms=True)
    update = np.full((psi.nband, psi.nx, psi.ny), 0.5)  # band sum 1.0 everywhere ...
    update[:, 0, :] = np.arange(psi.ny)[None, :] + 2.0  # ... except one row: MAD is 0
    reg.init_reweighting(update)
    assert_allclose(_rms_comps(reg), np.std(update.sum(axis=0)), rtol=1e-12)
    assert sum("MAD" in w for w in warnings) == 1
    reg.update_weights(np.abs(update))
    assert np.isfinite(reg.l1weight).all() and (reg.l1weight > 0).all()


def test_l21_robust_rms_comps_match_the_std_on_beam_correlated_noise():
    """On pure noise the robust scale agrees with the std for every basis (#434).

    A MAD taken per wavelet basis reads beam-correlated noise several times
    low: the finest detail subband holds most of the coefficients but almost
    none of the noise. The std is the same for every orthonormal basis, so the
    robust scale must be too.
    """
    from scipy.ndimage import gaussian_filter

    from pfb_imaging.operators.psi import Psi
    from pfb_imaging.prox.l21 import L21

    n, bases = 128, ("self", "db1", "db2")
    rng = np.random.default_rng(13)
    update = gaussian_filter(rng.standard_normal((n, n)), 2.0)[None]
    scales = {}
    for robust in (False, True):
        reg = L21(Psi(1, n, n, bases, 2, 1), bases, nu=len(bases), robust_rms=robust)
        reg.init_reweighting(update)
        scales[robust] = _rms_comps(reg)
    # ~5% sampling scatter over seeds at 128^2; the per-basis MAD bug was ~84% off
    assert_allclose(scales[True], scales[False], rtol=0.15)


@pytest.mark.parametrize("robust_rms", [False, True])
def test_l21_zero_scale_falls_back_to_unit_rms_comps(robust_rms, monkeypatch):
    """A single nonzero value has zero std and MAD; the weights must stay finite."""
    from pfb_imaging.prox import l21 as l21_mod

    warnings = []
    monkeypatch.setattr(l21_mod.log, "warning", lambda msg, *a, **k: warnings.append(msg))
    reg, psi = _l21_reg(robust_rms=robust_rms)
    update = np.zeros((psi.nband, psi.nx, psi.ny))
    update[:, 3, 3] = 1.0
    reg.init_reweighting(update)
    assert_allclose(_rms_comps(reg), 1.0)
    assert any("using rms_comps = 1.0" in w for w in warnings)
    reg.update_weights(update)
    assert np.isfinite(reg.l1weight).all()
