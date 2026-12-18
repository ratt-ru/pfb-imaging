"""Regulariser implementations against the Regulariser Protocol contract."""

import numpy as np
import pytest
import pywt
from numpy.testing import assert_allclose
from scipy.ndimage import gaussian_filter

from pfb_imaging.deconv import Regulariser
from pfb_imaging.operators.psi import IdentityPsi, WaveletDictionary
from pfb_imaging.prox import l21 as l21_mod
from pfb_imaging.prox.l1 import L1
from pfb_imaging.prox.l21 import L21, mad_rms


def test_l1_is_soft_threshold():
    nband, nx, ny = 2, 6, 5
    reg = L1(IdentityPsi(nband, nx, ny))
    assert isinstance(reg, Regulariser)

    rng = np.random.default_rng(1)
    v = rng.standard_normal((nband, 1, ny, nx))
    vout = np.zeros_like(v)
    lam, sigma = 0.3, 2.0
    reg.prox(v, vout, lam, sigma=sigma)

    # prox_{(lam/sigma) l1}(v/sigma) elementwise
    vs = v / sigma
    expected = np.sign(vs) * np.maximum(np.abs(vs) - lam / sigma, 0.0)
    assert_allclose(vout, expected, rtol=1e-14)


def test_l1_weighting():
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
            v[:, b, : self.ny, : self.nx] = x

    def hdot(self, v, xout):
        xout[:] = v[:, :, : self.ny, : self.nx].sum(axis=1)


def _l21_reg(nband=2, nx=8, ny=8, nbasis=2, npad=4, **kwargs):
    psi = SlicePsi(nband, nx, ny, nbasis, ny + npad, nx + npad)
    return L21(psi, bases=("self", "db1"), rmsfactor=1.0, alpha=2.0, **kwargs), psi


def test_l21_shrinks_by_absolute_band_sum() -> None:
    """Absolute band sums cancel, exceed the threshold or equal it, respectively."""
    reg = L21(IdentityPsi(2, 3, 1), bases=("self",))
    reg.l1weight[...] = [2.0, 4.0, 2.0]
    lam, sigma = 0.5, 2.0
    # Signed sums [0, -4, 1] against thresholds [1, 2, 1].
    trial = np.array([[1.0, -5.0, 2.0], [-1.0, 1.0, -1.0]])[:, None, None, :]
    primal = np.empty_like(trial)
    reg.prox(trial, primal, lam, sigma=sigma)
    assert_allclose(primal[:, 0, 0], [[0, -1.25, 0], [0, 0.25, 0]])

    dual = np.ones_like(trial)
    previous = trial - sigma * dual
    reg.dual_update(previous, dual, lam, sigma=sigma)
    assert_allclose(dual[:, 0, 0], [[1, -2.5, 2], [-1, 0.5, -1]])


def test_l21_reweighting_lifecycle():
    """Broadcast the image scale across both bases, including a very bright coefficient."""
    reg, _ = _l21_reg(nx=4, ny=1, npad=0)
    assert not reg.reweight_active

    # The band sum has two nonzero entries, 1 and 5, giving an rms of 2.
    update = np.array([[[1.0, 2.0, 0.0, 0.0]], [[0.0, 3.0, 0.0, 0.0]]])
    reg.init_reweighting(update)
    assert reg.reweight_active
    model = np.array([[[0.0, 1.0, -4.0, 1e200]], [[0.0, 1.0, 0.0, 0.0]]])
    with np.errstate(over="raise"):
        reg.update_weights(model)
    assert_allclose(reg.l1weight, np.tile([2.0, 1.0, 0.4, 0.0], (2, 1, 1)))


def test_l21_reweighting_survives_zero_update():
    """All-zero update (empty per-basis coefficients) must not poison the weights with NaN."""
    reg, psi = _l21_reg()
    reg.init_reweighting(np.zeros((psi.nband, psi.ny, psi.nx)))
    assert reg.reweight_active

    rng = np.random.default_rng(7)
    model = np.abs(rng.standard_normal((psi.nband, psi.ny, psi.nx)))
    reg.update_weights(model)
    assert np.isfinite(reg.l1weight).all()


def test_mad_rms_is_gaussian_consistent_and_ignores_bright_outliers():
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
    update = rng.standard_normal((psi.nband, psi.ny, psi.nx))
    update[:, :4, :4] += 200.0  # unsubtracted bright structure
    return update


@pytest.mark.parametrize("robust_rms", [False, True])
def test_l21_rms_comps_is_one_value_from_the_band_summed_image(robust_rms, monkeypatch):
    """No per-basis analysis: one std (or MAD) of the band-summed update serves every basis."""

    reg, psi = _l21_reg(nx=32, ny=32, robust_rms=robust_rms)
    update = _noisy_update_with_bright_source(psi)

    def no_analysis(*args, **kwargs):
        raise AssertionError("init_reweighting must not analyse the update into coefficients")

    monkeypatch.setattr(psi, "dot", no_analysis)
    reg.init_reweighting(update)
    usum = update.sum(axis=0)
    want = mad_rms(usum) if robust_rms else np.std(usum)
    assert_allclose(_rms_comps(reg), np.full(psi.nbasis, want), rtol=1e-12)


def test_l21_robust_rms_comps_tracks_the_noise_not_the_bright_structure():
    reg, psi = _l21_reg(nx=32, ny=32, robust_rms=True)
    update = _noisy_update_with_bright_source(psi)
    reg.init_reweighting(update)
    csum = update.sum(axis=0)
    assert_allclose(_rms_comps(reg), np.full(psi.nbasis, mad_rms(csum)), rtol=1e-12)
    # band-summed noise has sigma sqrt(nband); the std is pulled far above it
    assert_allclose(_rms_comps(reg), np.sqrt(psi.nband), rtol=0.15)
    assert np.std(csum) > 5 * np.sqrt(psi.nband)


def test_l21_robust_rms_falls_back_to_the_std_when_the_mad_is_zero(monkeypatch):
    warnings = []
    monkeypatch.setattr(l21_mod.log, "warning", lambda msg, *a, **k: warnings.append(msg))
    reg, psi = _l21_reg(robust_rms=True)
    update = np.full((psi.nband, psi.ny, psi.nx), 0.5)  # band sum 1.0 everywhere ...
    update[:, 0, :] = np.arange(psi.nx)[None, :] + 2.0  # ... except one row: MAD is 0
    reg.init_reweighting(update)
    assert_allclose(_rms_comps(reg), np.std(update.sum(axis=0)), rtol=1e-12)
    assert sum("MAD" in w for w in warnings) == 1
    reg.update_weights(np.abs(update))
    assert np.isfinite(reg.l1weight).all() and (reg.l1weight > 0).all()


def test_l21_image_rms_matches_every_bases_coefficient_std_on_psf_correlated_noise():
    """The image's std stands in for every basis's coefficient std (#434).

    The bases are orthonormal, so each basis's coefficients carry the image's
    energy; only the boundary padding of the longer wavelets spreads it over a
    few more coefficients. On pure noise the robust value agrees too. A MAD
    per wavelet basis would not: the finest wavelet level holds most of the
    coefficients but little of the PSF-correlated noise (~84% low here).
    """

    n, bases = 128, ("self", "db1", "db2")
    rng = np.random.default_rng(13)
    update = gaussian_filter(rng.standard_normal((n, n)), 2.0)[None]
    with WaveletDictionary(1, n, n, bases, 2, 1) as psi:
        coeffs = np.zeros((1, psi.nbasis, psi.nymax, psi.nxmax))
        psi.dot(update, coeffs)
        per_basis_std = [np.std(c[c != 0]) for c in coeffs[0]]
        # std: db2 boundary padding biases its coefficient std ~2.8% low at 128^2;
        # MAD: ~5% sampling scatter over seeds
        for robust, rtol in ((False, 0.05), (True, 0.15)):
            reg = L21(psi, bases, nu=len(bases), robust_rms=robust)
            reg.init_reweighting(update)
            assert_allclose(_rms_comps(reg), per_basis_std, rtol=rtol)


@pytest.mark.parametrize("robust_rms", [False, True])
def test_l21_zero_scale_falls_back_to_unit_rms_comps(robust_rms, monkeypatch):
    """A single nonzero value has zero std and MAD; the weights must stay finite."""

    warnings = []
    monkeypatch.setattr(l21_mod.log, "warning", lambda msg, *a, **k: warnings.append(msg))
    reg, psi = _l21_reg(robust_rms=robust_rms)
    update = np.zeros((psi.nband, psi.ny, psi.nx))
    update[:, 3, 3] = 1.0
    reg.init_reweighting(update)
    assert_allclose(_rms_comps(reg), 1.0)
    assert any("using rms_comps = 1.0" in w for w in warnings)
    reg.update_weights(update)
    assert np.isfinite(reg.l1weight).all()


@pytest.mark.parametrize("robust", [False, True])
def test_level_rms_weights_match_independent_wavelet_groups(robust: bool) -> None:
    """Compare every packed weight to an independent PyWavelets decomposition."""

    rng = np.random.default_rng(440)
    bases = ("db2", "self", "db1")
    shape = (2, 32, 44)
    nband, ny, nx = shape
    update = gaussian_filter(rng.normal(size=shape), sigma=(0, 2, 0.8))
    model = rng.normal(size=shape)

    def reference_groups(image):
        result = {}
        for i, basis in enumerate(bases):
            if basis == "self":
                result[i, "image"] = image
                continue
            approx, *levels = pywt.wavedec2(image, basis, mode="zero", level=2)
            result[i, "L2 approximation"] = approx
            for k, details in enumerate(reversed(levels), 1):
                for orientation, values in zip(("horizontal", "vertical", "diagonal"), details, strict=True):
                    result[i, f"L{k} {orientation}"] = values
        return result

    with WaveletDictionary(nband, nx, ny, bases, 2, 1) as psi:
        reg = L21(psi, bases, alpha=4, robust_rms=robust, coefficient_rms_per="level")
        reg.init_reweighting(update)
        reg.update_weights(model)

        updates = reference_groups(update.sum(axis=0))
        models = reference_groups(model.sum(axis=0))
        covered = np.zeros_like(reg.l1weight, dtype=bool)
        for idx, label in psi.coefficient_groups():
            key = (idx[0], label)
            c = updates.pop(key)
            scale = (mad_rms if robust else np.std)(c[c != 0])
            expected = 2.0 / (1 + (np.abs(models[key]) / scale) ** 4)
            assert_allclose(reg.l1weight[idx], expected, atol=1e-12)
            assert not covered[idx].any()
            covered[idx] = True
        assert not updates
        assert_allclose(reg.l1weight[~covered], 2.0)


def test_level_rms_zero_groups_and_refresh():
    with WaveletDictionary(1, 24, 16, ("db1",), 2, 1) as psi:
        reg = L21(psi, ("db1",), coefficient_rms_per="level", robust_rms=True)
        model = np.random.default_rng(440).normal(size=(1, 16, 24))
        reg.init_reweighting(np.zeros_like(model))
        reg.update_weights(model)
        coeffs = reg._coeff_sum(model)
        assert_allclose(reg.l1weight, 2 / (1 + coeffs**2))
        reg.init_reweighting(model)
        reg.update_weights(model)
        assert np.all(np.isfinite(reg.l1weight))
        assert not np.allclose(reg.l1weight, 2 / (1 + coeffs**2))


@pytest.mark.parametrize("robust", [False, True])
@pytest.mark.parametrize("mode", ["basis", "level"])
def test_constant_nonzero_image_uses_unit_scale(robust: bool, mode: str) -> None:
    update = np.full((1, 128, 128), 3e-6)
    nband, ny, nx = update.shape
    reg = L21(IdentityPsi(nband, nx, ny), ("self",), coefficient_rms_per=mode, robust_rms=robust)
    reg.init_reweighting(update)
    reg.update_weights(update)
    assert_allclose(reg.l1weight, 2 / (1 + update**2), rtol=1e-14)


@pytest.mark.parametrize("robust", [False, True])
def test_identity_level_weights_use_full_band_sum(robust: bool) -> None:
    update = np.arange(24.0).reshape(2, 3, 4)
    nband, ny, nx = update.shape
    reg = L21(IdentityPsi(nband, nx, ny), ("self",), coefficient_rms_per="level", robust_rms=robust)
    reg.init_reweighting(update)
    reg.update_weights(update)
    summed = update.sum(axis=0)
    scale = mad_rms(summed) if robust else np.std(summed)
    assert_allclose(reg.l1weight[0], 2 / (1 + (summed / scale) ** 2))


def test_level_requires_coefficient_groups_at_construction() -> None:
    with pytest.raises(TypeError, match="coefficient_groups"):
        _l21_reg(coefficient_rms_per="level")
