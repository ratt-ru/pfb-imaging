"""L2 reweighting of the imaging weights by their residuals, against the model's fit weights (#432, D72)."""

import numpy as np
import pytest

from pfb_imaging.utils.l2reweight import L2_DOWN, L2Config, apply_l2, gauss_mean_tau, l2_config
from pfb_imaging.utils.stokes import stokes_expr_funcs
from pfb_imaging.utils.weighting import briggs_denominator, briggs_floor

pmp = pytest.mark.parametrize
DOF = 5.0


def _data(nrow=4000, nchan=8, seed=0, outliers=0.0, wrange=(0.1, 10.0)):
    """Pass-2 Stokes residuals: each part has variance ``1 / w_nat``.

    ``outliers`` of the samples are 30x larger.
    """
    rng = np.random.default_rng(seed)
    wnat = rng.uniform(*wrange, (nrow, nchan))
    r = (rng.standard_normal(wnat.shape) + 1j * rng.standard_normal(wnat.shape)) / np.sqrt(wnat)
    bad = rng.random(wnat.shape) < outliers
    r[bad] *= 30
    return np.ones(wnat.shape, np.uint8), wnat, r, bad


def _tau(mask, wfit, r, wfit_scale=1.0, dof=DOF, wimg=None):
    wimg = np.ones(r.shape) if wimg is None else wimg
    w0 = wimg.copy()
    down = apply_l2(mask, wfit, r, wfit_scale, dof, wimg)
    return wimg / w0, down


def test_gaussian_residuals_average_one():
    """Calibrated noise has |r|^2 w_nat chi-square(2), so tau over its Gaussian mean averages 1."""
    rng = np.random.default_rng(42)
    # MS correlation weights are inverse complex noise power. Independent
    # equal-noise hands with unit gains reproduce the ESO137 minvar path.
    hand_weight = 0.5
    shape = (2, 40000, 8)
    xx, yy = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2 * hand_weight)
    (stokes_i,), (minvar_weight,) = stokes_expr_funcs("I", "linear", "2", "minvar", 5)
    residual = stokes_i(xx, 0, 0, yy, 1, 1, 1, 1)
    weight = np.full(residual.shape, minvar_weight(hand_weight, 0, 0, hand_weight, 1, 1, 1, 1))
    assert np.mean(np.abs(residual) ** 2 * weight) == pytest.approx(2.0, abs=0.02)
    tau, down = _tau(np.ones(weight.shape, np.uint8), weight, residual)
    assert tau.mean() == pytest.approx(1.0, abs=0.005)
    # the Student-t's own Gaussian tail: tau < 0.5 where x > 8.2 at dof 5
    assert down == pytest.approx(np.exp(-(2 * (DOF + 2) / gauss_mean_tau(DOF) - DOF) / 2), rel=0.1)


def test_outliers_get_the_irls_weight():
    """tau is exactly (dof + 2) / (dof + |r|^2 w_fit) over its Gaussian mean; outliers are cut."""
    mask, wnat, r, bad = _data(outliers=0.01)
    tau, down = _tau(mask, wnat, r)
    x = np.abs(r) ** 2 * wnat
    np.testing.assert_allclose(tau, (DOF + 2) / (DOF + x) / gauss_mean_tau(DOF), rtol=1e-12)
    assert np.median(tau[bad]) < 0.02
    assert np.median(tau[~bad]) > 0.9
    assert 0.01 < down < 0.05
    assert down == pytest.approx((tau < L2_DOWN).mean())


def test_the_fit_taper_keeps_the_sky_it_tapered():
    """Residual power the fit's taper left unmodelled keeps its weight; true outliers there are cut more slowly.

    A fit under robust weighting under-fits the samples it tapered: here their
    residual power is 1/taper times the noise's. Measured against the natural
    weights almost all of them are down-weighted; against the fit's weights
    ``w_nat * taper`` they average 1, as clean data do (D72).
    """
    mask, wnat, r, _ = _data(nrow=20000)
    rng = np.random.default_rng(1)
    taper = np.where(rng.random(wnat.shape) < 0.2, 0.01, 1.0)
    noise = r
    r = r / np.sqrt(taper)
    tapered = taper < 1
    natural, _ = _tau(mask, wnat, r)
    assert (natural[tapered] < L2_DOWN).mean() > 0.9
    fit, _ = _tau(mask, wnat * taper, r)
    assert fit[tapered].mean() == pytest.approx(1.0, abs=0.02)
    assert fit[~tapered].mean() == pytest.approx(1.0, abs=0.02)
    # an outlier 30x the noise on a 1% taper keeps (dof + 2) / (dof + 9 x) of its weight, not ~0
    pick = (slice(None, 100), None)
    outlier = noise[tapered][pick] * 30
    out_tau, _ = _tau(mask[tapered][pick], (wnat * taper)[tapered][pick], outlier)
    assert 0.1 < np.median(out_tau) < 0.5


def test_wfit_scale_multiplies_the_fit_weights():
    mask, wnat, r, _ = _data(outliers=0.01)
    tau_scaled, down_scaled = _tau(mask, wnat / 7.0, r, wfit_scale=7.0)
    tau, down = _tau(mask, wnat, r)
    np.testing.assert_allclose(tau_scaled, tau, rtol=1e-12)
    assert down_scaled == down


def test_the_fit_weights_may_be_the_imaging_weights_themselves():
    """``wfit is wimg`` (the fit used this run's weighting): each sample is read before it is written."""
    mask, wnat, r, _ = _data(outliers=0.01)
    wimg = wnat.copy()
    apply_l2(mask, wimg, r, 1.0, DOF, wimg)
    ref = wnat.copy()
    apply_l2(mask, wnat.copy(), r, 1.0, DOF, ref)
    np.testing.assert_array_equal(wimg, ref)


def test_samples_that_take_no_part_keep_their_weights():
    """Masked samples, non-positive fit weights, exact-zero and non-finite residuals are not reweighted."""
    mask, wnat, r, _ = _data(outliers=0.01)
    mask[0, 0] = 0
    wnat[1, 1] = 0.0
    r[2, 2] = 0
    r[3, 3] = np.nan
    r[4, 4] = np.inf
    tau, _ = _tau(mask, wnat, r)
    assert all(tau[i, i] == 1 for i in range(5))
    assert (tau[5:] != 1).all()


def test_a_zero_residual_reweights_nothing():
    mask, wnat, r, _ = _data()
    tau, down = _tau(mask, wnat, np.zeros_like(r))
    assert down == 0.0 and (tau == 1).all()


def test_gauss_mean_tau_is_the_chi_square_mean_and_tends_to_one():
    y = 2 * np.random.default_rng(4).exponential(size=2_000_000)
    for dof in (0.5, 2.0, 5.0, 30.0):
        assert gauss_mean_tau(dof) == pytest.approx(((dof + 2) / (dof + y)).mean(), rel=2e-3)
    # continuous across the switch to the asymptotic series at dof = 1200
    assert gauss_mean_tau(1200.0 - 1e-9) == pytest.approx(gauss_mean_tau(1200.0), rel=1e-9)
    assert gauss_mean_tau(1e6) == pytest.approx(1.0, rel=1e-6)


@pmp(
    "attrs, expected",
    [
        (None, L2Config(DOF)),
        ({}, L2Config(DOF, "unknown")),
        ({"weighting": "natural"}, L2Config(DOF, "natural")),
        (
            {"weighting": "briggs", "robustness": -0.5, "weight_density": "weights"},
            L2Config(DOF, "briggs", -0.5, "weights"),
        ),
        # the legacy rules: Briggs without a density summed the weights (before #436),
        # and a robustness without a weighting is Briggs
        ({"weighting": "briggs", "robustness": 0.0}, L2Config(DOF, "briggs", 0.0, "weights")),
        ({"robustness": 0.5}, L2Config(DOF, "briggs", 0.5, "weights")),
        # above 2 is natural, as for the imager's own option
        ({"weighting": "briggs", "robustness": 3.0, "weight_density": "counts"}, L2Config(DOF, "natural")),
    ],
)
def test_l2_config_reads_the_fit_weighting(attrs, expected):
    assert l2_config(DOF, attrs) == expected


@pmp(
    "dof, attrs, match",
    [
        (0.0, None, "positive"),
        (-1.0, None, "positive"),
        (np.inf, None, "finite"),
        (np.nan, None, "finite"),
        (DOF, {"weighting": "uniform"}, "weighting"),
    ],
)
def test_l2_config_refuses(dof, attrs, match):
    with pytest.raises(ValueError, match=match):
        l2_config(dof, attrs)


@pmp("robust", [1.0, 0.0, -1.0, -2.0])
def test_briggs_floor_is_the_least_tapered_cells_divisor(robust):
    """The floor makes the sparsest cell's taper 1, whatever the robustness; below 0 its divisor is well above 1."""
    rng = np.random.default_rng(int(10 * robust) + 50)
    density = np.where(rng.random((2, 32, 32)) < 0.5, rng.integers(1, 200, (2, 32, 32)), 0).astype(np.float64)
    density[1] = 0  # an empty plane
    ref = density.copy()
    floor = briggs_floor(density, robust)
    np.testing.assert_array_equal(density, ref)  # not modified
    divisor = briggs_denominator(density.copy(), robust)
    occupied = density[0] > 0
    assert floor[0] == divisor[0][occupied].min()
    assert floor[1] == 1.0
    assert (floor[0] / divisor[0][occupied]).max() == 1.0
    if -2 < robust <= -1:  # uniform (-2) divides by the density itself
        assert floor[0] > 5
