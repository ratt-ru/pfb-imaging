"""L2 reweighting of the imaging weights by their residuals, against the model's fit weights (#432, D72)."""

import numpy as np
import pytest

from pfb_imaging.utils.l2reweight import L2_DOWN, L2Config, apply_l2, gauss_mean_tau, l2_config
from pfb_imaging.utils.stokes import stokes_expr_funcs
from pfb_imaging.utils.stokes2vis import _stokes_weighted_variance
from pfb_imaging.utils.weighting import briggs_denominator, briggs_floor, counts_to_weights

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


def _tau(mask, wfit, r, dof=DOF, wimg=None, **fit):
    wimg = np.ones(r.shape) if wimg is None else wimg
    w0 = wimg.copy()
    sigma = np.divide(1, np.sqrt(wfit), out=np.full_like(wfit, np.inf), where=wfit > 0)
    down = apply_l2(mask, sigma, r, dof, wimg, **fit)
    return wimg / w0, down


def test_gaussian_residuals_average_one():
    """Calibrated noise has |r|^2 w_nat chi-square(2), so tau over its Gaussian mean averages 1."""
    rng = np.random.default_rng(42)
    # Test the measured ESO137 convention with strongly unequal hand sensitivities.
    hand_weights = np.array([1.0, 25.0])
    shape = (40000, 8, 2)
    hands = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2 * hand_weights)
    for mode, expected_imaging_weight in [("l2", 26.0), ("minvar", 4.0)]:
        (stokes_i,), (stokes_weight,) = stokes_expr_funcs("I", "linear", "2", mode, 5)
        residual = stokes_i(hands[..., 0], 0, 0, hands[..., 1], 1, 1, 1, 1)
        imaging_weight = stokes_weight(hand_weights[0], 0, 0, hand_weights[1], 1, 1, 1, 1)
        assert imaging_weight == expected_imaging_weight
        weighted_variance = _stokes_weighted_variance(
            hand_weights[None, None], np.array([[[imaging_weight]]]), ["I"], "linear"
        )
        precision = np.full(residual.shape, imaging_weight / weighted_variance.item())
        assert np.mean(np.abs(residual) ** 2 * precision) == pytest.approx(2.0, abs=0.02)
        tau, down = _tau(
            np.ones(residual.shape, np.uint8), precision, residual, wimg=np.full(residual.shape, imaging_weight)
        )
        assert tau.mean() == pytest.approx(1.0, abs=0.005)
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


def test_fit_taper_scales_the_standardized_residual_power():
    mask, precision, residual, _ = _data(outliers=0.01)
    taper = np.full_like(precision, 0.1)
    actual, down = _tau(mask, precision, residual, fit_taper=taper)
    expected, expected_down = _tau(mask, precision * taper, residual)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    assert down == expected_down


def test_large_single_precision_residual_is_downweighted():
    wimg = np.ones((1, 1), np.float32)
    r = np.full((1, 1), 1e20, np.complex64)
    sigma = np.full((1, 1), 1e19, np.float32)
    down = apply_l2(np.ones((1, 1), np.uint8), sigma, r, DOF, wimg)
    assert down == 1.0
    assert wimg.item() == pytest.approx(7 / 105 / gauss_mean_tau(DOF))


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

    # An off-grid visibility keeps unit taper even when the uniform-weight floor is < 1.
    grid = np.zeros((1, 4, 4))
    grid[0, 0, 0], grid[0, 2, 2] = 0.1, 1.0
    floor = briggs_floor(grid, robust)
    taper = np.ones((1, 2, 1))
    uvw = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    counts_to_weights(
        grid.copy(),
        uvw,
        np.array([3e8]),
        None,
        np.ones((2, 1), np.uint8),
        4,
        4,
        1.0,
        1.0,
        robust,
        fit_taper=taper,
        fit_floor=floor,
    )
    np.testing.assert_allclose(taper.ravel(), [floor[0] / briggs_denominator(grid, robust)[0, 2, 2], 1.0])
