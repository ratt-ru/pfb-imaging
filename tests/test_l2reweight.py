"""L2 reweighting of the natural weights by their residuals (#432, D72)."""

import numpy as np
import pytest

from pfb_imaging.utils.l2reweight import (
    HIST_NBIN,
    L2_DOWN,
    L2_MAX_BINS,
    L2_RAW_SAMPLES,
    _merge_sparse,
    accumulate_hist,
    apply_l2,
    fit_scales,
    hist_sums,
    l2_config,
    partition_sums,
    sample_bins,
)

pmp = pytest.mark.parametrize
DOF = 5.0


def _data(profile=None, nrow=4000, nchan=8, seed=0, outliers=0.0, wrange=(0.1, 10.0)):
    """Rotating baselines from 3 m to 3 km, natural weights spread over two decades.

    The residual is complex Gaussian with variance ``s(bin) / w``, so a perfect
    reweighting finds tau ~ 1 in every bin whatever ``s``; ``outliers`` of the
    samples are 30x larger.
    """
    rng = np.random.default_rng(seed)
    freq = np.linspace(1.0e9, 1.4e9, nchan)
    blen = np.exp(rng.uniform(np.log(3), np.log(3000), nrow))
    ang = rng.uniform(0, 2 * np.pi, nrow)
    uvw = np.stack([blen * np.cos(ang), blen * np.sin(ang), np.zeros(nrow)], -1)
    mask = np.ones((nrow, nchan), np.uint8)
    cfg = l2_config(DOF, 3 * 1e9 / 3e8, 3000 * 1.4e9 / 3e8, 32)
    bins = sample_bins(uvw, freq, mask, cfg.log_lo, cfg.dlog, cfg.nbins)
    wnat = rng.uniform(*wrange, (nrow, nchan))
    s = np.ones(bins.shape) if profile is None else profile(bins.astype(float))
    r = (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)) * np.sqrt(s / wnat)
    bad = rng.random(s.shape) < outliers
    r[bad] *= 30
    return cfg, bins, wnat, r, bad


def _tau(cfg, bins, wnat, r, smooth=True):
    scale = fit_scales(partition_sums(bins, wnat, r, cfg.dof, cfg.nbins), cfg.centres(), smooth)
    w = wnat.copy()
    down = apply_l2(bins, wnat, r, scale, cfg.dof, w)
    return w / wnat, scale, down


PROFILES = {
    "flat": None,
    # a 10x excess over the shortest four bins: kanterp alone flattened it, as outliers
    "step": lambda b: np.where(b < 4, 10.0, 1.0),
    # a steep knee at short spacings: kanterp alone gave the shortest bin tau 0.03
    "knee": lambda b: 1 + ((b + 0.5) / 3.5) ** -3,
    "broad": lambda b: 1 + 30 * np.exp(-b / 4.6),
}


@pmp("smooth", [True, False])
@pmp("profile", list(PROFILES))
def test_gaussian_residuals_are_not_tapered(profile, smooth):
    """Whatever the noise scale does with baseline length, Gaussian data keep tau ~ 1 in every bin.

    The scale only normalises the outlier test; a reweighting that tapered a
    stretch of baselines would down-weight the scales the fit cares least about.
    """
    cfg, bins, wnat, r, _ = _data(PROFILES[profile])
    tau, _, _ = _tau(cfg, bins, wnat, r, smooth)
    for b in np.unique(bins[bins >= 0]):
        sel = bins == b
        if sel.sum() > 200:
            assert tau[sel].mean() == pytest.approx(1.0, abs=0.05), (b, tau[sel].mean())


def test_outliers_get_the_irls_weight():
    """Outliers are down-weighted to (dof + 2) / (dof + x / s); clean samples are not."""
    cfg, bins, wnat, r, bad = _data(outliers=0.01)
    tau, scale, down = _tau(cfg, bins, wnat, r)
    x = np.abs(r) ** 2 * wnat
    want = (cfg.dof + 2) / (cfg.dof + x / scale[bins])
    np.testing.assert_allclose(tau, want, rtol=1e-12)
    assert np.median(tau[bad]) < 0.02
    assert np.median(tau[~bad]) > 0.9
    # the injected 1% and the Student-t's own Gaussian tails (x / s > 9 at dof 5)
    assert 0.01 < down < 0.06 == pytest.approx(0.06)
    assert down == pytest.approx((tau < L2_DOWN).mean())


def test_the_fixed_point_tau_averages_one_per_bin():
    """At the EM fixed point tau * (dof + x/s) = dof + 2, so tau sums to the bin's sample count."""
    cfg, bins, wnat, r, _ = _data(outliers=0.02)
    tau, _, _ = _tau(cfg, bins, wnat, r, smooth=False)
    for b in np.unique(bins[bins >= 0]):
        sel = bins == b
        if sel.sum() >= L2_RAW_SAMPLES:
            assert tau[sel].mean() == pytest.approx(1.0, abs=1e-2)


def test_a_zero_residual_reweights_nothing():
    cfg, bins, wnat, r, _ = _data()
    r[:] = 0
    tau, scale, down = _tau(cfg, bins, wnat, r)
    assert scale is None and down == 0.0 and (tau == 1).all()


@pmp("smooth", [True, False])
def test_a_bin_with_a_zero_residual_keeps_its_weights(smooth):
    """On every path: kanterp, the merge, and the single scale of too few bins."""
    cfg, bins, wnat, r, _ = _data()
    zero = bins == bins.min()
    r[zero] = 0
    tau, scale, _ = _tau(cfg, bins, wnat, r, smooth)
    assert (tau[zero] == 1).all() and scale[bins.min()] == 0
    # two live bins only: the single-scale fallback
    keep = (bins == 10) | (bins == 20) | (bins == 25)
    r2 = np.where(keep, r, 0)
    r2[bins == 25] = 0
    tau, scale, _ = _tau(cfg, bins, wnat, r2, smooth)
    assert (tau[bins == 25] == 1).all() and scale[25] == 0 and scale[10] == scale[20] > 0


def test_non_finite_residuals_take_no_part():
    """A NaN or inf residual neither informs the scales nor disables the reweighting."""
    cfg, bins, wnat, r, _ = _data(outliers=0.01)
    tau_ref, scale_ref, _ = _tau(cfg, bins, wnat, r.copy())
    r[0, 0] = np.nan
    r[1, 1] = np.inf
    tau, scale, _ = _tau(cfg, bins, wnat, r)
    assert scale is not None and np.isfinite(scale).all()
    assert tau[0, 0] == 1 and tau[1, 1] == 1
    np.testing.assert_allclose(scale, scale_ref, rtol=1e-2)


def test_histogram_pooling_matches_the_exact_fixed_point():
    """image mode's histograms reproduce the exact per-sample fixed point to the bin width."""
    cfg, bins, wnat, r, _ = _data(PROFILES["broad"], outliers=0.01)
    exact = fit_scales(partition_sums(bins, wnat, r, cfg.dof, cfg.nbins), cfg.centres(), True)
    hist = np.zeros((cfg.nbins, HIST_NBIN))
    xsum = np.zeros(cfg.nbins)
    # two halves accumulated separately, as two partitions are
    half = r.shape[0] // 2
    accumulate_hist(bins[:half], wnat[:half], r[:half], hist, xsum)
    accumulate_hist(bins[half:], wnat[half:], r[half:], hist, xsum)
    pooled = fit_scales(hist_sums(hist, xsum, cfg.dof), cfg.centres(), True)
    live = exact > 0
    np.testing.assert_allclose(pooled[live], exact[live], rtol=1e-2)
    # an exactly zero residual is told exactly, as in partition mode
    hist[:] = 0
    xsum[:] = 0
    accumulate_hist(bins, wnat, np.zeros_like(r), hist, xsum)
    assert fit_scales(hist_sums(hist, xsum, cfg.dof), cfg.centres(), True) is None


def test_merge_sparse_pools_runs_of_bins():
    num = np.array([0.0, 2.0, 0.0, 40.0, 6.0, 1.0])
    cnt = np.array([0.0, 1.0, 0.0, 10.0, 3.0, 1.0])
    out = _merge_sparse(num, cnt, min_samples=5)
    # [0..3] reaches 11 samples; the short trailing [4, 5] joins it
    np.testing.assert_allclose(out, 49.0 / (2 * 15.0))
    out = _merge_sparse(num, cnt, min_samples=2)
    assert out[0] == out[1] == 2.0 / (2 * 1.0) or out[0] == out[3]
    assert (_merge_sparse(np.zeros(3), np.zeros(3), 5) == 0).all()


def test_sample_bins_clips_to_the_end_bins_and_skips_masked():
    uvw = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1e9, 0.0, 0.0], [10.0, 0.0, 0.0]])
    freq = np.array([3e8])
    mask = np.array([[1], [1], [1], [0]], np.uint8)
    cfg = l2_config(DOF, 0.5, 100.0, 8)
    bins = sample_bins(uvw, freq, mask, cfg.log_lo, cfg.dlog, cfg.nbins)
    assert bins[:, 0].tolist() == [0, int(np.floor(np.log(2.0) / cfg.dlog)), cfg.nbins - 1, -1]


@pmp(
    "kw, match",
    [
        (dict(dof=0.0), "dof"),
        (dict(nbins=2), "nbins"),
        (dict(nbins=L2_MAX_BINS + 1), "nbins"),
        (dict(scale_per="band"), "scale_per"),
        (dict(piece_stride=0), "stride"),
        (dict(uv_min=0.0), "uv_min"),
    ],
)
def test_l2_config_refuses(kw, match):
    args = dict(dof=DOF, uv_min=1.0, uv_max=10.0, nbins=8) | kw
    with pytest.raises(ValueError, match=match):
        l2_config(**args)
