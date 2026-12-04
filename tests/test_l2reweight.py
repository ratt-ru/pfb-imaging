"""L2 reweighting of the natural weights by their residuals (#432, D72)."""

import numpy as np
import pytest
from scipy.constants import c as lightspeed

from pfb_imaging.utils.l2reweight import (
    HIST_NBIN,
    L2_DOWN,
    L2_MAX_BINS,
    L2_MIN_SAMPLES,
    UVLEN_LOG_HI,
    UVLEN_LOG_LO,
    UVLEN_NBIN,
    accumulate_hist,
    apply_l2,
    fit_scales,
    hist_sums,
    l2_config,
    l2_edges,
    partition_sums,
    sample_bins,
    uvlen_hist,
)

pmp = pytest.mark.parametrize
DOF = 5.0


def _tracks(nrow, nchan, seed):
    """Rotating baselines from 3 m to 3 km: log-uniform, so the samples thin out with |uv|."""
    rng = np.random.default_rng(seed)
    freq = np.linspace(1.0e9, 1.4e9, nchan)
    blen = np.exp(rng.uniform(np.log(3), np.log(3000), nrow))
    ang = rng.uniform(0, 2 * np.pi, nrow)
    uvw = np.stack([blen * np.cos(ang), blen * np.sin(ang), np.zeros(nrow)], -1)
    return rng, uvw, freq


def _data(profile=None, nrow=4000, nchan=8, seed=0, outliers=0.0, nbins=32, wrange=(0.1, 10.0)):
    """Equal-count bins from the data's own histogram, as the driver places them.

    The residual is complex Gaussian with variance ``s / w``, where ``s`` follows
    ``profile`` of log |uv| in wavelengths, so a perfect reweighting finds tau ~ 1
    in every bin whatever ``s``; ``outliers`` of the samples are 30x larger.
    """
    rng, uvw, freq = _tracks(nrow, nchan, seed)
    mask = np.ones((nrow, nchan), np.uint8)
    edges = l2_edges(uvlen_hist(uvw, freq, mask), nbins)
    bins = sample_bins(uvw, freq, mask, edges)
    luv = np.log(np.hypot(uvw[:, 0], uvw[:, 1])[:, None] * freq[None] / lightspeed)
    wnat = rng.uniform(*wrange, (nrow, nchan))
    s = np.ones(bins.shape) if profile is None else profile(luv)
    r = (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)) * np.sqrt(s / wnat)
    bad = rng.random(s.shape) < outliers
    r[bad] *= 30
    return edges, bins, wnat, r, bad


def _tau(edges, bins, wnat, r):
    nbins = edges.size - 1
    scale = fit_scales(partition_sums(bins, wnat, r, DOF, nbins), nbins)
    w = wnat.copy()
    down = apply_l2(bins, wnat, r, scale, DOF, w)
    return w / wnat, scale, down


# noise-scale profiles over log |uv|, from ~2.3 (10 wavelengths) to ~9.6
PROFILES = {
    "flat": None,
    "step": lambda luv: np.where(luv < 3.5, 10.0, 1.0),
    "knee": lambda luv: 1 + (np.exp(luv - 2.3) / 3.0) ** -3,
    "excess x100": lambda luv: 1 + 100 * np.exp(-(luv - 2.3) / 0.6),
}


def test_uvlen_hist_counts_every_unflagged_visibility():
    rng, uvw, freq = _tracks(500, 4, 1)
    mask = (rng.random((500, 4)) > 0.2).astype(np.uint8)
    hist = uvlen_hist(uvw, freq, mask)
    assert hist.shape == (UVLEN_NBIN,) and hist.dtype == np.int64
    assert hist.sum() == mask.sum()
    luv = np.log(np.hypot(uvw[:, 0], uvw[:, 1])[:, None] * freq[None] / lightspeed)[mask > 0]
    ref = np.histogram(luv, bins=UVLEN_NBIN, range=(UVLEN_LOG_LO, UVLEN_LOG_HI))[0]
    # np.histogram and the kernel may round a sample on a fine edge differently
    assert np.abs(hist - ref).sum() <= 2


@pmp("nrow, nbins", [(4000, 32), (4000, 500), (300, 32), (100, 32)])
def test_l2_edges_hold_equal_counts_of_at_least_the_minimum(nrow, nbins):
    """At most nbins bins, each with >= L2_MIN_SAMPLES visibilities where there are enough."""
    rng, uvw, freq = _tracks(nrow, 8, 2)
    mask = (rng.random((nrow, 8)) > 0.1).astype(np.uint8)
    edges = l2_edges(uvlen_hist(uvw, freq, mask), nbins)
    assert np.all(np.diff(edges) > 0)
    bins = sample_bins(uvw, freq, mask, edges)
    cnt = np.bincount(bins[bins >= 0], minlength=edges.size - 1)
    total = int(mask.sum())
    assert edges.size - 1 == max(1, min(nbins, total // L2_MIN_SAMPLES)) or cnt.min() >= L2_MIN_SAMPLES
    assert edges.size - 1 <= nbins and cnt.sum() == total
    if total >= L2_MIN_SAMPLES:
        assert cnt.min() >= L2_MIN_SAMPLES
        # about equal where the fine grid allows
        assert cnt.max() < 3 * cnt.min()


def test_l2_edges_of_nothing_or_too_little_is_one_bin():
    assert l2_edges(np.zeros(UVLEN_NBIN, np.int64), 32).size == 2
    hist = np.zeros(UVLEN_NBIN, np.int64)
    hist[[100, 900]] = [10, 5]
    edges = l2_edges(hist, 32)
    assert edges.size == 2 and edges[0] < edges[1]


@pmp("profile", list(PROFILES))
def test_gaussian_residuals_are_not_tapered(profile):
    """Whatever the noise scale does with baseline length, Gaussian data keep tau ~ 1 in every bin.

    The scale only normalises the outlier test; a reweighting that tapered a
    stretch of baselines would down-weight the scales the fit cares least about.
    """
    edges, bins, wnat, r, _ = _data(PROFILES[profile])
    tau, _, _ = _tau(edges, bins, wnat, r)
    for b in range(edges.size - 1):
        assert tau[bins == b].mean() == pytest.approx(1.0, abs=0.02), (b, tau[bins == b].mean())


def test_outliers_get_the_irls_weight():
    """Outliers are down-weighted to (dof + 2) / (dof + x / s); clean samples are not."""
    edges, bins, wnat, r, bad = _data(outliers=0.01)
    tau, scale, down = _tau(edges, bins, wnat, r)
    x = np.abs(r) ** 2 * wnat
    np.testing.assert_allclose(tau, (DOF + 2) / (DOF + x / scale[bins]), rtol=1e-12)
    assert np.median(tau[bad]) < 0.02
    assert np.median(tau[~bad]) > 0.9
    # the injected 1% and the Student-t's own Gaussian tails (x / s > 9 at dof 5)
    assert 0.01 < down < 0.06
    assert down == pytest.approx((tau < L2_DOWN).mean())


def test_the_fixed_point_tau_averages_one_per_bin():
    """At the EM fixed point tau * (dof + x/s) = dof + 2, so tau sums to the bin's sample count."""
    edges, bins, wnat, r, _ = _data(outliers=0.02)
    tau, _, _ = _tau(edges, bins, wnat, r)
    for b in range(edges.size - 1):
        assert tau[bins == b].mean() == pytest.approx(1.0, abs=1e-2)


def test_a_zero_residual_reweights_nothing():
    edges, bins, wnat, r, _ = _data()
    r[:] = 0
    tau, scale, down = _tau(edges, bins, wnat, r)
    assert scale is None and down == 0.0 and (tau == 1).all()


def test_a_bin_with_a_zero_residual_keeps_its_weights():
    edges, bins, wnat, r, _ = _data()
    zero = bins == 0
    r[zero] = 0
    tau, scale, _ = _tau(edges, bins, wnat, r)
    assert (tau[zero] == 1).all() and scale[0] == 0 and (scale[1:] > 0).all()


def test_non_finite_residuals_take_no_part():
    """A NaN or inf residual neither informs the scales nor disables the reweighting."""
    edges, bins, wnat, r, _ = _data(outliers=0.01)
    _, scale_ref, _ = _tau(edges, bins, wnat, r.copy())
    r[0, 0] = np.nan
    r[1, 1] = np.inf
    tau, scale, _ = _tau(edges, bins, wnat, r)
    assert scale is not None and np.isfinite(scale).all()
    assert tau[0, 0] == 1 and tau[1, 1] == 1
    np.testing.assert_allclose(scale, scale_ref, rtol=1e-2)


def test_histogram_pooling_matches_the_exact_fixed_point():
    """image mode's histograms reproduce the exact per-sample fixed point to the bin width."""
    edges, bins, wnat, r, _ = _data(PROFILES["excess x100"], outliers=0.01)
    nbins = edges.size - 1
    exact = fit_scales(partition_sums(bins, wnat, r, DOF, nbins), nbins)
    hist = np.zeros((nbins, HIST_NBIN))
    xsum = np.zeros(nbins)
    # two halves accumulated separately, as two partitions are
    half = r.shape[0] // 2
    accumulate_hist(bins[:half], wnat[:half], r[:half], hist, xsum)
    accumulate_hist(bins[half:], wnat[half:], r[half:], hist, xsum)
    pooled = fit_scales(hist_sums(hist, xsum, DOF), nbins)
    np.testing.assert_allclose(pooled, exact, rtol=5e-3)
    # an exactly zero residual is told exactly, as in partition mode
    hist[:] = 0
    xsum[:] = 0
    accumulate_hist(bins, wnat, np.zeros_like(r), hist, xsum)
    assert fit_scales(hist_sums(hist, xsum, DOF), nbins) is None


def test_sample_bins_follows_the_edges_and_skips_masked():
    uvw = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1e9, 0.0, 0.0], [10.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    freq = np.array([lightspeed])
    mask = np.array([[1], [1], [1], [0], [1]], np.uint8)
    edges = np.log(np.array([0.5, 2.0, 5.0, 100.0]))
    bins = sample_bins(uvw, freq, mask, edges)
    assert bins[:, 0].tolist() == [0, 0, 2, -1, 1]


@pmp(
    "kw, match",
    [
        (dict(dof=0.0), "dof"),
        (dict(nbins=0), "nbins"),
        (dict(nbins=L2_MAX_BINS + 1), "nbins"),
        (dict(scale_per="band"), "scale_per"),
        (dict(piece_stride=0), "stride"),
    ],
)
def test_l2_config_refuses(kw, match):
    with pytest.raises(ValueError, match=match):
        l2_config(**(dict(dof=DOF, nbins=8) | kw))
