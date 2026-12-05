"""L2 reweighting of the natural weights by their residuals (#432, D72)."""

import numpy as np
import pytest
from scipy.constants import c as lightspeed

from pfb_imaging.utils.l2reweight import (
    CHI2_2_MEDIAN,
    HIST_NBIN,
    L2_DOWN,
    L2_MAX_BINS,
    L2_MIN_SAMPLES,
    UVLEN_LOG_HI,
    UVLEN_LOG_LO,
    UVLEN_NBIN,
    accumulate_hist,
    apply_l2,
    gauss_mean_tau,
    l2_config,
    l2_edges,
    median_scales,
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


def _scales(edges, bins, wnat, r):
    hist = np.zeros((edges.size - 1, HIST_NBIN))
    accumulate_hist(bins, wnat, r, hist)
    return median_scales(hist)


def _tau(edges, bins, wnat, r, dof=DOF):
    scale = _scales(edges, bins, wnat, r)
    w = wnat.copy()
    down = apply_l2(bins, wnat, r, scale, dof, w)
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


@pmp("nrow", [100, 400, 1000, 2000, 4000, 20000])
def test_l2_edges_hold_equal_counts_of_at_least_the_minimum(nrow):
    """About min(nbins, N // L2_MIN_SAMPLES) bins of nearly equal counts, none short.

    The fixed grid's granularity can cost one bin; recutting rather than merging
    keeps the rest equal.
    """
    rng, uvw, freq = _tracks(nrow, 8, 2)
    mask = (rng.random((nrow, 8)) > 0.1).astype(np.uint8)
    edges = l2_edges(uvlen_hist(uvw, freq, mask), 32)
    assert np.all(np.diff(edges) > 0)
    bins = sample_bins(uvw, freq, mask, edges)
    cnt = np.bincount(bins[bins >= 0], minlength=edges.size - 1)
    total = int(mask.sum())
    ideal = max(1, min(32, total // L2_MIN_SAMPLES))
    assert cnt.sum() == total
    assert ideal - 1 <= edges.size - 1 <= ideal and edges.size >= 2
    if total >= L2_MIN_SAMPLES:
        assert cnt.min() >= L2_MIN_SAMPLES
        assert cnt.max() <= 1.1 * cnt.min()


def test_l2_edges_with_dense_fine_bins_recut_rather_than_merge():
    """A spike holding most samples cannot be split; the other bins stay equal around it."""
    hist = np.zeros(UVLEN_NBIN, np.int64)
    hist[1000:1100] = 100  # 10 000 spread evenly
    hist[1200] = 20_000  # one fine bin
    edges = l2_edges(hist, 32)
    fine = np.rint((edges - UVLEN_LOG_LO) / ((UVLEN_LOG_HI - UVLEN_LOG_LO) / UVLEN_NBIN)).astype(int)
    cnt = np.add.reduceat(hist, fine[:-1])[: edges.size - 1]
    assert cnt.sum() == hist.sum() and cnt.min() >= L2_MIN_SAMPLES and edges.size - 1 <= 30


def test_l2_edges_of_nothing_or_too_little_is_one_bin():
    assert l2_edges(np.zeros(UVLEN_NBIN, np.int64), 32).size == 2
    hist = np.zeros(UVLEN_NBIN, np.int64)
    hist[[100, 900]] = [10, 5]
    edges = l2_edges(hist, 32)
    assert edges.size == 2 and edges[0] < edges[1]


@pmp("profile", list(PROFILES))
def test_gaussian_residuals_are_not_tapered(profile):
    """Whatever the noise scale does with baseline length, Gaussian data keep tau ~ 1 along |uv|.

    Measured over |uv| deciles, not over the bins, because a taper can hide
    inside a bin where the scale varies across it. With 32 bins of 1000 that
    stays small; a small fit's few wide bins taper more (D72).
    """
    edges, bins, wnat, r, _ = _data(PROFILES[profile])
    tau, _, _ = _tau(edges, bins, wnat, r)
    rng, uvw, freq = _tracks(4000, 8, 0)
    luv = np.broadcast_to(np.log(np.hypot(uvw[:, 0], uvw[:, 1]))[:, None] + np.log(freq)[None], tau.shape)
    dec = np.quantile(luv, np.linspace(0, 1, 11))
    for lo, hi in zip(dec[:-1], dec[1:]):
        sel = (luv >= lo) & (luv <= hi)
        assert tau[sel].mean() == pytest.approx(1.0, abs=0.03), (lo, tau[sel].mean())


def test_outliers_get_the_irls_weight():
    """Outliers are down-weighted to (dof + 2) / (dof + x / s) over its Gaussian mean; clean samples are not."""
    edges, bins, wnat, r, bad = _data(outliers=0.01)
    tau, scale, down = _tau(edges, bins, wnat, r)
    x = np.abs(r) ** 2 * wnat
    np.testing.assert_allclose(tau, (DOF + 2) / (DOF + x / scale[bins]) / gauss_mean_tau(DOF), rtol=1e-12)
    assert np.median(tau[bad]) < 0.02
    assert np.median(tau[~bad]) > 0.9
    # the injected 1% and the Student-t's own Gaussian tails (x / s > 8.2 at dof 5)
    assert 0.01 < down < 0.05
    assert down == pytest.approx((tau < L2_DOWN).mean())


def test_gaussian_bins_average_one():
    """The scale is the median over the chi-square's, and tau is over its Gaussian mean: clean bins average 1."""
    edges, bins, wnat, r, _ = _data(PROFILES["knee"])
    tau, _, _ = _tau(edges, bins, wnat, r)
    for b in range(edges.size - 1):
        assert tau[bins == b].mean() == pytest.approx(1.0, abs=0.04)


@pmp("dof", [2.0, 5.0, 30.0])
@pmp("frac", [0.1, 0.25, 0.4])
def test_heavy_rfi_on_the_short_baselines_is_caught(dof, frac):
    """RFI on up to half a bin's samples is down-weighted, whatever the dof (D72).

    The shortest quarter of the samples (the first quarter of the equal-count
    bins) carries a 10x diffuse excess and RFI
    on ``frac`` of its samples. A Student-t EM scale breaks down at 2 / (dof + 2)
    (29% at dof 5) and then absorbs the RFI; the median breaks down only at 50%.
    Clean samples beside the RFI gain some weight, the more the smaller the dof
    (the EM scale gave them 1.71 at dof 2 and 40%), and long baselines none.
    """
    rng, uvw, freq = _tracks(8000, 8, 3)
    mask = np.ones((8000, 8), np.uint8)
    edges = l2_edges(uvlen_hist(uvw, freq, mask), 32)
    bins = sample_bins(uvw, freq, mask, edges)
    short = bins < (edges.size - 1) // 4
    wnat = rng.uniform(0.1, 10.0, bins.shape)
    s = np.where(short, 10.0, 1.0)
    r = (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)) * np.sqrt(s / wnat)
    rfi = short & (rng.random(s.shape) < frac)
    r[rfi] *= 30
    tau, _, _ = _tau(edges, bins, wnat, r, dof)
    assert np.median(tau[rfi]) < 0.1
    assert tau[short & ~rfi].mean() < 1 + frac
    assert tau[~short].mean() == pytest.approx(1.0, abs=0.02)


def test_gauss_mean_tau_is_the_chi_square_mean_and_tends_to_one():
    y = 2 * np.random.default_rng(4).exponential(size=2_000_000)
    for dof in (0.5, 2.0, 5.0, 30.0):
        assert gauss_mean_tau(dof) == pytest.approx(((dof + 2) / (dof + y)).mean(), rel=2e-3)
    # continuous across the switch to the asymptotic series at dof = 1200
    assert gauss_mean_tau(1200.0 - 1e-9) == pytest.approx(gauss_mean_tau(1200.0), rel=1e-9)
    assert gauss_mean_tau(1e6) == pytest.approx(1.0, rel=1e-6)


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


def test_exact_zero_residuals_take_no_part_in_the_scale():
    """Exact zeros are not noise: 40% of a bin's residuals zeroed leaves its scale that of the rest."""
    edges, bins, wnat, r, _ = _data()
    ref = _scales(edges, bins, wnat, r)
    zero = (bins == 0) & (np.random.default_rng(6).random(bins.shape) < 0.4)
    r0 = r.copy()
    r0[zero] = 0
    keep = bins == 0
    hist = np.zeros((edges.size - 1, HIST_NBIN))
    accumulate_hist(bins[keep & ~zero][:, None], wnat[keep & ~zero][:, None], r[keep & ~zero][:, None], hist)
    scale = _scales(edges, bins, wnat, r0)
    assert scale[0] == median_scales(hist)[0]
    np.testing.assert_array_equal(scale[1:], ref[1:])


def test_a_median_off_the_histogram_warns():
    edges, bins, wnat, r, _ = _data()
    with pytest.warns(UserWarning, match="only bounds"):
        _scales(edges, bins, wnat, r * 1e-9)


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


def test_histogram_median_matches_the_exact_median_and_pools():
    """The interpolated histogram median is the exact one to within a column (2.7%), and pools across partitions.

    A median of 1000 samples is itself uncertain by ~4.6%, so the column costs nothing that matters.
    """
    edges, bins, wnat, r, _ = _data(PROFILES["excess x100"], outliers=0.01)
    nbins = edges.size - 1
    x = np.abs(r) ** 2 * wnat
    exact = np.array([np.median(x[bins == b]) for b in range(nbins)]) / CHI2_2_MEDIAN
    whole = _scales(edges, bins, wnat, r)
    np.testing.assert_allclose(whole, exact, rtol=1.5e-2)
    # two halves accumulated separately, as two partitions are
    hist = np.zeros((nbins, HIST_NBIN))
    half = r.shape[0] // 2
    accumulate_hist(bins[:half], wnat[:half], r[:half], hist)
    accumulate_hist(bins[half:], wnat[half:], r[half:], hist)
    np.testing.assert_array_equal(median_scales(hist), whole)
    # an exactly zero residual is told exactly
    hist[:] = 0
    accumulate_hist(bins, wnat, np.zeros_like(r), hist)
    assert median_scales(hist) is None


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
        (dict(dof=np.inf), "dof"),
        (dict(nbins=0), "nbins"),
        (dict(nbins=L2_MAX_BINS + 1), "nbins"),
        (dict(scale_per="band"), "scale_per"),
        (dict(piece_stride=0), "stride"),
    ],
)
def test_l2_config_refuses(kw, match):
    with pytest.raises(ValueError, match=match):
        l2_config(**(dict(dof=DOF, nbins=8) | kw))


def test_fit_l2_edges_per_partition_and_per_image():
    """Per partition each fit has its own edges; per image they are shared and need stride x the minimum."""
    from pfb_imaging.core.imager import fit_l2_edges

    def hist(n, at):
        h = np.zeros(UVLEN_NBIN, np.int64)
        h[at : at + 100] = n // 100
        return h

    nodes = [{("a",): hist(20_000, 1000), ("b",): hist(3_000, 2000)}, {("a",): hist(20_000, 1000)}]
    per_part = fit_l2_edges(nodes, l2_config(DOF, 32))
    assert set(per_part) == {("a",), ("b",)}
    # partition a sums its two nodes: 40 bins' worth capped at 32; b holds 3, less one
    # when 30 a fine bin cannot make three of 1000
    assert per_part[("a",)].size - 1 == 32 and per_part[("b",)].size - 1 in (2, 3)
    per_image = fit_l2_edges(nodes, l2_config(DOF, 32, "image", piece_stride=4))
    assert per_image[("a",)] is per_image[("b",)]
    # 43 000 visibilities at 4000 a bin
    assert per_image[("a",)].size - 1 in (9, 10)
