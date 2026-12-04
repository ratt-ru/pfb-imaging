"""Robust (L2) reweighting of the natural weights from residual visibilities (#432, D72).

Each visibility's natural weight is multiplied by a Student-t factor

    tau = (dof + 2) / (dof + |r|^2 w_nat / s_b)

where ``r`` is its residual against a transferred model, ``w_nat`` its natural
weight and ``s_b`` the noise scale of its baseline-length bin. ``s_b`` and
``tau`` are iterated to a fixed point per bin (the EM scale update of a complex
Student-t, for which ``E[|r|^2 w_nat / s] = 2`` under Gaussian noise), and the
bins' log-scales are smoothed across baseline length with smoove's ``kanterp``.
The scale only normalises the outlier test, so ``tau`` is relative to 1 and the
weights keep their absolute scale; the density of robust weighting never sees
``tau``.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.constants import c as lightspeed
from smoove.kanterp import kanterp

from pfb_imaging.utils import logging as pfb_logging

log = pfb_logging.get_logger("L2REWEIGHT")

# fixed-point controls (constants by design, #432)
L2_TOL = 1e-3  # stop at this largest relative change of a bin's scale
L2_MAXITER = 20
L2_MIN_BINS = 3  # kanterp needs three non-empty bins; fewer -> one scale per partition
L2_MERGE_SAMPLES = 100  # without smoothing, smaller bins are merged into a neighbour
# with smoothing, a bin this full keeps its own scale (var log s ~ 1/N: ~3%) and
# kanterp only fills sparser bins: kanterp alone flattens an excess spanning a few
# bins as outliers, down-weighting exactly those baselines (#432 review)
L2_RAW_SAMPLES = 1000
# ... and so does a sparser bin whose own scale differs from the fit by more than
# this many of its counting errors (sd of log s ~ 1/sqrt(N)): kanterp then only
# replaces estimates it is consistent with, so it denoises without overriding
L2_RAW_NSIGMA = 3.0
# image mode pools log10(|r|^2 w_nat) in histograms over this range (~0.094 dex bins)
HIST_LOG_LO, HIST_LOG_HI, HIST_NBIN = -12.0, 12.0, 256
L2_SCALES_PER = ("partition", "image")
# the bin index is int16
L2_MAX_BINS = 1000
# a sample is reported as down-weighted below this tau. tau averages exactly 1
# over a bin at the fixed point, so the weight it keeps says nothing; how many
# samples it suppresses does
L2_DOWN = 0.5


class L2Config(NamedTuple):
    """What pass 2 needs to reweight a partition.

    Attributes:
        dof: Student-t degrees of freedom of the complex residuals.
        log_lo: Natural log of the lowest bin edge (|uv| in wavelengths).
        dlog: Width of a bin in natural log |uv|.
        nbins: Number of baseline-length bins.
        smooth: Smooth the bins' log-scales with ``kanterp``.
        scale_per: ``"partition"`` or ``"image"``: what one fixed point pools.
        piece_stride: ``image`` mode estimates the scales from every k-th piece.
    """

    dof: float
    log_lo: float
    dlog: float
    nbins: int
    smooth: bool = True
    scale_per: str = "partition"
    piece_stride: int = 1

    def edges(self) -> np.ndarray:
        """Bin edges in wavelengths, ``(nbins + 1,)``."""
        return np.exp(self.log_lo + self.dlog * np.arange(self.nbins + 1))

    def centres(self) -> np.ndarray:
        """Bin centres in natural log |uv|, ``(nbins,)``: strictly increasing."""
        return self.log_lo + self.dlog * (np.arange(self.nbins) + 0.5)


def l2_config(
    dof: float,
    uv_min: float,
    uv_max: float,
    nbins: int,
    smooth: bool = True,
    scale_per: str = "partition",
    piece_stride: int = 1,
) -> L2Config:
    """An ``L2Config`` with log-spaced bins between the run's shortest and longest |uv|.

    Args:
        dof: Student-t degrees of freedom (``> 0``).
        uv_min, uv_max: Shortest and longest |uv| of the run, in wavelengths.
            Samples beyond them fall in the end bins.
        nbins: Number of bins, in ``[L2_MIN_BINS, L2_MAX_BINS]``.
        smooth, scale_per, piece_stride: as ``L2Config``.

    Returns:
        The configuration.

    Raises:
        ValueError: on a non-positive ``dof`` or ``piece_stride``, a bin count out of range,
            an unknown ``scale_per`` or an empty |uv| range.
    """
    if not dof > 0:
        raise ValueError(f"l2_reweight_dof must be positive, got {dof}")
    if not L2_MIN_BINS <= nbins <= L2_MAX_BINS:
        raise ValueError(f"l2_nbins must be in [{L2_MIN_BINS}, {L2_MAX_BINS}], got {nbins}")
    if scale_per not in L2_SCALES_PER:
        raise ValueError(f"l2_scale_per must be one of {L2_SCALES_PER}, got {scale_per!r}")
    if piece_stride < 1:
        raise ValueError(f"l2_piece_stride must be at least 1, got {piece_stride}")
    if not 0 < uv_min < uv_max:
        raise ValueError(f"need 0 < uv_min < uv_max for the L2 bins, got {uv_min} and {uv_max}")
    log_lo = float(np.log(uv_min))
    dlog = float((np.log(uv_max) - log_lo) / nbins)
    return L2Config(float(dof), log_lo, dlog, int(nbins), bool(smooth), scale_per, int(piece_stride))


@njit(nogil=True, cache=True)
def sample_bins(uvw, freq, mask, log_lo, dlog, nbins):
    """Baseline-length bin of every visibility.

    Args:
        uvw: ``(row, 3)`` baselines (m).
        freq: ``(chan,)`` frequencies (Hz).
        mask: ``(row, chan)``, non-zero where unflagged.
        log_lo, dlog, nbins: the bins (``L2Config``); samples beyond them go to the end bins.

    Returns:
        ``(row, chan)`` int16 bin indices, -1 where masked.
    """
    nrow, nchan = mask.shape
    out = np.full((nrow, nchan), -1, dtype=np.int16)
    for r in range(nrow):
        uv = np.sqrt(uvw[r, 0] ** 2 + uvw[r, 1] ** 2)
        for f in range(nchan):
            if not mask[r, f]:
                continue
            luv = np.log(max(uv * freq[f] / lightspeed, 1e-300))
            b = int(np.floor((luv - log_lo) / dlog))
            out[r, f] = min(max(b, 0), nbins - 1)
    return out


@njit(nogil=True, cache=True, inline="always")
def _sample_x(bins, wnat, rvis, r, f):
    """``(bin, x)`` of one visibility, ``x = |r|^2 w_nat``; bin -1 when it takes no part.

    Masked samples, non-positive weights and non-finite ``x`` take no part: they
    neither inform the scales nor get reweighted.
    """
    b = bins[r, f]
    w = wnat[r, f]
    if b < 0 or not w > 0:
        return -1, 0.0
    v = rvis[r, f]
    x = (v.real * v.real + v.imag * v.imag) * w
    if not np.isfinite(x):
        return -1, 0.0
    return b, x


@njit(nogil=True, cache=True)
def _bin_sums(bins, wnat, rvis, scale, dof, nbins, first):
    """Per-bin ``sum(tau * x)`` and sample count, in float64 whatever the data precision.

    ``tau`` is 1 on the first pass (``first``) and where a bin's scale is not positive.
    """
    num = np.zeros(nbins)
    cnt = np.zeros(nbins)
    nrow, nchan = bins.shape
    for r in range(nrow):
        for f in range(nchan):
            b, x = _sample_x(bins, wnat, rvis, r, f)
            if b < 0:
                continue
            s = scale[b]
            if first or not s > 0:
                num[b] += x
            else:
                num[b] += (dof + 2) / (dof + x / s) * x
            cnt[b] += 1
    return num, cnt


@njit(nogil=True, cache=True)
def _apply_tau(bins, wnat, rvis, scale, dof, wimg):
    """Multiply ``wimg`` by tau in place; return the samples reweighted and those with tau below ``L2_DOWN``."""
    nsamp = 0
    ndown = 0
    nrow, nchan = bins.shape
    for r in range(nrow):
        for f in range(nchan):
            b, x = _sample_x(bins, wnat, rvis, r, f)
            if b < 0:
                continue
            s = scale[b]
            tau = (dof + 2) / (dof + x / s) if s > 0 else 1.0
            wimg[r, f] *= tau
            nsamp += 1
            if tau < L2_DOWN:
                ndown += 1
    return nsamp, ndown


@njit(nogil=True, cache=True)
def accumulate_hist(bins, wnat, rvis, hist, xsum):
    """Add one Stokes' samples to the per-bin histograms of ``log10 x`` used by ``image`` mode.

    Args:
        bins, wnat, rvis: as ``partition_sums``.
        hist: ``(nbins, HIST_NBIN)`` counts, updated in place. ``x`` beyond the
            histogram's range goes to its end bins; ``x = 0`` to the first.
        xsum: ``(nbins,)`` exact float64 ``sum(x)``, updated in place: the
            first pass of the fixed point, and what tells a zero residual.
    """
    nh = hist.shape[1]
    dh = (HIST_LOG_HI - HIST_LOG_LO) / nh
    nrow, nchan = bins.shape
    for r in range(nrow):
        for f in range(nchan):
            b, x = _sample_x(bins, wnat, rvis, r, f)
            if b < 0:
                continue
            lx = np.log10(x) if x > 0 else HIST_LOG_LO
            h = int(np.floor((lx - HIST_LOG_LO) / dh))
            hist[b, min(max(h, 0), nh - 1)] += 1
            xsum[b] += x


def hist_sums(hist: np.ndarray, xsum: np.ndarray, dof: float) -> Callable:
    """The fixed point's ``sums(scale, first)`` from per-bin histograms of ``log10 x``.

    Args:
        hist: ``(nbins, HIST_NBIN)`` counts (``accumulate_hist``).
        xsum: ``(nbins,)`` exact ``sum(x)``: the first pass, exactly.
        dof: Student-t degrees of freedom.

    Returns:
        ``sums(scale, first) -> (num, cnt)``; later passes evaluate tau at the
        histogram's bin centres.
    """
    dh = (HIST_LOG_HI - HIST_LOG_LO) / hist.shape[1]
    xc = 10.0 ** (HIST_LOG_LO + dh * (np.arange(hist.shape[1]) + 0.5))
    cnt = hist.sum(axis=1)

    def sums(scale, first):
        if first:
            return xsum.copy(), cnt
        s = np.where(scale > 0, scale, 1.0)[:, None]
        tau = np.where(scale[:, None] > 0, (dof + 2) / (dof + xc[None, :] / s), 1.0)
        # a bin of only exact zeros keeps its zero
        num = np.where(xsum > 0, (hist * tau * xc[None, :]).sum(axis=1), 0.0)
        return num, cnt

    return sums


def partition_sums(bins: np.ndarray, wnat: np.ndarray, rvis: np.ndarray, dof: float, nbins: int) -> Callable:
    """The fixed point's ``sums(scale, first)`` over one partition's visibilities of one Stokes.

    Args:
        bins: ``(row, chan)`` bin indices (``sample_bins``).
        wnat: ``(row, chan)`` natural weights.
        rvis: ``(row, chan)`` residual visibilities.
        dof: Student-t degrees of freedom.
        nbins: Number of bins.

    Returns:
        ``sums(scale, first) -> (num, cnt)``.
    """

    def sums(scale, first):
        return _bin_sums(bins, wnat, rvis, scale, float(dof), nbins, first)

    return sums


def _merge_sparse(num: np.ndarray, cnt: np.ndarray, min_samples: int) -> np.ndarray:
    """One pooled raw scale per run of adjacent bins holding at least ``min_samples`` samples.

    The last run, when short, joins the previous one; empty bins share their run's scale.

    Args:
        num, cnt: per-bin ``sum(tau * x)`` and sample counts.
        min_samples: the samples a run needs.

    Returns:
        ``(nbins,)`` scales.
    """
    nbins = num.size
    out = np.zeros(nbins)
    groups, start, acc = [], 0, 0.0
    for b in range(nbins):
        acc += cnt[b]
        if acc >= min_samples:
            groups.append((start, b + 1))
            start, acc = b + 1, 0.0
    if start < nbins:
        if groups:
            groups[-1] = (groups[-1][0], nbins)
        else:
            groups.append((0, nbins))
    for lo, hi in groups:
        n = cnt[lo:hi].sum()
        out[lo:hi] = num[lo:hi].sum() / (2 * n) if n > 0 else 0.0
    return out


def _smoothed(raw: np.ndarray, cnt: np.ndarray, centres: np.ndarray, theta: np.ndarray | None):
    """The bins' own scales where they are well measured, ``kanterp`` of the log-scales elsewhere.

    ``kanterp``'s fit across bins (weighted by their sample counts) replaces a
    bin's raw scale only where the bin cannot contradict it: it has fewer than
    ``L2_RAW_SAMPLES`` samples and differs from the fit by less than
    ``L2_RAW_NSIGMA`` of its own counting error, ``1 / sqrt(N)`` in log scale.

    Args:
        raw: ``(nbins,)`` raw scales; 0 where a bin has no positive scale.
        cnt: ``(nbins,)`` sample counts.
        centres: Bin centres in log |uv|.
        theta: kanterp's hyperparameters from the previous call, or ``None``.

    Returns:
        ``(scales, theta)`` on every bin, and kanterp's hyperparameters for the next call.
    """
    live = raw > 0
    if (cnt[live] >= L2_RAW_SAMPLES).all():
        return raw, theta
    res = kanterp(
        centres, np.where(live, np.log(np.where(live, raw, 1.0)), 0.0), np.where(live, cnt, 0.0), theta0=theta
    )
    lraw = np.log(np.where(live, raw, 1.0))
    own = (cnt >= L2_RAW_SAMPLES) | (np.abs(lraw - res.muf) > L2_RAW_NSIGMA / np.sqrt(np.maximum(cnt, 1)))
    return np.where(live & own, raw, np.exp(res.muf)), res.theta


def fit_scales(sums: Callable, centres: np.ndarray, smooth: bool, label: str = "") -> np.ndarray | None:
    """The noise scale of every bin, at the tau/scale fixed point.

    Args:
        sums: ``sums(scale, first) -> (num, cnt)``: per-bin ``sum(tau * x)``
            and sample counts (``partition_sums`` or ``hist_sums``).
        centres: Bin centres in log |uv| (``L2Config.centres``).
        smooth: Fill sparse bins from ``kanterp``'s fit across bins (else merge them).
        label: What the scales are for, in warnings.

    Returns:
        ``(nbins,)`` scales; 0 marks a bin whose samples keep their weights
        (empty, or with an exactly zero residual). ``None`` when the whole
        residual is exactly zero: nothing to reweight.
    """
    nbins = centres.size
    num, cnt = sums(np.zeros(nbins), True)
    if not num.sum() > 0:
        return None
    theta = None
    scale = None
    for it in range(L2_MAXITER):
        raw = np.where(cnt > 0, num / (2 * np.maximum(cnt, 1)), 0.0)
        live = raw > 0
        if live.sum() < L2_MIN_BINS:
            # too few bins to resolve a trend: one scale for the partition
            new = np.full(nbins, num.sum() / (2 * cnt[live].sum()))
        elif smooth:
            try:
                new, theta = _smoothed(raw, cnt, centres, theta)
            except (RuntimeError, ValueError) as e:
                log.warning(f"kanterp failed for {label} ({e}); not smoothing these scales")
                smooth = False
                new = _merge_sparse(num, cnt, L2_MERGE_SAMPLES)
        else:
            new = _merge_sparse(num, cnt, L2_MERGE_SAMPLES)
        # an empty bin, or one whose residual is exactly zero, keeps its weights
        new = np.where(live, new, 0.0)
        done = scale is not None and np.all(np.abs(new - scale) <= L2_TOL * np.maximum(scale, 1e-300))
        scale = new
        if done:
            break
        if it == L2_MAXITER - 1:
            log.debug(f"L2 noise scales for {label} stopped at {L2_MAXITER} iterations before converging to {L2_TOL}")
            break
        num, cnt = sums(scale, False)
    return scale


def apply_l2(
    bins: np.ndarray, wnat: np.ndarray, rvis: np.ndarray, scale: np.ndarray | None, dof: float, wimg: np.ndarray
) -> float:
    """Multiply one Stokes' imaging weights ``wimg`` by tau in place.

    Args:
        bins, wnat, rvis, dof: as ``partition_sums``.
        scale: ``(nbins,)`` scales (``fit_scales``), or ``None`` to leave the weights.
        wimg: ``(row, chan)`` imaging weights, updated in place.

    Returns:
        The fraction of the samples down-weighted below ``L2_DOWN`` (0 when
        nothing is reweighted).
    """
    if scale is None:
        return 0.0
    nsamp, ndown = _apply_tau(bins, wnat, rvis, scale, float(dof), wimg)
    return ndown / nsamp if nsamp else 0.0
