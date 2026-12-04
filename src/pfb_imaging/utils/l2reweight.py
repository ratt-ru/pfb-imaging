"""Robust (L2) reweighting of the natural weights from residual visibilities (#432, D72).

Each visibility's natural weight is multiplied by a Student-t factor

    tau = (dof + 2) / (dof + |r|^2 w_nat / s_b)

where ``r`` is its residual against a transferred model, ``w_nat`` its natural
weight and ``s_b`` the noise scale of its baseline-length bin. ``s_b`` and
``tau`` are iterated to a fixed point per bin (the EM scale update of a complex
Student-t, for which ``E[|r|^2 w_nat / s] = 2`` under Gaussian noise). The bins
hold about equal numbers of visibilities, at least ``L2_MIN_SAMPLES`` each: the
driver places their edges from the visibility histograms pass 1 records over a
fixed log-|uv| grid (``uvlen_hist``), so every bin's scale is measured to about
the same precision and none needs smoothing. The scale only normalises the
outlier test, so ``tau`` is relative to 1 and the weights keep their absolute
scale; the density of robust weighting never sees ``tau``.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.constants import c as lightspeed

# fixed-point controls (constants by design, #432)
L2_TOL = 1e-3  # stop at this largest relative change of a bin's scale
L2_MAXITER = 20
# visibilities per bin: the sd of a bin's log-scale is ~1/sqrt(N), ~3% here
L2_MIN_SAMPLES = 1000
L2_MAX_BINS = 1000  # the bin index is int16
# pass 1's visibility histogram over |uv|: a fixed absolute log grid, so it
# depends on no run setting (0.45% wide bins from 1 to 1e8 wavelengths)
UVLEN_LOG_LO, UVLEN_LOG_HI, UVLEN_NBIN = 0.0, float(np.log(1e8)), 4096
# image mode pools log10(|r|^2 w_nat) in histograms over this range (~0.094 dex bins)
HIST_LOG_LO, HIST_LOG_HI, HIST_NBIN = -12.0, 12.0, 256
L2_SCALES_PER = ("partition", "image")
# a sample is reported as down-weighted below this tau. tau averages exactly 1
# over a bin at the fixed point, so the weight it keeps says nothing; how many
# samples it suppresses does
L2_DOWN = 0.5


class L2Config(NamedTuple):
    """The run's L2 options; the bins themselves are set per fit (``l2_edges``).

    Attributes:
        dof: Student-t degrees of freedom of the complex residuals.
        nbins: The most baseline-length bins a fit may have.
        scale_per: ``"partition"`` or ``"image"``: what one fixed point pools.
        piece_stride: ``image`` mode estimates the scales from every k-th piece.
    """

    dof: float
    nbins: int
    scale_per: str = "partition"
    piece_stride: int = 1


def l2_config(dof: float, nbins: int, scale_per: str = "partition", piece_stride: int = 1) -> L2Config:
    """A validated ``L2Config``.

    Args:
        dof: Student-t degrees of freedom (``> 0``).
        nbins: The most bins a fit may have, in ``[1, L2_MAX_BINS]``.
        scale_per, piece_stride: as ``L2Config``.

    Returns:
        The configuration.

    Raises:
        ValueError: on a non-positive ``dof`` or ``piece_stride``, a bin count
            out of range or an unknown ``scale_per``.
    """
    if not dof > 0:
        raise ValueError(f"l2_reweight_dof must be positive, got {dof}")
    if not 1 <= nbins <= L2_MAX_BINS:
        raise ValueError(f"l2_nbins must be in [1, {L2_MAX_BINS}], got {nbins}")
    if scale_per not in L2_SCALES_PER:
        raise ValueError(f"l2_scale_per must be one of {L2_SCALES_PER}, got {scale_per!r}")
    if piece_stride < 1:
        raise ValueError(f"l2_piece_stride must be at least 1, got {piece_stride}")
    return L2Config(float(dof), int(nbins), scale_per, int(piece_stride))


@njit(nogil=True, cache=True)
def _uvlen_hist(uvw, freq, mask, out):
    nrow, nchan = mask.shape
    nb = out.size
    dlog = (UVLEN_LOG_HI - UVLEN_LOG_LO) / nb
    for r in range(nrow):
        uv = np.sqrt(uvw[r, 0] ** 2 + uvw[r, 1] ** 2)
        for f in range(nchan):
            if not mask[r, f]:
                continue
            luv = np.log(max(uv * freq[f] / lightspeed, 1e-300))
            k = int(np.floor((luv - UVLEN_LOG_LO) / dlog))
            out[min(max(k, 0), nb - 1)] += 1


def uvlen_hist(uvw: np.ndarray, freq: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Unflagged visibilities per bin of the fixed log-|uv| grid, for the L2 bin edges.

    Args:
        uvw: ``(row, 3)`` baselines (m).
        freq: ``(chan,)`` frequencies (Hz).
        mask: ``(row, chan)``, non-zero where unflagged.

    Returns:
        ``(UVLEN_NBIN,)`` int64 counts; |uv| beyond the grid goes to its end bins.
    """
    out = np.zeros(UVLEN_NBIN, dtype=np.int64)
    _uvlen_hist(uvw, freq, mask, out)
    return out


def l2_edges(hist: np.ndarray, nbins: int, min_samples: int = L2_MIN_SAMPLES) -> np.ndarray:
    """Log-|uv| edges of at most ``nbins`` bins holding about equal numbers of visibilities.

    The edges fall on the fixed grid's edges at equal steps of the cumulative
    count, with ``min(nbins, N // min_samples)`` bins (at least one); a bin left
    short by the grid's granularity is merged into its neighbour. The outer
    edges are the occupied grid's ends; visibilities beyond them go to the end
    bins.

    Args:
        hist: ``(UVLEN_NBIN,)`` visibility counts (``uvlen_hist``, summed over the fit's pieces).
        nbins: The most bins.
        min_samples: The fewest visibilities a bin may hold, where there are enough.

    Returns:
        Strictly increasing edges in natural log |uv| (wavelengths), ``(nb + 1,)``.
    """
    dlog = (UVLEN_LOG_HI - UVLEN_LOG_LO) / hist.size
    occupied = np.flatnonzero(hist)
    if occupied.size == 0:
        return np.array([UVLEN_LOG_LO, UVLEN_LOG_HI])
    lo, hi = occupied[0], occupied[-1] + 1
    cum = np.cumsum(hist[lo:hi])
    total = int(cum[-1])
    nb = max(1, min(nbins, total // min_samples))
    # grid edges at the targets j * total / nb, then any bin still short merged away
    cuts = np.unique(np.searchsorted(cum, total * np.arange(1, nb) / nb, side="left") + 1)
    bounds = [0, *(int(c) for c in cuts if 0 < c < hi - lo), hi - lo]
    counts = np.diff(np.concatenate([[0], cum])[bounds])
    while len(bounds) > 2 and counts.min() < min_samples:
        k = int(np.argmin(counts))
        # drop the boundary shared with the smaller neighbour
        if k == 0:
            drop = 1
        elif k == counts.size - 1:
            drop = k
        else:
            drop = k if counts[k - 1] <= counts[k + 1] else k + 1
        del bounds[drop]
        counts = np.diff(np.concatenate([[0], cum])[bounds])
    return UVLEN_LOG_LO + dlog * (lo + np.asarray(bounds, dtype=np.float64))


@njit(nogil=True, cache=True)
def sample_bins(uvw, freq, mask, log_edges):
    """Baseline-length bin of every visibility, given the fit's edges.

    Args:
        uvw: ``(row, 3)`` baselines (m).
        freq: ``(chan,)`` frequencies (Hz).
        mask: ``(row, chan)``, non-zero where unflagged.
        log_edges: ``(nbins + 1,)`` increasing edges in natural log |uv|
            (``l2_edges``); samples beyond them go to the end bins.

    Returns:
        ``(row, chan)`` int16 bin indices, -1 where masked.
    """
    nrow, nchan = mask.shape
    inner = log_edges[1:-1]
    out = np.full((nrow, nchan), -1, dtype=np.int16)
    for r in range(nrow):
        uv = np.sqrt(uvw[r, 0] ** 2 + uvw[r, 1] ** 2)
        for f in range(nchan):
            if not mask[r, f]:
                continue
            luv = np.log(max(uv * freq[f] / lightspeed, 1e-300))
            out[r, f] = np.searchsorted(inner, luv, side="right")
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


def fit_scales(sums: Callable, nbins: int) -> np.ndarray | None:
    """The noise scale of every bin, at the tau/scale fixed point.

    Args:
        sums: ``sums(scale, first) -> (num, cnt)``: per-bin ``sum(tau * x)``
            and sample counts (``partition_sums`` or ``hist_sums``).
        nbins: Number of bins.

    Returns:
        ``(nbins,)`` scales; 0 marks a bin whose samples keep their weights
        (empty, or with an exactly zero residual). ``None`` when the whole
        residual is exactly zero: nothing to reweight.
    """
    num, cnt = sums(np.zeros(nbins), True)
    if not num.sum() > 0:
        return None
    scale = None
    for _ in range(L2_MAXITER):
        new = np.where(cnt > 0, num / (2 * np.maximum(cnt, 1)), 0.0)
        done = scale is not None and np.all(np.abs(new - scale) <= L2_TOL * np.maximum(scale, 1e-300))
        scale = new
        if done:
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
