"""Robust (L2) reweighting of the natural weights from residual visibilities (#432, D72).

Each visibility's natural weight is multiplied by a Student-t factor

    tau = (dof + 2) / (dof + |r|^2 w_nat / s_b)

where ``r`` is its residual against a transferred model, ``w_nat`` its natural
weight and ``s_b`` the noise scale of its baseline-length bin: the median of
``x = |r|^2 w_nat`` over the bin divided by ``2 ln 2``, the median of ``x / s``
under Gaussian noise (a chi-square with two degrees of freedom). Unlike the
Student-t EM scale it breaks down only when RFI fills half a bin, whatever the
degrees of freedom, so heavy RFI on the short baselines is still down-weighted
(D72). ``tau`` is divided by its Gaussian mean, so clean data average 1. The bins
hold about equal numbers of visibilities, at least ``L2_MIN_SAMPLES`` each: the
driver places their edges from the visibility histograms pass 1 records over a
fixed log-|uv| grid (``uvlen_hist``), so every bin's scale is measured to about
the same precision and none needs smoothing. The scale only normalises the
outlier test, so ``tau`` is relative to 1 and the weights keep their absolute
scale; the density of robust weighting never sees ``tau``.
"""

import warnings
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.constants import c as lightspeed
from scipy.special import exp1

# visibilities per bin: a bin's median scale is uncertain by ~1.44/sqrt(N), ~4.6% here
L2_MIN_SAMPLES = 1000
L2_MAX_BINS = 1000  # the bin index is int16
# pass 1's visibility histogram over |uv|: a fixed absolute log grid, so it
# depends on no run setting (0.45% wide bins from 1 to 1e8 wavelengths)
UVLEN_LOG_LO, UVLEN_LOG_HI, UVLEN_NBIN = 0.0, float(np.log(1e8)), 4096
# the scales are medians of per-bin histograms of log10(|r|^2 w_nat) over this
# range (0.012 dex, 2.7% wide columns, interpolated: within a fraction of a column,
# well below the ~4.6% sampling error of a median of 1000)
HIST_LOG_LO, HIST_LOG_HI, HIST_NBIN = -12.0, 12.0, 2048
# median of a chi-square with two degrees of freedom: median(x) / s under Gaussian noise
CHI2_2_MEDIAN = 2 * np.log(2)
L2_SCALES_PER = ("partition", "image")
# a sample is reported as down-weighted below this tau. tau averages 1 over a
# clean bin, so the weight it keeps says little; how many samples it suppresses does
L2_DOWN = 0.5


class L2Config(NamedTuple):
    """The run's L2 options; the bins themselves are set per fit (``l2_edges``).

    Attributes:
        dof: Student-t degrees of freedom of the complex residuals.
        nbins: The most baseline-length bins a fit may have.
        scale_per: ``"partition"`` or ``"image"``: what one scale fit pools.
        piece_stride: ``image`` mode estimates the scales from every k-th piece.
    """

    dof: float
    nbins: int
    scale_per: str = "partition"
    piece_stride: int = 1


def l2_config(dof: float, nbins: int, scale_per: str = "partition", piece_stride: int = 1) -> L2Config:
    """A validated ``L2Config``.

    Args:
        dof: Student-t degrees of freedom (``> 0`` and finite).
        nbins: The most bins a fit may have, in ``[1, L2_MAX_BINS]``.
        scale_per, piece_stride: as ``L2Config``.

    Returns:
        The configuration.

    Raises:
        ValueError: on a non-positive ``dof`` or ``piece_stride``, a bin count
            out of range or an unknown ``scale_per``.
    """
    if not (dof > 0 and np.isfinite(dof)):
        raise ValueError(f"l2_reweight_dof must be positive and finite, got {dof}")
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

    Cuts fall on the fixed grid's edges at equal steps of the cumulative count.
    Start from ``min(nbins, N // min_samples)`` bins (at least one); while the
    grid's granularity leaves any bin short of ``min_samples``, recut with one
    bin fewer. The outer edges are the occupied grid's ends; visibilities
    beyond them go to the end bins.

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
    cum0 = np.concatenate([[0], np.cumsum(hist[lo:hi])])
    total = int(cum0[-1])
    for nb in range(max(1, min(nbins, total // min_samples)), 0, -1):
        # the fine edge nearest each target j * total / nb
        targets = total * np.arange(1, nb) / nb
        cuts = np.searchsorted(cum0, targets)
        cuts = np.where(
            (cuts > 0)
            & (np.abs(cum0[np.maximum(cuts - 1, 0)] - targets) < np.abs(cum0[np.minimum(cuts, hi - lo)] - targets)),
            cuts - 1,
            cuts,
        )
        bounds = np.unique(np.concatenate([[0], cuts, [hi - lo]]))
        if bounds.size == nb + 1 and np.diff(cum0[bounds]).min() >= min_samples:
            break
    else:
        bounds = np.array([0, hi - lo])
    return UVLEN_LOG_LO + dlog * (lo + bounds.astype(np.float64))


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


def gauss_mean_tau(dof: float) -> float:
    """``E[(dof + 2) / (dof + y)]`` for ``y`` chi-square with two degrees of freedom.

    Equals ``(dof + 2) / 2 * exp(z) E1(z)`` with ``z = dof / 2``; dividing tau by it
    makes tau average 1 over Gaussian noise.
    """
    z = dof / 2
    if z < 600:  # neither factor over- or underflows
        ez = float(np.exp(z) * exp1(z))
    else:  # asymptotic series, relative error ~ 24 / z**4 < 2e-10
        iz = 1 / z
        ez = iz * (1 - iz * (1 - iz * (2 - 6 * iz)))
    return (dof + 2) / 2 * ez


@njit(nogil=True, cache=True)
def _apply_tau(bins, wnat, rvis, scale, dof, norm, wimg):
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
            tau = norm * (dof + 2) / (dof + x / s) if s > 0 else 1.0
            wimg[r, f] *= tau
            nsamp += 1
            if tau < L2_DOWN:
                ndown += 1
    return nsamp, ndown


@njit(nogil=True, cache=True)
def accumulate_hist(bins, wnat, rvis, hist):
    """Add one Stokes' samples to the per-bin histograms of ``log10 x`` the scales are the medians of.

    Args:
        bins: ``(row, chan)`` bin indices (``sample_bins``).
        wnat: ``(row, chan)`` natural weights.
        rvis: ``(row, chan)`` residual visibilities.
        hist: ``(nbins, HIST_NBIN)`` counts over the log grid, updated in place;
            ``x`` beyond the grid goes to its end columns. Exact zeros take no part
            in the scale (they are not noise, and would pull the median down) and
            are not counted.
    """
    nh = hist.shape[1]
    dh = (HIST_LOG_HI - HIST_LOG_LO) / nh
    nrow, nchan = bins.shape
    for r in range(nrow):
        for f in range(nchan):
            b, x = _sample_x(bins, wnat, rvis, r, f)
            if b < 0:
                continue
            if x > 0:
                h = int(np.floor((np.log10(x) - HIST_LOG_LO) / dh))
                hist[b, min(max(h, 0), nh - 1)] += 1


def median_scales(hist: np.ndarray) -> np.ndarray | None:
    """The noise scale of every bin: its median non-zero ``x`` over ``CHI2_2_MEDIAN``.

    The median is interpolated linearly in ``log10 x`` within its histogram column.
    A median in an end column means ``x`` ran off the grid, so that scale is only
    a bound; a warning says so.

    Args:
        hist: ``(nbins, HIST_NBIN)`` counts (``accumulate_hist``), pooled over
            whatever the fit spans.

    Returns:
        ``(nbins,)`` scales; 0 marks a bin whose samples keep their weights (no
        non-zero residual in it). ``None`` when no bin has a scale: nothing to
        reweight.
    """
    nbins, ncol = hist.shape
    dh = (HIST_LOG_HI - HIST_LOG_LO) / ncol
    scale = np.zeros(nbins)
    clipped = 0
    for b in range(nbins):
        cum = np.cumsum(hist[b])
        if cum[-1] == 0:
            continue
        k = cum[-1] / 2  # rank of the median
        i = int(np.searchsorted(cum, k))
        below = cum[i - 1] if i > 0 else 0.0
        lx = HIST_LOG_LO + dh * (i + (k - below) / hist[b, i])
        scale[b] = 10.0**lx / CHI2_2_MEDIAN
        clipped += i in (0, ncol - 1)
    if clipped:
        warnings.warn(
            f"L2 reweighting: the median |r|^2 w_nat of {clipped} baseline-length bin(s) is beyond "
            f"[1e{HIST_LOG_LO:g}, 1e{HIST_LOG_HI:g}]; their noise scales are only bounds",
            stacklevel=2,
        )
    return scale if np.any(scale > 0) else None


def apply_l2(
    bins: np.ndarray, wnat: np.ndarray, rvis: np.ndarray, scale: np.ndarray | None, dof: float, wimg: np.ndarray
) -> float:
    """Multiply one Stokes' imaging weights ``wimg`` by tau in place.

    Args:
        bins, wnat, rvis: as ``accumulate_hist``.
        scale: ``(nbins,)`` scales (``median_scales``), or ``None`` to leave the weights.
        dof: Student-t degrees of freedom.
        wimg: ``(row, chan)`` imaging weights, updated in place.

    Returns:
        The fraction of the samples down-weighted below ``L2_DOWN`` (0 when
        nothing is reweighted).
    """
    if scale is None:
        return 0.0
    nsamp, ndown = _apply_tau(bins, wnat, rvis, scale, float(dof), 1.0 / gauss_mean_tau(dof), wimg)
    return ndown / nsamp if nsamp else 0.0
