"""Select uv samples, accumulate densities and apply imaging weights."""

from dataclasses import dataclass

import numexpr as ne
import numpy as np
import xarray as xr
from numba import njit, prange
from numba.extending import register_jitable
from scipy.constants import c as lightspeed
from scipy.ndimage import uniform_filter

# Preserve the original Python import paths for callers of the Stokes kernel.
from pfb_imaging.utils.stokes import as_contiguous_readonly_view as as_contiguous_readonly_view
from pfb_imaging.utils.stokes import weight_data as weight_data

JIT_OPTIONS = {
    "nogil": True,
    "cache": True,
    "error_model": "numpy",
    # "fastmath": True  # causes weighting tests to fail
}


@dataclass(frozen=True)
class UVSelection:
    """Per-channel projected baseline limits and inner taper width, in wavelengths."""

    minimum: float | None = None
    maximum: float | None = None
    sigma: float | None = None

    def __post_init__(self) -> None:
        for name, value in (("--uv-min", self.minimum), ("--uv-max", self.maximum)):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("--uv-min must be at most --uv-max")
        if self.sigma is not None and (not np.isfinite(self.sigma) or self.sigma <= 0):
            raise ValueError("--uv-taper must be finite and positive")

    def flag_samples(self, uvw: np.ndarray, freq: np.ndarray, flag: np.ndarray) -> np.ndarray | None:
        """Flag excluded (row, channel) samples across all hands.

        Args:
            uvw: Baseline coordinates in metres, one triple per row.
            freq: Channel frequencies in Hz.
            flag: Boolean (row, channel, correlation) flags, updated in place.
                Samples outside the inclusive limits or with zero taper are flagged.

        Returns:
            The (row, channel) taper or None when no taper was requested.
        """
        if self.minimum is None and self.maximum is None and self.sigma is None:
            return None
        # Broadcast two vectors in numexpr so a cut never allocates a float uv-distance grid.
        radius = np.hypot(uvw[:, 0], uvw[:, 1], dtype=np.float64)[:, None]
        if self.minimum is not None or self.maximum is not None:
            # Compare radius * frequency directly. Scaling frequency first can
            # round a sample on an inclusive boundary out of the interval.
            lo = (self.minimum or 0.0) * lightspeed
            hi = np.inf if self.maximum is None else self.maximum * lightspeed
            outside = ne.evaluate(
                "~((radius * freq >= lo) & (radius * freq <= hi))",
                local_dict=dict(radius=radius, freq=freq, lo=lo, hi=hi),
            )
            flag |= outside[:, :, None]
            del outside
        if self.sigma is None:
            return None
        scale = np.divide(freq, lightspeed, dtype=np.float64)
        taper = ne.evaluate(
            "where(radius > 0, -expm1(-0.5 * ((radius * scale) / sigma)**2), 0.0)",
            local_dict=dict(radius=radius, scale=scale, sigma=self.sigma),
        )
        flag |= (taper == 0)[:, :, None]
        return taper


@register_jitable(inline="always")
def _folded_uv_cell(
    uvw_row: np.ndarray,
    normfreq: float,
    usign: float,
    vsign: float,
    u_cell: float,
    v_cell: float,
    umax: float,
    vmax: float,
    packed_v_origin: float | None,
) -> tuple[np.int32, np.int32]:
    """Return (u, v) cell indices after Hermitian folding.

    Args:
        uvw_row: Baseline coordinates in metres.
        normfreq: Frequency divided by the speed of light.
        usign, vsign: Handedness of the density grid.
        u_cell, v_cell: Spacing in wavelengths.
        umax, vmax: Nyquist offsets in wavelengths for full-grid indexing.
        packed_v_origin: Zero-v origin in cells for HCI, or None for full-grid imager scratch.

    Returns:
        Signed cell indices. Callers handle baselines outside the grid.
    """
    u = uvw_row[0] * normfreq * usign
    v = uvw_row[1] * normfreq * vsign
    if v < 0:
        u, v = -u, -v
    u_idx = np.int32(np.floor((u + umax) / u_cell))
    if packed_v_origin is None:
        vg = (v + vmax) / v_cell  # imager lookup must match existing full-grid scratch
    else:
        # In cells the even or odd grid's origin is exact. In wavelengths its
        # conversion can round v=0 a row below HCI's stored half-grid.
        vg = v / v_cell + packed_v_origin
    v_idx = np.int32(np.floor(vg))
    return u_idx, v_idx


@njit(nogil=True, cache=True)
def _accumulate_counts(
    uvw, freq, mask, wgt, nsamp, counts, nsum, seen, cell_size_x, cell_size_y, usign, vsign, packed_v=False
):
    """Nearest-cell sums of the weights and the sample counts (folded, v >= 0 padded uv grid).

    ``counts`` ``(corr, nx, ny)`` accumulates the weight sums. With a non-empty
    ``nsum`` ``(nx, ny)``, the scatter also adds ``nsamp[r, f]`` -- the
    unflagged raw samples behind each (possibly averaged) visibility -- into
    it: the counts (#432). One loop fills both, so they share their cells.

    Serial on purpose: per-thread grids plus their sum held nthreads + 1 padded
    grids (1.6 GiB at 3840^2 with 4 threads) and, measured on 1.3M-27M samples
    on a 6528^2 grid, were no faster -- zeroing and summing whole grids costs
    more than the scatter they parallelise (#339).

    Returns ``(cells, offgrid)``. With a non-empty ``seen`` (``nx * ny`` u1,
    zeroed) ``cells`` holds the flat ``u * ny + v`` cells it touched, in
    first-touch order, so a caller can read the occupied cells without scanning
    the grid (#365); with an empty one it is empty. ``offgrid`` is the float64
    per-correlation weight of the unflagged samples beyond the grid, which keep
    their natural weight in ``counts_to_weights`` (``piece_imaging_wsum``).
    """
    # factor of 2 because -umax/2 <= u < umax
    nx, ny = counts.shape[1], counts.shape[2]
    u_cell = 1 / (nx * cell_size_x)
    umax = np.abs(1 / cell_size_x / 2)
    v_cell = 1 / (ny * cell_size_y)
    vmax = np.abs(1 / cell_size_y / 2)
    packed_v_origin = ny / 2 if packed_v else None

    track = seen.size > 0
    count = nsum.size > 0
    cells = np.empty(1024 if track else 0, dtype=np.int64)
    ncell = 0
    ncorr = wgt.shape[0]
    offgrid = np.zeros(ncorr, dtype=np.float64)
    nrow, nchan = mask.shape
    for r in range(nrow):
        uvw_row = uvw[r]
        wgt_row = wgt[:, r]
        mask_row = mask[r]
        for f in range(nchan):
            if not mask_row[f]:
                continue
            u_idx, v_idx = _folded_uv_cell(
                uvw_row, freq[f] / lightspeed, usign, vsign, u_cell, v_cell, umax, vmax, packed_v_origin
            )

            if (u_idx < 0) or (u_idx >= nx) or (v_idx < 0) or (v_idx >= ny):
                # out of bounds so continue.
                # raising an error means we can't grid at sub-Nyquist
                for c in range(ncorr):
                    offgrid[c] += wgt_row[c, f]
                continue

            if track:
                k = np.int64(u_idx) * ny + v_idx
                if not seen[k]:
                    seen[k] = 1
                    if ncell == cells.size:
                        grown = np.empty(2 * cells.size, dtype=np.int64)
                        grown[:ncell] = cells
                        cells = grown
                    cells[ncell] = k
                    ncell += 1

            # nearest neighbour
            counts[:, u_idx, v_idx] += wgt_row[:, f]
            if count:
                nsum[u_idx, v_idx] += nsamp[r, f]

    return cells[:ncell], offgrid


@njit(nogil=True, cache=True)
def _compute_counts(
    uvw, freq, mask, wgt, nx, ny, cell_size_x, cell_size_y, dtype, usign=1.0, vsign=-1.0, packed_v=False
):
    """Dense ``(corr, nx, ny)`` weight-sum grid; see ``_accumulate_counts``."""
    counts = np.zeros((wgt.shape[0], nx, ny), dtype=dtype)
    _accumulate_counts(
        uvw,
        freq,
        mask,
        wgt,
        np.empty((0, 0), dtype=np.int64),
        counts,
        np.empty((0, 0), dtype=np.int64),
        np.empty(0, dtype=np.uint8),
        cell_size_x,
        cell_size_y,
        usign,
        vsign,
        packed_v,
    )
    return counts


def compute_sparse_counts(
    uvw, freq, mask, wgt, nsamp, nx, ny, cell_size_x, cell_size_y, dtype, usign=1.0, vsign=-1.0, accum_dtype=None
):
    """A piece's counts and weight sums as its occupied cells, without scanning the dense grid (#365).

    Equal to ``sparse_counts`` of the dense grids when ``accum_dtype`` is
    ``dtype``. The grids and the touched mask are allocated by numpy, whose
    zeroed allocations are lazily mapped, so only the pages the piece's samples
    land on are ever touched; the occupied cells come from the scatter itself
    rather than ``np.flatnonzero`` over the whole padded grid, which #365
    measured at 6% of pass 1.

    Args:
        uvw: Baseline coordinates in metres, one triple per row.
        freq: Channel frequencies in Hz.
        mask: Nonzero for each (row, channel) sample to include.
        wgt: Natural weights with shape (correlation, row, channel).
        nsamp: ``(row, chan)`` unflagged raw samples behind each visibility
            (1 everywhere without averaging); summed into the counts (#432).
        nx: Grid size along u.
        ny: Grid size along v.
        cell_size_x: Image pixel width in radians.
        cell_size_y: Image pixel height in radians.
        usign: Sign applied to u before folding.
        vsign: Sign applied to v before folding.
        dtype: dtype of the stored ``WSUM_VALUE`` (the data precision, D27).
        accum_dtype: dtype the weight sums are accumulated in (``--double-accum``
            gives float64); defaults to ``dtype``. Values are rounded to
            ``dtype`` once, after accumulation.

    Returns:
        ``(data_vars, wsum_offgrid)``: ``COUNTS_INDEX``/``COUNTS_VALUE``/``WSUM_VALUE``
        as ``sparse_counts`` gives them, and the corr-summed natural weight of
        the unflagged samples beyond the grid (float).
    """
    ncorr = wgt.shape[0]
    nsamp = np.require(nsamp, dtype=np.int64)
    counts = np.zeros((ncorr, nx, ny), dtype=dtype if accum_dtype is None else accum_dtype)
    # int32 halves the dense grid (0.9 GB at 14872^2) and cannot overflow while
    # the piece's whole sample count fits; stored as int64 either way
    nsum = np.zeros((nx, ny), dtype=np.int32 if nsamp.sum() < 2**31 else np.int64)
    seen = np.zeros(nx * ny, dtype=np.uint8)
    cells, offgrid = _accumulate_counts(
        uvw,
        freq,
        mask,
        wgt,
        nsamp,
        counts,
        nsum,
        seen,
        cell_size_x,
        cell_size_y,
        usign,
        vsign,
    )
    del seen
    cells.sort()
    values = counts.reshape(ncorr, -1)[:, cells].astype(dtype, copy=False)
    del counts
    nvalues = nsum.reshape(-1)[cells].astype(np.int64)
    del nsum
    # every touched cell holds at least one unflagged sample, so it is kept even
    # when its weights are all zero: the counts see it (#432)
    data_vars = {
        "COUNTS_INDEX": (("counts_cell",), cells, {"shape": [nx, ny]}),
        "COUNTS_VALUE": (("counts_cell",), nvalues),
        "WSUM_VALUE": (("corr", "counts_cell"), values),
    }
    return data_vars, float(offgrid.sum())


@njit(**JIT_OPTIONS)
def briggs_denominator(counts, robust):
    """Turn an applied density grid into the per-cell Briggs divisor, in place.

    The imaging weight of a sample in cell ``k`` is ``w_nat / D[k]`` wherever
    ``D[k] > 0``. For ``robust > -2`` that is ``D = 1 + ssq * density``; at
    ``robust <= -2`` (uniform) it is the density itself. ``ssq`` scales as
    ``1 / density``, so ``ssq * density`` is the same whether the density is
    the counts or the weight sums (#432). The single source of the divisor for
    both ``counts_to_weights`` and the pre-pass-2 imaging wsum
    (``piece_imaging_wsum``), so the two cannot drift.

    Args:
        counts: Applied ``(plane, u, v)`` density grid; overwritten.
        robust: Briggs robustness.

    Returns:
        ``counts``, now holding ``D``.
    """
    real_type = counts.dtype
    ncorr, nx, ny = counts.shape
    if robust > -2:
        numsqrt = 5 * 10 ** (-robust)
        avgwnum = np.zeros(ncorr, dtype=real_type)
        avgwden = np.zeros(ncorr, dtype=real_type)
        for c in range(ncorr):
            for i in range(nx):
                for j in range(ny):
                    cval = counts[c, i, j]
                    avgwnum[c] += cval * cval
                    avgwden[c] += cval
        ssq = numsqrt * numsqrt * avgwden / avgwnum
        counts *= ssq[:, None, None]
        counts += 1
    return counts


def briggs_floor(density, robust):
    """Smallest Briggs divisor over each plane's occupied cells: that of its least-tapered sample.

    ``w_nat * floor / D`` is then the weighting's taper relative to natural on
    the sparsest cells, whatever the robustness. ``D`` itself is not: below
    robustness 0 it is well above 1 even on a cell holding one sample (D72).

    Args:
        density: Applied ``(plane, u, v)`` density grid (not modified).
        robust: Briggs robustness.

    Returns:
        ``(plane,)`` float64 floors, 1 for a plane with no occupied cell.
    """
    divisor = briggs_denominator(density.copy(), robust)
    occupied = density > 0
    return np.array([float(d[o].min()) if o.any() else 1.0 for d, o in zip(divisor, occupied)])


@njit(**JIT_OPTIONS)
def counts_to_weights(
    counts,
    uvw,
    freq,
    weight,
    mask,
    nx,
    ny,
    cell_size_x,
    cell_size_y,
    robust,
    usign=1.0,
    vsign=-1.0,
    fit_taper=None,
    fit_floor=None,
    packed_v=False,
):
    """Apply Briggs weights and optionally record the fit taper on the same cell lookup.

    Masked and off-grid samples retain their input weights and fit taper.

    Args:
        counts: Density grid (plane, u, v), overwritten with Briggs divisors.
            A single plane is shared by all correlations.
        uvw: Baseline coordinates in metres, one triple per row.
        freq: Channel frequencies in Hz.
        weight: Natural weights (correlation, row, channel), updated in place.
            Pass None for a fit-only lookup.
        mask: Nonzero for each (row, channel) sample to include.
        nx: Grid size along u.
        ny: Grid size along v.
        cell_size_x: Image pixel width in radians.
        cell_size_y: Image pixel height in radians.
        usign: Sign applied to u before folding.
        vsign: Sign applied to v before folding.
        robust: Briggs robustness. Values at or below -2 give uniform weighting.
        fit_taper: Optional output array shaped like the weights, initialised to ones.
        fit_floor: Minimum occupied divisor per plane, required with a fit taper.
        packed_v: Use the packed v origin. Must match the density grid convention.

    Returns:
        The updated weight array, or None for a fit-only lookup.

    Raises:
        ValueError: The grid is nonzero and both output arrays are missing.
    """
    # an all-zero grid (nothing gridded) leaves the natural weights
    if not counts.any():
        return weight

    # ufreq
    u_cell = 1 / (nx * cell_size_x)
    umax = np.abs(1 / cell_size_x / 2)

    # vfreq
    v_cell = 1 / (ny * cell_size_y)
    vmax = np.abs(1 / cell_size_y / 2)
    packed_v_origin = ny / 2 if packed_v else None

    if fit_taper is not None:
        ncorr, nrow, nchan = fit_taper.shape
    elif weight is not None:
        ncorr, nrow, nchan = weight.shape
    else:
        raise ValueError("An imaging weight or fit taper array is required")
    nplane = counts.shape[0]

    counts = briggs_denominator(counts, robust)

    for r in prange(nrow):
        uvw_row = uvw[r]
        mask_row = mask[r]
        for f in range(nchan):
            if mask_row[f] == 0:
                continue
            u_idx, v_idx = _folded_uv_cell(
                uvw_row, freq[f] / lightspeed, usign, vsign, u_cell, v_cell, umax, vmax, packed_v_origin
            )

            if (u_idx < 0) or (u_idx >= nx) or (v_idx < 0) or (v_idx >= ny):
                # out of bounds so continue.
                # raising an error means we can't grid at sub-Nyquist
                continue

            # the density can be zero if there are zero weights; a single
            # plane (the counts, #432) is shared by every correlation
            for c in range(ncorr):
                cc = c if nplane > 1 else 0
                if counts[cc, u_idx, v_idx] > 0:
                    if weight is not None:
                        weight[c, r, f] /= counts[cc, u_idx, v_idx]
                    if fit_taper is not None:
                        fit_taper[c, r, f] = min(1.0, fit_floor[cc] / counts[cc, u_idx, v_idx])

    return weight


def filter_extreme_counts(counts, level=10.0):
    """Limit the upweighting of nearly empty cells.

    Args:
        counts: Density grid (plane, u, v), updated in place.
        level: Divide the median positive density across all planes by this
            factor to obtain the floor. Zero disables filtering.

    Returns:
        The same grid with positive densities raised to at least the floor.
    """
    # get the median counts value
    if not level:
        return counts
    ic, ix, iy = np.where(counts > 0)
    cnts = counts[ic, ix, iy]
    med = np.median(cnts)
    lowval = med / level
    cnts = np.maximum(cnts, lowval)
    counts[ic, ix, iy] = cnts
    return counts


def box_sum_counts(counts, npix_super):
    """Box-sum the counts grid for super-uniform weighting.

    Replaces each cell of ``counts`` with the sum over a
    ``(2*npix_super+1)^2`` window centred on that cell, with zero-padding at
    image edges. Returns ``counts`` unchanged when ``npix_super`` is ``None``
    or non-positive, which recovers standard uniform weighting.

    Args:
        counts: Array of shape ``(ncorr, nx, ny)``.
        npix_super: Half-size of the box in pixels. ``0`` => standard uniform.

    Returns:
        Array of shape ``(ncorr, nx, ny)`` with box-summed counts.
    """
    if npix_super is None or npix_super <= 0:
        return counts

    assert np.issubdtype(counts.dtype, np.floating), (
        f"box_sum_counts requires a floating-point counts array; got dtype={counts.dtype}"
    )
    size = 2 * npix_super + 1
    out = np.empty_like(counts)
    for c in range(counts.shape[0]):
        out[c] = uniform_filter(counts[c], size=size, mode="constant", cval=0.0) * (size * size)
    return out


def sparse_counts(nsum, wsum):
    """A piece's uv counts and weight sums as their occupied cells, for the scratch store.

    A piece covers a sliver of the padded uv plane: on a 4608^2 MeerKAT image
    the grid is 491 MB of float64 with 0.05% of its cells occupied. Stored
    densely, every piece cost a 491 MB encode in pass 1 and a 491 MB decode
    and add in the driver's reduction.

    Args:
        nsum: ``(u, v)`` integer counts grid (unflagged raw samples per cell).
        wsum: ``(corr, u, v)`` weight-sum grid.

    Returns:
        Data variables ``COUNTS_INDEX`` (flat ``u * ny + v`` indices of the
        cells either grid occupies, carrying the grid's ``(u, v)`` ``shape`` as
        an attribute), ``COUNTS_VALUE`` (the counts there, int64) and
        ``WSUM_VALUE`` (``(corr, counts_cell)`` weight sums there).
    """
    ncorr = wsum.shape[0]
    idx = np.flatnonzero((nsum.reshape(-1) != 0) | (wsum.reshape(ncorr, -1) != 0).any(axis=0))
    return {
        "COUNTS_INDEX": (("counts_cell",), idx, {"shape": list(nsum.shape)}),
        "COUNTS_VALUE": (("counts_cell",), nsum.reshape(-1)[idx].astype(np.int64)),
        "WSUM_VALUE": (("corr", "counts_cell"), wsum.reshape(ncorr, -1)[:, idx]),
    }


DENSITIES = ("counts", "weights")
# a scratch piece's sparse counts and weight sums (compute_sparse_counts), read
# only by the counts reduction: pass 2 drops them when it loads the piece
SPARSE_COUNTS_VARS = ("COUNTS_INDEX", "COUNTS_VALUE", "WSUM_VALUE")


def piece_imaging_wsum(index, wsum, denom, wsum_offgrid):
    """A piece's imaging-weight sum, from its sparse weight sums and the group's Briggs divisor.

    The imaging weight is ``w_nat / D[cell]`` (``briggs_denominator``), so the
    samples a piece put in a cell sum to ``W[cell] / D[cell]``, where ``W`` is
    the piece's own weight sum, whichever density ``D`` was built from.
    Samples beyond the padded uv grid are in neither ``W`` nor the divisor and
    keep their natural weight in ``counts_to_weights``; the scatter records
    their sum directly (``wsum_offgrid``). Deriving it as ``wsum_nat - sum(W)``
    instead cancelled catastrophically with float32 sums: 1.3e-3 relative
    error at 2e8 samples on a 256^2 grid at robust -2, against 2e-9 recorded
    directly.

    Args:
        index: The piece's ``COUNTS_INDEX`` (flat cell indices).
        wsum: The piece's ``WSUM_VALUE`` ``(corr, counts_cell)``.
        denom: The group's divisor ``D`` ``(plane, u, v)``, one plane shared by
            every correlation (counts) or one per correlation (weight sums),
            or ``None`` for an all-zero group grid (natural weights throughout).
        wsum_offgrid: The piece's corr-summed natural weight beyond the grid.

    Returns:
        The piece's corr-summed imaging-weight sum.
    """
    wsum = np.asarray(wsum, dtype=np.float64)
    if denom is None:
        return float(wsum.sum()) + float(wsum_offgrid)
    d = np.broadcast_to(denom.reshape(denom.shape[0], -1)[:, index].astype(np.float64), wsum.shape)
    inside = float(np.sum(np.divide(wsum, d, out=wsum.copy(), where=d > 0)))
    return inside + float(wsum_offgrid)


def write_group_counts(store, sources, robust, density="counts", filter_level=5.0, npix_super=0, prefix="counts"):
    """Reduce pass-1 piece counts or weight sums into one applied density grid per weighting group, on disk.

    Streams: each piece's occupied cells (``sparse_counts``) are read and added
    into the group's dense accumulator, so the caller holds one grid whatever
    the number of pieces. The tree
    is opened with ``cache=False`` because xarray's default memoises every
    ``.values`` read on an open tree, which kept every piece's grid alive in the
    imager driver (#339). The applied grid (``filter_extreme_counts`` then
    ``box_sum_counts``) is written once per group, so pass-2 workers read it from
    the store instead of receiving a copy per task through the Ray object store.

    The density is the counts (one plane shared by every correlation,
    accumulated in float64 and stored at the data precision, D27) or the
    weight sums (one plane per correlation, as before #432). Every piece
    carries both, so the choice needs no new pass 1.

    With the applied grid in hand, a second (sparse) read of the group's pieces
    gives each piece's imaging-weight sum (``piece_imaging_wsum``). That is the
    reduction that needs a full scan of the data, done here so the driver knows
    every image's effective frequency before pass 2 (wiki D28).

    Args:
        store: scratch store URL holding the pass-1 pieces.
        sources: weighting-group key -> scratch node paths of the group's pieces.
        robust: Briggs robustness the grids will be applied with.
        density: ``"counts"`` or ``"weights"``: what the Briggs density sums.
        filter_level: ``filter_extreme_counts`` level.
        npix_super: ``box_sum_counts`` half-width (0 = standard uniform).
        prefix: Store group the grids are written under; L2 writes the density
            its model was fitted with beside the run's own (D72).

    Returns:
        ``(groups, wsum_img)``: weighting-group key -> node path
        (``{prefix}/group####``) of its applied ``DENSITY`` grid in ``store``, and
        piece node path -> corr-summed imaging-weight sum.

    Raises:
        ValueError: for an unknown ``density``.
    """
    if density not in DENSITIES:
        raise ValueError(f"density must be one of {DENSITIES}, got {density!r}")
    dt = xr.open_datatree(store, engine="zarr", chunks=None, cache=False)
    out = {}
    wsum_img = {}
    try:
        for gi, key in enumerate(sorted(sources)):
            acc = None
            dtype = None
            for path in sources[key]:
                ds = dt[path].ds
                index = ds.COUNTS_INDEX
                cells = index.values
                if density == "counts":
                    if acc is None:
                        dtype = ds.WSUM_VALUE.dtype
                        acc = np.zeros((1, *index.attrs["shape"]), dtype=np.float64)
                    acc.reshape(-1)[cells] += ds.COUNTS_VALUE.values
                else:
                    wsum = ds.WSUM_VALUE.values
                    if acc is None:
                        dtype = wsum.dtype
                        acc = np.zeros((wsum.shape[0], *index.attrs["shape"]), dtype=dtype)
                    # cells are unique within a piece, so the fancy-indexed add is
                    # exact and sums each cell in the same order as a dense add
                    acc.reshape(wsum.shape[0], -1)[:, cells] += wsum
            acc = box_sum_counts(filter_extreme_counts(acc, level=filter_level), npix_super).astype(dtype, copy=False)
            group = f"{prefix}/group{gi:04d}"
            xr.Dataset({"DENSITY": (("plane", "u", "v"), acc)}).to_zarr(
                store, group=group, mode="w", consolidated=False
            )
            out[key] = group
            # counts_to_weights leaves an all-zero grid's weights natural
            denom = briggs_denominator(acc, robust) if acc.any() else None
            del acc
            for path in sources[key]:
                ds = dt[path].ds
                wsum_img[path] = piece_imaging_wsum(
                    ds.COUNTS_INDEX.values, ds.WSUM_VALUE.values, denom, ds.attrs["wsum_offgrid"]
                )
            del denom
    finally:
        dt.close()
    return out, wsum_img
