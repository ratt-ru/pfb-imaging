import os
import subprocess
import sys
import textwrap
import tracemalloc

import numpy as np
import pytest
import xarray as xr
from scipy.constants import c as lightspeed

from pfb_imaging.operators.gridder import wgridder_conventions
from pfb_imaging.utils.weighting import (
    UVSelection,
    _compute_counts,
    box_sum_counts,
    compute_sparse_counts,
    counts_to_weights,
    filter_extreme_counts,
    sparse_counts,
    write_group_counts,
)

pmp = pytest.mark.parametrize


@pmp("params", [(-1, None, None), (0, np.inf, None), (2, 1, None), (None, None, 0), (None, None, np.nan)])
def test_invalid_uv_selection(params):
    with pytest.raises(ValueError, match="--uv-"):
        UVSelection(*params)


def test_uv_selection_tracks_each_channel_and_includes_boundaries():
    uvw = np.array([[3.0, 4.0, 1000.0], [0.0, 0.0, 1.0], [np.nan, 0.0, 0.0]])
    freq = np.array([2.0, 1.0, 0.5]) * lightspeed
    flag = np.zeros((3, 3, 2), bool)
    flag[0, 1, 0] = True
    assert UVSelection().flag_samples(uvw, freq, flag) is None and flag.sum() == 1
    taper = UVSelection(5.0, 10.0, 5.0).flag_samples(uvw, freq, flag)
    np.testing.assert_array_equal(flag[0], [[False, False], [True, False], [True, True]])
    assert flag[1:].all()
    np.testing.assert_allclose(taper[0], -np.expm1(-0.5 * np.array([2.0, 1.0, 0.5]) ** 2))


def test_single_precision_frequency_preserves_uv_cut_boundary():
    freq = np.array([1e9], np.float32)
    uvw = np.array([[lightspeed / 1e9, 0.0, 0.0]])
    flag = np.zeros((1, 1, 1), bool)
    UVSelection(1.0, 1.0).flag_samples(uvw, freq, flag)
    assert not flag.item()


def _counts_grid(value):
    return np.full((1, 4, 4), float(value))


@pmp("srf", [1.0, 2.0, 3.2])
@pmp("fov", [0.1, 0.33, 1.0])
def test_counts(ms_meta, srf, fov):
    """
    Compares _compute_counts to memory greedy numpy implementation
    """

    import numpy as np

    np.random.seed(420)
    from africanus.constants import c as lightspeed

    freq = ms_meta.freq
    nchan = ms_meta.nchan
    ncorr = ms_meta.ncorr
    uvw = ms_meta.uvw
    nrow = ms_meta.nrow
    max_blength = ms_meta.max_blength

    # image size
    cell_n = 1.0 / (2 * max_blength * freq.max() / lightspeed)
    cell_rad = cell_n / srf
    cell_deg = cell_rad * 180 / np.pi
    cell_size = cell_deg * 3600
    print("Cell size set to %5.5e arcseconds" % cell_size)

    from ducc0.fft import good_size

    npix = good_size(int(fov / cell_deg))
    while npix % 2:
        npix += 1
        npix = good_size(npix)

    nx = npix
    ny = npix

    print("Image size set to (%i, %i, %i)" % (ncorr, nx, ny))
    flip_u, flip_v, flip_w, x0, y0 = wgridder_conventions(0.0, 0.0)
    usign = 1.0 if not flip_u else -1.0
    vsign = 1.0 if not flip_v else -1.0
    mask = np.ones((nrow, nchan), dtype=np.uint8)
    # wgt = np.ones((ncorr, nrow, nchan), dtype=uvw.dtype)
    wgt = np.exp(np.random.randn(ncorr, nrow, nchan))

    counts = _compute_counts(
        uvw, freq, mask, wgt, nx, ny, cell_rad, cell_rad, dtype=np.float64, usign=usign, vsign=vsign
    )

    # convert counts to imaging weights
    imwgt = counts_to_weights(
        counts, uvw, freq, np.ones_like(wgt), mask, nx, ny, cell_rad, cell_rad, -3, usign=usign, vsign=vsign
    )

    # computing counts with uniform weights should yield
    # ones everywhere
    counts2 = _compute_counts(
        uvw,
        freq,
        mask,
        wgt * imwgt,
        nx,
        ny,
        cell_rad,
        cell_rad,
        dtype=np.float64,
        usign=usign,
        vsign=vsign,
    )

    ic, ix, iy = np.where(counts2 > 0)
    assert np.allclose(counts2[ic, ix, iy], 1.0, rtol=1e-8, atol=1e-8)


@pmp("nx", [128, 1034, 44, 10000])
@pmp("cellx", [1.0, 0.01, 100, 1e-5])
def test_uv2xy(nx, cellx):
    import numpy as np

    np.random.seed(42)
    x = np.arange(0, nx)

    ucell = 1.0 / (nx * cellx)  # 1/fov
    umax = np.abs(1 / cellx / 2)
    u = (-(nx // 2) + np.arange(nx)) * ucell

    utmp = u + np.random.random(nx) * ucell

    ug = (utmp + umax) / ucell

    assert ((np.floor(ug) - x) == 0).all()


def test_box_sum_counts_identity():
    """npix_super <= 0 returns counts unchanged (super-uniform disabled)."""
    import numpy as np

    from pfb_imaging.utils.weighting import box_sum_counts

    rng = np.random.default_rng(0)
    counts = rng.random((2, 16, 16))

    out0 = box_sum_counts(counts, 0)
    out_neg = box_sum_counts(counts, -3)
    out_none = box_sum_counts(counts, None)

    # Identity function for all "disabled" inputs
    assert out0 is counts
    assert out_neg is counts
    assert out_none is counts


def test_box_sum_counts_3x3():
    """npix_super=1 replaces each cell with the sum of its 3x3 neighbourhood
    with zero-padding at image edges.
    """
    import numpy as np

    from pfb_imaging.utils.weighting import box_sum_counts

    counts = np.array(
        [
            [
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [6.0, 7.0, 8.0, 9.0, 10.0],
                [11.0, 12.0, 13.0, 14.0, 15.0],
                [16.0, 17.0, 18.0, 19.0, 20.0],
                [21.0, 22.0, 23.0, 24.0, 25.0],
            ]
        ]
    )

    out = box_sum_counts(counts, 1)

    # Interior cell (2,2): sum of rows 1..3 and cols 1..3 = 7+8+9+12+13+14+17+18+19 = 117
    assert out[0, 2, 2] == pytest.approx(117.0)
    # Corner cell (0,0): sum of rows 0..1 and cols 0..1 = 1+2+6+7 = 16 (zero-padded outside)
    assert out[0, 0, 0] == pytest.approx(16.0)
    # Edge cell (0,2): sum of rows 0..1 and cols 1..3 = 2+3+4+7+8+9 = 33
    assert out[0, 0, 2] == pytest.approx(33.0)
    # Shape preserved and dtype preserved
    assert out.shape == counts.shape
    assert out.dtype == counts.dtype


def test_as_contiguous_readonly_view_flags():
    from pfb_imaging.utils.weighting import as_contiguous_readonly_view

    # contiguous input: no copy, readonly view
    a = np.ones((4, 3, 2), dtype=np.float32)
    v = as_contiguous_readonly_view(a)
    assert v.flags["C_CONTIGUOUS"] and not v.flags["WRITEABLE"]
    assert np.shares_memory(a, v)
    assert a.flags["WRITEABLE"]  # original untouched

    # non-contiguous input (like the jones swapaxes view): copied contiguous
    b = np.ones((4, 3, 2), dtype=np.complex64).swapaxes(0, 1)
    assert not b.flags["C_CONTIGUOUS"]
    w = as_contiguous_readonly_view(b)
    assert w.flags["C_CONTIGUOUS"] and not w.flags["WRITEABLE"]
    assert not np.shares_memory(b, w)


def _write_piece(store, path, grids, wsum_offgrid=0.0, data_vars=None):
    data_vars = sparse_counts(*grids) if data_vars is None else data_vars
    attrs = {"wsum_offgrid": float(wsum_offgrid)}
    xr.Dataset(data_vars, attrs=attrs).to_zarr(store, group=path, mode="a", consolidated=False)


def _sparse_grids(rng, n, fill, ncorr=1):
    """A piece's ``(nsum, wsum)``: mostly empty cells, a few occupied ones, as in pass 1."""
    nsum = np.zeros((n, n), dtype=np.int64)
    wsum = np.zeros((ncorr, n, n))
    idx = rng.integers(0, n, size=(2, n * 4))
    nsum[idx[0], idx[1]] = rng.integers(1, 20, idx.shape[1])
    wsum[:, idx[0], idx[1]] = fill + rng.random((ncorr, idx.shape[1]))
    return nsum, wsum


@pmp("density", ["counts", "weights"])
@pmp("npix_super", [0, 1])
def test_write_group_counts_matches_in_memory_reduction(tmp_path, npix_super, density):
    rng = np.random.default_rng(0)
    store = str(tmp_path / "s.scratch")
    grids = {f"band{b:04d}_time0000/p{i}": _sparse_grids(rng, 64, b + 1, ncorr=2) for b in range(2) for i in range(3)}
    for path, g in grids.items():
        _write_piece(store, path, g)
    sources = {(b,): [p for p in grids if p.startswith(f"band{b:04d}")] for b in range(2)}

    out, _ = write_group_counts(store, sources, 0.0, density=density, filter_level=5.0, npix_super=npix_super)

    assert set(out) == set(sources)
    dt = xr.open_datatree(store, engine="zarr", chunks=None, consolidated=False)
    for key, paths in sources.items():
        if density == "counts":
            # one plane, shared by every correlation, summed in float64
            dense = sum(grids[p][0] for p in paths).astype(np.float64)[None]
        else:
            dense = sum(grids[p][1] for p in paths)
        ref = box_sum_counts(filter_extreme_counts(dense, level=5.0), npix_super)
        np.testing.assert_array_equal(dt[out[key]].ds.DENSITY.values, ref)


def test_write_group_counts_refuses_an_unknown_density(tmp_path):
    with pytest.raises(ValueError, match="density"):
        write_group_counts(str(tmp_path / "s.scratch"), {}, 0.0, density="samples")


def test_sparse_counts_round_trips_and_handles_an_empty_piece():
    rng = np.random.default_rng(1)
    empty = (np.zeros((32, 32), dtype=np.int64), np.zeros((2, 32, 32)))
    for nsum, wsum in (_sparse_grids(rng, 32, 1.0, ncorr=2), empty):
        sv = sparse_counts(nsum, wsum)
        cells = sv["COUNTS_INDEX"][1]
        assert sv["COUNTS_INDEX"][2]["shape"] == [32, 32]
        assert sv["COUNTS_VALUE"][1].dtype == np.int64
        dense_n = np.zeros(32 * 32, dtype=np.int64)
        dense_n[cells] = sv["COUNTS_VALUE"][1]
        dense_w = np.zeros((2, 32 * 32))
        dense_w[:, cells] = sv["WSUM_VALUE"][1]
        np.testing.assert_array_equal(dense_n.reshape(32, 32), nsum)
        np.testing.assert_array_equal(dense_w.reshape(2, 32, 32), wsum)
        assert cells.size == np.count_nonzero(nsum)


def test_write_group_counts_streams(tmp_path):
    """The driver holds O(1) counts grids, not one per piece (#339).

    xarray's default cache=True memoises every .values read on an open tree,
    which kept every piece's grid alive for the rest of the run.
    """
    rng = np.random.default_rng(1)
    store = str(tmp_path / "s.scratch")
    n, npiece = 512, 12
    paths = [f"band0000_time{t:04d}/p0" for t in range(npiece)]
    for p in paths:
        _write_piece(store, p, _sparse_grids(rng, n, 1.0))
    grid_bytes = n * n * 8

    tracemalloc.start()
    write_group_counts(store, {(0,): paths}, 0.0, filter_level=5.0, npix_super=0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 4 * grid_bytes, f"peak {peak / grid_bytes:.1f} grids for {npiece} pieces"


def _counts_reference(uvw, freq, mask, wgt, nx, ny, cell, usign, vsign):
    """Plain-python nearest-cell accumulation with _compute_counts' conventions."""
    from scipy.constants import c as lightspeed

    u_cell, umax = 1 / (nx * cell), abs(1 / cell / 2)
    v_cell, vmax = 1 / (ny * cell), abs(1 / cell / 2)
    out = np.zeros((wgt.shape[0], nx, ny))
    for r in range(uvw.shape[0]):
        for f in range(freq.size):
            if not mask[r, f]:
                continue
            u = uvw[r, 0] * freq[f] / lightspeed * usign
            v = uvw[r, 1] * freq[f] / lightspeed * vsign
            if v < 0:
                u, v = -u, -v
            iu = int(np.floor((u + umax) / u_cell))
            iv = int(np.floor((v + vmax) / v_cell))
            if 0 <= iu < nx and 0 <= iv < ny:
                out[:, iu, iv] += wgt[:, r, f]
    return out


@pmp("usign,vsign", [(1.0, -1.0), (-1.0, 1.0)])
def test_compute_counts_matches_reference(usign, vsign):
    rng = np.random.default_rng(3)
    nrow, nchan, n = 300, 3, 64
    cell = np.deg2rad(20 / 3600)
    # some baselines fall off the grid on purpose; a third of the samples are flagged
    uvw = rng.uniform(-6000, 6000, (nrow, 3))
    freq = np.linspace(1.0e9, 1.4e9, nchan)
    mask = (rng.random((nrow, nchan)) > 0.33).astype(np.uint8)
    wgt = rng.random((2, nrow, nchan))
    got = _compute_counts(uvw, freq, mask, wgt, n, n, cell, cell, np.float64, usign=usign, vsign=vsign)
    np.testing.assert_allclose(got, _counts_reference(uvw, freq, mask, wgt, n, n, cell, usign, vsign), rtol=1e-12)


@pmp("ny,expected_rows", [(112, [56, 56, 56]), (113, [56, 56, 57])])
def test_folded_v_origin_in_density_and_weight_lookup(ny: int, expected_rows: list[int]) -> None:
    """Zero v belongs to the stored half; odd grids place it at the central cell's centre."""
    # Deferred: only this diagnostic exercises HCI's export alongside the shared kernels.
    from pfb_imaging.utils.stokes2im import weight_grid_factors

    cell = 13.75 * np.pi / 60 / 60 / 180  # 56 pixels padded 2x used to bin v=0 at row 55.
    uvw = np.zeros((3, 3))
    uvw[:, 0] = np.array([2.25, 3.25, 4.25]) / (112 * cell)
    uvw[:, 1] = np.array([0.0, 0.25, -0.75]) / (ny * cell)
    freq = np.array([lightspeed])  # one-metre wavelength
    weight = np.array([[[3.0], [7.0], [11.0]]])
    mask = np.ones((3, 1), dtype=np.uint8)
    args = 112, ny, cell, cell
    signs = dict(usign=-1.0, vsign=1.0)
    density = _compute_counts(uvw, freq, mask, weight, *args, np.float64, **signs, packed_v=True)
    indices = [53, 52, 60], expected_rows
    np.testing.assert_array_equal(density[0][indices], weight.ravel())
    sampled = density > 0
    imaging = counts_to_weights(density, uvw, freq, weight.copy(), mask, *args, -2.0, **signs, packed_v=True)
    np.testing.assert_allclose(imaging, 1.0)
    if ny % 2 == 0:
        exported = weight_grid_factors(density, sampled)
        np.testing.assert_allclose(exported[0, 0, indices[0]], (imaging / weight).ravel())
        assert np.count_nonzero(exported) == 3

        # Older imager scratch stores zero v in row 55 for this geometry.
        full = _compute_counts(uvw, freq, mask, weight, *args, np.float64, **signs)
        assert full[0, 53, 55] == 3.0
        full_imaging = counts_to_weights(full, uvw, freq, weight.copy(), mask, *args, -2.0, **signs)
        np.testing.assert_allclose(full_imaging, 1.0)


@pytest.mark.slow
def test_compute_counts_holds_one_grid():
    """Counts accumulate into the returned grid alone (#339).

    Per-thread grids plus their sum held nthreads + 1 padded grids (1.6 GiB at
    3840^2 with 4 threads) and were slower than one grid at realistic sizes.
    Numba's allocations are invisible to tracemalloc, so measure peak RSS in a
    fresh process.
    """
    script = textwrap.dedent(
        """
        import numpy as np
        from pfb_imaging.utils.weighting import _compute_counts

        def hwm():
            for line in open("/proc/self/status"):
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024

        rng = np.random.default_rng(0)
        nrow, nchan, n = 20000, 4, 4096
        uvw = rng.uniform(-2000, 2000, (nrow, 3))
        freq = np.linspace(1.0e9, 1.4e9, nchan)
        mask = np.ones((nrow, nchan), np.uint8)
        wgt = np.ones((1, nrow, nchan))
        cell = np.deg2rad(1 / 3600)
        _compute_counts(uvw[:8], freq, mask[:8], wgt[:, :8], 16, 16, cell, cell, np.float64)
        # reset the high-water mark to current RSS, so import/JIT peaks do not mask the call
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        base = hwm()
        c = _compute_counts(uvw, freq, mask, wgt, n, n, cell, cell, np.float64)
        print((hwm() - base) / c.nbytes)
        """
    )
    env = {**os.environ, "PFB_NUMBA_THREADING_LAYER": "workqueue"}
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env)
    grids = float(out.stdout.strip().splitlines()[-1])
    assert grids < 1.5, f"peak {grids:.2f} grids"


@pmp("density", ["counts", "weights"])
@pmp("robust", [-2.0, 0.0, 1.5])
@pmp("npix_super", [0, 1])
def test_predicted_imaging_wsum_matches_the_applied_weights(tmp_path, robust, npix_super, density):
    """Each piece's imaging wsum is known from its sparse counts before pass 2 (wiki D28).

    It must equal what counts_to_weights then gives that piece's samples,
    including the samples that fall off the padded uv grid: those keep their
    natural weight and are in neither the counts nor the divisor.
    """
    rng = np.random.default_rng(11)
    nchan, n = 4, 64
    cell = np.deg2rad(20 / 3600)
    freq = np.linspace(1.0e9, 1.4e9, nchan)
    flip_u, flip_v, _, _, _ = wgridder_conventions(0.0, 0.0)
    signs = {"usign": 1.0 if flip_u else -1.0, "vsign": 1.0 if flip_v else -1.0}
    store = str(tmp_path / "s.scratch")
    pieces = {}
    for i in range(3):
        nrow = 200 + 50 * i
        # a few baselines reach past the grid on purpose
        uvw = rng.uniform(-6000, 6000, (nrow, 3))
        mask = (rng.random((nrow, nchan)) > 0.2).astype(np.uint8)
        wgt = rng.random((2, nrow, nchan))
        # averaged visibilities stand for several raw samples
        nsamp = rng.integers(1, 5, (nrow, nchan)) * mask
        cv, offgrid = compute_sparse_counts(uvw, freq, mask, wgt, nsamp, n, n, cell, cell, np.float64, **signs)
        path = f"band0000_time0000/p{i}"
        _write_piece(store, path, None, wsum_offgrid=offgrid, data_vars=cv)
        pieces[path] = (uvw, mask, wgt)
        # the scatter's off-grid term is exactly the natural weight it did not grid
        ref = _counts_reference(uvw, freq, mask, wgt, n, n, cell, **signs).sum()
        np.testing.assert_allclose(offgrid, (wgt * mask[None]).sum() - ref, rtol=1e-12)
    assert any(
        _counts_reference(u, freq, m, w, n, n, cell, **signs).sum() < (w * m[None]).sum() - 1e-9
        for u, m, w in pieces.values()
    ), "no sample fell off the grid; the out-of-grid term is untested"

    groups, wsum_img = write_group_counts(
        store, {(0,): list(pieces)}, robust, density=density, filter_level=5.0, npix_super=npix_super
    )

    applied = xr.open_zarr(store, group=groups[(0,)], consolidated=False).DENSITY.values
    assert applied.shape[0] == (1 if density == "counts" else 2)
    for path, (uvw, mask, wgt) in pieces.items():
        img = counts_to_weights(applied.copy(), uvw, freq, wgt.copy(), mask, n, n, cell, cell, robust, **signs)
        want = float(img[:, mask.astype(bool)].sum())
        np.testing.assert_allclose(wsum_img[path], want, rtol=1e-12)


@pmp("dtype", [np.float32, np.float64])
def test_compute_sparse_counts_equals_the_dense_grid_made_sparse(dtype):
    """The scatter-tracked occupied cells equal flatnonzero over the dense grid (#365).

    Two correlations, flagged samples, baselines past the grid edge, averaged
    samples standing for several raw ones, and cells reached only by zero
    weights: those hold samples, so the counts keep them (#432).
    """
    rng = np.random.default_rng(5)
    nrow, nchan, n = 400, 3, 64
    cell = np.deg2rad(20 / 3600)
    uvw = rng.uniform(-6000, 6000, (nrow, 3))
    freq = np.linspace(1.0e9, 1.4e9, nchan)
    mask = (rng.random((nrow, nchan)) > 0.3).astype(np.uint8)
    wgt = rng.random((2, nrow, nchan)).astype(dtype)
    wgt[:, :20] = 0
    nsamp = rng.integers(1, 7, (nrow, nchan)) * mask
    kw = dict(usign=-1.0, vsign=1.0)
    nsum = _counts_reference(uvw, freq, mask, nsamp[None].astype(np.float64), n, n, cell, **kw)[0]
    want = sparse_counts(nsum.astype(np.int64), _compute_counts(uvw, freq, mask, wgt, n, n, cell, cell, dtype, **kw))
    got, _ = compute_sparse_counts(uvw, freq, mask, wgt, nsamp, n, n, cell, cell, dtype, **kw)
    assert want["COUNTS_INDEX"][2] == got["COUNTS_INDEX"][2] == {"shape": [n, n]}
    for var in ("COUNTS_INDEX", "COUNTS_VALUE", "WSUM_VALUE"):
        np.testing.assert_array_equal(got[var][1], want[var][1])
    assert got["COUNTS_VALUE"][1].dtype == np.int64
    assert got["WSUM_VALUE"][1].dtype == dtype
    # the zero-weight rows reached cells the weight sums alone would have dropped
    assert (got["WSUM_VALUE"][1] == 0).all(axis=0).any()


@pmp("density", ["counts", "weights"])
@pmp("accum_dtype", [np.float32, np.float64])
def test_float32_prediction_holds_with_many_samples_per_cell(tmp_path, accum_dtype, density):
    """Single-precision counts with thousands of samples per cell still predict the wsum.

    Deriving the off-grid weight as wsum_nat - sum(N) cancelled catastrophically
    in float32: on this case it was off by ~1e-4 relative, the pass-2 check's
    whole tolerance (2e8 samples gave 1.3e-3). The scatter now records the
    off-grid weight directly; --double-accum accumulates the cells in float64
    and stores them in float32 (D27).
    """
    rng = np.random.default_rng(0)
    nchan, n, nbl, ntime = 32, 128, 500, 400
    cell = np.deg2rad(2 / 3600)
    freq = np.linspace(0.9e9, 1.7e9, nchan)
    # tracked baselines: short ones pile thousands of samples into a few cells
    # (the longest reach past the 51.6 k-lambda grid edge)
    length = rng.uniform(20, 12000, nbl)
    ang = rng.uniform(0, 2 * np.pi, nbl)[None, :] + np.linspace(0, 0.3, ntime)[:, None]
    uvw = np.stack([length * np.cos(ang), 0.5 * length * np.sin(ang), np.zeros_like(ang)], -1).reshape(-1, 3)
    mask = np.ones((uvw.shape[0], nchan), np.uint8)
    wgt = rng.uniform(0.5, 1.5, (1, uvw.shape[0], nchan)).astype(np.float32)
    flip_u, flip_v, _, _, _ = wgridder_conventions(0.0, 0.0)
    signs = {"usign": 1.0 if flip_u else -1.0, "vsign": 1.0 if flip_v else -1.0}
    cv, offgrid = compute_sparse_counts(
        uvw, freq, mask, wgt, mask, n, n, cell, cell, np.float32, accum_dtype=accum_dtype, **signs
    )
    assert cv["WSUM_VALUE"][1].dtype == np.float32
    assert offgrid > 0, "nothing fell off the grid; the off-grid term is untested"
    store = str(tmp_path / "s.scratch")
    _write_piece(store, "band0000_time0000/p0", None, wsum_offgrid=offgrid, data_vars=cv)

    groups, wsum_img = write_group_counts(store, {(0,): ["band0000_time0000/p0"]}, -2.0, density=density)

    applied = xr.open_zarr(store, group=groups[(0,)], consolidated=False).DENSITY.values
    assert applied.dtype == np.float32
    img = counts_to_weights(applied.copy(), uvw, freq, wgt.copy(), mask, n, n, cell, cell, -2.0, **signs)
    want = float(img[:, mask.astype(bool)].astype(np.float64).sum())
    np.testing.assert_allclose(wsum_img["band0000_time0000/p0"], want, rtol=1e-7)
    if accum_dtype is np.float32:
        # the case is hard enough: the old derivation of the off-grid term fails it
        wsum_nat = float(wgt.astype(np.float64).sum())
        value = cv["WSUM_VALUE"][1].astype(np.float64)
        old = wsum_img["band0000_time0000/p0"] - offgrid + (wsum_nat - value.sum())
        assert abs(old - want) > 10 * 1e-7 * want


@pmp("robust", [-2.0, -0.5, 0.0, 1.0])
def test_counts_and_weight_sums_agree_at_constant_weight(robust):
    """With every raw weight equal, the two densities give the same image (#432).

    ``W = w0 * N`` per cell, and ``ssq`` scales as ``1 / density``, so the
    Briggs divisors agree exactly for ``robust > -2``; uniform divides by the
    density itself, so the weights differ by ``w0`` and the wsum-normalised
    image does not. The counts plane is shared by both correlations.
    """
    rng = np.random.default_rng(7)
    nrow, nchan, n, w0 = 500, 4, 64, 3.5
    cell = np.deg2rad(20 / 3600)
    # every baseline on the grid: an off-grid sample keeps its natural weight in either mode
    uvw = rng.uniform(-600, 600, (nrow, 3))
    freq = np.linspace(1.0e9, 1.4e9, nchan)
    mask = (rng.random((nrow, nchan)) > 0.2).astype(np.uint8)
    wgt = np.full((2, nrow, nchan), w0)
    kw = dict(usign=-1.0, vsign=1.0)
    wsum = _compute_counts(uvw, freq, mask, wgt, n, n, cell, cell, np.float64, **kw)
    nsum = _counts_reference(uvw, freq, mask, mask[None].astype(np.float64), n, n, cell, **kw)
    np.testing.assert_allclose(wsum, w0 * np.broadcast_to(nsum, wsum.shape), rtol=1e-12)

    by_weights = counts_to_weights(wsum.copy(), uvw, freq, wgt.copy(), mask, n, n, cell, cell, robust, **kw)
    by_counts = counts_to_weights(nsum.copy(), uvw, freq, wgt.copy(), mask, n, n, cell, cell, robust, **kw)
    scale = w0 if robust <= -2 else 1.0
    # flagged samples keep their weights in either mode
    on = mask.astype(bool)
    np.testing.assert_allclose(by_counts[:, on], scale * by_weights[:, on], rtol=1e-12)
    assert not np.allclose(by_counts[:, on], wgt[:, on]), "the weighting did nothing; the comparison is vacuous"
