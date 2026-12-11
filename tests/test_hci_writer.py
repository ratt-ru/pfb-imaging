"""CubeWriterImpl: one write per slab, fill kept for missing images, hci's reductions."""

import logging
import pstats
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from astropy.io import fits
from numpy.testing import assert_allclose

from pfb_imaging.utils.fits import write_fits_vars
from pfb_imaging.utils.hci_actors import CubeWriterImpl
from pfb_imaging.utils.hci_common import build_scaffold
from pfb_imaging.utils.misc import fitcleanbeam

NY = NX = 16


def _store(tmp_path, ntime=5, nband=1, ipc=2, psf_out=True, spatial_chunk=128, dirty_out=False, weight_grid_shape=None):
    ds, _ = build_scaffold(
        5.0e9 + 8.0 * np.arange(ntime),
        1e9 + 1e7 * np.arange(nband),
        np.array([10.0]),
        np.array([-30.0]),
        product="I",
        beam=False,
        psf_out=psf_out,
        nx=NX,
        ny=NY,
        nx_psf=NX,
        ny_psf=NY,
        cell_deg=1e-3,
        spatial_chunk=spatial_chunk,
        images_per_chunk=ipc,
        obs_label=None,
        dirty_out=dirty_out,
        weight_grid_shape=weight_grid_shape,
    )
    path = str(tmp_path / "cube.zarr")
    ds.to_zarr(path, mode="w", compute=False)
    return path


def _result(t, b, value, weight=1.0, rms=1.0, psf_out=True):
    r = {
        "time_index": t,
        "band_index": b,
        "cube": np.full((1, NY, NX), value, np.float32),
        "weight": np.array([weight], np.float32),
        "rms": np.array([rms], np.float32),
        "nonzero": np.array([weight > 0]),
        "psf_maj": np.ones(1, np.float32),
        "psf_min": np.ones(1, np.float32),
        "psf_pa": np.zeros(1, np.float32),
        "orig_phase_dir_ra": 0.1,
        "orig_phase_dir_dec": -0.5,
    }
    if psf_out:
        r["psf"] = np.full((1, NY, NX), 1.0, np.float32)
    return r


def _expected(ntime, ipc, band=0):
    return {(band, blk): min(ipc, ntime - blk * ipc) for blk in range(-(-ntime // ipc))}


def test_slab_written_once_complete_out_of_order(tmp_path):
    store = _store(tmp_path)
    w = CubeWriterImpl(store, _expected(5, 2), 2, np.array([1e6]), 1.5)
    assert w.add(_result(1, 0, 2.0)) is None
    assert w.open_blocks() == 1
    key, mem = w.add(_result(0, 0, 1.0))
    assert key == (0, 0)
    assert {"pid", "rss_gb", "peak_gb"} <= set(mem)  # writer telemetry on flush
    assert w.open_blocks() == 0
    cube = xr.open_zarr(store).cube.values
    assert_allclose(cube[0, 0, 0], 1.0)
    assert_allclose(cube[0, 0, 1], 2.0)
    assert np.isnan(cube[0, 0, 2]).all()  # block 1 not yet written: fill


def test_writer_times_its_adds_and_slab_writes(tmp_path):
    store = _store(tmp_path)
    w = CubeWriterImpl(store, _expected(5, 2), 2, np.array([1e6]), 1.5)
    w.add(_result(1, 0, 2.0))
    _, mem = w.add(_result(0, 0, 1.0))
    assert mem["wall_s"] > 0 and "cpu_s" in mem  # the slab write's own clock
    st = w.stats()
    assert st["adds"] == 2 and st["slabs"] == 1
    assert st["busy_s"] >= st["write_s"] == pytest.approx(mem["wall_s"])
    # one slab of two (cube, psf) images, 16x16 float32 each
    assert st["write_gb"] == pytest.approx(2 * 2 * NY * NX * 4 / 2**30)


def test_writer_profile_capture_is_written_at_finalise(tmp_path, monkeypatch):
    from pfb_imaging.utils.memprof import CPROFILE_DIR_ENV, MEMRAY_DIR_ENV

    monkeypatch.delenv(MEMRAY_DIR_ENV, raising=False)
    prof_dir = tmp_path / "prof"
    monkeypatch.setenv(CPROFILE_DIR_ENV, str(prof_dir))
    w = CubeWriterImpl(_store(tmp_path, ntime=2), _expected(2, 2), 2, np.array([1e6]), 1.5)
    for t in range(2):
        w.add(_result(t, 0, 1.0))
    assert not prof_dir.exists()  # nothing until the last call
    w.finalise()
    (f,) = prof_dir.glob("cube_writer-*.pstats")
    assert {"_add", "_finalise"} <= {k[2] for k in pstats.Stats(str(f)).stats}


def test_accumulate_matches_the_numpy_expression_bit_for_bit():
    from pfb_imaging.utils.hci_actors import _accumulate

    rng = np.random.default_rng(3)
    img = rng.standard_normal((2, 33, 17)).astype(np.float32)
    w = np.array([0.37, 1.9e3])
    for square in (False, True):
        acc = rng.standard_normal((2, 33, 17))
        want = acc + ((w[:, None, None] * img) ** 2 if square else w[:, None, None] * img)
        _accumulate(acc, w, img, square)
        np.testing.assert_array_equal(acc, want)
    # a band slice of the (stokes, band, y, x) running sum is not contiguous
    acc4 = np.zeros((2, 3, 33, 17))
    _accumulate(acc4[:, 1], w, img, False)
    np.testing.assert_array_equal(acc4[:, 1], w[:, None, None] * img)
    assert not acc4[:, [0, 2]].any()


def test_slab_is_written_in_concurrent_strips_with_gaps_filled(tmp_path):
    """Several Y strips per slab (spatial chunk 8 < NY 16), written by the thread pool."""
    store = _store(tmp_path, ntime=4, ipc=4, spatial_chunk=8, dirty_out=True)
    w = CubeWriterImpl(store, {(0, 0): 3}, 4, np.array([1e6]), 10.0, write_threads=3)
    ramp = np.arange(NY * NX, dtype=np.float32).reshape(1, NY, NX)
    for t in (0, 1, 3):  # the plan has no image at time 2
        r = _result(t, 0, 0.0)
        r["dirty"] = 2 * ramp + t
        r["cube"] = ramp + t
        out = w.add(r)
    assert out[0] == (0, 0)
    cube = xr.open_zarr(store).cube.values[0, 0]
    for t in (0, 1, 3):
        np.testing.assert_array_equal(cube[t], ramp[0] + t)
    dirty = xr.open_zarr(store).dirty.values[0, 0]
    for t in (0, 1, 3):
        np.testing.assert_array_equal(dirty[t], 2 * ramp[0] + t)
    assert np.isnan(dirty[2]).all()
    assert np.isnan(cube[2]).all()
    w.finalise()


def test_short_last_block(tmp_path):
    store = _store(tmp_path)
    w = CubeWriterImpl(store, _expected(5, 2), 2, np.array([1e6]), 1.5)
    assert w.add(_result(4, 0, 9.0))[0] == (0, 2)
    assert_allclose(xr.open_zarr(store).cube.values[0, 0, 4], 9.0)


def test_writer_partial_slab_keeps_fill_and_means_only_received(tmp_path):
    store = _store(tmp_path, ntime=4, ipc=4)
    # time 2 has no data for this band: the plan expects 3 images in the slab
    w = CubeWriterImpl(store, {(0, 0): 3}, 4, np.array([1e6]), 10.0)
    for t, v in [(0, 1.0), (1, 2.0)]:
        assert w.add(_result(t, 0, v)) is None
    assert w.add(_result(3, 0, 4.0))[0] == (0, 0)
    w.finalise()
    ds = xr.open_zarr(store)
    assert np.isnan(ds.cube.values[0, 0, 2]).all()
    assert_allclose(ds.cube_mean.values[0, 0], (1.0 + 2.0 + 4.0) / 3)
    assert bool(ds.flag.values[0, 0, 2])  # missing image is flagged (~nonzero), as in hci


def test_cube_mean_fits_beam_with_missing_integrations(tmp_path: Path) -> None:
    store = _store(tmp_path, ntime=3, nband=2, ipc=3, spatial_chunk=6)
    # Band 0 has two measurements in one time chunk. Band 1 has none.
    writer = CubeWriterImpl(store, {(0, 0): 2}, 3, np.array([1e6, 1e6]), 1.5)
    y, x = np.mgrid[-8:8, -8:8]
    psfs = []
    for t, width, weight in [(0, 2.0, 1.0), (2, 3.0, 4.0)]:
        psf = np.exp(-((x + y) ** 2 / width**2 + (x - y) ** 2 / 1.5**2) / 4).astype(np.float32)
        result = _result(t, 0, value=1.0, weight=weight)
        result["psf"] = psf[None]
        writer.add(result)
        psfs.append(psf)
    writer.finalise()

    with xr.open_zarr(store) as ds:
        assert ds.flag.values[0, 0].tolist() == [False, True, False]
        assert np.isnan(ds.psf.isel(STOKES=0, FREQ=0, TIME=1).values).all()
    mean_psf = np.average(psfs, axis=0, weights=[1.0, 4.0])
    major, minor, pa = fitcleanbeam(mean_psf[None], level=0.5, pixsize=1e-3, yx_order=True)[0]
    assert major > minor > 0
    write_fits_vars(store, ["cube_mean"], tmp_path, 3, logging.getLogger(__name__))
    with fits.open(tmp_path / "cube_mean.fits") as hdul:
        beams = hdul["BEAMS"].data
        assert beams["CHAN"].tolist() == [0, 1]
        assert beams["POL"].tolist() == [0, 0]
        got = np.column_stack([beams[col] for col in ("BMAJ", "BMIN", "BPA")])
        assert_allclose(got[0], [major, minor, np.rad2deg(pa)], rtol=1e-5)
        assert_allclose(got[1], 0.0)


def test_finalise_flags_excess_rms_and_excludes_it_from_means(tmp_path):
    store = _store(tmp_path, ntime=5, ipc=2)
    w = CubeWriterImpl(store, _expected(5, 2), 2, np.array([3e6]), 1.5)
    rms = [1.0, 1.1, 0.9, 5.0, 1.0]  # time 3 is an outlier
    vals = [1.0, 2.0, 3.0, 100.0, 5.0]
    wts = [1.0, 2.0, 1.0, 1.0, 0.5]
    for t in range(5):
        w.add(_result(t, 0, vals[t], weight=wts[t], rms=rms[t]))
    out = w.finalise()
    ds = xr.open_zarr(store)
    flag = ds.flag.values[0, 0]
    assert flag.tolist() == [False, False, False, True, False]
    assert out["nflagged"] == 1
    keep = ~flag
    ref = np.sum(np.array(vals)[keep] * np.array(wts)[keep]) / np.sum(np.array(wts)[keep])
    assert_allclose(ds.cube_mean.values[0, 0], ref, rtol=1e-6)
    # psf2 = sum((w psf)^2) / sum(w^2) over unflagged images; psf == 1
    assert_allclose(ds.psf2.values[0], 1.0, rtol=1e-6)
    assert_allclose(ds.channel_width.values, [3e6])
    assert_allclose(ds.rms.values[0, 0], rms, rtol=1e-6)
    assert_allclose(ds.orig_phase_dir_ra.values, 0.1)


def test_unknown_slab_is_an_error(tmp_path):
    store = _store(tmp_path)
    w = CubeWriterImpl(store, _expected(5, 2), 2, np.array([1e6]), 1.5)
    with pytest.raises(KeyError, match="not in the plan"):
        w.add(_result(0, 3, 1.0))


@pytest.mark.parametrize("spatial_chunk", [128, 8])
def test_finalise_drops_two_flagged_images_from_one_block(tmp_path, spatial_chunk):
    """Two outliers in the same time block are both removed from the means (one block read).

    A spatial chunk of 8 makes the read-back two Y strips, read concurrently.
    """
    store = _store(tmp_path, ntime=6, ipc=3, spatial_chunk=spatial_chunk)
    w = CubeWriterImpl(store, _expected(6, 3), 3, np.array([1e6]), 1.5)
    rms = [1.0, 6.0, 7.0, 1.0, 1.1, 0.9]  # times 1 and 2 share block 0
    vals = [1.0, 50.0, 80.0, 2.0, 3.0, 4.0]
    wts = [1.0, 2.0, 3.0, 1.0, 0.5, 2.0]
    # a spatial ramp, so a strip read back into the wrong rows changes the means
    ramp = np.arange(NY * NX, dtype=np.float32).reshape(1, NY, NX) / (NY * NX)
    for t in range(6):
        r = _result(t, 0, vals[t], weight=wts[t], rms=rms[t])
        r["cube"] = r["cube"] + ramp
        r["psf"] = r["psf"] + ramp
        w.add(r)
    out = w.finalise()
    ds = xr.open_zarr(store)
    flag = ds.flag.values[0, 0]
    assert flag.tolist() == [False, True, True, False, False, False]
    assert out["nflagged"] == 2
    keep = ~flag
    ref = np.sum(np.array(vals)[keep] * np.array(wts)[keep]) / np.sum(np.array(wts)[keep])
    assert_allclose(ds.cube_mean.values[0, 0], ref + ramp[0], rtol=1e-6)
    wk = np.array(wts)[keep]
    psf_ref = np.sum(wk[:, None, None] ** 2 * (1.0 + ramp[0].astype(np.float64)) ** 2, axis=0) / np.sum(wk**2)
    assert_allclose(ds.psf2.values[0], psf_ref, rtol=1e-6)


def test_multiband_shuffled_with_missing_zero_weight_and_flagged_images(tmp_path):
    """Three bands, arrivals shuffled across bands and blocks, against hand-built references.

    Band 1 has no image at time 4 (the plan expects one fewer), band 2's time 5 has zero
    weight, and bands 0 and 2 each have an rms outlier.
    """
    ntime, nband, ipc = 7, 3, 3
    store = _store(tmp_path, ntime=ntime, nband=nband, ipc=ipc)
    present = {(b, t) for b in range(nband) for t in range(ntime)} - {(1, 4)}
    expected = Counter((b, t // ipc) for b, t in present)
    rms = {(b, t): 1.0 + 0.01 * t for b, t in present}
    rms[(0, 2)] = 9.0
    rms[(2, 6)] = 8.0
    weight = {(b, t): 1.0 + 0.5 * b + 0.1 * t for b, t in present}
    weight[(2, 5)] = 0.0
    psf = {b: 1.0 + 0.5 * b for b in range(nband)}

    w = CubeWriterImpl(store, dict(expected), ipc, np.array([1e6, 2e6, 3e6]), 1.5)
    order = sorted(present)
    random.Random(0).shuffle(order)
    flushed = []
    for b, t in order:
        r = _result(t, b, 10.0 * b + t, weight=weight[(b, t)], rms=rms[(b, t)])
        r["psf"][:] = psf[b]
        out = w.add(r)
        if out is not None:
            flushed.append(out[0])
    assert sorted(flushed) == sorted(expected)  # every slab written exactly once
    assert w.finalise()["nflagged"] == 2
    ds = xr.open_zarr(store)

    flag = ds.flag.values[0]
    want_flag = np.zeros((nband, ntime), bool)
    want_flag[0, 2] = want_flag[2, 6] = True  # rms outliers
    want_flag[1, 4] = True  # missing: not nonzero, as in hci
    want_flag[2, 5] = True  # zero weight: not nonzero
    assert (flag == want_flag).all()

    cube = ds.cube.values[0]
    for b in range(nband):
        for t in range(ntime):
            if (b, t) in present:
                assert_allclose(cube[b, t], 10.0 * b + t)
            else:
                assert np.isnan(cube[b, t]).all()
        keep = [t for t in range(ntime) if (b, t) in present and not want_flag[b, t]]
        wts = np.array([weight[(b, t)] for t in keep])
        assert_allclose(ds.cube_mean.values[0, b], np.sum(wts * (10.0 * b + np.array(keep))) / wts.sum(), rtol=1e-6)
    kept = [(b, t) for b, t in present if not want_flag[b, t]]
    num = sum((weight[k] * psf[k[0]]) ** 2 for k in kept)
    den = sum(weight[k] ** 2 for k in kept)
    assert_allclose(ds.psf2.values[0], num / den, rtol=1e-6)
    assert_allclose(ds.channel_width.values, [1e6, 2e6, 3e6])


def test_padded_grid_slab_and_fits_share_the_folded_uv_axes(tmp_path):
    padded = (24, 36)
    shape = (padded[0] // 2, padded[1])  # folding fills one half of v
    store = _store(tmp_path, ntime=3, nband=2, ipc=2, spatial_chunk=8, weight_grid_shape=padded)
    w = CubeWriterImpl(store, {(1, 0): 1, (1, 1): 1}, 2, np.ones(2), 10.0)
    image = np.arange(np.prod(shape), dtype=np.float32).reshape(1, *shape)
    for t in (2, 0):
        r = _result(t, 1, 1.0)
        r["weight_grid"] = image + t
        w.add(r)
    w.finalise()
    ds = xr.open_zarr(store)
    assert ds.weight_grid.dims == ("STOKES", "FREQ", "TIME", "V", "U")
    assert ds.weight_grid.shape[-2:] == shape
    assert np.isnan(ds.weight_grid[0, 0]).all()
    np.testing.assert_array_equal(ds.weight_grid[0, 1, 2], image[0] + 2)
    assert np.isnan(ds.weight_grid[0, 1, 1]).all()
    write_fits_vars(store, ["weight_grid", "cube"], tmp_path, 2, logging.getLogger(__name__))
    data, hdr = fits.getdata(tmp_path / "weight_grid.band0001.fits", header=True)
    np.testing.assert_array_equal(data, ds.weight_grid[:, 1])
    assert (hdr["CTYPE1"], hdr["CTYPE2"], hdr["BTYPE"]) == ("UU", "VV", "Briggs weight factor")
    for axis, coord, size in ((1, ds.U, padded[1]), (2, ds.V, padded[0])):
        assert abs(hdr[f"CDELT{axis}"]) == pytest.approx(1 / (size * np.deg2rad(1e-3)))
        pixels = np.arange(coord.size) + 1
        assert_allclose(coord, hdr[f"CRVAL{axis}"] + (pixels - hdr[f"CRPIX{axis}"]) * hdr[f"CDELT{axis}"])
    image_hdr = fits.getheader(tmp_path / "cube.band0001.fits")
    assert image_hdr["CTYPE1"] == "RA---SIN"
    # u is conjugate to l, so it runs the same way as the image's RA axis
    assert np.sign(hdr["CDELT1"]) == np.sign(image_hdr["CDELT1"])
