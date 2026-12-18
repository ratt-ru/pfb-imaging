"""Select visibility data, build reusable scratch data and grid weighted images."""

import gc
import importlib.util
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import psutil
import ray
import xarray as xr
import zarr
from ducc0.misc import resize_thread_pool
from meerkat_beams.utils import BeamWizard
from pfb_model_spec.utils.degrid import model_geometry, model_sampling, render_model_region
from pfb_model_spec.utils.spec import open_mds
from rarg_python_patterns.multiton import Multiton
from scipy.constants import c as lightspeed

from pfb_imaging import init_ray, pfb_version, set_envs, set_numba_threads, setup_ray_worker, thread_env
from pfb_imaging.operators.gridder import grid_partition, wgridder_conventions
from pfb_imaging.utils import logging as pfb_logging
from pfb_imaging.utils.baselines import (
    GROUP_LABELS,
    check_group_telescope,
    node_baseline_groups,
    preflight_baseline_groups,
    resolve_group_beam_cache,
)
from pfb_imaging.utils.beam import (
    BEAM_DISH_DIAMETER,
    beam_frequency_ranges,
    beam_grid,
    beam_wizard_options,
    detect_beam_band,
)
from pfb_imaging.utils.coordinates import parse_sky_coords, radec_barycentre, radec_to_lm, target_offset
from pfb_imaging.utils.degrid import check_stokes_subset, flux_scale_warning
from pfb_imaging.utils.fits import rdt2fits, save_fits, set_wcs, stokes_axis_warning
from pfb_imaging.utils.gains import gain_arithmetic_warning, node_gain_grid, resolve_gain_terms
from pfb_imaging.utils.gaussian import fitcleanbeam
from pfb_imaging.utils.grid import check_gridder_epsilon, set_image_size
from pfb_imaging.utils.l2reweight import l2_config
from pfb_imaging.utils.memplan import (
    GIB,
    P1_THREADS,
    available_cpus,
    available_memory,
    pass1_task_bytes,
    pass2_image_bytes,
    plan_pass,
)
from pfb_imaging.utils.memprof import PhaseClock, dump_timeline, format_memory, profile_env, profile_task, task_memory
from pfb_imaging.utils.msv4 import (
    VisibilityColumns,
    baseline_dimension,
    get_engine,
    ignore_xarray_ms_warnings,
    imaging_basis,
    load_detached,
    parse_data_column,
    resolve_ms_column,
    select_vis_nodes,
    wrapped_angle_diff,
)
from pfb_imaging.utils.naming import glob_uris, set_output_names, uri_and_fs
from pfb_imaging.utils.stokes2vis import needed_variables, partition_beam, safe_stokes_vis
from pfb_imaging.utils.uvw import choose_uvw_plan, log_uvw_plans, same_phase_centre, validate_uvw_engine
from pfb_imaging.utils.weighting import DENSITIES, SPARSE_COUNTS_VARS, UVSelection, briggs_floor, write_group_counts

ignore_xarray_ms_warnings()


log = pfb_logging.get_logger("IMAGER")


def _partition_fits(
    fits_dir, out_name, pid, field_name, baseline_group, prod, meta, freq_out, cell_rad, do_psf, do_beam, stokes=None
):
    """Write one partition's sanity-check FITS (dirty [+residual] [+psf] [+beam]).

    Runs inside the pass-2 worker while the partition products are in memory;
    per-partition DIRTY/RESIDUAL/PSF are wsum-normalised, the beam is written as
    stored (effective response B/n, wiki D22). The residual exists under
    ``--transfer-model-from``: each partition's own misfit to the band model,
    so a partition that calibrated worse than its siblings stands out.
    """
    field = str(field_name).replace(" ", "_").replace("/", "-")
    cell_deg = np.rad2deg(cell_rad)
    ncorr = prod["DIRTY"].shape[0]

    def mk_hdr(nx_, ny_, unit):
        return set_wcs(
            cell_deg,
            cell_deg,
            nx_,
            ny_,
            (meta["ra"], meta["dec"]),
            np.atleast_1d(freq_out),
            unit=unit,
            ms_time=meta["time_out"],
            time_is_unix=True,
            l0=meta.get("l0", 0.0),
            m0=meta.get("m0", 0.0),
            ncorr=ncorr,
            stokes=stokes,
        )

    # the group suffix is conditional: with grouping off there is one partition
    # per field and today's filenames must not change
    bg = "" if str(baseline_group) == "all" else f"_{baseline_group}"
    stem = f"{fits_dir}/{{var}}_{out_name}_part{pid:04d}_{field}{bg}.fits"
    wsum = prod["WSUM"][:, None, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        dirty = np.where(wsum > 0, prod["DIRTY"] / wsum, 0.0)
    ny_im, nx_im = prod["DIRTY"].shape[1:]
    save_fits(dirty, stem.format(var="dirty"), mk_hdr(nx_im, ny_im, "Jy/beam"), yx_order=True)
    if "RESIDUAL" in prod:
        with np.errstate(invalid="ignore", divide="ignore"):
            residual = np.where(wsum > 0, prod["RESIDUAL"] / wsum, 0.0)
        save_fits(residual, stem.format(var="residual"), mk_hdr(nx_im, ny_im, "Jy/beam"), yx_order=True)
    if do_psf:
        with np.errstate(invalid="ignore", divide="ignore"):
            psf = np.where(wsum > 0, prod["PSF"] / wsum, 0.0)
        ny_psf_, nx_psf_ = prod["PSF"].shape[1:]
        save_fits(psf, stem.format(var="psf"), mk_hdr(nx_psf_, ny_psf_, "Jy/beam"), yx_order=True)
    if do_beam:
        hdr = mk_hdr(nx_im, ny_im, "")
        hdr["BEAMINCN"] = (True, "beam includes the wgridder n-term (D22)")
        save_fits(prod["BEAM"], stem.format(var="beam"), hdr, yx_order=True)


def _write_partition(ds, store, group, slab_bytes=256 * 2**20):
    """Write one partition node into the ``.dt`` store, a row slab at a time.

    zarr encodes every chunk of a ``to_zarr`` call before an fsspec store
    writes any of them, so one call holds encoded copies of everything it
    writes -- 7.4 GiB at the pass-2 peak of a 5120^2 UHF run, for the
    vis-space variables (#339). The first call writes the non-row variables
    and the first slab of rows; the rest are appended along ``row``, so the
    transient is about one slab. The stored arrays are identical either way.

    Args:
        ds: the partition Dataset (vis-space variables on ``row``).
        store: the ``.dt`` store URL.
        group: the node path, ``band####_time####/part####``.
        slab_bytes: target size of the row variables written per call.
    """
    nrow = ds.sizes.get("row", 0)
    row_vars = [v for v in ds.data_vars if "row" in ds[v].dims]
    row_bytes = sum(ds[v].nbytes for v in row_vars) / max(nrow, 1)
    step = max(1, int(slab_bytes // max(row_bytes, 1)))
    # consolidated=False: each pass-2 worker owns a distinct image_name node,
    # but they share the store root; the driver consolidates once at the end
    ds.isel(row=slice(0, step)).to_zarr(store, group=group, mode="a", consolidated=False)
    for start in range(step, nrow, step):
        slab = ds[row_vars].isel(row=slice(start, start + step))
        slab.to_zarr(store, group=group, mode="a", append_dim="row", consolidated=False)


def effective_robustness(robustness: float | None) -> float | None:
    """Map the CLI's robustness onto the imager's: ``> 2`` is natural (``None``).

    Args:
        robustness: Requested Briggs parameter, or ``None`` for natural weights.

    Returns:
        The Briggs parameter to use, or ``None`` to skip computing uv counts.
    """
    if robustness is not None and robustness > 2:
        return None
    return robustness


def _load_piece(node, *, with_noise_sigma: bool = False):
    """Load one scratch piece into memory, minus its sparse COUNTS.

    COUNTS is only consumed by the driver's weight reduction, which has
    already happened. Loaded
    detached from the open scratch tree (see ``load_detached``), or every piece
    would stay reachable from it -- through its concat, past ``del plist`` and
    into the worker's next task.

    Args:
        node: the piece's node in the scratch DataTree.
        with_noise_sigma: Load propagated Stokes noise sigma for L2 reweighting.

    Returns:
        The piece as an in-memory Dataset.
    """
    omit = SPARSE_COUNTS_VARS if with_noise_sigma else (*SPARSE_COUNTS_VARS, "NOISE_SIGMA")
    return load_detached(node.ds.drop_vars(omit, errors="ignore"))


def _load_transfer_model(path: str) -> xr.Dataset:
    """Open and load a `--transfer-model-from` `.mds`. Module level so a `Multiton` can pickle it.

    Args:
        path: Absolute path to the `.mds`.

    Returns:
        The in-memory model Dataset.
    """
    return open_mds(path).load()


def _transfer_planes(model_stokes: list[str], corr: list[str]) -> list[int]:
    """Indices of the model's Stokes planes, in the band's `corr` order (#309).

    Args:
        model_stokes: The `.mds` `stokes` coord labels.
        corr: The band's Stokes labels.

    Returns:
        One index into `model_stokes` per entry of `corr`.

    Raises:
        ValueError: If a band Stokes is missing from the model (the driver
            refuses this upfront).
    """
    return [list(model_stokes).index(str(c)) for c in corr]


def _sampling_bounds(infos: list[dict], band_lo: float, band_hi: float) -> dict:
    """Channel extent and integration-edge time extent of one output image (#327).

    Stored on the band node so `deconv` can hand them to the `.mds`, where
    `degrid` derives its chunking from them. The band edges are the outer
    channel edges of the channels assigned to the band (flagged or not), not
    the equal-width nominal edges used to assign them: those disagree whenever
    the bands do not divide the channels evenly, and degrid must place its
    chunks on the band's real channels to reproduce deconv's forward model (D59).

    Args:
        infos: The image's per-scratch-node summaries (`time_lo`, `time_hi`: the
            outermost integration edges).
        band_lo: Lower channel edge of the band in Hz.
        band_hi: Upper channel edge of the band in Hz.

    Returns:
        `{"freq_bounds": [lo, hi], "time_bounds": [lo, hi]}`.
    """
    return {
        "freq_bounds": [float(band_lo), float(band_hi)],
        "time_bounds": [min(i["time_lo"] for i in infos), max(i["time_hi"] for i in infos)],
    }


def check_transfer_geometry(model_ds, *, grid_radec) -> None:
    """Refuse a transfer model the pass-2 render cannot place correctly (#309).

    Any cell size and image size are fine: the render remaps the model onto this
    run's grid conserving flux, refining or coarsening (landmanbester/pfb-model-spec#32, D52).

    Args:
        model_ds: The opened `--transfer-model-from` `.mds`.
        grid_radec: This run's tangent point `(ra, dec)` in radians.

    Raises:
        ValueError: If the tangent points differ (in-plane offsets are handled
            by x0/y0, a different tangent point needs reprojection).
    """
    model_radec = np.array([float(model_ds.attrs["ra"]), float(model_ds.attrs["dec"])])
    sep = wrapped_angle_diff(np.asarray(grid_radec, dtype=np.float64), model_radec)
    if np.any(sep > 1e-9):
        raise ValueError(
            f"Tangent point mismatch: this run is centred on (ra, dec) = {np.rad2deg(grid_radec)} deg, "
            f"the transfer model on {np.rad2deg(model_radec)} deg. Transferring a model to a different "
            "tangent point needs reprojection, which is not supported."
        )


def transfer_freq_coverage(model_ds) -> tuple[float, float, bool]:
    """The frequency range a transfer model's fit covers (#309, D52).

    Args:
        model_ds: The opened `--transfer-model-from` `.mds`.

    Returns:
        `(lo, hi, from_bounds)` in Hz: the extent of `freq_bounds` when the model
        records them, else of its fitted `freqs` (D50).
    """
    fb = model_sampling(model_ds)["freq_bounds"]
    if fb is not None:
        return float(fb.min()), float(fb.max()), True
    return float(model_ds.freqs.min()), float(model_ds.freqs.max()), False


def transfer_coverage_warning(freqs_out, coverage: tuple[float, float, bool]) -> str | None:
    """Warn when pass 2 rendered the model outside its fitted range (#309, D52).

    Checked against the effective frequencies the model was actually rendered
    at, which are known only after pass 2 (D28): the nominal band centres differ
    from them, and a model from a run with identical settings was fitted at
    exactly these frequencies.

    Args:
        freqs_out: The bands' effective frequencies in Hz.
        coverage: `transfer_freq_coverage` of the model.

    Returns:
        The message, or `None` when every frequency lies inside the coverage.
    """
    lo, hi, from_bounds = coverage
    freqs_out = np.sort(np.asarray(freqs_out, dtype=np.float64))
    # relative slack for float round-off in a recomputed effective frequency
    tol = 1e-9 * hi
    outside = freqs_out[(freqs_out < lo - tol) | (freqs_out > hi + tol)]
    if not outside.size:
        return None
    source = "its freq_bounds" if from_bounds else "its fitted frequencies; it records no freq_bounds"
    return (
        f"The transfer model was rendered at {', '.join(f'{f / 1e6:.3f}' for f in outside)} MHz, outside the "
        f"{lo / 1e6:.3f}-{hi / 1e6:.3f} MHz it covers ({source}); its frequency fit was extrapolated there."
    )


def effective_frequency(pieces, freq_nominal):
    """An output image's effective frequency, from its pieces, before pass 2 (wiki D28).

    The imaging-wsum-weighted mean of the pieces' own effective frequencies:
    the image is a sum of imaging-weighted visibilities, so to first order in
    the spectrum a source appears at this frequency, and it is the one the
    transferred model is rendered at. Partition frequencies and beams are
    reduced on the same weights (``_concat_pieces``), and so is the band level
    in pass 2, which recomputes this from its gridded ``WSUM`` and refuses a
    disagreement.

    Args:
        pieces: ``(wsum_img, freq_out)`` per piece of the image.
        freq_nominal: Fallback when the image carries no weight.

    Returns:
        The effective frequency in Hz.
    """
    w = np.array([p[0] for p in pieces], dtype=np.float64)
    f = np.array([p[1] for p in pieces], dtype=np.float64)
    den = float(w.sum())
    return float((w * f).sum() / den) if den > 0 else float(freq_nominal)


def _concat_pieces(plist):
    """Reduce a partition's scratch pieces to a single Dataset.

    Rows are concatenated; the field-centred BEAM_SMALL and the effective
    frequency are combined as ``wsum_img``-weighted means, the pieces'
    imaging-weight sums the driver predicted before pass 2
    (``weighting.piece_imaging_wsum``). Pieces of a partition can differ in
    both -- BeamWizard evaluates the beam at the piece's own timestamps, and
    post-#296 at its own effective frequency -- so taking piece 0's beam, as
    this used to, silently discarded every other piece (wiki D28). The caller
    places the mean on the image grid once (``partition_beam``); placement is
    linear, so that equals averaging the placed beams (#365). The weights are
    the imaging ones, the same basis as the band-level reduction in pass 2,
    because those are what each piece contributes to the gridded image.

    Args:
        plist: scratch-piece Datasets of one partition, all sharing a FREQ axis.

    Returns:
        The merged partition Dataset, carrying the weighted ``freq_out`` and
        the summed ``wsum_img`` in its attrs. A single-piece list is returned
        unchanged.
    """
    if len(plist) == 1:
        return plist[0]

    # rows are only concatenatable when they share the freq axis (same
    # spw + band channel-chunk); guard the invariant before concat
    f0 = plist[0].FREQ.values
    for p in plist[1:]:
        assert np.array_equal(p.FREQ.values, f0), "concat group has mismatched FREQ; cannot concatenate rows"

    # the small beams share one field-centred grid by construction (the wizard's
    # cube axes, or katbeam's run-wide Nyquist grid); averaging them before the
    # one placement in pass 2 is exact only on a shared grid
    has_beam = "BEAM_SMALL" in plist[0]
    if has_beam:
        lb, mb = plist[0].l_beam.values, plist[0].m_beam.values
        for p in plist[1:]:
            assert np.array_equal(p.l_beam.values, lb) and np.array_equal(p.m_beam.values, mb), (
                "concat group has mismatched beam grids; cannot average BEAM_SMALL"
            )

    w = np.array([float(p.attrs["wsum_img"]) for p in plist], dtype=np.float64)
    wsum_img = float(w.sum())
    beam = None
    if wsum_img > 0:
        freqs = np.array([float(p.attrs["freq_out"]) for p in plist], dtype=np.float64)
        freq_out = float((w * freqs).sum() / wsum_img)
        if has_beam:
            # accumulate rather than stack: one buffer, not npiece of them
            beam = np.zeros(plist[0].BEAM_SMALL.shape, dtype=np.float64)
            for wi, p in zip(w, plist):
                beam += wi * p.BEAM_SMALL.values
            beam /= wsum_img
    else:
        freq_out = float(plist[0].attrs["freq_out"])
        if has_beam:
            beam = plist[0].BEAM_SMALL.values

    rowvars = ["VIS", "WEIGHT", "MASK", "UVW"]
    if "NOISE_SIGMA" in plist[0]:
        rowvars.append("NOISE_SIGMA")
    cat = xr.concat([p[rowvars] for p in plist], dim="row", coords="minimal", compat="override")
    part = plist[0].drop_vars(rowvars)
    for v in rowvars:
        part[v] = cat[v]
    del cat
    if has_beam:
        part["BEAM_SMALL"] = (part.BEAM_SMALL.dims, beam.astype(part.BEAM_SMALL.dtype))
    part.attrs["freq_out"] = freq_out
    part.attrs["wsum_img"] = wsum_img
    # Re(B) diagnostic (wiki D46): report the WORST piece, not piece 0's, which
    # is what `part = plist[0].drop_vars(...)` would otherwise leave here.
    part.attrs["beam_imre_ratio"] = max(float(p.attrs.get("beam_imre_ratio", 0.0)) for p in plist)
    return part


def _check_prediction(what, where, got, predicted, rtol):
    """Refuse a pass-2 product that disagrees with the driver's pre-pass-2 reduction.

    Raises:
        RuntimeError: If ``got`` and ``predicted`` differ by more than ``rtol``.
    """
    if not np.isclose(got, predicted, rtol=rtol, atol=0.0):
        raise RuntimeError(
            f"{what} of {where}: gridded {got!r} but predicted {predicted!r} before pass 2 "
            f"(wiki D28: the counts reduction and pass 2 must agree)"
        )


@ray.remote
def _grid_image(*args, **kwargs):
    """Ray entry point for :func:`_grid_image_body` (opt-in profiling, see memprof)."""
    set_numba_threads(kwargs.get("nthreads", 1))
    with profile_task("grid_image") as clock:
        try:
            res = _grid_image_body(*args, **kwargs)
        finally:
            # also on failure: loaded xarray objects sit in reference cycles (see safe_stokes_vis)
            gc.collect()
    res["mem"].update(clock)
    return res


def _grid_image_body(
    scratch_store,
    dt_store,
    src_names,
    out_name,
    counts_group,
    nx,
    ny,
    nx_psf,
    ny_psf,
    cell_rad,
    freq_nominal,
    meta,
    robustness=None,
    weight_density="counts",
    counts_nx=None,
    counts_ny=None,
    counts_cell=None,
    nthreads=1,
    epsilon=1e-5,
    do_wgridding=True,
    double_accum=True,
    do_psf=True,
    part_fits_dir=None,
    part_fits_beam=True,
    transfer_model=None,
    transfer_path=None,
    l2=None,
    l2_group=None,
):
    """Pass-2 worker for one output image.

    Groups the image's fine scratch pieces into partitions ``(msid, field, spw,
    baseline_group)`` and processes them one at a time: loads a partition's
    pieces, concatenates scans along ``row``, grids it with
    :func:`grid_partition`, sums the image-space products into the band node, and
    writes the band node + ``part####`` children into the ``.dt`` store. Returns a
    light summary (``timeid``/``wsum``/telemetry); the band PSF goes to the ``.dt``
    only -- returning it would put an image per task in the Ray object store.

    ``transfer_model`` is a ``Multiton`` over ``_load_transfer_model``, or ``None``;
    ``transfer_path`` is its path, recorded on the band node. With a model, the
    band node also gets ``MODEL``/``RESIDUAL``/``BRESIDUAL`` (#309).

    ``l2`` (an ``l2reweight.L2Config``, needs ``transfer_model``) reweights the
    imaging weights by their residuals, measured against the weights the model
    was fitted with (#432, D72). ``l2_group`` is the scratch node of the density
    grid that fit weighting is rebuilt from, or ``None`` when it is this run's own
    grid (or the fit was natural). The predicted imaging wsum and frequency are
    checked on the weights before tau, and the stored ``freq_out`` is the one the
    reweighted data were gridded at.
    """
    resize_thread_pool(nthreads)
    # cache=False: otherwise the counts read below is memoised on the tree,
    # which outlives the task in a reference cycle until the next gc (#339).
    # Pieces are detached from the tree by _load_piece for the same reason.
    dt = xr.open_datatree(scratch_store, engine="zarr", chunks=None, cache=False)
    # partition key -> its pieces' node paths, from the pieces' attrs alone: a
    # piece is loaded only when its partition is gridded, so the task holds one
    # partition's visibilities at a time, not the whole image's
    groups = {}
    # each partition's imaging wsum as the driver predicted it (write_group_counts)
    wsum_pred = {}
    for sn in src_names:
        for cname, child in dt[sn].children.items():
            a = child.ds.attrs  # lazy: nothing is read
            key = (a["msid"], a["field_name"], a["spw_name"], a["baseline_group"])
            path = f"{sn}/{cname}"
            groups.setdefault(key, []).append(path)
            wsum_pred[key] = wsum_pred.get(key, 0.0) + meta["wsum_img"][path]

    # the applied (filtered, box-summed) group counts, written once by the driver
    # (write_group_counts); grid_partition copies before use
    counts = dt[counts_group].ds.DENSITY.values if robustness is not None else None

    # a lazy piece, for the correlations and the dtype: reading nothing else
    first = dt[next(iter(groups.values()))[0]].ds
    corr = first.corr.values
    ncorr = corr.size
    bpar = ["BMAJ", "BMIN", "BPA"]
    # The whole tree carries the requested --precision: pass 1 stamped it on the
    # scratch pieces, grid_partition's ducc buffers follow the vis dtype (ducc
    # templates every array on one type), and the accumulation below must not
    # upcast it back to f8 (--double-accum is a wgridder-internal control only).
    real_type = np.empty(0, dtype=first.VIS.dtype).real.dtype
    del first
    model = None
    if transfer_model is not None:
        # Render at the image's effective frequency, which the driver predicted
        # from the counts before pass 2 (D28): the residual is then formed per
        # partition while its visibilities are in memory (#309, #365).
        model_ds = transfer_model.instance  # one load per worker process
        _, _, _, x0, y0 = wgridder_conventions(meta.get("l0", 0.0), meta.get("m0", 0.0))
        rendered = render_model_region(
            model_ds,
            time=meta["time_out"],
            freq_out=float(meta["freq_out"]),
            nx=nx,
            ny=ny,
            cell_rad=cell_rad,
            x0=x0,
            y0=y0,
            # flux-conserving remap onto this grid, refining or coarsening (D52)
            kernel="box",
        )
        planes = _transfer_planes([str(s) for s in model_ds.stokes.values], [str(c) for c in corr])
        model = np.ascontiguousarray(rendered[planes], dtype=real_type)
        del rendered, model_ds
    dirty_sum = np.zeros((ncorr, ny, nx), dtype=real_type)
    residual_sum = np.zeros((ncorr, ny, nx), dtype=real_type) if model is not None else None
    bresidual_sum = np.zeros((ncorr, ny, nx), dtype=real_type) if model is not None else None
    psf_sum = np.zeros((ncorr, ny_psf, nx_psf), dtype=real_type) if do_psf else None
    beam_sum = np.zeros((ncorr, ny, nx), dtype=real_type)
    bdirty_sum = np.zeros((ncorr, ny, nx), dtype=real_type)
    wsum_sum = np.zeros(ncorr, dtype=real_type)
    # float64 copy for the frequency check alone: summed over hundreds of
    # partitions in float32 it drifts to within a factor of 2 of the 1e-6 rtol
    wsum_check = np.zeros(ncorr, dtype=np.float64)
    # worst Re(B) approximation error over this image's partitions (wiki D46)
    beam_imre_max = 0.0
    # float64 regardless of --precision: the tree may be single-precision
    # (wiki D27) and float32 resolves 1e9 Hz only to ~64 Hz
    freq_sum = np.zeros(ncorr, dtype=np.float64)
    # the same reduction over the weights before tau, which the driver predicted (D72)
    freq_pre = np.zeros(ncorr, dtype=np.float64)
    wsum_pre_check = np.zeros(ncorr, dtype=np.float64)

    # the model's fit weighting, rebuilt on this run's counts grid (D72): from its
    # own density grid, or this run's when it summed the same thing. Only when the
    # robustness matches too are the fit's weights this run's imaging weights
    l2_density, l2_floor = None, None
    if l2 is not None and l2.fit_robustness is not None:
        if l2_group is not None:
            l2_density = dt[l2_group].ds.DENSITY.values
        elif l2.fit_robustness != robustness:
            l2_density = counts
        l2_floor = briggs_floor(counts if l2_density is None else l2_density, l2.fit_robustness)

    for pid, key in enumerate(list(sorted(groups))):
        plist = []
        for path in groups.pop(key):
            piece = _load_piece(dt[path], with_noise_sigma=l2 is not None)
            piece.attrs["wsum_img"] = meta["wsum_img"][path]
            plist.append(piece)
        # for a one-piece partition _concat_pieces returns the piece itself
        del piece
        part = _concat_pieces(plist)
        # release the pre-concat originals before gridding (concat copied them)
        del plist
        # place the partition's (mean) field-centred beam on the image grid once,
        # at the offset the partition is gridded with, and fold in 1/n (D22, #365)
        beam = partition_beam(
            part,
            np.array([meta["ra"], meta["dec"]]),
            cell_rad,
            nx,
            ny,
            l0=meta.get("l0", 0.0),
            m0=meta.get("m0", 0.0),
            dtype=real_type,
            nthreads=nthreads,
        )
        part = part.drop_vars(["BEAM_SMALL", "l_beam", "m_beam"], errors="ignore").assign(
            BEAM=(("corr", "y", "x"), beam)
        )
        del beam

        prod = grid_partition(
            part,
            counts,
            nx,
            ny,
            nx_psf,
            ny_psf,
            cell_rad,
            robustness=robustness,
            counts_nx=counts_nx,
            counts_ny=counts_ny,
            counts_cell=counts_cell,
            l0=meta.get("l0", 0.0),
            m0=meta.get("m0", 0.0),
            nthreads=nthreads,
            epsilon=epsilon,
            do_wgridding=do_wgridding,
            double_accum=double_accum,
            do_psf=do_psf,
            # part is this task's own concat (or loaded piece), and only the
            # imaging weights are stored: reuse its WEIGHT buffer (#339)
            overwrite_weight=True,
            model=model,
            l2=l2,
            l2_density=l2_density,
            l2_floor=l2_floor,
        )
        # the weights before tau are still what the driver predicted (D65); under L2
        # tau then moves them, and the partition's frequency by its own shift (D72)
        wsum_pre = prod["WSUM_PRE"] if l2 is not None else prod["WSUM"]
        # before anything is written, so a failed prediction leaves no partial node
        _check_prediction("imaging wsum", key, float(wsum_pre.astype(np.float64).sum()), wsum_pred[key], 1e-4)
        part_freq = float(part.attrs["freq_out"]) + (prod["FREQ_SHIFT"] if l2 is not None else 0.0)

        part_vars = {
            "VIS": (("corr", "row", "chan"), part.VIS.values),
            "WEIGHT": (("corr", "row", "chan"), prod["WEIGHT"]),
            "MASK": (("row", "chan"), part.MASK.values),
            "UVW": (("row", "three"), part.UVW.values),
            "FREQ": (("chan",), part.FREQ.values),
            "BEAM": (("corr", "y", "x"), prod["BEAM"]),
        }
        part_coords = {"corr": corr}
        # what the reweighting did: the share of each Stokes' samples it suppressed
        part_l2_attrs = {"l2_down": prod["L2_DOWN"].tolist()} if l2 is not None else {}
        if do_psf:
            part_vars["PSF"] = (("corr", "y_psf", "x_psf"), prod["PSF"])
            part_vars["PSFHAT"] = (("corr", "y_psf", "xo2"), prod["PSFHAT"])
            part_vars["PSFPARSN"] = (("corr", "bpar"), prod["PSFPARSN"])
            part_coords["bpar"] = bpar
        part_out = xr.Dataset(
            part_vars,
            coords=part_coords,
            attrs={
                "msid": int(key[0]),
                "field_name": key[1],
                "spw_name": key[2],
                "baseline_group": key[3],
                "freq_out": part_freq,
                "ra": meta["ra"],
                "dec": meta["dec"],
                "ra0": float(part.attrs.get("ra0", meta["ra"])),
                "dec0": float(part.attrs.get("dec0", meta["dec"])),
                "l0": meta.get("l0", 0.0),
                "m0": meta.get("m0", 0.0),
                # stored BEAM = effective image-plane response B/n (D22)
                "beam_includes_n": True,
                # max|Im|/max|Re| of the evaluated beam; non-zero only for the
                # MPM cross group, where the stored BEAM is Re(B) (wiki D46)
                "beam_imre_ratio": float(part.attrs.get("beam_imre_ratio", 0.0)),
                "wsum": prod["WSUM"].tolist(),
                **part_l2_attrs,
            },
        )
        _write_partition(part_out, dt_store, f"{out_name}/part{pid:04d}")
        beam_imre_max = max(beam_imre_max, float(part.attrs.get("beam_imre_ratio", 0.0)))

        if part_fits_dir is not None:
            _partition_fits(
                part_fits_dir,
                out_name,
                pid,
                key[1],
                key[3],
                prod,
                meta,
                part_freq,
                cell_rad,
                do_psf=do_psf,
                do_beam=part_fits_beam,
                stokes=corr,
            )

        dirty_sum += prod["DIRTY"]
        beam_sum += prod["WSUM"][:, None, None] * prod["BEAM"]
        # exact beam-attenuated dirty sum_p B_p * dirty_p: the model-free term
        # of the deconv gradient (D23), not derivable from the summed DIRTY
        # when partitions carry distinct beams
        bdirty_sum += prod["BEAM"] * prod["DIRTY"]
        if model is not None:
            residual_sum += prod["RESIDUAL"]
            # the outer per-partition beam of the gradient residual (D23)
            bresidual_sum += prod["BEAM"] * prod["RESIDUAL"]
        if do_psf:
            psf_sum += prod["PSF"]
        wsum_sum += prod["WSUM"]
        wsum_check += prod["WSUM"]
        freq_sum += prod["WSUM"].astype(np.float64) * part_freq
        freq_pre += wsum_pre.astype(np.float64) * float(part.attrs["freq_out"])
        wsum_pre_check += wsum_pre.astype(np.float64)
        # Release this partition before the next one loads, and the last one before
        # the band products are assembled (#339). part_vars and part_out hold the
        # same VIS/WEIGHT/MASK/UVW buffers as part; prod holds its image products,
        # which would otherwise live on through the next partition's gridding.
        # The collect: loaded xarray objects sit in reference cycles (see safe_stokes_vis).
        del part, part_vars, part_out, prod
        gc.collect()

    # Level-2 reduction: the band product is the wsum-weighted sum of its
    # partitions, so its effective frequency is the wsum-weighted mean of the
    # partition frequencies -- the identical reduction beam_sum uses below.
    # These are the imaging prod["WSUM"], the same basis _concat_pieces uses
    # one level down, so the whole reduction is the imaging-weighted mean over
    # pieces (wiki D28). Reduced with corr-summed weights and stored scalar, as
    # dt2fits already does for freq_mfs.
    wsum_tot = float(wsum_check.sum())
    freq_gridded = float(freq_sum.sum() / wsum_tot) if wsum_tot > 0 else float(freq_nominal)
    # the driver's value is the one the model was rendered at; this pins that it
    # is the same reduction (to the --precision rounding of WSUM)
    freq_eff = float(meta["freq_out"])
    wsum_pre_tot = float(wsum_pre_check.sum())
    freq_pre_eff = float(freq_pre.sum() / wsum_pre_tot) if wsum_pre_tot > 0 else float(freq_nominal)
    _check_prediction("effective frequency", out_name, freq_pre_eff, freq_eff, 1e-6)
    l2_attrs = {}
    if l2 is not None:
        # the model was rendered at the prediction, before tau existed; the band
        # reports the frequency it was actually gridded at (D72)
        l2_attrs = {
            "model_freq": freq_eff,
            "l2_reweight_dof": l2.dof,
            "l2_fit_weighting": l2.fit_weighting,
            "l2_fit_robustness": l2.fit_robustness,
            "l2_fit_density": l2.fit_density if l2.fit_robustness is not None else None,
        }
        freq_eff = freq_gridded
    band_attrs = {
        "bandid": meta["bandid"],
        "timeid": meta["timeid"],
        "freq_out": freq_eff,
        "freq_nominal": float(freq_nominal),
        "time_out": meta["time_out"],
        "freq_bounds": meta.get("freq_bounds"),
        "time_bounds": meta.get("time_bounds"),
        "ra": meta["ra"],
        "dec": meta["dec"],
        "l0": meta.get("l0", 0.0),
        "m0": meta.get("m0", 0.0),
        "cell_rad": cell_rad,
        "robustness": robustness,
        # what the Briggs density summed (#432); only meaningful when robust
        "weight_density": weight_density if robustness is not None else None,
        "niters": 0,
        **l2_attrs,
    }
    band_attrs = {k: v for k, v in band_attrs.items() if v is not None}
    # band-level BEAM: wsum-weighted mean of the partition beams -- the
    # linear-mosaic response (still the effective B/n of wiki D22).
    # RESIDUAL/BRESIDUAL are only computed here with --transfer-model-from
    # (deconv falls back to DIRTY/BDIRTY otherwise).
    with np.errstate(invalid="ignore", divide="ignore"):
        beam_avg = np.where(wsum_sum[:, None, None] > 0, beam_sum / wsum_sum[:, None, None], 0.0)
    band_vars = {
        "DIRTY": (("corr", "y", "x"), dirty_sum),
        "BDIRTY": (("corr", "y", "x"), bdirty_sum),
        "BEAM": (("corr", "y", "x"), beam_avg),
        "WSUM": (("corr",), wsum_sum),
    }
    band_coords = {"corr": corr}
    if do_psf:
        band_vars["PSF"] = (("corr", "y_psf", "x_psf"), psf_sum)
        band_vars["PSFPARSN"] = (
            ("corr", "bpar"),
            # fitcleanbeam returns python floats; keep the tree at --precision
            np.array(fitcleanbeam(psf_sum / wsum_sum[:, None, None], yx_order=True), dtype=real_type),
        )
        band_coords["bpar"] = bpar
    if model is not None:
        band_vars["MODEL"] = (("corr", "y", "x"), model)
        band_vars["RESIDUAL"] = (("corr", "y", "x"), residual_sum)
        band_vars["BRESIDUAL"] = (("corr", "y", "x"), bresidual_sum)
        band_attrs_extra = {"transferred_from": transfer_path}
    else:
        band_attrs_extra = {}
    band_ds = xr.Dataset(
        band_vars,
        coords=band_coords,
        attrs={**band_attrs, **band_attrs_extra},
    )
    band_ds.to_zarr(dt_store, group=out_name, mode="a", consolidated=False)

    # break the reference cycles holding the loaded pieces so a reused Ray
    # worker doesn't accumulate them across tasks (see safe_stokes_vis)
    dt.close()
    del groups, dt
    gc.collect()

    # post-gc memory telemetry (see safe_stokes_vis for interpretation)
    mem = task_memory()
    return {
        "timeid": meta["timeid"],
        "freq_out": freq_eff,
        "wsum": wsum_sum,
        "mem": mem,
        "beam_imre_ratio": beam_imre_max,
    }


def scan_ms(
    ms,
    *,
    partition_columns,
    data_group,
    field_names,
    spw_names,
    scan_names,
    freq_min,
    freq_max,
    check_telescope,
    quack: int = 0,
    phase_dir,
    channels_per_image,
    columns=("FLAG",),
    visibility_columns: VisibilityColumns | None = None,
):
    """Read what set-up needs from the MSs: the extent of the data and the bands.

    This is the expensive part of set-up (it loads every selected node's UVW),
    and what a reused scratch skips: ``derived`` is stored in its record.

    Args:
        ms: Measurement set paths or URLs, in dispatch order.
        partition_columns: Columns used to partition each measurement set.
        data_group: Visibility data group within each node.
        field_names: Field selection, or ``None`` for all fields.
        spw_names: Spectral window selection, or ``None`` for all windows.
        scan_names: Scan selection, or ``None`` for all scans.
        freq_min: Inclusive lower channel frequency in Hz.
        freq_max: Inclusive upper channel frequency in Hz.
        check_telescope: Check that the telescope supports baseline grouping.
        quack: Distinct timestamps to discard from each end of a scan.
        phase_dir: Explicit mosaic tangent point. Multiple field centres
            otherwise use their barycentre.
        channels_per_image: Channels per output band. Zero, -1 or ``None``
            uses the number of distinct frequency grids as the band count.
        columns: Additional columns required in every selected node.
        visibility_columns: Optional visibility expression and uncertainty
            columns to validate against the selected data group.

    Returns:
        ``(derived, selected, all_freqs, vis_col, wgt_col)``: ``derived`` is
        JSON-serialisable (``max_blength``, ``max_uvw``, ``max_freq``,
        ``min_chan_width``, ``band_centres``, ``field_centres``, ``radec_new``,
        ``times``); ``selected`` caches each node for the pass-1 dispatch;
        ``all_freqs`` every selected channel (the wizards' frequency check). The last two entries
        name the first group's data and weight columns.
    """
    all_freqs = []
    all_chan_widths = []
    max_blength = 0.0
    # 3D: bounds |uv| after any rephasing, which max_blength (uv only) does not
    max_uvw = 0.0
    selected = []  # cached (ims, node, freqs_node, times_node, chan0, field_radec) for the dispatch loop
    for ims, ms_name in enumerate(ms):
        dt_kwargs = get_engine(ms_name, partition_columns)
        if "file://" in ms_name:
            ms_name = ms_name.replace("file://", "")
        # the only open of this MS in the driver: the --baseline-groups telescope
        # check reads the same tree (#365)
        dt = xr.open_datatree(ms_name, **dt_kwargs)
        if check_telescope:
            check_group_telescope(dt, ms_name)
        # Name-based selection, the frequency window and the chan0 offset all
        # come from utils/msv4.select_vis_nodes, shared with degrid so the
        # two front ends cannot drift. It selects channels by matching index
        # rather than by label slice, which is correct for a descending
        # spectral window and gives each node a chan0 on its own axis.
        for sel in select_vis_nodes(
            dt,
            data_group=data_group,
            field_names=field_names,
            spw_names=spw_names,
            scan_names=scan_names,
            freq_min=freq_min,
            freq_max=freq_max,
            quack=quack,
            chronological=True,
        ):
            node = dt[sel.path]
            group = node.ds.attrs["data_groups"][data_group]
            for name in columns:
                if name is not None and (column := resolve_ms_column(name, group)) not in node.ds.data_vars:
                    raise ValueError(
                        f"Column {column!r} missing from {ms_name} node {node.path}; have {sorted(node.ds.data_vars)}"
                    )
            imaging_basis(sel.corr_types)
            if visibility_columns is not None:
                visibility_columns.validate(node.ds, group)
            if quack or sel.time_order is not None:
                node = node.isel(time=sel.time_index())
            # chan0 indexes the *unsliced* node, which is also what the dispatch
            # loop applies its isel to
            ds = node.ds.isel(frequency=slice(sel.chan0, sel.chan0 + sel.nchan))
            freqs_node = ds.frequency.load().values
            all_freqs.append(freqs_node)
            all_chan_widths.append(sel.chan_width)
            # xarray-ms establishes a regular grid over irregular or missing data,
            # inserting nans (xarray reads them as missing data)
            uvw = ds.UVW.load().values
            uvw_mask = np.isnan(uvw).all(axis=-1)
            # this forces a reshape (t, bl, 3) -> (row, 3)
            uvw = uvw[~uvw_mask]
            if uvw.size:
                max_blength = max(max_blength, float(np.sqrt(uvw[:, 0] ** 2 + uvw[:, 1] ** 2).max()))
                max_uvw = max(max_uvw, float(np.linalg.norm(uvw, axis=-1).max()))
            selected.append((ims, node, freqs_node, ds.time.load().values, sel.chan0, sel.field_radec))

    if not selected:
        log.error_and_raise("Selection matched no data", ValueError)

    # resolve the common phase centre (mosaic tangent point): explicit
    # phase_dir wins; multiple distinct field centres default to their
    # barycentre; a single field keeps its own centre (no rephasing)
    field_centres = np.unique(np.array([np.round(fc, 12) for *_, fc in selected]), axis=0)
    if phase_dir is not None:
        radec_new = parse_sky_coords(phase_dir)
        log.info("Rephasing all data to phase_dir")
    elif field_centres.shape[0] > 1:
        radec_new = radec_barycentre(field_centres)
        log.info("Multiple fields selected; rephasing to their barycentre")
    else:
        radec_new = None

    # guard against irregular channel widths
    cw = np.asarray(all_chan_widths)
    cw = cw[np.isfinite(cw)]
    if cw.size == 0:
        log.error_and_raise("No SPW has a usable channel_width", ValueError)
    min_chan_width = float(np.min(cw))
    if channels_per_image in (0, None, -1):
        nband = len(np.unique([f.tobytes() for f in all_freqs]))  # one per spw
    else:
        flat_freqs = np.concatenate(all_freqs)
        nband = int(np.ceil((flat_freqs.max() - flat_freqs.min()) / (min_chan_width * channels_per_image)))
        nband = max(nband, 1)
    all_freqs = np.unique(np.concatenate(all_freqs))
    band_edges = np.linspace(all_freqs.min() - min_chan_width / 2, all_freqs.max() + min_chan_width / 2, nband + 1)
    # Band-edge midpoints. These define which channels belong to which band and
    # nothing else -- the band's reported frequency is the effective (weighted)
    # one reduced in pass 2 (issue #296, wiki D28).
    band_centres = band_edges[:-1] + (band_edges[1] - band_edges[0]) / 2

    # a --target is resolved at the ends and middle of the track: a named body moves
    times = np.concatenate([np.ravel(t) for *_, t, _, _ in selected])
    times = times[np.isfinite(times)]
    derived = {
        "max_blength": max_blength,
        "max_uvw": max_uvw,
        "max_freq": float(all_freqs.max()),
        "min_chan_width": min_chan_width,
        "band_centres": band_centres.tolist(),
        "field_centres": field_centres.tolist(),
        "radec_new": None if radec_new is None else [float(v) for v in radec_new],
        "times": [float(times.min()), float(times.mean()), float(times.max())],
    }
    group = selected[0][1].ds.attrs["data_groups"][data_group]
    return derived, selected, all_freqs, group["correlated_data"], group["weight"]


def settled_free_resources(timeout: float = 10.0, poll: float = 0.1) -> dict:
    """``ray.available_resources()``, once it shows a CPU and some memory free.

    The figure is the GCS's view of the cluster, refreshed asynchronously, so just
    after another run's tasks finish (a second imager call in one session) it can
    still count their claims. It is read again every ``poll`` seconds, up to
    ``timeout``, before a short cluster is believed; the last reading is returned
    either way.

    Args:
        timeout: Seconds to wait for at least one CPU and some memory to show free.
        poll: Seconds between readings.

    Returns:
        The last ``ray.available_resources()`` reading.
    """
    deadline = time.monotonic() + timeout
    free = ray.available_resources()
    while (free.get("CPU", 0) < 1 or free.get("memory", 0) <= 0) and time.monotonic() < deadline:
        time.sleep(poll)
        free = ray.available_resources()
    return free


def pointing_reach(field_centres, grid_radec, max_fov_rad):
    """How far from a pointing centre the scratch must describe the sky (deg).

    Every image the scratch can serve lies within ``--max-field-of-view`` (a
    radius ``R`` about the image tangent point, the same radius BDA bounds its
    decorrelation over), so a field's beam is needed out to ``R`` plus that
    field's distance from the tangent point. Neither depends on the image grid
    (#354).

    Args:
        field_centres: ``(nfield, 2)`` pointing centres (rad).
        grid_radec: The image tangent point (rad).
        max_fov_rad: ``R`` (rad).

    Returns:
        The largest such distance over the fields (deg).
    """
    dist = max(float(np.hypot(*radec_to_lm(np.asarray(fc), grid_radec))) for fc in field_centres)
    return float(np.rad2deg(dist + max_fov_rad))


def check_image_extent(nx, ny, cell_rad, offsets, max_fov_rad):
    """Refuse an image reaching past ``--max-field-of-view`` from the tangent point.

    Args:
        nx: Image pixels along x.
        ny: Image pixels along y.
        cell_rad: Image cell (rad).
        offsets: ``(l0, m0)`` image-centre offsets to cover (rad).
        max_fov_rad: ``R`` (rad).

    Returns:
        The distance of the farthest image pixel from the tangent point (deg).

    Raises:
        ValueError: If that distance exceeds ``R``.
    """
    half_diag = 0.5 * np.hypot(nx, ny) * cell_rad
    reach = max(float(np.hypot(l0, m0)) for l0, m0 in offsets) + half_diag
    if reach > max_fov_rad * (1 + 1e-12):
        raise ValueError(
            f"the image reaches {np.rad2deg(reach):.3f} deg from the phase centre, beyond "
            f"--max-field-of-view {np.rad2deg(max_fov_rad):.3f} deg (a radius). Reduce the image "
            f"(--field-of-view, --nx/--ny, --cell-size) or the --target offset, or raise --max-field-of-view."
        )
    return float(np.rad2deg(reach))


# Bump when what pass 1 writes changes, so older scratches are refused (#354).
# 2: the counts beside the weight sums, on a cell-only sparse index (#432).
# Schemas 3 and 4 were used by earlier L2 prototypes.
SCRATCH_SCHEMA = 5  # per-Stokes NOISE_SIGMA after averaging
TIME_PLAN_VERSION = 1  # time IDs distinguish scans by their chronological integrations


def read_scratch_record(scratch_url: str) -> dict | None:
    """Read the validity record written when pass 1 finishes.

    Args:
        scratch_url: Root of the scratch Zarr store.

    Returns:
        Decoded record, or ``None`` for a missing, incomplete or unreadable record.
    """
    try:
        raw = zarr.open_group(scratch_url, mode="r").attrs.get("pass1")
        return None if raw is None else json.loads(raw)
    except (FileNotFoundError, KeyError, ValueError, zarr.errors.GroupNotFoundError):
        # ValueError covers a truncated or corrupt record (json.JSONDecodeError)
        return None


def record_diffs(
    record: dict | None, inputs: dict, counts: dict | None = None, *, need_noise_sigma: bool = False
) -> list[str]:
    """Why a scratch cannot serve this run: one line per differing field.

    Args:
        record: :func:`read_scratch_record`'s result.
        inputs: This run's pass-1 inputs (:func:`pass1_inputs`).
        counts: This run's counts grid, compared once the inputs match.
        need_noise_sigma: L2 requires the propagated sigma introduced in schema 5.

    Returns:
        Empty when the scratch can be reused.
    """
    if record is None:
        return ["it has no validity record (written by an older pfb-imaging, or pass 1 did not finish)"]
    if record.get("schema") == 2 and need_noise_sigma:
        return ["its schema 2 has no propagated Stokes NOISE_SIGMA for L2 reweighting"]
    if record.get("schema") not in (2, SCRATCH_SCHEMA):
        return [f"its schema is {record.get('schema')}, this pfb-imaging writes {SCRATCH_SCHEMA}"]
    old = record["inputs"]
    # UVW preflight has no effect when every field was already at the requested centre.
    derived = record.get("derived", {})
    centre = derived.get("radec_new")
    fields = derived.get("field_centres")
    if centre is None or (fields is not None and same_phase_centre(centre, fields)):
        old = {**old, **{k: inputs[k] for k in ("uvw_engine", "uvw_plan_version") if k in inputs}}
    diffs = [f"{k}: {old.get(k)!r} -> {v!r}" for k, v in inputs.items() if old.get(k) != v]
    diffs += [f"{k}: {old[k]!r} (no longer an input)" for k in old if k not in inputs]
    if not diffs and counts is not None and record["counts"] != counts:
        diffs.append(
            f"counts grid: {record['counts']} -> {counts} (under --weight-on-image-grid it follows the image: "
            f"--field-of-view, --cell-size, --nx/--ny, --super-resolution-factor, --min-padding)"
        )
    return diffs


def scratch_time_plan_diff(record: dict, scratch_url: str, concat_row: bool) -> str | None:
    """Check time-plan compatibility without opening an input MS.

    In an old whole-node scratch a time parent could contain independent nodes
    that reused a scan name. Splitting such a parent can change the mean time
    of a collapsed band. Baseline-group pieces from the same node stay together.

    Args:
        record: Decoded pass 1 validity record.
        scratch_url: Scratch store to inspect for legacy time groups.
        concat_row: Whether to collapse time blocks into one image per band.

    Returns:
        Reason to rebuild, or ``None`` if the time plan is compatible.
    """
    version = record.get("time_plan_version")
    if version == TIME_PLAN_VERSION:
        return None
    if version is not None:
        return f"its time-plan version is {version!r}, this imager writes {TIME_PLAN_VERSION}"
    inputs = record["inputs"]
    if not concat_row or inputs["integrations_per_image"] not in (None, 0, -1):
        return "its legacy time plan cannot verify chronological integration blocks across scans and measurement sets"
    if inputs["bda_decorr"] < 1:
        return "its legacy time plan cannot verify chronological inputs to baseline-dependent averaging"

    # Whole-node, unaveraged time axes retain the same visibilities. The old
    # (scan, block 0) grouping can split under the new planner but cannot merge.
    # Verify its occupied parents through consolidated scratch metadata only.
    root = zarr.open_group(scratch_url, mode="r")
    for name, parent in root.groups():
        if name.startswith("band"):
            sources = {
                (piece.attrs["msid"], piece.attrs["field_name"], piece.attrs["spw_name"])
                for _, piece in parent.groups()
            }
            if len(sources) > 1:
                return "its legacy time plan combines input nodes under one scan ID; the collapsed band time may differ"
    return None


def pass1_inputs(**kwargs) -> dict:
    """Canonical, JSON-comparable values of everything pass 1's output depends on.

    Sequences become lists and MS paths are absolute. A beam model given as an
    object (tests pass BeamWizards) cannot be compared: it gets a fresh uuid, so
    it never matches (an ``id`` can be reused after garbage collection).

    Args:
        **kwargs: Inputs affecting the selection, calibration and scratch layout.

    Returns:
        Normalised values to store and compare when deciding whether to reuse pass 1.
    """
    out = {}
    for k, v in kwargs.items():
        if isinstance(v, (tuple, list)):
            v = [str(x) if k == "ms" else x for x in v]
        elif isinstance(v, np.generic):
            v = v.item()
        out[k] = v
    beam_model = out.get("beam_model")
    if isinstance(beam_model, str):
        if beam_model.lower() == "auto":
            out["beam_model"] = "auto"
        if beam_model.lower() != "katbeam":
            # BEAM_SMALL already includes this orientation. A missing key cannot verify it.
            out["beam_flip_y"] = bool(BeamWizard.flip_y)
    elif beam_model is not None:
        out["beam_model"] = f"<{type(beam_model).__name__} object {uuid.uuid4().hex}>"
    return json.loads(json.dumps(out))


def image_geometry(
    max_blength,
    max_uvw,
    max_freq,
    *,
    field_of_view,
    super_resolution_factor,
    cell_size,
    nx,
    ny,
    psf_oversize,
    min_padding,
    weight_on_image_grid,
    max_fov_rad,
):
    """Plan image, PSF and density grids from the selected visibility extent.

    Args:
        max_blength: Longest projected baseline in metres.
        max_uvw: Longest three-dimensional baseline in metres.
        max_freq: Highest selected frequency in Hz.
        field_of_view: Requested image diameter in degrees.
        super_resolution_factor: Oversampling relative to Nyquist.
        cell_size: Explicit pixel size in arcseconds, overriding the oversampling.
        nx: Requested first image dimension in pixels.
        ny: Requested second image dimension in pixels.
        psf_oversize: PSF size relative to the image.
        min_padding: Minimum grid padding factor.
        weight_on_image_grid: Accumulate densities on the padded image grid.
        max_fov_rad: Field radius in radians for a reusable density grid.

    Returns:
        dict: ``nx``, ``ny``, ``nx_psf``, ``ny_psf``, ``cell_n``, ``cell_rad``,
        ``cell_deg``, ``nx_pad``, ``ny_pad`` and ``counts`` (``{"nx", "ny",
        "cell"}``, the grid pass 1 grids the counts on).
    """
    nx, ny, nx_psf, ny_psf, cell_n, cell_rad, cell_deg = set_image_size(
        max_blength, max_freq, field_of_view, super_resolution_factor, cell_size, nx, ny, psf_oversize
    )
    # the padded uv grid of the image; ideally the wgridder's own padding,
    # which it chooses internally (consider adding that to radiomesh)
    nx_pad = int(np.ceil(min_padding * nx))
    nx_pad += nx_pad % 2
    ny_pad = int(np.ceil(min_padding * ny))
    ny_pad += ny_pad % 2
    if weight_on_image_grid:
        cnx, cny, ccell = nx_pad, ny_pad, cell_rad
    else:
        cnx, cny, ccell = counts_grid(max_uvw, max_freq, max_fov_rad, min_padding)
    return {
        "nx": nx,
        "ny": ny,
        "nx_psf": nx_psf,
        "ny_psf": ny_psf,
        "cell_n": cell_n,
        "cell_rad": cell_rad,
        "cell_deg": cell_deg,
        "nx_pad": nx_pad,
        "ny_pad": ny_pad,
        "counts": {"nx": int(cnx), "ny": int(cny), "cell": float(ccell)},
    }


def counts_grid(max_uvw, max_freq, max_fov_rad, min_padding):
    """The counts grid that serves every image within ``--max-field-of-view`` (#354).

    Its uv cell, ``1 / (min_padding * sqrt(2) * R)``, is the padded image-grid
    cell of the largest square image within ``R`` (side ``sqrt(2) * R``), and
    it reaches one cell past the longest baseline at the highest frequency,
    measured in 3D: rephasing (``--phase-dir``, a mosaic barycentre) rotates
    ``uvw``, so only ``|uvw|`` bounds the ``uv`` pass 1 grids. It
    is returned as the padded uv grid of a virtual image, the form the counts
    kernels take: an even ``n`` puts every cell edge on a multiple of the uv
    cell, so a grid with the same cell bins identically whatever its extent.

    Args:
        max_uvw: Longest baseline, ``max |uvw|`` (m).
        max_freq: Highest frequency gridded (Hz).
        max_fov_rad: ``R`` (rad).
        min_padding: ``--min-padding``.

    Returns:
        ``(n, n, cell)``: grid size and the virtual image cell (rad).
    """
    du = 1.0 / (min_padding * np.sqrt(2.0) * max_fov_rad)
    umax = max_uvw * max_freq / lightspeed
    n = 2 * (int(np.ceil(umax / du)) + 1)
    return n, n, 1.0 / (n * du)


def field_beam_axis(wizards, reach_deg, max_freq, groups=None):
    """The field-centred beam axis every pass-1 piece evaluates its beam on (#365, #354).

    It reaches ``reach_deg`` from the pointing (:func:`pointing_reach`), at the
    cell ``utils.beam.beam_grid`` sets for the bilinear placement tolerance, but
    no further than the beam cube covers. The rotation average turns the field
    with parallactic angle, so only the cube's largest centred disk is covered
    at every angle, and beyond it the placement error does not converge with the
    cell (wiki D64). The farthest pixel reads bilinear nodes up to one diagonal
    cell further out, and two cube pixels at the edge are kept clear, where the
    cube's cubic spline is pulled towards its zero fill. An image reaching past
    the returned axis is refused by :func:`check_beam_reach`.

    Args:
        wizards: Baseline group (None when ungrouped) -> BeamWizard.
        reach_deg: Distance from a pointing the beam is wanted out to (deg).
        max_freq: Highest frequency gridded (Hz).

    Returns:
        ``(beam_lm, axis_deg, limit_deg)``: the axis (deg), the distance from
        the pointing it serves, and the radius the cube covers less the edge
        margin.
    """
    limit_deg = np.inf
    for wizard in wizards.values():
        x, y = wizard.bds.X.values, wizard.bds.Y.values
        xy = np.concatenate([x, y])
        cover = float(np.abs([xy.min(), xy.max()]).min())
        dx = float(max(np.abs(np.diff(x)).max(), np.abs(np.diff(y)).max()))
        limit_deg = min(limit_deg, cover - 2.0 * dx)
    # the largest dish any of these beams describes bounds the error for all of them
    dish = max(BEAM_DISH_DIAMETER.get(g, BEAM_DISH_DIAMETER["MPMP"]) for g in (wizards if groups is None else groups))
    cell = float(np.diff(beam_grid(max_freq, dish, 0.0))[0])
    axis_deg = min(reach_deg, limit_deg - np.sqrt(2.0) * cell)
    return beam_grid(max_freq, dish, axis_deg), axis_deg, limit_deg


def check_beam_reach(field_centres, grid_radec, offsets, nx, ny, cell_rad, axis_deg, limit_deg):
    """Refuse an image reaching past the beam axis from any pointing (wiki D64).

    Only binds when the beam cube capped the axis (:func:`field_beam_axis`);
    otherwise :func:`check_image_extent` already keeps every image inside it.

    Args:
        field_centres: ``(nfield, 2)`` pointing centres (rad).
        grid_radec: The image tangent point (rad).
        offsets: ``(l0, m0)`` image-centre offsets to cover (rad).
        nx: Image pixels along x.
        ny: Image pixels along y.
        cell_rad: Image cell (rad).
        axis_deg: Distance from a pointing the beam axis serves (deg).
        limit_deg: Radius the beam cube covers less its edge margin (deg).

    Raises:
        ValueError: If the image reaches beyond ``axis_deg`` from a pointing.
    """
    half_diag = 0.5 * np.hypot(nx, ny) * cell_rad
    radius = 0.0
    for fc in field_centres:
        lf, mf = radec_to_lm(np.asarray(fc), grid_radec)
        for l0, m0 in offsets:
            radius = max(radius, float(np.hypot(l0 - lf, m0 - mf)) + half_diag)
    radius_deg = float(np.rad2deg(radius))
    if radius_deg > axis_deg * (1 + 1e-12):
        raise ValueError(
            f"the image reaches {radius_deg:.3f} deg from a pointing centre, beyond the {axis_deg:.3f} deg "
            f"the beam can be placed out to: the beam cube covers {limit_deg:.2f} deg at every parallactic "
            f"angle (less a two-pixel margin at its edge). "
            f"Reduce --field-of-view or the pointing offset, or image without --beam-model."
        )


def chronological_time_ids(
    scan_times: list[tuple[str, np.ndarray]], integrations_per_image: int | None
) -> list[list[int]]:
    """Return chronological block IDs for each selected node, in input order.

    Different observations can reuse scan numbers. Blocks share an ID only when
    the scan and its selected integration times coincide, including across SPWs.

    Args:
        scan_times: Scan name and ordered integration timestamps per node.
        integrations_per_image: Block length. Zero, -1 and ``None`` group
            all integrations of a node into one block.
    """
    node_blocks = []
    for scan_name, times in scan_times:
        times = np.asarray(times, dtype=np.float64)
        ipi = times.size if integrations_per_image in (0, None, -1) else integrations_per_image
        blocks = []
        for start in range(0, times.size, ipi):
            # Compare the leading timestamp numerically for time ordering; the
            # remaining times distinguish irregular blocks with the same start.
            blocks.append((times[start], scan_name, times[start + 1 : start + ipi].tobytes()))
        node_blocks.append(blocks)
    unique_blocks = {block for blocks in node_blocks for block in blocks}
    tids = {block: tid for tid, block in enumerate(sorted(unique_blocks))}
    return [[tids[block] for block in blocks] for blocks in node_blocks]


@pfb_logging.log_exceptions
def imager(
    ms: list[Path],
    output_filename: str,
    scan_names: list[str] | None = None,
    spw_names: list[str] | None = None,
    field_names: list[str] | None = None,
    freq_range: str | None = None,
    overwrite: bool = False,
    rebuild_scratch: bool = False,
    data_column: str = "DATA",
    data_group: str = "base",
    partition_columns: list[str] | None = None,
    weight_column: str | None = None,
    sigma_column: str | None = None,
    flag_column: str = "FLAG",
    gain_table: list[Path] | None = None,
    transfer_model_from: str | Path | None = None,
    integrations_per_image: int = -1,
    channels_per_image: int = -1,
    concat_row: bool = True,
    precision: str = "double",
    bda_decorr: float = 1.0,
    max_field_of_view: float = 3.0,
    beam_model: str | None = None,
    baseline_groups: bool = False,
    antenna_groups: str | None = None,
    phase_dir: str | None = None,
    target: str | None = None,
    chan_average: int = 1,
    progressbar: bool = True,
    log_directory: str | None = None,
    product: str = "I",
    ncpu: int | None = None,
    mem_limit: float | None = None,
    wgt_mode: str = "l2",
    weight_grouping: str = "per-band-time",
    robustness: float | None = None,
    weight_density: str = "counts",
    field_of_view: float | None = None,
    super_resolution_factor: float = 2.0,
    cell_size: float | None = None,
    nx: int | None = None,
    ny: int | None = None,
    psf_oversize: float = 1.4,
    min_padding: float = 1.7,
    weight_on_image_grid: bool = True,
    filter_counts_level: float = 5.0,
    npix_super: int = 0,
    l2_reweight_dof: float | None = None,
    epsilon: float = 1e-5,
    do_wgridding: bool = True,
    double_accum: bool = True,
    keep_scratch: bool = True,
    psf: bool = True,
    beam: bool = True,
    fits_per_partition: bool = False,
    fits_output_folder: str | None = None,
    fits_mfs: bool = True,
    fits_cubes: bool = True,
    ray_address: str = "local",
    keep_ray_alive: bool = False,  # not used by CLI
    quack: int = 0,
    uv_min: float | None = None,
    uv_max: float | None = None,
    uv_taper: float | None = None,
    model_column: str | None = None,
    uvw_engine: str = "auto",
):
    """Grid selected visibilities into a Stokes image tree for deconvolution.

    Pass 1 writes calibrated data to scratch. Pass 2 applies imaging weights
    and produces the requested images. See ``pfb imager --help`` for the
    selection, weighting and output options.

    Args:
        ms: Input measurement sets.
        output_filename: Base name for the image tree and derived products.
        keep_ray_alive: Leave Ray running for subsequent Python calls.
    """
    # for logging options
    opts_dict = locals().copy()
    time_start = time.time()
    phases = PhaseClock(log)
    output_filename, fits_output_folder, log_directory, oname = set_output_names(
        output_filename,
        product,
        fits_output_folder,
        log_directory,
    )
    opts_dict["output_filename"] = output_filename
    opts_dict["fits_output_folder"] = fits_output_folder
    opts_dict["log_directory"] = log_directory

    # before any validation that reads data, so log_exceptions has a file (#348)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    logname = f"{str(log_directory)}/imager_{timestamp}.log"
    pfb_logging.log_to_file(logname)
    uv_selection = UVSelection(uv_min, uv_max, uv_taper)
    validate_uvw_engine(uvw_engine)

    # One core budget and one memory budget, shared out afresh by each pass
    # (utils/memplan, D68). Locally they size the cluster; on an existing
    # cluster they are its own CPU and memory resources.
    if ncpu is not None and ncpu < 1:
        log.error_and_raise(f"--ncpu must be at least 1, got {ncpu}", ValueError)
    if mem_limit is not None and mem_limit <= 0:
        log.error_and_raise(f"--mem-limit must be positive, got {mem_limit}", ValueError)
    if ray_address == "local":
        # what this process may use, not the host's: a SLURM job, a container or
        # a taskset run gets less (#399 review). Page cache counts as available.
        ncpu = ncpu or available_cpus()
        mem_budget = int(mem_limit * GIB) if mem_limit else int(0.8 * available_memory())
        more_memory = "Raise --mem-limit"
    elif mem_limit is not None:
        log.error_and_raise(
            "--mem-limit sizes a local cluster; on an existing one (--ray-address) the cluster's own "
            "memory resource is the budget. Set it with `ray start --memory`, or drop --mem-limit.",
            ValueError,
        )
    else:
        mem_budget = None
        more_memory = "Give the cluster more memory (ray start --memory)"

    remprod = product.upper().strip("IQUV")
    if len(remprod):
        log.error_and_raise(f"Product {remprod} not yet supported", NotImplementedError)
    # Any subset of IQUV is imaged, its planes in IQUV order. Say up front when
    # the FITS STOKES axis cannot label them (IQV, IUV).
    if fits_mfs or fits_cubes or fits_per_partition:
        warning = stokes_axis_warning(sorted(set(product.upper())))
        if warning is not None:
            log.warning(warning)

    # africanus' BDA refuses the same range, but only inside pass 1
    if not 0.0 < max_field_of_view <= 90.0:
        log.error_and_raise(f"--max-field-of-view must lie in (0, 90] deg, got {max_field_of_view}", ValueError)
    max_fov_rad = float(np.deg2rad(max_field_of_view))
    if min_padding < 1.0:
        log.error_and_raise(f"--min-padding must be at least 1, got {min_padding}", ValueError)

    # Before init_ray and before pass 1: ducc only refuses an unreachable
    # epsilon when it is handed data, which in the imager is pass 2 -- after the
    # expensive half has run and written the scratch store (#340).
    try:
        check_gridder_epsilon(precision, epsilon, do_wgridding=do_wgridding)
    except ValueError as e:
        log.error_and_raise(str(e), ValueError)

    if (eff := effective_robustness(robustness)) != robustness:
        log.info(f"robustness {robustness} > 2: using natural weighting")
        robustness = eff
    if weight_density not in DENSITIES:
        log.error_and_raise(f"weight_density must be one of {DENSITIES}, got {weight_density!r}", ValueError)
    if robustness is None and weight_density != "counts":
        log.warning(f"weight_density {weight_density!r} has no effect under natural weighting")
    if quack < 0:
        log.error_and_raise("--quack must be non-negative", ValueError)
    if uv_taper is not None and robustness is not None and weight_density == "weights":
        # Pass 1 sums the already tapered (and averaged) weights into WSUM_VALUE,
        # so this density would divide the taper back out of the Briggs weights.
        log.error_and_raise(
            "--uv-taper with --weight-density weights would cancel the taper under robust "
            "weighting; use --weight-density counts",
            ValueError,
        )

    msnames = []
    for ms_path in ms:
        matches = glob_uris(ms_path)
        if not matches:
            log.error_and_raise(f"No MS at {ms_path}", ValueError)
        msnames += matches
    ms = msnames
    opts_dict["ms"] = ms

    antenna_group_override = None
    if baseline_groups:
        antenna_group_override = preflight_baseline_groups(beam_model, antenna_groups)
    elif antenna_groups is not None:
        # Refuse rather than ignore: an ungrouped run with --antenna-groups set
        # is indistinguishable in its output from the grouped run the user asked
        # for, and the spec would not even have parsed the pattern.
        log.error_and_raise(
            "--antenna-groups only has an effect with --baseline-groups, which is not set. "
            "Add --baseline-groups, or drop --antenna-groups.",
            ValueError,
        )

    revisions = None
    if gain_table is not None:
        try:
            gain_table, revisions = resolve_gain_terms(gain_table, len(ms))
        except (ValueError, FileNotFoundError) as e:
            log.error_and_raise(str(e), type(e))
        opts_dict["gain_table"] = gain_table

    if l2_reweight_dof is not None:
        if transfer_model_from is None:
            log.error_and_raise(
                "--l2-reweight-dof needs --transfer-model-from: the reweighting is driven by the "
                "residual visibilities against that model.",
                ValueError,
            )
        try:
            l2_config(l2_reweight_dof)
        except ValueError as e:
            log.error_and_raise(str(e), ValueError)

    transfer_ds = None
    model_bytes = 0
    if transfer_model_from is not None:
        # absolute before any Ray worker (with its own cwd) sees it
        transfer_model_from = str(Path(transfer_model_from).resolve())
        opts_dict["transfer_model_from"] = transfer_model_from
        if not Path(transfer_model_from).exists():
            log.error_and_raise(f"No .mds at {transfer_model_from}", ValueError)
        transfer_ds = open_mds(transfer_model_from)
        try:
            check_stokes_subset(product, model_geometry(transfer_ds)["stokes"])
        except ValueError as e:
            log.error_and_raise(str(e), ValueError)
        # Without a primary beam pass 2 applies only the geometric 1/n (D22).
        flux_scale = model_sampling(transfer_ds)["flux_scale"]
        if beam_model is None:
            if (msg := flux_scale_warning(flux_scale)) is not None:
                log.warning(msg)
        elif flux_scale == "apparent":
            log.error_and_raise(
                f"{transfer_model_from} is an apparent-flux model. With --beam-model, --transfer-model-from "
                "needs an intrinsic-flux model to avoid applying the primary beam twice.",
                ValueError,
            )

    l2 = None
    if l2_reweight_dof is not None:
        # the residuals are measured against the weights the model was fitted with (D72)
        try:
            l2 = l2_config(l2_reweight_dof, transfer_ds.attrs)
        except ValueError as e:
            log.error_and_raise(str(e), ValueError)
        if uv_taper is not None and l2.fit_robustness is not None and l2.fit_density == "weights":
            log.error_and_raise(
                "--uv-taper cannot reconstruct the L2 model's Briggs weight-sum density from tapered sample weights. "
                "Use a model fitted with --weight-density counts or omit --uv-taper.",
                ValueError,
            )
        if l2.fit_weighting == "unknown":
            log.warning(
                f"{transfer_model_from} does not record the weighting its model was fitted with: L2 reweighting "
                "measures the residuals against the natural weights, so sky the fit tapered is down-weighted too."
            )
        if weight_column is None and sigma_column is None:
            log.warning(
                "L2 reweighting assumes calibrated inverse complex noise variance per input correlation. "
                "Without --weight-column or --sigma-column the input correlation weights are all 1."
            )
        fit = f"robustness {l2.fit_robustness} ({l2.fit_density})" if l2.fit_robustness is not None else "natural"
        log.info(f"L2 reweighting at dof {l2.dof}, against the model's {l2.fit_weighting} fit weighting: {fit}")

    log.log_options_dict(opts_dict, title="IMAGER options")

    # the job env carries pass 1's threads; pass 2 overrides them per task
    env_vars = set_envs(P1_THREADS, psutil.cpu_count(logical=False), log=log)

    basename = f"{output_filename}"

    # refused here rather than after pass 1 (#354): a run must not fail halfway
    dt_fs, dt_url = uri_and_fs(f"{basename}.dt")
    if dt_fs.exists(dt_url) and not overwrite:
        log.error_and_raise(f"{basename}.dt exists. Set overwrite to overwrite it.", RuntimeError)

    if freq_range is not None and len(freq_range):
        fmin, fmax = freq_range.strip(" ").split(":")
        if len(fmin) > 0:
            freq_min = float(fmin)
        else:
            freq_min = -np.inf
        if len(fmax) > 0:
            freq_max = float(fmax)
        else:
            freq_max = np.inf
    else:
        freq_min = -np.inf
        freq_max = np.inf

    # Everything pass 1's output depends on (#354). A scratch whose record
    # matches is reused and pass 1 is skipped; the image grid enters through
    # the counts grid, compared below once the record's data extent is known.
    dc1, dc2, operator = parse_data_column(data_column)
    if gain_table is not None and operator is not None:
        log.warning(gain_arithmetic_warning(dc1, dc2, operator))
    if model_column is not None and transfer_model_from is not None:
        log.warning(
            f"--model-column {model_column} is subtracted in pass 1 and --transfer-model-from subtracts its model "
            "again in pass 2: make sure the two models are disjoint, or the residual is subtracted twice."
        )
    visibility_columns = VisibilityColumns(dc1, dc2, operator, model_column, uncertainty=sigma_column or weight_column)
    inputs = pass1_inputs(
        ms=ms,
        uv_min=uv_min,
        uv_max=uv_max,
        uv_taper=uv_taper,
        quack=quack or None,  # missing in older scratch records with no trimming
        # selection is by membership, so the order names are given in is irrelevant
        field_names=None if field_names is None else sorted(field_names),
        spw_names=None if spw_names is None else sorted(spw_names),
        scan_names=None if scan_names is None else sorted(scan_names),
        # parsed, so "1.4e9:" and "1400000000:" agree; None for an open end
        freq_range=[None if np.isinf(f) else float(f) for f in (freq_min, freq_max)],
        data_column=data_column,
        flag_column=flag_column,
        model_column=model_column,
        gain_table=gain_table,
        gain_revisions=revisions,
        data_group=data_group,
        partition_columns=partition_columns,
        weight_column=weight_column,
        sigma_column=sigma_column,
        integrations_per_image=integrations_per_image,
        channels_per_image=channels_per_image,
        product=product,
        precision=precision,
        chan_average=chan_average,
        bda_decorr=bda_decorr,
        max_field_of_view=max_field_of_view,
        beam_model=beam_model,
        baseline_groups=baseline_groups,
        antenna_groups=antenna_groups,
        phase_dir=phase_dir,
        uvw_engine=uvw_engine,
        uvw_plan_version=2,  # writer reference positions and tighter direct-mode tolerances
        target=target,
        wgt_mode=wgt_mode,
        double_accum=double_accum,
        weight_on_image_grid=weight_on_image_grid,
    )
    geom_kw = dict(
        field_of_view=field_of_view,
        super_resolution_factor=super_resolution_factor,
        cell_size=cell_size,
        nx=nx,
        ny=ny,
        psf_oversize=psf_oversize,
        min_padding=min_padding,
        weight_on_image_grid=weight_on_image_grid,
        max_fov_rad=max_fov_rad,
    )

    # pass-1 fine averaged Stokes pieces are written into a .scratch DataTree
    scratch_fs, scratch_url = uri_and_fs(f"{basename}.scratch")
    reuse = False
    record = None
    if scratch_fs.exists(scratch_url):
        record = read_scratch_record(scratch_url)
        diffs = record_diffs(record, inputs, need_noise_sigma=l2 is not None)
        if not diffs:
            d = record["derived"]
            counts = image_geometry(d["max_blength"], d["max_uvw"], d["max_freq"], **geom_kw)["counts"]
            diffs = record_diffs(record, inputs, counts, need_noise_sigma=l2 is not None)
        if not diffs and not rebuild_scratch:
            time_diff = scratch_time_plan_diff(record, scratch_url, concat_row)
            if time_diff is not None:
                diffs.append(time_diff)
        why = "".join(f"\n  {d}" for d in diffs)
        if rebuild_scratch:
            # removed only once every set-up refusal has passed, just before pass 1
            log.info(
                f"Scratch {scratch_url} will be rebuilt (--rebuild-scratch)" + (f", and differs:{why}" if diffs else "")
            )
        elif not diffs:
            reuse = True
            log.info(
                f"Reusing scratch {scratch_url}: its pass-1 inputs match this run, so pass 1 is skipped. "
                f"Run with --rebuild-scratch to run pass 1 again."
            )
            if record.get("pfb-imaging-version") != pfb_version:
                log.warning(
                    f"The scratch was written by pfb-imaging {record.get('pfb-imaging-version')}, this is "
                    f"{pfb_version}. A fix to pass 1 between them is not in it: run with --rebuild-scratch."
                )
        else:
            log.error_and_raise(
                f"{scratch_url} exists but cannot serve this run, because:{why}\n"
                f"Run with --rebuild-scratch to run pass 1 again, or change the options back.",
                RuntimeError,
            )

    # ---- the MS metadata, or a reused scratch's record of it ----
    if reuse:
        derived = record["derived"]
        selected = all_freqs = None
    else:
        derived, selected, all_freqs, _, _ = scan_ms(
            ms,
            partition_columns=partition_columns,
            data_group=data_group,
            field_names=field_names,
            spw_names=spw_names,
            scan_names=scan_names,
            freq_min=freq_min,
            freq_max=freq_max,
            columns=(dc1, dc2, model_column, flag_column, sigma_column or weight_column),
            visibility_columns=visibility_columns,
            quack=quack,
            check_telescope=bool(baseline_groups and beam_model is not None),
            phase_dir=phase_dir,
            channels_per_image=channels_per_image,
        )
    gain_grids = []
    if gain_table is not None and not reuse:
        for ims, node, freqs_node, times_node, _chan0, _radec in selected:
            grid = node_gain_grid(
                gain_table[ims],
                str(np.unique(node.ds.scan_name.values).item()),
                times_node,
                freqs_node,
                str(np.unique(node.ds.field_name.values).item()),
                node["antenna_xds"].antenna_name.values,
                ncorr=node.ds.sizes["polarization"],
                wgt_mode=wgt_mode,
                revision=revisions[ims],
            )
            if grid.missing:
                log.warning(f"Antennas {list(grid.missing)} missing from {gain_table[ims]} on {node.path} are flagged")
            gain_grids.append(grid)
    max_blength = float(derived["max_blength"])
    max_uvw = float(derived["max_uvw"])
    max_freq = float(derived["max_freq"])
    min_chan_width = float(derived["min_chan_width"])
    band_centres = np.asarray(derived["band_centres"])
    nband = band_centres.size
    field_centres = np.asarray(derived["field_centres"])
    radec_new = None if derived["radec_new"] is None else np.asarray(derived["radec_new"])
    if radec_new is not None:
        log.info(f"Rephasing to ra={np.rad2deg(radec_new[0]):.8f} deg dec={np.rad2deg(radec_new[1]):.8f} deg")
    log.info(f"Number of output bands determined to be {nband} based on channel width and freq range")
    # tangent point of the output image grid
    grid_radec = radec_new if radec_new is not None else field_centres[0]

    # A cached pass 1 needs no UVW synthesis. Target coordinates are resolved even on reuse.
    named_target = target is not None and "," not in target
    rephase = not reuse and radec_new is not None and not all(same_phase_centre(radec_new, fc) for fc in field_centres)
    if named_target and importlib.util.find_spec("pyrap") is None:
        log.error_and_raise(
            "A named --target needs python-casacore: install pfb-imaging[casacore]",
            ImportError,
        )

    uvw_plans = {}
    if rephase:
        for ims, node, _, _, _, field_dir in selected:
            if not same_phase_centre(radec_new, field_dir):
                try:
                    uvw_plans[ims] = choose_uvw_plan(node, field_dir, uvw_engine, uvw_plans.get(ims))
                except (ImportError, ValueError) as e:
                    log.error_and_raise(f"{ms[ims]}: {e}", type(e))
        log_uvw_plans(log, ms, uvw_plans)

    # shared imaging geometry, and the grid pass 1 grids the counts on
    geom = image_geometry(max_blength, max_uvw, max_freq, **geom_kw)
    nx, ny, nx_psf, ny_psf = geom["nx"], geom["ny"], geom["nx_psf"], geom["ny_psf"]
    cell_rad, nx_pad = geom["cell_rad"], geom["nx_pad"]
    counts_nx, counts_ny, counts_cell = geom["counts"]["nx"], geom["counts"]["ny"], geom["counts"]["cell"]
    log.info(f"Image size (nx={nx}, ny={ny}), cell={np.rad2deg(cell_rad) * 3600:.4e} arcsec")
    if not weight_on_image_grid:
        # < 1: finer than the image's own uv cell, so robust weights lean towards natural
        ratio = (nx_pad * cell_rad) / (counts_nx * counts_cell)
        log.info(
            f"Counts grid {counts_nx}^2 set by --max-field-of-view: its uv cell is {ratio:.2f} times the image's "
            f"(--weight-on-image-grid matches them)"
        )

    # a --target is resolved at the ends and middle of the track: a named body moves
    offsets = {target_offset(target, grid_radec, t) for t in derived["times"]}
    # before anything is computed: a scratch serves every image within --max-field-of-view
    try:
        image_reach_deg = check_image_extent(nx, ny, cell_rad, offsets, max_fov_rad)
    except ValueError as e:
        log.error_and_raise(str(e), ValueError)
    beam_reach_deg = pointing_reach(field_centres, grid_radec, max_fov_rad)
    log.info(
        f"The image reaches {image_reach_deg:.3f} deg of the {max_field_of_view:.3f} deg --max-field-of-view; "
        f"beams are described out to {beam_reach_deg:.3f} deg from a pointing"
    )

    if transfer_ds is not None:
        try:
            check_transfer_geometry(transfer_ds, grid_radec=grid_radec)
        except ValueError as e:
            log.error_and_raise(str(e), ValueError)
        model_cell = float(transfer_ds.attrs["cell_rad_x"])
        if not np.isclose(cell_rad, model_cell, rtol=1e-9, atol=0.0):
            log.info(
                f"Remapping the transfer model from its {np.rad2deg(model_cell) * 3600:.4e} arcsec cell onto "
                f"{np.rad2deg(cell_rad) * 3600:.4e} arcsec (flux-conserving box kernel)"
            )
        # checked after pass 2, against the frequencies the model is rendered at
        transfer_coverage = transfer_freq_coverage(transfer_ds)
        # each pass-2 worker caches its own copy, so its size enters their estimate
        model_bytes = int(transfer_ds.nbytes)
        # pass-2 workers load their own copy through a Multiton; the driver holds none
        del transfer_ds

    beam_axis = None  # (axis_deg, limit_deg) of a cube-capped wizard axis
    if not reuse:
        # Baseline-group masks, one dict per selected node. Computed here rather
        # than inside the dispatch loop so the set of groups that actually exist is
        # known before any BeamWizard is built -- an eager wizard for an absent
        # group would stage MdV-2026 products for a beam no task consumes.
        # Still strictly per node: different scans/SPWs can carry different antenna
        # subsets, so baseline_id indices are only valid for their own node.
        node_bands = [beam_model] * len(selected)
        if isinstance(beam_model, str) and beam_model.lower() == "auto":
            try:
                node_bands = [detect_beam_band(node) for _, node, *_ in selected]
            except ValueError as e:
                log.error_and_raise(str(e), ValueError)
            if baseline_groups:
                for band in set(node_bands):
                    try:
                        preflight_baseline_groups(band, antenna_groups)
                    except ValueError as e:
                        log.error_and_raise(f"--beam-model auto detected {band}: {e}", ValueError)
        node_masks_list = []
        for _ims, node, _f, _t, _c, _r in selected:
            if not baseline_groups:
                node_masks_list.append({"all": None})
                continue
            try:
                node_masks_list.append(node_baseline_groups(node, antenna_group_override)[0])
            except ValueError as e:
                log.error_and_raise(str(e), ValueError)
        if baseline_groups:
            present_groups = sorted({g for m in node_masks_list for g in m}, key=GROUP_LABELS.index)
            log.info("Baseline groups present: " + ", ".join(present_groups))
            if beam_model is not None and not isinstance(beam_model, BeamWizard):
                # may repoint MBEAMS_CACHE_DIR, so before the workers inherit it
                for band in {str(band).upper() for band in node_bands}:
                    missing = resolve_group_beam_cache(band, present_groups)
                    if missing:
                        log.error_and_raise(missing, RuntimeError)
                env_vars["MBEAMS_CACHE_DIR"] = os.environ["MBEAMS_CACHE_DIR"]

        # MeerKAT band name -> BeamWizard from the meerkat-beams band cache (the
        # same convention as hci); "katbeam"/None pass through to stokes_vis as is
        beam_refs = None
        beam_lm = None
        wizards = {}
        if beam_model is not None and not isinstance(beam_model, BeamWizard) and beam_model.lower() != "katbeam":
            # Each wizard is built once here, single process and before Ray, so a
            # staging error or a beam that cannot cover the data stops the run
            # before a cluster exists, and concurrent first downloads cannot race.
            # The tasks then get a Multiton recipe rather than the wizard: a worker
            # builds its own once from the warmed cache and keeps it across tasks,
            # and with it the spline prefilters, which a wizard shipped by value
            # arrives without -- ~0.8 s per correlation per task to rebuild (degrid
            # does the same, D38). No image_name: detached mode, pass 1 supplies
            # explicit l/m/times/freq.
            groups = present_groups if baseline_groups else [None]
            bands = sorted(set(node_bands))
            log.info(f"Preparing beam models for {', '.join(bands)}")
            beam_refs = {}
            frequency_ranges = {}
            if len(bands) > 1:
                frequency_ranges = beam_frequency_ranges((band, entry[2]) for band, entry in zip(node_bands, selected))
            for band in bands:
                frequencies = frequency_ranges.get(band, all_freqs)
                for group in groups:
                    kw = beam_wizard_options(band, group)
                    wizard = BeamWizard(**kw)
                    try:
                        wizard.check_freqs(frequencies)
                    except ValueError as e:
                        log.error_and_raise(f"beam {group or band}: {e}", ValueError)
                    wizards[(band, group)] = wizard
                    beam_refs[(band, group)] = Multiton(BeamWizard, **kw)
            del wizard
        elif isinstance(beam_model, BeamWizard):
            groups = [getattr(beam_model, "group", None)]
            wizards = {groups[0]: beam_model}
        if wizards:
            beam_lm, axis_deg, limit_deg = field_beam_axis(wizards, beam_reach_deg, max_freq, groups)
            # a reuse checks later images against the same axis
            beam_axis = [float(axis_deg), float(limit_deg)]
            if axis_deg < beam_reach_deg:
                # routine under --baseline-groups (1.81 deg group cubes against the default R)
                log.info(
                    f"The beam cube covers {limit_deg:.2f} deg, less than the {beam_reach_deg:.2f} deg "
                    f"--max-field-of-view and the pointing offsets ask for: images reaching past "
                    f"{axis_deg:.2f} deg from a pointing are refused"
                )
            try:
                check_beam_reach(field_centres, grid_radec, offsets, nx, ny, cell_rad, axis_deg, limit_deg)
            except ValueError as e:
                log.error_and_raise(str(e), ValueError)
            log.info(
                f"Beam grid {beam_lm.size}^2 at {(beam_lm[1] - beam_lm[0]) * 3600:.1f} arcsec, "
                f"out to {axis_deg:.2f} deg (the beam cube allows {limit_deg:.2f} deg)"
            )
            del wizards
        elif isinstance(beam_model, str) and beam_model.lower() == "katbeam":
            # analytic, so no cube limits it (D66)
            beam_lm = beam_grid(max_freq, BEAM_DISH_DIAMETER[None], beam_reach_deg)
            log.info(f"katbeam grid {beam_lm.size}^2 at {(beam_lm[1] - beam_lm[0]) * 3600:.1f} arcsec")
    elif record.get("beam_axis") is not None:
        # the reused scratch's beams reach only as far as its axis did
        try:
            check_beam_reach(field_centres, grid_radec, offsets, nx, ny, cell_rad, *record["beam_axis"])
        except ValueError as e:
            log.error_and_raise(str(e), ValueError)

    # only now: every refusal above, the transfer geometry included, needs the
    # MS metadata but no cluster
    init_ray(
        ncpu,
        ray_address=ray_address,
        runtime_env={
            "env_vars": {**env_vars, **profile_env()},
            "worker_process_setup_hook": setup_ray_worker,
        },
        log=log,
        memory=mem_budget,
        # pass-1 workers would otherwise idle through pass 2 with their memory
        reap_idle_workers=True,
    )
    # What the cluster has free is the budget: an existing cluster (or a test
    # session's) has its own size, and other work may hold some of it -- deconv's
    # band actors claim nominal CPUs (D8). A claim beyond what is free waits forever.
    # Ray leaves a fully claimed resource out of available_resources().
    free = settled_free_resources()
    free_cpus = int(free.get("CPU", 0))
    free_memory = int(free.get("memory", 0))
    if free_cpus < 1 or free_memory <= 0:
        log.error_and_raise(
            f"The Ray cluster has {free.get('CPU', 0):g} CPUs and {free_memory / GIB:.1f} GiB of memory "
            "free; the imager needs at least one CPU and some memory",
            RuntimeError,
        )
    ncpu = min(ncpu or free_cpus, free_cpus)
    mem_budget = min(mem_budget or free_memory, free_memory)
    alive = [n["Resources"] for n in ray.nodes() if n["Alive"]]
    node_cpus = int(max(r.get("CPU", 0) for r in alive))
    # a claim beyond every node's memory is infeasible and would wait forever
    node_memory = min(int(max(r.get("memory", 0) for r in alive)), mem_budget)
    resize_thread_pool(ncpu)
    log.info(
        f"Core budget {ncpu} CPUs (largest node {node_cpus}), memory budget {mem_budget / GIB:.1f} GiB "
        f"(largest node {node_memory / GIB:.1f} GiB)"
    )
    # pass 2's per-image terms, fixed before pass 1 writes any data
    itemsize = 4 if precision.lower() == "single" else 8
    ncorr_out = len(set(product.upper()))  # the output correlations, as stokes_vis dedups them
    p2_geometry = dict(
        npix=nx * ny,
        npsf=nx_psf * ny_psf if psf else 0,
        ncorr=ncorr_out,
        itemsize=itemsize,
        counts_cells=counts_nx * counts_ny if robustness is not None else 0,
        model_bytes=model_bytes,
        # the counts are one plane shared by every correlation (#432)
        counts_planes=1 if weight_density == "counts" else ncorr_out,
    )
    p2_floor = pass2_image_bytes([0], **p2_geometry)
    if p2_floor > node_memory:
        # refused before pass 1, which would otherwise run only for pass 2 to fail (#340)
        log.error_and_raise(
            f"One pass-2 image needs an estimated {p2_floor / GIB:.1f} GiB before any of its data, "
            f"more than the {node_memory / GIB:.1f} GiB it can have on one node. {more_memory}, or make the "
            f"image (--field-of-view, --super-resolution-factor) or the PSF (--psf-oversize) smaller.",
            ValueError,
        )

    phases.lap("Setup")
    if reuse:
        # JSON keys are strings
        band_extent = {int(b): ext for b, ext in record["band_extent"].items()}
        # the previous run's applied counts groups; this run writes its own
        if scratch_fs.exists(f"{scratch_url}/counts"):
            scratch_fs.rm(f"{scratch_url}/counts", recursive=True)
        zarr.consolidate_metadata(scratch_url)
    else:
        tasks = []
        # (kwargs, estimated peak) per pass-1 task: planned once all are known
        p1_tasks = []
        accum_itemsize = 8 if double_accum or precision.lower() == "double" else 4
        node_time_ids = chronological_time_ids(
            [(np.unique(node.ds.scan_name.load().values).item(), times) for _, node, _, times, _, _ in selected],
            integrations_per_image,
        )
        # the band/time parent groups, created once the pass is planned
        parents = set()
        # bandid -> [lo, hi]: outer channel edges of every block assigned to the band
        band_extent = {}
        for node_index, (
            (ims, node, freqs_node, times_node, chan0, _field_radec),
            node_masks,
            node_band,
            time_ids,
        ) in enumerate(zip(selected, node_masks_list, node_bands, node_time_ids, strict=True)):
            group = node.ds.attrs["data_groups"][data_group]
            baseline_dim = baseline_dimension(node.ds)
            vis1 = resolve_ms_column(dc1, group)
            vis2 = resolve_ms_column(dc2, group)
            model_var = resolve_ms_column(model_column, group)
            flags = resolve_ms_column(flag_column, group)
            weights = resolve_ms_column(weight_column, group)
            nchan_node = freqs_node.size
            ntimes_node = times_node.size
            if integrations_per_image in (0, None, -1):
                ipi_node = ntimes_node
            else:
                ipi_node = integrations_per_image
            if channels_per_image in (0, None, -1):
                cpi_node = nchan_node
            else:
                cpi_node = channels_per_image
            for tlow in range(0, ntimes_node, ipi_node):
                thigh = min(tlow + ipi_node, ntimes_node)
                t_index = slice(tlow, thigh)
                timeid = time_ids[tlow // ipi_node]
                for flow in range(0, nchan_node, cpi_node):
                    fhigh = min(flow + cpi_node, nchan_node)
                    # flow/fhigh index the freq-range-trimmed axis; isel below acts
                    # on the unsliced node, so shift by the selection offset chan0
                    nu_index = slice(chan0 + flow, chan0 + fhigh)
                    bandid = int(np.argmin(np.abs(band_centres - freqs_node[flow:fhigh].mean())))
                    lo = float(freqs_node[flow:fhigh].min()) - min_chan_width / 2
                    hi = float(freqs_node[flow:fhigh].max()) + min_chan_width / 2
                    extent = band_extent.setdefault(bandid, [lo, hi])
                    extent[:] = [min(extent[0], lo), max(extent[1], hi)]

                    # slice out subset of node
                    subdt = node.isel(time=t_index, frequency=nu_index)

                    parents.add(f"band{bandid:04d}_time{timeid:04d}")

                    for bg, bl_idx in node_masks.items():
                        subdt_bg = subdt if bl_idx is None else subdt.isel({baseline_dim: bl_idx})
                        # lazy: nbytes comes from shapes and dtypes, nothing is read
                        p1_vars = needed_variables(subdt_bg.ds, vis1, vis2, sigma_column, weights, flags, model_var)
                        sizes = subdt_bg.ds.sizes
                        gain_cells = 0
                        if gain_table is not None:
                            grid = gain_grids[node_index]
                            gain_cells = (
                                min(sizes["time"], grid.ntime) * min(sizes["frequency"], grid.nfreq) * grid.nant
                            )
                        loaded_bytes = int(subdt_bg.ds[p1_vars].nbytes)
                        uncertainty = sigma_column or weights
                        if uncertainty is not None:
                            source = subdt_bg.ds.variables[uncertainty]
                            if source.ndim < 4:
                                # The Stokes kernel consumes a contiguous weight spectrum even for row weights.
                                loaded_bytes += (subdt_bg.ds.variables[vis1].size - source.size) * source.dtype.itemsize
                        p1_bytes = pass1_task_bytes(
                            loaded_bytes,
                            counts_nx * counts_ny,
                            accum_itemsize,
                            ncorr=ncorr_out,
                            gain_cells=gain_cells,
                            nvis=sizes["time"] * sizes[baseline_dim] * sizes["frequency"],
                            itemsize=itemsize,
                        )
                        p1_tasks.append(
                            (
                                dict(
                                    dc1=vis1,
                                    dc2=vis2,
                                    model_column=model_var,
                                    gain_spec=gain_table[ims] if gain_table is not None else None,
                                    gain_revision=revisions[ims] if revisions is not None else None,
                                    operator=operator,
                                    node_dt=subdt_bg,
                                    scratch_store=scratch_url,
                                    bandid=bandid,
                                    timeid=timeid,
                                    msid=ims,
                                    freq_nominal=band_centres[bandid],
                                    precision=precision,
                                    sigma_column=sigma_column,
                                    weight_column=weights,
                                    flag_column=flags,
                                    product=product,
                                    uv_selection=uv_selection,
                                    chan_average=chan_average,
                                    bda_decorr=bda_decorr,
                                    max_field_of_view=max_field_of_view,
                                    beam_model=beam_model
                                    if beam_refs is None
                                    else beam_refs[(node_band, bg if baseline_groups else None)],
                                    wgt_mode=wgt_mode,
                                    max_blength=max_blength,
                                    max_freq=max_freq,
                                    counts_nx=counts_nx,
                                    counts_ny=counts_ny,
                                    counts_cell=counts_cell,
                                    baseline_group=bg,
                                    data_group=data_group,
                                    radec_new=radec_new,
                                    uvw_plan=uvw_plans.get(ims),
                                    target=target,
                                    beam_lm=beam_lm,
                                    double_accum=double_accum,
                                ),
                                p1_bytes,
                            )
                        )

        if p1_tasks:
            # planned (the estimates are lazy) before the scratch is touched
            try:
                p1_plan = plan_pass(
                    len(p1_tasks),
                    ncpu,
                    node_cpus,
                    [b for _, b in p1_tasks],
                    mem_budget,
                    node_memory=node_memory,
                    nthreads=P1_THREADS,
                )
            except ValueError as e:
                log.error_and_raise(f"Pass 1: {e}. {more_memory}.", ValueError)
        # Only now, with every refusal behind it, the pass-1 plan's included: a
        # refused run must neither delete a scratch nor leave an empty one behind (#354)
        if scratch_fs.exists(scratch_url):
            scratch_fs.rm(scratch_url, recursive=True)
        scratch_fs.makedirs(scratch_url, exist_ok=True)
        log.info(f"Pass-1 scratch products will be stored in {scratch_url}")
        # Pre-create the band/time parent groups single-threaded so concurrent
        # pass-1 workers only ever create their own distinct leaf piece group. This
        # avoids a check-then-create race (ContainsGroupError) on the shared parent;
        # combined with consolidated=False on the worker writes (consolidation is
        # done once below, in the driver), it removes all shared-mutable-state races
        # on the scratch store. See utils/stokes2vis.stokes_vis.
        scratch_root = zarr.open_group(scratch_url, mode="a")
        for parent in sorted(parents):
            scratch_root.require_group(parent)
        if p1_tasks:
            log.info(
                f"Pass 1: {len(p1_tasks)} tasks, up to {p1_plan.nconcurrent} at once with {p1_plan.nthreads} "
                f"threads each (largest estimate {max(b for _, b in p1_tasks) / GIB:.1f} GiB)"
            )
            for kwargs, p1_bytes in p1_tasks:
                tasks.append(
                    safe_stokes_vis.options(num_cpus=p1_plan.task_cpus, memory=p1_bytes).remote(
                        **kwargs, nthreads=p1_plan.nthreads
                    )
                )
        del p1_tasks

        # submission pickles every task's datatree node, so it is timed on its own
        phases.lap("Pass 1 submission")
        nds = len(tasks)
        ncomplete = 0
        remaining_tasks = tasks.copy()
        bandids_out = []
        timeids_out = []
        while remaining_tasks:
            # Wait for at least 1 task to complete
            ready, remaining_tasks = ray.wait(remaining_tasks, num_returns=1)

            # Process the completed task
            for task in ready:
                result, mem = ray.get(task)
                if result is not None:
                    bandids_out.append(result[0])
                    timeids_out.append(result[1])
                ncomplete += 1
                if progressbar:
                    # post-gc rss ratcheting up for a pid across tasks indicates
                    # retention below Python (C-level caches/arenas); peak is the
                    # worker's lifetime high-water mark
                    log.info(f"Completed: {ncomplete} / {nds} [{format_memory(mem)}]", extra=pfb_logging.NO_MARKUP)

        ntime = len(set(timeids_out))
        nband_out = len(set(bandids_out))

        log.info(f"Pass 1 wrote fine pieces for {nband_out} bands and {ntime} time chunks to {scratch_url}")
        phases.lap("Pass 1")

        # consolidate the scratch metadata once, single-threaded, now that all
        # workers have finished (workers wrote with consolidated=False to avoid
        # racing on the shared root .zmetadata; see stokes_vis)
        zarr.consolidate_metadata(scratch_url)
        # written last, so a scratch whose pass 1 did not finish has no record
        zarr.open_group(scratch_url, mode="a").attrs["pass1"] = json.dumps(
            {
                "schema": SCRATCH_SCHEMA,
                "time_plan_version": TIME_PLAN_VERSION,
                "inputs": inputs,
                "derived": derived,
                "counts": geom["counts"],
                "band_extent": {str(b): ext for b, ext in band_extent.items()},
                "beam_axis": beam_axis,
                "pfb-imaging-version": pfb_version,
            }
        )
        zarr.consolidate_metadata(scratch_url)

    # ---- between passes: stream per-piece counts into the applied grouping ----
    # effective grouping first: time-resolved groupings contradict a
    # time-collapsed image, so concat_row maps each to its band-collapsed
    # analogue (per-band-time -> per-band, per-time -> mfs)
    if concat_row:
        grouping_eff = {"per-band-time": "per-band", "per-time": "mfs"}.get(weight_grouping, weight_grouping)
        if grouping_eff != weight_grouping and robustness is not None:
            log.warning(
                f"concat_row collapses the time axis; using weight_grouping "
                f"'{grouping_eff}' instead of '{weight_grouping}'"
            )
    else:
        grouping_eff = weight_grouping

    def counts_key(bandid, timeid):
        """Applied-weighting group of an output image (concat_row collapses time)."""
        tid = 0 if concat_row else timeid
        if grouping_eff == "per-band-time":
            return (bandid, tid)
        if grouping_eff == "per-band":
            return (bandid,)
        if grouping_eff == "per-time":
            return (tid,)
        return ()  # mfs

    # L2 against a robust fit rebuilds that fit's weights from the counts (D72)
    l2_rebuilds_fit = l2 is not None and l2.fit_robustness is not None
    scratch_dt = xr.open_datatree(scratch_url, engine="zarr", chunks=None)
    # per-scratch-node summary: (bandid, timeid, ra, dec, time_out)
    node_info = {}
    # applied-weighting group -> its pieces' node paths; the counts themselves
    # are streamed by write_group_counts below, never held per piece
    counts_sources = {}
    # piece node path -> (wsum_nat, freq_out), for the effective frequency
    # computed below before pass 2; scratch node -> its piece paths
    piece_info = {}
    piece_mem = {}
    node_pieces = {}
    skipped_vars = SPARSE_COUNTS_VARS if l2 is not None else (*SPARSE_COUNTS_VARS, "NOISE_SIGMA")
    for name in scratch_dt.children:
        if not name.startswith("band"):
            continue
        children = scratch_dt[name].children
        pieces = [child.ds for child in children.values()]
        if not pieces:
            continue
        bandid = int(pieces[0].attrs["bandid"])
        timeid = int(pieces[0].attrs["timeid"])
        # natural weighting never touches counts, unless L2 rebuilds a robust fit's
        if robustness is not None or l2_rebuilds_fit:
            counts_sources.setdefault(counts_key(bandid, timeid), []).extend(f"{name}/{c}" for c in children)
        for c, ds in zip(children, pieces):
            a = ds.attrs
            piece_info[f"{name}/{c}"] = (float(a["wsum_nat"]), float(a["freq_out"]))
            # partition and in-memory size (as _load_piece loads it), for pass 2's estimate
            piece_mem[f"{name}/{c}"] = (
                (a["msid"], a["field_name"], a["spw_name"], a["baseline_group"]),
                int(ds.drop_vars(skipped_vars, errors="ignore").nbytes)
                + (8 * ds.WEIGHT.size if l2_rebuilds_fit else 0),
            )
            node_pieces.setdefault(name, []).append(f"{name}/{c}")
        node_info[name] = {
            "bandid": bandid,
            "timeid": timeid,
            "ra": float(pieces[0].attrs["ra"]),
            "dec": float(pieces[0].attrs["dec"]),
            "time_out": float(np.mean([ds.attrs["time_out"] for ds in pieces])),
            "time_min": float(min(ds.attrs["time_min"] for ds in pieces)),
            "time_max": float(max(ds.attrs["time_max"] for ds in pieces)),
            "time_lo": float(min(ds.attrs["time_lo"] for ds in pieces)),
            "time_hi": float(max(ds.attrs["time_hi"] for ds in pieces)),
        }
    if not node_info:
        log.error_and_raise("Pass 1 produced no output images (all data flagged?)", RuntimeError)

    # build the pass-2 work list: (out_name, src_names, meta)
    work = []
    if concat_row:
        by_band = {}
        for name, info in node_info.items():
            by_band.setdefault(info["bandid"], []).append((name, info))
        for bandid, items in sorted(by_band.items()):
            src_names = [name for name, _ in items]
            infos = [info for _, info in items]
            out_name = f"band{bandid:04d}_time0000"
            # ra/dec: the common tangent point (all nodes agree after phase-centre
            # resolution above); time_out is the mean of the collapsed nodes' times
            time_out = float(np.mean([info["time_out"] for info in infos]))
            l0, m0 = target_offset(target, grid_radec, time_out)
            work.append(
                (
                    out_name,
                    src_names,
                    {
                        "bandid": bandid,
                        "timeid": 0,
                        "ra": float(grid_radec[0]),
                        "dec": float(grid_radec[1]),
                        "l0": l0,
                        "m0": m0,
                        "time_out": time_out,
                        **_sampling_bounds(infos, *band_extent[bandid]),
                    },
                )
            )
    else:
        for name, info in node_info.items():
            l0, m0 = target_offset(target, grid_radec, info["time_out"])
            meta = {k: info[k] for k in ("bandid", "timeid", "time_out")}
            meta.update(ra=float(grid_radec[0]), dec=float(grid_radec[1]), l0=l0, m0=m0)
            meta.update(_sampling_bounds([info], *band_extent[info["bandid"]]))
            work.append((name, [name], meta))

    ntime = len({meta["timeid"] for _, _, meta in work})

    # one applied counts grid per weighting group, streamed into the scratch
    # store; pass-2 workers read their group's grid from there (#339)
    counts_groups = {}
    # natural weighting: the imaging weights are the natural ones
    wsum_img = {path: info[0] for path, info in piece_info.items()}
    if robustness is not None:
        counts_groups, wsum_img = write_group_counts(
            scratch_url,
            counts_sources,
            robustness,
            density=weight_density,
            filter_level=filter_counts_level,
            npix_super=npix_super,
        )
        # the counts groups were written after pass 1's consolidation
        zarr.consolidate_metadata(scratch_url)
    if robustness is not None:
        log.info(f"Applied uv {weight_density} grouping '{grouping_eff}' over {len(counts_groups)} group(s)")
    # the density grid the model's robust fit is rebuilt from, unless it is this run's own (D72)
    l2_groups = {}
    if l2_rebuilds_fit and not (robustness is not None and l2.fit_density == weight_density):
        l2_groups, _ = write_group_counts(
            scratch_url,
            counts_sources,
            l2.fit_robustness,
            density=l2.fit_density,
            filter_level=filter_counts_level,
            npix_super=npix_super,
            prefix="l2fit",
        )
        zarr.consolidate_metadata(scratch_url)
        log.info(f"L2: the model's fit {l2.fit_density} grid over {len(l2_groups)} group(s)")

    # every image's effective frequency, before pass 2 (wiki D28): the model is
    # rendered at it, so pass 2 can form residuals while the vis are in memory
    for _, src_names, meta in work:
        pieces = {p: wsum_img[p] for sn in src_names for p in node_pieces[sn]}
        meta["wsum_img"] = pieces
        meta["freq_out"] = effective_frequency(
            [(w, piece_info[p][1]) for p, w in pieces.items()], band_centres[meta["bandid"]]
        )
    if transfer_model_from is not None:
        msg = transfer_coverage_warning([meta["freq_out"] for _, _, meta in work], transfer_coverage)
        if msg is not None:
            log.warning(msg)

    # ---- initialise the .dt store root ----
    dt_fs, dt_url = uri_and_fs(f"{basename}.dt")
    if dt_fs.exists(dt_url):
        if overwrite:
            dt_fs.rm(dt_url, recursive=True)
        else:
            log.error_and_raise(f"{basename}.dt exists. Set overwrite to overwrite it.", RuntimeError)
    dt_fs.makedirs(dt_url, exist_ok=True)
    root_attrs = {
        "pfb-imaging-version": pfb_version,
        "product": product,
        # BEAM always includes 1/n, even without a primary beam (D22, D54).
        "has_primary_beam": beam_model is not None,
        "nband": int(nband),
        "ntime": int(ntime),
        "nx": int(nx),
        "ny": int(ny),
        "nx_psf": int(nx_psf),
        "ny_psf": int(ny_psf),
        "cell_rad": float(cell_rad),
        "max_blength": float(max_blength),
        "max_freq": float(max_freq),
        # the uv grid the imaging weights were computed on (D66)
        "counts_nx": int(counts_nx),
        "counts_ny": int(counts_ny),
        "counts_cell": float(counts_cell),
    }
    xr.Dataset(attrs=root_attrs).to_zarr(dt_url, mode="w")
    log.info(f"Imaging products will be written to {dt_url}")

    # per-partition sanity FITS (field/beam orientation checks); the driver
    # creates the directory single-threaded so workers never race on mkdir
    part_fits_dir = None
    if fits_per_partition:
        part_fits_dir = f"{fits_output_folder}/{oname}_partitions"
        os.makedirs(part_fits_dir, exist_ok=True)
        log.info(f"Per-partition FITS will be written to {part_fits_dir}")

    # ---- pass 2: grid each output image into the .dt tree (parallel over images) ----
    # per-worker cached model: one load per process, not per task (degrid's pattern)
    transfer = Multiton(_load_transfer_model, transfer_model_from) if transfer_model_from else None
    phases.lap("Counts and .dt set-up")
    p2_bytes = []
    for _, src_names, _ in work:
        part_bytes = {}
        for sn in src_names:
            for path in node_pieces[sn]:
                key, nbytes = piece_mem[path]
                part_bytes[key] = part_bytes.get(key, 0) + nbytes
        p2_bytes.append(pass2_image_bytes(list(part_bytes.values()), **p2_geometry))
    del piece_mem
    try:
        p2_plan = plan_pass(len(work), ncpu, node_cpus, p2_bytes, mem_budget, node_memory=node_memory)
    except ValueError as e:
        log.error_and_raise(f"Pass 2: {e}. {more_memory}, or image fewer channels per image.", ValueError)
    log.info(
        f"Pass 2: {len(work)} images, up to {p2_plan.nconcurrent} at once with {p2_plan.nthreads} threads "
        f"each (largest estimate {max(p2_bytes) / GIB:.1f} GiB)"
    )
    # Its own runtime_env: Ray starts fresh workers for pass 2 instead of reusing
    # pass 1's, whose retained memory they would carry, and reaps the idle pass-1
    # ones. The job's env and setup hook still apply; the thread counts are pass 2's.
    p2_env = {"env_vars": thread_env(p2_plan.nthreads)}
    tasks = []
    for (out_name, src_names, meta), image_bytes in zip(work, p2_bytes):
        fut = _grid_image.options(num_cpus=p2_plan.task_cpus, memory=image_bytes, runtime_env=p2_env).remote(
            scratch_url,
            dt_url,
            src_names,
            out_name,
            # None under natural weighting (robustness None); grid_partition
            # ignores counts in that case
            counts_groups.get(counts_key(meta["bandid"], meta["timeid"])),
            nx,
            ny,
            nx_psf,
            ny_psf,
            cell_rad,
            band_centres[meta["bandid"]],
            meta,
            robustness=robustness,
            weight_density=weight_density,
            counts_nx=counts_nx,
            counts_ny=counts_ny,
            counts_cell=counts_cell,
            nthreads=p2_plan.nthreads,
            epsilon=epsilon,
            do_wgridding=do_wgridding,
            double_accum=double_accum,
            do_psf=psf,
            part_fits_dir=part_fits_dir,
            part_fits_beam=beam,
            transfer_model=transfer,
            transfer_path=transfer_model_from,
            l2=l2,
            l2_group=l2_groups.get(counts_key(meta["bandid"], meta["timeid"])),
        )
        tasks.append(fut)

    phases.lap("Pass 2 submission")
    nds = len(tasks)
    ncomplete = 0
    remaining_tasks = tasks.copy()
    beam_imre_max = 0.0
    while remaining_tasks:
        ready, remaining_tasks = ray.wait(remaining_tasks, num_returns=1)
        for task in ready:
            res = ray.get(task)
            beam_imre_max = max(beam_imre_max, float(res.get("beam_imre_ratio", 0.0)))
            ncomplete += 1
            if progressbar:
                mem = res["mem"]
                log.info(f"Gridded: {ncomplete} / {nds} [{format_memory(mem)}]", extra=pfb_logging.NO_MARKUP)

    if beam_imre_max > 0:
        # The MPM cross-group beam is complex and we store Re(B) (wiki D46).
        # This is the evidence that the approximation holds; it is also on every
        # partition as the beam_imre_ratio attr.
        log.info(
            f"Cross-group beam max|Im|/max|Re| = {beam_imre_max:.3e} "
            f"(stored BEAM is Re(B); see wiki design-decisions D46)"
        )

    # consolidate the .dt metadata once, single-threaded, now that all pass-2
    # workers have finished (they wrote with consolidated=False; see _grid_image)
    zarr.consolidate_metadata(dt_url)
    phases.lap("Pass 2")

    # MFS beam parameters per time chunk, from the wsum-normalised sum of the band
    # PSFs. Read back from the .dt one band at a time rather than returned by the
    # pass-2 tasks, which put an image per task in the object store (#339);
    # summed at the precision the workers gridded in (see _grid_image).
    psf_mfs = {}
    wsum_mfs = {}
    if psf:
        dt_out = xr.open_datatree(dt_url, engine="zarr", chunks=None, cache=False)
        try:
            for out_name, _, meta in work:
                node = dt_out[out_name].ds
                tid = meta["timeid"]
                band_psf = node.PSF.values
                if tid in psf_mfs:
                    psf_mfs[tid] += band_psf
                    wsum_mfs[tid] += node.WSUM.values
                else:
                    psf_mfs[tid] = band_psf
                    wsum_mfs[tid] = node.WSUM.values
                del band_psf, node
        finally:
            dt_out.close()
    psfparsn = {}
    for tid in psf_mfs:
        psfparsn[tid] = np.array(fitcleanbeam(psf_mfs[tid] / wsum_mfs[tid][:, None, None], yx_order=True))
    del psf_mfs
    if psf:
        phases.lap("MFS PSF fit")

    # ---- FITS ----
    if fits_mfs or fits_cubes:
        fits_oname = f"{fits_output_folder}/{oname}"
        log.info(f"Writing fits files to {fits_oname}")
        base_kwargs = dict(
            norm_wsum=True,
            nthreads=None,  # set below, once the columns are known
            do_mfs=fits_mfs,
            do_cube=fits_cubes,
            psfpars_mfs=psfparsn if psf else None,
        )
        columns = {"DIRTY": {}}
        if transfer_model_from is not None:
            # the pass-2 residual of the transferred model (#309), Jy/beam like deconv's
            columns["RESIDUAL"] = {}
        if psf:
            columns["PSF"] = {}
        if beam:
            # stored beam is the effective response B/n (wiki D22)
            columns["BEAM"] = dict(
                norm_wsum=False,
                force_unit="",
                psfpars_mfs=None,
                extra_hdr={"BEAMINCN": (True, "beam includes the wgridder n-term (D22)")},
            )
        # the FITS tasks run together and share the core budget
        base_kwargs["nthreads"] = max(1, min(ncpu // len(columns), node_cpus))
        fits_tasks = [
            rdt2fits.remote(dt_url, column, fits_oname, **{**base_kwargs, **overrides})
            for column, overrides in columns.items()
        ]
        for task in fits_tasks:
            ray.get(task)
        phases.lap("FITS")

    if not keep_scratch:
        log.info(f"Removing scratch store {scratch_url}")
        scratch_fs.rm(scratch_url, recursive=True)
        phases.lap("Scratch removal")

    phases.summary()
    log.info(f"All done after {time.time() - time_start}s")

    dump_timeline(log)
    if not keep_ray_alive:
        ray.shutdown()

    return
