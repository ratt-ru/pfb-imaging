"""pfb hci: high cadence imaging of MSv4 data with worker actors and an actor writer."""

import contextlib
import gc
import importlib.util
import multiprocessing
import os
import time
from collections import Counter, deque
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import repeat
from pathlib import Path

import fsspec
import numpy as np
import psutil
import ray
import xarray as xr
from ducc0.misc import resize_thread_pool
from rarg_python_patterns.multiton import Multiton

from pfb_imaging import init_ray, set_envs, setup_ray_worker
from pfb_imaging.hci.actors import IMAGE_VARS, CubeWriterImpl, HciWorkerImpl
from pfb_imaging.hci.beam import hci_beam_band, hci_beam_wizard
from pfb_imaging.hci.cube import build_scaffold, default_phase_dir, image_centre_deg
from pfb_imaging.hci.stokes2im import IMAGE_SECTIONS, HciConfig
from pfb_imaging.hci.transients import write_transient_spectra
from pfb_imaging.hci.weights import padded_axis_size
from pfb_imaging.hci.xradio import xradio_scaffold
from pfb_imaging.utils import logging as pfb_logging
from pfb_imaging.utils.beam import beam_frequency_ranges, detect_beam_band
from pfb_imaging.utils.coordinates import parse_sky_coords, to_mjd_time
from pfb_imaging.utils.fits import stokes_axis_warning, write_fits_vars
from pfb_imaging.utils.gains import gain_arithmetic_warning, node_gain_grid, resolve_gain_terms
from pfb_imaging.utils.grid import check_gridder_epsilon, set_image_size
from pfb_imaging.utils.memprof import PhaseClock, dump_timeline, format_memory, profile_env
from pfb_imaging.utils.msv4 import (
    VisibilityColumns,
    get_engine,
    ignore_xarray_ms_warnings,
    imaging_basis,
    parse_data_column,
    resolve_ms_column,
    select_vis_nodes,
)
from pfb_imaging.utils.naming import glob_uris, uri_and_fs
from pfb_imaging.utils.uvw import (
    UVWPlan,
    UVWProbe,
    choose_uvw_plan,
    log_uvw_plans,
    same_phase_centre,
    uvw_probe_sample,
    validate_uvw_engine,
)
from pfb_imaging.utils.weighting import UVSelection

# module scope so the spawned planning processes, which re-import this module, filter too
ignore_xarray_ms_warnings()

log = pfb_logging.get_logger("HCI")

_WHOLE = (-1, 0, None)
# planning processes: each imports the scientific stack (~0.5 GB), and on NFS more than this
# bought little (#358: 8 threads 0.43 s/MS, 32 processes ~0.7 s/MS on a shared filer)
_PLAN_PROCS = 8


@dataclass(frozen=True)
class WorkItem:
    """One output image: a (time, frequency) region of one MSv4 node."""

    ms_index: int
    node_path: str
    time: slice | np.ndarray  # full-node indices in chronological order
    frequency: slice  # full-node indices (already offset by SelectedNode.chan0)
    time_index: int  # into the output TIME axis
    band_index: int  # into the output FREQ axis
    block: int  # time_index // images_per_chunk
    beam_band: str | None = None

    @property
    def region(self) -> dict[str, slice | np.ndarray]:
        """Return the time and frequency indexers for this image."""
        return {"time": self.time, "frequency": self.frequency}


@dataclass(frozen=True)
class PlannedNode:
    """What the driver checks per selected node once the trees are closed."""

    scan_name: str
    field_name: str
    antenna_names: tuple[str, ...]  # antenna_xds order, as the workers index gains
    times_unix: np.ndarray  # the node's time coordinate
    freqs: np.ndarray  # Hz, the selected channels: the union of the node's image regions
    ncorr: int
    data_vars: frozenset[str]  # the node's data variables
    beam_band: str | None
    data_group: dict  # the node's entry for the requested data group, e.g. {"correlated_data": ...}


@dataclass
class HciPlan:
    """The full set of work items plus the output axes and global scalars."""

    items: list[WorkItem]  # sorted by (block, band_index, time_index)
    out_times: np.ndarray  # (ntime,) MJD seconds, sorted unique image mean times
    out_freqs: np.ndarray  # (nband,) Hz, sorted unique band mean frequencies
    expected: dict[tuple[int, int], int]  # (band_index, block) -> images planned in that slab
    channel_width: np.ndarray  # (nband,) max - min channel frequency of the band
    field_radecs: np.ndarray  # (nnode, 2) radians, one row per selected node
    max_blength: float
    max_freq: float
    all_times: np.ndarray  # unique MJD integration times over the selection (transients)
    all_freqs: np.ndarray  # unique channel frequencies of the selected nodes' full spws (transients)
    uvw_plans: dict[int, UVWPlan] = field(default_factory=dict)
    implicit_centre: str | None = None
    nodes: dict[tuple[int, str], PlannedNode] = field(default_factory=dict)  # (ms_index, path) -> node
    # (nband,) Hz, the summed CHAN_WIDTH of each band's channels: the XRadio channel_width
    bandwidth: np.ndarray | None = None


@dataclass
class _MsScan:
    """What one measurement set contributes to the plan (picklable, so it can come from a process)."""

    raw: list = field(default_factory=list)  # (ms_index, path, tslice, fslice, tmean_mjd, fmean)
    bands: list = field(default_factory=list)  # (centre, centre spread, summed absolute channel widths) per node band
    radecs: list = field(default_factory=list)
    all_times: list = field(default_factory=list)
    all_freqs: list = field(default_factory=list)
    nodes: dict = field(default_factory=dict)
    uvw_plans: dict[int, UVWPlan] = field(default_factory=dict)
    implicit_centre: str | None = None
    probes: dict[int, list[tuple[np.ndarray, UVWProbe | None]]] = field(default_factory=dict)
    max_blength: float = 0.0
    max_freq: float = 0.0


def _check_plan_args(integrations_per_image: int, channels_per_image: int, images_per_chunk: int) -> None:
    if integrations_per_image not in _WHOLE and integrations_per_image < 1:
        raise ValueError(
            f"integrations_per_image must be >= 1, or -1 for one image per scan (got {integrations_per_image})"
        )
    if channels_per_image not in _WHOLE and channels_per_image < 1:
        raise ValueError(
            f"channels_per_image must be >= 1, or -1 for one image per spectral window (got {channels_per_image})"
        )
    if images_per_chunk < 1:
        raise ValueError(f"images_per_chunk must be >= 1 (got {images_per_chunk})")


def _scan_tree(
    ims: int,
    dt: xr.DataTree,
    *,
    integrations_per_image: int,
    channels_per_image: int,
    data_group: str = "base",
    field_names: list[str] | None = None,
    spw_names: list[str] | None = None,
    scan_names: list[str] | None = None,
    freq_min: float = -np.inf,
    freq_max: float = np.inf,
    auto_beam: bool = False,
    quack: int = 0,
    visibility_columns: VisibilityColumns | None = None,
    uvw_probe: tuple[str, np.ndarray | None] | None = None,
    defer_uvw: bool = False,
) -> _MsScan:
    """Plan one opened MS: its selected nodes and their image regions."""
    scan = _MsScan()
    raw, radecs, all_times, all_freqs, nodes = scan.raw, scan.radecs, scan.all_times, scan.all_freqs, scan.nodes
    max_blength, max_freq = 0.0, 0.0
    selected = select_vis_nodes(
        dt,
        data_group=data_group,
        field_names=field_names,
        spw_names=spw_names,
        scan_names=scan_names,
        freq_min=freq_min,
        freq_max=freq_max,
        quack=quack,
        chronological=True,
    )
    if selected and uvw_probe and uvw_probe[1] is None and not defer_uvw:
        # With just one MS we know the mosaic centre before reading any samples.
        fields = np.array([sel.field_radec for sel in selected])
        scan.implicit_centre = default_phase_dir(fields[:, 0] % (2 * np.pi), fields[:, 1])
        uvw_probe = (uvw_probe[0], parse_sky_coords(scan.implicit_centre)) if scan.implicit_centre else None
    for sel in selected:
        node = dt[sel.path]
        group = node.ds.attrs["data_groups"][data_group]
        imaging_basis(sel.corr_types)
        if visibility_columns is not None:
            visibility_columns.validate(node.ds, group)
        if quack or sel.time_order is not None:
            node = node.isel(time=sel.time_index())
        ds = node.ds
        tmjd = to_mjd_time(ds.time.values)
        freqs = sel.freq
        widths = np.abs(sel.chan_widths)
        uvw = ds.UVW.values  # share the extent read without caching it on the node
        if defer_uvw:
            sample = uvw_probe_sample(node, ds.UVW.copy(deep=False, data=uvw), defer=True)
            scan.probes.setdefault(ims, []).append((sel.field_radec, sample))
        elif uvw_probe and not same_phase_centre(sel.field_radec, uvw_probe[1]):
            scan.uvw_plans[ims] = choose_uvw_plan(
                node, sel.field_radec, uvw_probe[0], scan.uvw_plans.get(ims), uvw=ds.UVW.copy(deep=False, data=uvw)
            )
        uvw = uvw[~np.isnan(uvw).any(axis=-1)]
        if uvw.size:
            max_blength = max(max_blength, float(np.hypot(uvw[:, 0], uvw[:, 1]).max()))
        max_freq = max(max_freq, float(freqs.max()))
        radec = np.array(sel.field_radec, dtype=np.float64)
        radec[0] = radec[0] % (2 * np.pi)  # as read_item, and the retired dask hci
        radecs.append(radec)
        all_times.append(tmjd)
        all_freqs.append(node.ds.frequency.values)  # full spw, unfiltered by freq range
        nodes[(ims, sel.path)] = PlannedNode(
            str(sel.scan_name),
            str(sel.field_name),
            tuple(map(str, node["antenna_xds"].antenna_name.values)),
            ds.time.values,
            freqs,
            len(sel.corr_types),
            frozenset(node.ds.data_vars),
            detect_beam_band(node) if auto_beam else None,
            dict(group),
        )
        ipi = tmjd.size if integrations_per_image in _WHOLE else integrations_per_image
        cpi = freqs.size if channels_per_image in _WHOLE else min(channels_per_image, freqs.size)
        times = [
            (sel.time_index(t, min(t + ipi, tmjd.size)), float(np.mean(tmjd[t : t + ipi])))
            for t in range(0, tmjd.size, ipi)
        ]
        for f0 in range(0, freqs.size, cpi):
            f1 = min(f0 + cpi, freqs.size)
            band = freqs[f0:f1]
            frequency = slice(sel.chan0 + f0, sel.chan0 + f1)
            centre, spread = float(band.mean()), float(np.ptp(band))
            band_widths = widths[f0:f1]
            bandwidth = float(band_widths.sum(dtype=np.float64)) if (band_widths > 0).all() else np.nan
            scan.bands.append((centre, spread, bandwidth))
            for ts, tm in times:
                raw.append((ims, sel.path, ts, frequency, tm, centre))
    scan.max_blength, scan.max_freq = max_blength, max_freq
    return scan


def _scan_ms(ims: int, ms_name: str, kw: dict) -> _MsScan:
    """Open, plan and close one MS: the unit of work of a planning process."""
    dt = xr.open_datatree(ms_name, **get_engine(ms_name))
    try:
        return _scan_tree(ims, dt, **kw)
    finally:
        dt.close()


def _mosaic_uvw_plan(
    probes: list[tuple[np.ndarray, UVWProbe | None]], centre: np.ndarray, engine: str
) -> UVWPlan | None:
    """Resolve one MS after the global mosaic centre is known, without reopening its tree."""
    plan = None
    for field_dir, sample in probes:
        if not same_phase_centre(centre, field_dir):
            plan = choose_uvw_plan(sample, field_dir, engine, plan)
            if plan.sampled and not plan.direct:
                break
    return plan


def _assemble_plan(
    scans: Iterable[_MsScan], images_per_chunk: int, engine: str = "auto", pool: ProcessPoolExecutor | None = None
) -> HciPlan:
    """Merge per-MS scans, in MS order, into the plan."""
    raw, radecs, all_times, all_freqs, nodes = [], [], [], [], {}
    max_blength, max_freq = 0.0, 0.0
    uvw_plans, probes = {}, {}
    implicit_centre = None
    bands = {}
    for sc in scans:
        uvw_plans.update(sc.uvw_plans)
        probes.update(sc.probes)
        implicit_centre = sc.implicit_centre
        for centre, spread, bandwidth in sc.bands:
            if centre in bands and bands[centre][1] != bandwidth:
                bandwidth = np.nan  # one frequency coordinate must describe every snapshot of this band
            bands[centre] = (spread, bandwidth)
        raw += sc.raw
        radecs += sc.radecs
        all_times += sc.all_times
        all_freqs += sc.all_freqs
        nodes.update(sc.nodes)
        max_blength = max(max_blength, sc.max_blength)
        max_freq = max(max_freq, sc.max_freq)
    if not raw:
        raise ValueError("Selection matched no data")

    out_times = np.unique([r[4] for r in raw])
    out_freqs = np.array(sorted(bands))
    channel_width, bandwidth = np.array([bands[f] for f in out_freqs]).T
    items, seen = [], set()
    for ims, path, ts, fs, tm, fm in raw:
        ti = int(np.searchsorted(out_times, tm))
        bi = int(np.searchsorted(out_freqs, fm))
        if (ti, bi) in seen:
            raise ValueError(
                f"Two partitions map to the same output image (TIME {tm}, FREQ {fm}); "
                "select fields/spws/scans so each output image has one source"
            )
        seen.add((ti, bi))
        items.append(WorkItem(ims, path, ts, fs, ti, bi, ti // images_per_chunk, nodes[(ims, path)].beam_band))
    items.sort(key=lambda it: (it.block, it.band_index, it.time_index))
    expected = Counter((it.band_index, it.block) for it in items)
    fields = np.asarray(radecs)
    if probes:
        implicit_centre = default_phase_dir(fields[:, 0], fields[:, 1])
        if implicit_centre:
            centre = parse_sky_coords(implicit_centre)
            if pool is None:
                plans = (_mosaic_uvw_plan(parts, centre, engine) for parts in probes.values())
            else:
                plans = pool.map(_mosaic_uvw_plan, probes.values(), repeat(centre), repeat(engine), chunksize=16)
            uvw_plans.update((ims, plan) for ims, plan in zip(probes, plans, strict=True) if plan is not None)
    return HciPlan(
        items=items,
        out_times=out_times,
        out_freqs=out_freqs,
        expected=dict(expected),
        channel_width=channel_width,
        field_radecs=fields,
        implicit_centre=implicit_centre,
        max_blength=max_blength,
        max_freq=max_freq,
        all_times=np.unique(np.concatenate(all_times)),
        all_freqs=np.unique(np.concatenate(all_freqs)),
        nodes=nodes,
        uvw_plans=uvw_plans,
        bandwidth=bandwidth,
    )


def plan_images(
    dts: Iterable[xr.DataTree],
    *,
    integrations_per_image: int,
    channels_per_image: int,
    images_per_chunk: int,
    data_group: str = "base",
    field_names: list[str] | None = None,
    spw_names: list[str] | None = None,
    scan_names: list[str] | None = None,
    freq_min: float = -np.inf,
    freq_max: float = np.inf,
    auto_beam: bool = False,
    quack: int = 0,
    visibility_columns: VisibilityColumns | None = None,
    uvw_probe: tuple[str, np.ndarray] | None = None,
) -> HciPlan:
    """One WorkItem per output image, with hci's time and band semantics.

    Args:
        dts: Opened MSv4 DataTrees, one per measurement set. Each is visited once, in order,
            and not used after the next is requested, so a generator may close each in turn.
        integrations_per_image: Integrations per image; -1/0/None means one image per scan.
        channels_per_image: Channels per image; -1/0/None means all selected channels.
        images_per_chunk: Output images per time block.
        data_group: Data group used to resolve the field_and_source subtable.
        field_names: Field names to keep; None keeps all.
        spw_names: Spectral window names to keep; None keeps all.
        scan_names: Scan names to keep; None keeps all.
        freq_min: Lower frequency bound in Hz, inclusive.
        freq_max: Upper frequency bound in Hz, inclusive.
        auto_beam: Identify the receiver on each full spectral window and attach it to every work item.
        quack: Timestamps to discard at each scan edge before forming image regions.
        visibility_columns: Input columns whose visibility dimensions must match the Stokes kernels.
        uvw_probe: Requested synthesis engine and explicit target phase centre for preflight.

    Returns:
        The HciPlan.

    Raises:
        ValueError: on an empty selection, a non-positive integrations_per_image or
            channels_per_image other than the whole-scan/spw sentinels, a non-positive
            images_per_chunk, or two partitions mapping to the same output image.
    """
    _check_plan_args(integrations_per_image, channels_per_image, images_per_chunk)
    kw = dict(
        integrations_per_image=integrations_per_image,
        channels_per_image=channels_per_image,
        data_group=data_group,
        field_names=field_names,
        spw_names=spw_names,
        scan_names=scan_names,
        freq_min=freq_min,
        freq_max=freq_max,
        auto_beam=auto_beam,
        quack=quack,
        visibility_columns=visibility_columns,
    )
    kw["uvw_probe"] = uvw_probe
    return _assemble_plan((_scan_tree(ims, dt, **kw) for ims, dt in enumerate(dts)), images_per_chunk)


def plan_ms(ms: list[str], *, nprocs: int = 1, log=None, **kw) -> HciPlan:
    """``plan_images`` over measurement-set paths, scanning them in ``nprocs`` processes.

    Opening an MSv4 tree costs ~2 s of mostly-Python work in xarray-ms (most of it
    probing secondary-column shapes; docs/msv4_issues.md), so a MeerKLASS tile of
    thousands of single-integration MSs takes hours to plan in one process.
    Processes, not threads: the open is GIL-bound (8 threads gave 4x, 32 threads
    less). With ``nprocs == 1`` or one MS each tree is opened and closed in turn
    in this process (#241). The plan is the same either way. The processes are spawned,
    which re-imports ``__main__`` only when it is a file: the ``pfb`` CLI (guarded) and
    stimela's python flavour (``python -c``) are safe, while a script file that calls
    ``hci`` at module level needs an ``if __name__ == "__main__":`` guard.

    Args:
        ms: Measurement-set paths.
        nprocs: Planning processes.
        log: Optional logger for progress.
        **kw: ``plan_images`` keyword arguments.

    Returns:
        The HciPlan.
    """
    images_per_chunk = kw.pop("images_per_chunk")
    _check_plan_args(kw["integrations_per_image"], kw["channels_per_image"], images_per_chunk)
    nprocs = max(1, min(nprocs, len(ms)))
    probe = kw.get("uvw_probe")
    engine = probe[0] if probe else "auto"
    kw["defer_uvw"] = len(ms) > 1 and probe is not None and probe[1] is None
    if nprocs == 1:
        return _assemble_plan((_scan_ms(ims, name, kw) for ims, name in enumerate(ms)), images_per_chunk, engine)

    def scans(ex: ProcessPoolExecutor) -> Iterable[_MsScan]:
        chunk = max(1, min(64, len(ms) // (4 * nprocs)))
        for n, sc in enumerate(ex.map(_scan_ms, range(len(ms)), ms, repeat(kw), chunksize=chunk), 1):
            if log is not None and (n % 500 == 0 or n == len(ms)):
                log.info(f"Planned {n} / {len(ms)} measurement sets")
            yield sc

    # Reuse the planning processes for the numeric probes when the centre emerges late.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=nprocs, mp_context=ctx) as ex:
        return _assemble_plan(scans(ex), images_per_chunk, engine, ex)


@pfb_logging.log_exceptions
def hci(
    ms: list[Path],
    output_dataset: str,
    log_directory: str | None = None,
    product: str = "I",
    scan_names: list[str] | None = None,
    spw_names: list[str] | None = None,
    field_names: list[str] | None = None,
    freq_range: str | None = None,
    overwrite: bool = False,
    transfer_model_from: str | None = None,
    data_column: str = "DATA",
    data_group: str = "base",
    model_column: str | None = None,
    weight_column: str | None = None,
    sigma_column: str | None = None,
    flag_column: str = "FLAG",
    gain_table: list[Path] | None = None,
    max_simul_chunks: int = 2,
    images_per_chunk: int = 128,
    spatial_chunk: int = 128,
    integrations_per_image: int = 1,
    channels_per_image: int = -1,
    channels_per_bin: int = -1,
    precision: str = "double",
    beam_model: str | None = None,
    field_of_view: float | None = 1.0,
    super_resolution_factor: float = 1.0,
    cell_size: float | None = None,
    nx: int | None = None,
    ny: int | None = None,
    psf_relative_size: float | None = None,
    robustness: float | None = None,
    target: str | None = None,
    eta: float = 1e-05,
    psf_out: bool = False,
    dirty: bool = False,
    weight_grid_out: bool = False,
    natural_grad: bool = False,
    inject_transients: str | None = None,
    filter_counts_level: float = 10,
    npix_super: int = 0,
    min_padding: float = 2.0,
    phase_dir: str | None = None,
    epsilon: float = 1e-05,
    do_wgridding: bool = True,
    double_accum: bool = True,
    nworkers: int = 1,
    nthreads: int | None = None,
    cg_tol: float = 1e-3,
    cg_maxit: int = 150,
    object_store_memory: float | None = None,
    fits_output_folder: str | None = None,
    fits_vars: list[str] | None = None,
    wgt_mode: str = "l2",
    obs_label: str | None = None,
    flag_excess_rms: float = 1.5,
    ray_address: str = "local",
    keep_ray_alive: bool = False,  # not used by CLI
    output_format: str = "legacy",
    quack: int = 0,
    uv_min: float | None = None,
    uv_max: float | None = None,
    uv_taper: float | None = None,
    uvw_engine: str = "auto",
):
    """Produce high cadence residual images from MSv4 data.

    The output store is hci's, up to chunking: a long TIME chunk
    (``images_per_chunk``) is assembled by a single writer actor while
    ``nworkers`` image actors read and grid one image each.

    See ``pfb hci --help`` for selection, gridding and output options.

    Args:
        ms: Measurement sets supplying the time and frequency samples.
        output_dataset: Destination for the image cube.
        keep_ray_alive: Leave Ray running for subsequent Python calls.
    """
    # for logging options
    opts_dict = locals().copy()

    # start timer
    time_start = time.time()

    if "://" in str(output_dataset):
        protocol = str(output_dataset).split("://")[0]
        prefix = f"{protocol}://"
    else:
        protocol = "file"
        prefix = ""

    fs = fsspec.filesystem(protocol)
    basedir = fs.expand_path("/".join(str(output_dataset).split("/")[:-1]))[0]
    if not fs.exists(basedir):
        fs.makedirs(basedir)

    oname = str(output_dataset).split("/")[-1]

    output_dataset = f"{prefix}{basedir}/{oname}"
    opts_dict["output_dataset"] = output_dataset

    # logs and fits need a file system
    if fits_output_folder is None:
        fits_output_folder = Path(basedir) / f"{oname}_fits"
    else:
        fits_output_folder = Path(fits_output_folder)
    opts_dict["fits_output_folder"] = fits_output_folder
    # only materialise it if something will be written there
    if fits_vars is not None:
        fits_output_folder.mkdir(parents=True, exist_ok=True)

    if log_directory is None:
        log_directory = Path(basedir) / "pfb_logs"
    else:
        log_directory = Path(log_directory)
    opts_dict["log_directory"] = log_directory
    log_directory.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    logname = f"{str(log_directory)}/hci_{timestamp}.log"
    pfb_logging.log_to_file(logname)
    uv_selection = UVSelection(uv_min, uv_max, uv_taper)
    validate_uvw_engine(uvw_engine)
    phases = PhaseClock(log)

    if nthreads is None:
        nthreads = psutil.cpu_count(logical=True)
        ncpu = psutil.cpu_count(logical=False)
        nthreads = nthreads // 2
        ncpu = ncpu // 2
    else:
        ncpu = np.minimum(psutil.cpu_count(logical=False), nthreads)
    opts_dict["nthreads"] = nthreads
    log.info(f"Using {nworkers} workers with {nthreads} threads per worker")

    remprod = product.upper().strip("IQUV")
    if len(remprod):
        log.error_and_raise(f"Product {remprod} not yet supported", NotImplementedError)

    # ducc only refuses an unreachable epsilon when it is handed data; say so up front (#340)
    try:
        check_gridder_epsilon(precision, epsilon, do_wgridding=do_wgridding)
    except ValueError as e:
        log.error_and_raise(str(e), ValueError)

    msnames = []
    for ms_name in map(str, ms):
        matches = glob_uris(ms_name)
        if not matches:
            log.error_and_raise(f"No MS at {ms_name}", ValueError)
        msnames += matches
    ms = msnames
    opts_dict["ms"] = ms
    gain_revisions = None
    if gain_table is not None:
        try:
            gain_table, gain_revisions = resolve_gain_terms(gain_table, len(ms))
        except (ValueError, FileNotFoundError) as e:
            log.error_and_raise(str(e), type(e))
        opts_dict["gain_table"] = gain_table

    log.log_options_dict(opts_dict, title="HCI options")

    # refusals before any I/O-heavy work
    if output_format not in ("legacy", "xradio"):
        log.error_and_raise(f"Unknown --output-format {output_format!r}; expected legacy or xradio", ValueError)
    if quack < 0:
        log.error_and_raise("--quack must be non-negative", ValueError)
    if weight_grid_out and robustness is None:
        log.error_and_raise("--weight-grid-out requires --robustness", ValueError)
    if transfer_model_from is not None:
        log.error_and_raise("Use the degrid app to populate a model column instead", NotImplementedError)
    if spatial_chunk < 1:
        log.error_and_raise(f"spatial_chunk must be >= 1 (got {spatial_chunk})", ValueError)
    if max_simul_chunks < 1:
        log.error_and_raise(f"max_simul_chunks must be >= 1 (got {max_simul_chunks})", ValueError)
    if nworkers < 1:
        log.error_and_raise(f"nworkers must be >= 1 (got {nworkers})", ValueError)
    try:
        beam_band = hci_beam_band(beam_model)
    except ValueError as e:
        log.error_and_raise(str(e), ValueError)

    fds_fs, fds_url = uri_and_fs(output_dataset)
    if fds_fs.exists(fds_url) and not overwrite:
        log.error_and_raise(f"{output_dataset} exists. Set overwrite to overwrite it. ", RuntimeError)

    if freq_range is not None:
        fmin, fmax = freq_range.strip(" ").split(":")
        freq_min = float(fmin) if len(fmin) > 0 else -np.inf
        freq_max = float(fmax) if len(fmax) > 0 else np.inf
    else:
        freq_min = -np.inf
        freq_max = np.inf

    dc1, dc2, operator = parse_data_column(data_column)
    if gain_table is not None and operator is not None:
        log.warning(gain_arithmetic_warning(dc1, dc2, operator))
    if dirty and operator != "-" and model_column is None:
        log.warning("--dirty with nothing subtracted from the data: the dirty cube will equal the residual cube")
    visibility_columns = VisibilityColumns(dc1, dc2, operator, model_column, uncertainty=sigma_column or weight_column)
    log.info("Planning images")
    # one MS open at a time (#241); the plan keeps what the checks below need
    nplan = min(nworkers, _PLAN_PROCS, len(os.sched_getaffinity(0)))
    try:
        plan = plan_ms(
            ms,
            nprocs=nplan,
            uvw_probe=(uvw_engine, parse_sky_coords(phase_dir) if phase_dir else None),
            log=log,
            integrations_per_image=integrations_per_image,
            channels_per_image=channels_per_image,
            images_per_chunk=images_per_chunk,
            data_group=data_group,
            field_names=field_names,
            spw_names=spw_names,
            scan_names=scan_names,
            freq_min=freq_min,
            freq_max=freq_max,
            auto_beam=beam_band == "AUTO",
            visibility_columns=visibility_columns,
            quack=quack,
        )
    except ValueError as e:
        # receiver detection and scan selection refuse here; keep it in the log
        log.error_and_raise(str(e), ValueError)
    phases.lap("Plan")

    # MSv2 column names -> the data group's MSv4 variables
    wanted = [dc1, dc2, model_column, visibility_columns.uncertainty, flag_column]
    for (ims, path), pn in plan.nodes.items():  # every node, not just the first: fail now, not in a worker
        missing = [n for n in wanted if n is not None and resolve_ms_column(n, pn.data_group) not in pn.data_vars]
        if missing:
            log.error_and_raise(
                f"{missing} not found in data group {data_group!r} of {ms[ims]} node {path}; "
                f"have {sorted(pn.data_vars)}",
                ValueError,
            )

    if gain_table is not None:
        # coordinates only, with the workers' own selection and alignment: fail now, not hours in
        missing_ants = {}
        for (ims, path), pn in plan.nodes.items():
            try:
                grid = node_gain_grid(
                    gain_table[ims],
                    pn.scan_name,
                    pn.times_unix,
                    pn.freqs,
                    field_name=pn.field_name,
                    antenna_names=pn.antenna_names,
                    wgt_mode=wgt_mode,
                    ncorr=pn.ncorr,
                    revision=gain_revisions[ims],
                )
            except ValueError as e:
                log.error_and_raise(
                    f"Gain term {gain_table[ims]} does not apply to {ms[ims]} node {path}: {e}", ValueError
                )
            missing_ants.setdefault(ims, set()).update(grid.missing)
        for ims, missing in missing_ants.items():
            if missing:
                log.warning(f"Antennas {sorted(missing)} are not in {gain_table[ims]}; their data will be flagged")

    if sigma_column is not None:
        log.info(f"Initialising weights from {sigma_column} column")
    elif weight_column is not None:
        log.info(f"Using weights from {weight_column} column")
    else:
        log.info("No weights provided, using unity weights")

    # image size and centre
    if phase_dir is None:
        phase_dir = plan.implicit_centre
    nx, ny, nx_psf, ny_psf, cell_n, cell_rad, cell_deg = set_image_size(
        plan.max_blength,
        plan.max_freq,
        field_of_view,
        super_resolution_factor,
        cell_size=cell_size,
        nx=nx,
        ny=ny,
        psf_oversize=psf_relative_size,  # 128 pix if not specified
        log=log,
    )
    if natural_grad and (nx_psf, ny_psf) != (2 * nx, 2 * ny):
        log.error_and_raise(
            f"--natural-grad needs a PSF twice the image size ({2 * nx}x{2 * ny}), got {nx_psf}x{ny_psf}; "
            "set --psf-relative-size 2",
            ValueError,
        )
    # Keep the CLI and native HCI target requirements aligned.
    if target is not None and importlib.util.find_spec("pyrap") is None:
        log.error_and_raise(
            "--target needs python-casacore: install pfb-imaging[casacore]",
            ImportError,
        )
    if phase_dir is not None:
        log_uvw_plans(log, ms, plan.uvw_plans)
    out_ra_deg, out_dec_deg = image_centre_deg(
        plan.field_radecs[:, 0], plan.field_radecs[:, 1], phase_dir, target, plan.out_times
    )

    # Build and check every beam before the scaffold, so a staging failure or a
    # beam that cannot cover the selected channels stops the run before an
    # existing cube is deleted. An explicit band ships its built wizard; auto
    # ships one Multiton recipe per receiver, built once per worker.
    auto_wizards = {}
    beam_wizard = None
    if beam_band is not None:
        auto = beam_band == "AUTO"
        ranges = beam_frequency_ranges(
            (node.beam_band if auto else beam_band, node.freqs) for node in plan.nodes.values()
        )
        log.info(f"Initialising meerkat-beams BeamWizards for {', '.join(sorted(ranges))}")
        for band, bounds in ranges.items():
            wizard = hci_beam_wizard(band)
            try:
                wizard.check_freqs(bounds)
            except ValueError as e:
                log.error_and_raise(f"beam {band}: {e}", ValueError)
            if auto:
                auto_wizards[band] = Multiton(hci_beam_wizard, band)
            else:
                beam_wizard = wizard
            del wizard
        phases.lap("Beam wizard")

    log.info("Creating scaffold for stacked cube")
    scaffold, _ = build_scaffold(
        plan.out_times,
        plan.out_freqs,
        out_ra_deg,
        out_dec_deg,
        product,
        beam_model is not None,
        psf_out,
        nx,
        ny,
        nx_psf,
        ny_psf,
        cell_deg,
        spatial_chunk=spatial_chunk,
        images_per_chunk=images_per_chunk,
        obs_label=obs_label,
        dirty_out=dirty,
        weight_grid_shape=(padded_axis_size(ny, min_padding), padded_axis_size(nx, min_padding))
        if weight_grid_out
        else None,
    )
    # Any subset of IQUV is imaged, its planes in IQUV order. Say up front when
    # a requested FITS image cannot label them on its STOKES axis (IQV, IUV).
    if fits_vars and any(
        "STOKES" in scaffold[var].dims and scaffold[var].dims[-1] in ("X", "X_PSF", "U")
        for var in fits_vars
        if var in scaffold.data_vars
    ):
        warning = stokes_axis_warning(list(scaffold.STOKES.values))
        if warning is not None:
            log.warning(warning)

    if output_format == "xradio":
        # the legacy channel_width variable is max - min of the channel centres
        # (0 Hz for one channel); XRadio's channel_width is the band's actual width
        if (
            plan.bandwidth is None
            or plan.bandwidth.shape != plan.out_freqs.shape
            or not plan.bandwidth.size
            or not np.all(np.isfinite(plan.bandwidth) & (plan.bandwidth > 0))
        ):
            log.error_and_raise(
                "--output-format xradio needs a consistent, finite positive CHAN_WIDTH on every selected band",
                ValueError,
            )
        scaffold = xradio_scaffold(scaffold, plan.bandwidth[0])

    # every refusal is behind us: only now may an existing cube go
    if fds_fs.exists(fds_url):
        log.info(f"Overwriting {output_dataset}")
        fds_fs.rm(fds_url, recursive=True)
    fds_fs.makedirs(fds_url, exist_ok=True)

    scaffold.to_zarr(output_dataset, mode="w", compute=False)
    nstokes = len(set(product))
    nband = plan.out_freqs.size
    log.info(
        f"Cube size = (n_stokes={nstokes}, n_freq={nband}, n_time={plan.out_times.size}, n_y={ny}, n_x={nx}); "
        f"{len(plan.items)} images"
    )
    chunk = scaffold.cube.encoding.get("chunks") or tuple(c[0] for c in scaffold.cube.chunks)
    log.info(f"Cube chunks = {dict(zip(scaffold.cube.dims, chunk))}: {np.prod(chunk) * 4 / 2**20:.1f} MiB uncompressed")

    per_image = sum(np.prod(scaffold[v].shape[-2:]) for v in IMAGE_VARS if v in scaffold)
    est = max_simul_chunks * nband * images_per_chunk * per_image * nstokes * 4  # float32 slabs
    log.info(
        f"Writer holds up to {max_simul_chunks} time blocks of {images_per_chunk} images per band: "
        f"~{est / 2**30:.1f} GiB"
    )
    if est > psutil.virtual_memory().available:
        log.warning("Writer estimate exceeds available memory; reduce --images-per-chunk or --max-simul-chunks")

    if inject_transients is not None:
        # needs the full (time, freq) domain, which no single worker sees
        log.info("Computing transient spectra")
        write_transient_spectra(inject_transients, plan.all_times, plan.all_freqs)

    cfg = HciConfig(
        dc1=dc1,
        dc2=dc2,
        operator=operator,
        model_column=model_column,
        weight_column=weight_column,
        dirty=dirty,
        weight_grid_out=weight_grid_out,
        sigma_column=sigma_column,
        flag_column=flag_column,
        product=product,
        precision=precision,
        nx=nx,
        ny=ny,
        cell_rad=cell_rad,
        psf_relative_size=psf_relative_size,
        phase_dir=phase_dir,
        target=target,
        uv_selection=uv_selection,
        robustness=robustness,
        min_padding=min_padding,
        filter_counts_level=filter_counts_level,
        npix_super=npix_super,
        channels_per_bin=channels_per_bin,
        epsilon=epsilon,
        do_wgridding=do_wgridding,
        double_accum=double_accum,
        natural_grad=natural_grad,
        eta=eta,
        cg_tol=cg_tol,
        cg_maxit=cg_maxit,
        psf_out=psf_out,
        wgt_mode=wgt_mode,
        inject_transients=inject_transients,
        nthreads=nthreads,
    )
    gc.collect()  # every planning tree is closed; drop what they left in cycles
    phases.lap("Checks and scaffold")

    resize_thread_pool(nthreads)
    env_vars = set_envs(nthreads, ncpu, log=log)
    init_ray(
        nworkers + 2,
        ray_address=ray_address,
        runtime_env={"env_vars": {**env_vars, **profile_env()}, "worker_process_setup_hook": setup_ray_worker},
        object_store_memory=None if object_store_memory is None else object_store_memory * 1e9,
        log=log,
    )
    phases.lap("Ray start")
    actors = []
    try:
        beam_ref = None
        if auto_wizards:
            beam_ref = ray.put(auto_wizards)
        elif beam_wizard is not None:
            beam_ref = ray.put(beam_wizard)
            del beam_wizard
        # nominal CPU claims: a real claim can deadlock scheduling (D8)
        writer = ray.remote(num_cpus=1e-2)(CubeWriterImpl).remote(
            output_dataset, plan.expected, images_per_chunk, plan.channel_width, flag_excess_rms
        )
        actors.append(writer)
        workers = [
            ray.remote(num_cpus=1e-2)(HciWorkerImpl).remote(
                ms,
                cfg,
                nx_psf,
                ny_psf,
                data_group,
                gain_table,
                beam_ref,
                plan.uvw_plans,
                gain_revisions=gain_revisions,
            )
            for _ in range(nworkers)
        ]
        actors += workers
        # waiting here keeps actor start-up (imports, MS opens) out of the imaging phase
        ray.get([a.__ray_ready__.remote() for a in actors])
        phases.lap("Actor start")
        stats = _dispatch(plan, workers, writer, max_simul_chunks)
        phases.lap("Imaging", mem=True)
        _log_utilisation(stats)
        ray.get([w.close.remote() for w in workers])
        out = ray.get(writer.finalise.remote())
        log.info(f"Flagged {out['nflagged']} images with excess rms")
        phases.lap("Finalise")
        dump_timeline(log)
    finally:
        # actors would outlive this call under keep_ray_alive; killing one also
        # fails its pending tasks, which is the error path's cancellation
        for actor in actors:
            with contextlib.suppress(Exception):  # the original error, if any, must win
                ray.kill(actor)
        if not keep_ray_alive:
            ray.shutdown()

    if fits_vars is not None:
        write_fits_vars(fds_url, fits_vars, fits_output_folder, images_per_chunk, log)
        phases.lap("FITS")

    phases.summary()
    log.info(f"All done after {time.time() - time_start}s")


_WORKER_TIMES = ("wall_s", "cpu_s", "read_s", "wait_s") + tuple(f"{k}_s" for k in IMAGE_SECTIONS)


def _image_times(mem: dict) -> str:
    """The per-image part of a progress line: the read and where the imaging time went."""
    parts = " ".join(f"{k} {mem[f'{k}_s']:.1f}" for k in IMAGE_SECTIONS)
    return f" | read {mem['read_s']:.1f} s (blocked {mem['wait_s']:.1f}) {parts}"


def _log_utilisation(stats: dict) -> None:
    """Summarise where the workers' time went over the imaging phase.

    ``busy`` is the summed call wall time over ``nworkers x`` the phase's wall time; the
    rest is idle, charged by the dispatcher to why each idle worker had no work: ``writer``
    (backpressure: too many unacknowledged writer calls), ``window`` (the next item is in a
    time block beyond ``--max-simul-chunks``) or ``drain`` (nothing left to hand out).
    """
    n, nw, span = stats["nimages"], stats["nworkers"], stats["wall_s"]
    if not n or span <= 0:
        return
    t = stats["times"]
    capacity = nw * span
    per = " ".join(f"{k} {t[f'{k}_s'] / n:.2f}" for k in IMAGE_SECTIONS)
    idle = " ".join(f"{k} {100 * v / capacity:.0f}%" for k, v in stats["idle_s"].items())
    log.info(
        f"Workers: {n} images in {span:.0f} s on {nw} workers ({n / span:.2f} images/s); "
        f"busy {100 * t['wall_s'] / capacity:.0f}% "
        f"(blocked on reads {100 * t['wait_s'] / capacity:.0f}%), idle: {idle or 'none'}; "
        f"per image (s): call {t['wall_s'] / n:.2f} read {t['read_s'] / n:.2f} "
        f"blocked {t['wait_s'] / n:.2f} {per}; cores per busy worker {t['cpu_s'] / max(t['wall_s'], 1e-9):.1f}"
    )
    w = stats["writer"]
    if w["adds"]:
        log.info(
            f"Writer: busy {100 * w['busy_s'] / span:.0f}% of the imaging phase; {w['adds']} adds "
            f"({1e3 * (w['busy_s'] - w['write_s']) / w['adds']:.0f} ms each); {w['slabs']} slabs, "
            f"{w['write_s']:.0f} s writing {w['write_gb']:.1f} GB "
            f"({w['write_gb'] / max(w['write_s'], 1e-9):.2f} GB/s, {w['write_s'] / max(w['slabs'], 1):.1f} s per slab)"
        )


def _dispatch(plan: HciPlan, workers: list, writer, max_open: int) -> dict:
    """Deal items to workers with a one-item lookahead; at most ``max_open`` time blocks in the writer.

    Each worker's next item is promised at call time so its prefetch is always for an item it
    will receive. A promise is made only when the allowed window still holds an item for every
    other idle, unpromised worker, so a narrow window keeps every worker busy, not half. Image
    refs go straight from worker to writer; the driver only sees telemetry.
    A worker is free again as soon as its own image call finishes, not when the writer has
    stored the image: Ray runs an actor's calls in submission order, so gating on the writer
    would make every worker wait on every earlier writer call (head-of-line blocking). Writer
    acks drive slab accounting only, and at most ``2 * len(workers)`` of them are outstanding.

    Args:
        plan: The image plan; items are sorted by (block, band, time).
        workers: HciWorkerImpl actor handles.
        writer: The CubeWriterImpl actor handle.
        max_open: Maximum number of time blocks open in the writer at once.

    Returns:
        Telemetry for ``_log_utilisation``: ``nimages``, ``nworkers``, ``wall_s`` (dispatch
        span), ``times`` (worker times summed over images), ``idle_s`` (idle worker-seconds
        by reason) and ``writer`` (``CubeWriterImpl.stats``).

    Raises:
        Exception: The first worker or writer error, re-raised as Ray delivers it; a worker's
            error is preferred over the writer error it causes.
        RuntimeError: If dispatch stalls with work remaining (a bug).
    """
    queue = deque(plan.items)
    slabs_left = Counter(block for _, block in plan.expected)  # block -> slabs not yet written
    promised: dict[int, WorkItem] = {}
    idle = list(range(len(workers)))
    imaging: dict = {}  # worker telemetry ref -> (worker index, item)
    writing: dict = {}  # writer ack -> (item, worker telemetry ref)
    max_writing = 2 * len(workers)
    nitems = len(plan.items)
    ndone = 0
    times = dict.fromkeys(_WORKER_TIMES, 0.0)
    idle_s = {"writer": 0.0, "window": 0.0, "drain": 0.0}
    t_start = time.perf_counter()

    def allowed(item: WorkItem) -> bool:
        lowest_open = min(slabs_left) if slabs_left else np.iinfo(np.int64).max
        return item.block < lowest_open + max_open

    def spare(nwanted: int) -> bool:
        """More than ``nwanted`` allowed items are queued (the queue is sorted by block)."""
        n = 0
        for it in queue:
            if not allowed(it):
                return False
            n += 1
            if n > nwanted:
                return True
        return False

    while queue or promised or imaging or writing:
        for w in list(idle):
            if len(writing) >= max_writing:
                break  # backpressure: the writer is behind
            if w in promised:
                item = promised.pop(w)
            elif queue and allowed(queue[0]):
                item = queue.popleft()
            else:
                continue
            # promise a next item only if every other idle, unpromised worker can still get one
            # now: in a window narrower than the pool, lookahead would idle half the workers
            waiting = sum(1 for v in idle if v != w and v not in promised)
            nxt = queue.popleft() if spare(waiting) else None
            if nxt is not None:
                promised[w] = nxt
            img_ref, mem_ref = workers[w].image.options(num_returns=2).remote(item, nxt)
            imaging[mem_ref] = (w, item)
            writing[writer.add.remote(img_ref)] = (item, mem_ref)
            idle.remove(w)
        if not imaging and not writing:
            raise RuntimeError("hci dispatch stalled with work remaining; this is a bug")
        if idle:
            if len(writing) >= max_writing:
                why = "writer"
            elif queue:
                why = "window"
            else:
                why = "drain"
        t_wait = time.perf_counter()
        (ref,), _ = ray.wait(list(imaging) + list(writing), num_returns=1)
        if idle:
            idle_s[why] += len(idle) * (time.perf_counter() - t_wait)
        if ref in imaging:
            w, item = imaging.pop(ref)
            try:
                mem = ray.get(ref)
            except Exception:
                log.error(f"Failed on {item}")
                raise
            idle.append(w)
            ndone += 1
            for k in _WORKER_TIMES:
                times[k] += mem[k]
            log.info(
                f"Imaged: {ndone} / {nitems} [{format_memory(mem)}{_image_times(mem)}]", extra=pfb_logging.NO_MARKUP
            )
            continue
        item, mem_ref = writing.pop(ref)
        try:
            slab = ray.get(ref)
        except Exception:
            log.error(f"Failed writing {item}")
            ray.get(mem_ref)  # re-raises the worker's own error if it failed there
            raise
        if slab is not None:
            (band, block), wmem = slab
            log.info(f"Wrote band {band} block {block}: writer [{format_memory(wmem)}]", extra=pfb_logging.NO_MARKUP)
            slabs_left[block] -= 1
            if slabs_left[block] == 0:
                del slabs_left[block]
    return {
        "nimages": ndone,
        "nworkers": len(workers),
        "wall_s": time.perf_counter() - t_start,
        "times": times,
        "idle_s": idle_s,
        "writer": ray.get(writer.stats.remote()),
    }
