"""Share one core budget and one memory budget between the imager's passes (#399).

The imager runs two Ray passes with very different tasks. Pass 1 runs many small
tasks that spend most of their time reading the MS. Pass 2 runs one task per
output image, and gridding dominates it. One ``--ncpu`` and one ``--mem-limit``
are shared out afresh by each pass (wiki glossary: core budget, concurrent tasks):

* every task claims its threads as Ray CPUs and its estimated peak as Ray
  ``memory``, so Ray itself holds each pass inside both budgets, per node;
* :func:`plan_pass` chooses each pass's threads per task, from how many tasks
  can run at once under both budgets.

The per-task estimates below are computed from array shapes and dtypes before a
task runs. Their terms follow the allocations alive together at each task's
peak, and their constants were measured with memray on the ESO137 production
command and five configurations of a 2-scan MS (wiki memory-and-ray.md,
"Pass 2 holds one partition at a time"; D68).
"""

import math
import os
from dataclasses import dataclass
from pathlib import Path

import psutil

GIB = 2**30
CGROUP_ROOT = "/sys/fs/cgroup"
PROC_CGROUP = "/proc/self/cgroup"
# a cgroup v1 limit at or above this means none (the kernel reports ~2**63)
_V1_UNLIMITED = 2**62

# Measured constants (D68). Every estimate is multiplied by MARGIN: across the
# ESO137 production run and five 2-scan configurations, the worst pass-2 image
# needed 1/0.90 of its unmargined estimate, so 1.12 covers every task measured.
MARGIN = 1.12
# pass 1: RSS per byte the task loads from the MS (the loaded columns, their
# Stokes products and BDA's outputs), and a worker's resident baseline
P1_PER_LOADED_BYTE = 3.49
P1_WORKER_BASELINE = 1.6 * GIB
# pass 2: ducc's grid, per pixel of the PSF it grids, at the measured visibility
# densities (26-50 B, rising with them; 45 B on production data)
DUCC_BYTES_PER_PIXEL = 45.0
# the transferred model, cached per worker, plus its render
MODEL_FACTOR = 1.07
P2_WORKER_BASELINE = 1.9 * GIB
# threads per pass-1 task: its tasks mostly read the MS, and 2 beat 1 and 3
P1_THREADS = 2


def _cgroup_dirs(root: str, proc_cgroup: str) -> dict[str, list[Path]]:
    """The process's cgroup directories per controller, innermost first.

    A limit set on any ancestor applies too: SLURM limits the job's cgroup and
    runs the task in a child of it. Inside a container with its own cgroup
    namespace the process sits at ``/``, which is the container's cgroup.

    Args:
        root: where the cgroup hierarchy is mounted.
        proc_cgroup: the process's cgroup membership file.

    Returns:
        ``"v2"`` (the unified hierarchy) or a v1 controller name -> directories.
    """
    try:
        lines = Path(proc_cgroup).read_text().splitlines()
    except OSError:
        return {}
    dirs = {}
    for line in lines:
        _, controllers, rel = line.split(":", 2)
        path = Path(rel.strip() or "/")
        chain = [path, *path.parents]
        if controllers == "":
            dirs["v2"] = [Path(root) / p.relative_to("/") for p in chain]
        else:
            for name in controllers.split(","):
                dirs[name] = [Path(root) / name / p.relative_to("/") for p in chain]
    return dirs


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _inactive_file(stat: str | None, key: str) -> int:
    for line in (stat or "").splitlines():
        name, _, value = line.partition(" ")
        if name == key:
            return int(value)
    return 0


def available_cpus(root: str = CGROUP_ROOT, proc_cgroup: str = PROC_CGROUP) -> int:
    """Logical CPUs this process may use: its affinity, capped by any cgroup CPU quota.

    ``psutil.cpu_count`` reports the host's CPUs, which overcommits a SLURM job,
    a ``docker --cpus`` container or a ``taskset`` run (#399 review).

    Args:
        root: where the cgroup hierarchy is mounted.
        proc_cgroup: the process's cgroup membership file.

    Returns:
        At least 1.
    """
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    dirs = _cgroup_dirs(root, proc_cgroup)
    for d in dirs.get("v2", []):
        quota, _, period = (_read(d / "cpu.max") or "max").partition(" ")
        if quota != "max":
            ncpu = min(ncpu, math.ceil(int(quota) / int(period)))
    for d in dirs.get("cpu", []):
        quota = _read(d / "cpu.cfs_quota_us")
        period = _read(d / "cpu.cfs_period_us")
        if quota is not None and period is not None and int(quota) > 0:
            ncpu = min(ncpu, math.ceil(int(quota) / int(period)))
    return max(1, ncpu)


def available_memory(root: str = CGROUP_ROOT, proc_cgroup: str = PROC_CGROUP) -> int:
    """Bytes this process may still allocate: the host's available memory, capped by any cgroup limit.

    ``psutil.virtual_memory().available`` reports the host's, which overcommits a
    SLURM job or a ``docker --memory`` container (#399 review). Within a cgroup,
    what is available is its limit less its usage, with its inactive page cache
    counted as available, as the kernel would reclaim it.

    Args:
        root: where the cgroup hierarchy is mounted.
        proc_cgroup: the process's cgroup membership file.

    Returns:
        Bytes.
    """
    avail = psutil.virtual_memory().available
    dirs = _cgroup_dirs(root, proc_cgroup)
    for d in dirs.get("v2", []):
        limit = _read(d / "memory.max")
        used = _read(d / "memory.current")
        if limit not in (None, "max") and used is not None:
            used = int(used) - _inactive_file(_read(d / "memory.stat"), "inactive_file")
            avail = min(avail, max(0, int(limit) - used))
    for d in dirs.get("memory", []):
        limit = _read(d / "memory.limit_in_bytes")
        used = _read(d / "memory.usage_in_bytes")
        if limit is not None and used is not None and int(limit) < _V1_UNLIMITED:
            used = int(used) - _inactive_file(_read(d / "memory.stat"), "total_inactive_file")
            avail = min(avail, max(0, int(limit) - used))
    return avail


def pass1_task_bytes(
    loaded_bytes: int,
    counts_cells: int,
    accum_itemsize: int,
    ncorr: int = 1,
    nvis: int = 0,
    itemsize: int = 8,
    gain_cells: int = 0,
) -> int:
    """Estimated peak RSS of one pass-1 task, margin included.

    ``P1_PER_LOADED_BYTE`` was measured on Stokes I. It matches what
    ``stokes_vis`` holds at ``weight_data``: the loaded columns, their casts to
    ``--precision`` and one output product (complex visibilities and real
    weights) for 4-correlation data. Each further output correlation adds one
    such product, counted from ``nvis`` (#399 review: code-derived, not measured).
    The dense accumulators (``compute_sparse_counts``: one weight-sum grid per
    output correlation and the int32 counts grid) are counted whole, with their
    uint8 touched-mask. Their pages are touched only where the task's samples
    land, but a task covering much of the uv plane touches most of them. The
    per-visibility raw-sample counts carried through the averaging (a float64
    and an int64 array, #432) are counted from ``nvis`` (code-derived, not
    measured). Thermal-noise propagation adds a float64 variance companion per Stokes and,
    during averaging, its output accumulator and normalisation buffers.
    The output bin count is bounded by the input sample count.

    Args:
        loaded_bytes: bytes of the MS variables ``stokes_vis`` loads (the lazy
            node subset's ``nbytes``).
        counts_cells: cells of the counts grid (``counts_nx * counts_ny``).
        accum_itemsize: itemsize the counts accumulate in (8 under ``--double-accum``).
        ncorr: output correlations.
        gain_cells: time x channel x antenna solution cells for this piece (singleton axes broadcast).
        nvis: visibilities per correlation the task loads (time x baseline x channel).
        itemsize: the tree's real itemsize (4 single, 8 double).

    Returns:
        Bytes.
    """
    products = (ncorr - 1) * 3 * itemsize * nvis + 16 * nvis
    counts = (ncorr * accum_itemsize + 4 + 1) * counts_cells
    sigma_buffers = 3 * 8 * ncorr * nvis
    peak = P1_PER_LOADED_BYTE * loaded_bytes + products + counts + sigma_buffers + P1_WORKER_BASELINE
    if gain_cells:
        # Source/antenna-aligned solutions, casts and inverse matrices, each at most four complex128s.
        # Gathering the two antenna flag arrays and their OR costs three boolean grids.
        peak += gain_cells * 4 * 4 * 16 + 3 * nvis
    return int(MARGIN * peak)


def pass2_image_bytes(
    partition_bytes: list[int],
    npix: int,
    npsf: int,
    ncorr: int,
    itemsize: int,
    counts_cells: int,
    model_bytes: int = 0,
    counts_planes: int | None = None,
) -> int:
    """Estimated peak RSS of one pass-2 task (one output image), margin included.

    Pass 2 holds one partition at a time, and peaks in the larger of two phases
    for its largest partition: concatenating it (its pieces and their concat,
    two copies) or gridding its PSF (one copy, the partition's products and
    ducc's grid). Both phases also hold the image-space sums, the dense applied
    counts grid, the cached transferred model and the worker's baseline.

    Args:
        partition_bytes: in-memory bytes of each partition's scratch pieces.
        npix: image pixels (``nx * ny``).
        npsf: PSF pixels, or 0 without ``--psf``.
        ncorr: output correlations.
        itemsize: the tree's real itemsize (4 single, 8 double).
        counts_cells: cells of the applied density grid, or 0 under natural weighting.
        model_bytes: in-memory bytes of the transferred model, or 0 without one.
        counts_planes: planes of the applied density grid: 1 for the counts
            (shared by every correlation, #432), ``ncorr`` (the default) for
            the weight sums.

    Returns:
        Bytes.
    """
    csize = 2 * itemsize
    part = max(partition_bytes)
    model = model_bytes > 0
    # dirty, beam and bdirty sums (+ model, residual, bresidual), and the psf sum
    sums = ncorr * (itemsize * npix * (6 if model else 3) + itemsize * npsf)
    # the partition's DIRTY and BEAM (+ RESIDUAL), PSF and PSFHAT
    prod = ncorr * (itemsize * npix * (3 if model else 2) + itemsize * npsf + csize * npsf // 2)
    planes = ncorr if counts_planes is None else counts_planes
    fixed = planes * itemsize * counts_cells + MODEL_FACTOR * model_bytes + P2_WORKER_BASELINE
    concat = 2 * part + sums + fixed
    grid = part + sums + prod + DUCC_BYTES_PER_PIXEL * ncorr * (npsf or npix) + fixed
    return int(MARGIN * max(concat, grid))


@dataclass(frozen=True)
class PassPlan:
    """How one pass shares the core and memory budgets.

    Attributes:
        nconcurrent: tasks that can run at once under both budgets.
        nthreads: threads each task is given.
        task_cpus: Ray CPUs each task claims (its threads).
    """

    nconcurrent: int
    nthreads: int
    task_cpus: int


def plan_pass(
    ntasks: int,
    ncpu: int,
    node_cpus: int,
    task_bytes: list[int],
    mem_limit: int,
    node_memory: int | None = None,
    nthreads: int | None = None,
) -> PassPlan:
    """Concurrency and threads for one pass.

    With ``nthreads`` given (pass 1), each task gets that many threads and the
    pass runs ``ncpu // nthreads`` tasks at once. Without it (pass 2), the pass
    runs as many tasks at once as the budgets allow, at most one per task, and
    shares ``ncpu`` out between them. Either way the memory budget caps the
    concurrency at what the largest tasks fit in, and no task claims more
    threads or memory than one node has, or Ray could never schedule it.

    Args:
        ntasks: tasks in the pass.
        ncpu: the core budget.
        node_cpus: CPUs of the largest node in the cluster.
        task_bytes: each task's estimated peak, margin included.
        mem_limit: the memory budget, in bytes.
        node_memory: Ray memory of the largest node, in bytes; None for ``mem_limit``.
        nthreads: fixed threads per task, or None to derive them.

    Returns:
        The pass's plan.

    Raises:
        ValueError: if the largest task alone does not fit in ``mem_limit`` or on one node.
    """
    if ntasks < 1:
        raise ValueError(f"a pass needs at least one task, got {ntasks}")
    largest = max(task_bytes)
    if largest > mem_limit:
        raise ValueError(
            f"one task needs an estimated {largest / GIB:.1f} GiB, more than the "
            f"memory budget of {mem_limit / GIB:.1f} GiB"
        )
    if node_memory is not None and largest > node_memory:
        raise ValueError(
            f"one task needs an estimated {largest / GIB:.1f} GiB, more than the "
            f"{node_memory / GIB:.1f} GiB of memory on the cluster's largest node"
        )
    # the largest tasks, run together, must fit: a conservative cap that holds
    # whatever order Ray starts them in
    by_mem = 0
    used = 0
    for nbytes in sorted(task_bytes, reverse=True):
        if used + nbytes > mem_limit:
            break
        used += nbytes
        by_mem += 1
    cap = min(ntasks, by_mem)
    if nthreads is not None:
        nthreads = max(1, min(nthreads, node_cpus, ncpu))
        nconcurrent = max(1, min(cap, ncpu // nthreads))
    else:
        nconcurrent = max(1, min(cap, ncpu))
        nthreads = max(1, min(ncpu // nconcurrent, node_cpus))
    return PassPlan(nconcurrent=nconcurrent, nthreads=nthreads, task_cpus=nthreads)
