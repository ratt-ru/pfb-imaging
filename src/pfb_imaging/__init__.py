"""Radio interferometric imaging and runtime configuration for drivers and Ray workers."""

import ctypes
import importlib
import json
import logging
import os
import platform
import resource
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version

from pfb_imaging.utils import logging as pfb_logging

__version__ = "0.1.0rc1"
pfb_version = version("pfb-imaging")
# x86_64 aliases across the platforms we care about. platform.machine() reports
# "x86_64" on Linux/macOS and "AMD64" on Windows.
_X86_MACHINES = ("x86_64", "AMD64", "amd64")


def _tbb_available():
    """True when the `tbb` distribution is installed in this environment."""
    try:
        importlib.metadata.distribution("tbb")
    except PackageNotFoundError:
        return False
    return True


def _default_threading_layer():
    """Numba threading layer to request for this environment.

    Numba treats an explicit NUMBA_THREADING_LAYER as a demand, not a
    preference: if the named layer cannot be loaded it raises

        ValueError: No threading layer could be loaded.

    at the first parallel dispatch, in whichever process hit it -- including
    Ray workers, where it surfaces as a dead actor. So the value here has to
    reflect what is actually installed, not what we would like.

    Intel TBB publishes manylinux_2_28_x86_64 and win_amd64 wheels only, and no
    sdist, for every version ever released. On aarch64 (DGX Spark / Grace,
    Graviton, arm64 Linux generally) it therefore cannot be installed at all,
    and it is absent on x86_64 too whenever the full extra is not installed.

    "default" is numba's own fallback chain -- tbb, then omp, then workqueue,
    first one that loads -- and never raises. Set PFB_NUMBA_THREADING_LAYER to
    pin a specific layer (benchmarking, or forcing omp where workqueue would
    silently cost you all your threads).
    """
    override = os.environ.get("PFB_NUMBA_THREADING_LAYER")
    if override:
        return override
    if platform.machine() in _X86_MACHINES and _tbb_available():
        return "tbb"
    return "default"


def _load_tbb(log=None):
    """ctypes-load the libtbb.so bundled in the `tbb` wheel, if there is one.

    numba needs libtbb.so resolvable before it initialises its threading layer,
    and the wheel does not put it anywhere the loader looks by default.

    Returns the loaded path, or None when TBB is not in use on this platform or
    is not installed. Never raises: absence of TBB is the expected state off
    x86_64, and callers that genuinely require it check the return value.
    """
    if _default_threading_layer() != "tbb":
        return None
    try:
        dist = importlib.metadata.distribution("tbb")
    except PackageNotFoundError:
        # Only reachable when PFB_NUMBA_THREADING_LAYER=tbb was forced.
        msg = "TBB was requested but the tbb package is not installed. Install pfb-imaging[full]."
        (log.warning if log else logging.warning)(msg)
        return None
    for f in dist.files or ():
        if str(f).endswith("/libtbb.so"):
            tbb_path = str(dist.locate_file(f).resolve())
            ctypes.CDLL(tbb_path)
            return tbb_path
    return None


# This need to happen before importing numba
os.environ["NUMBA_THREADING_LAYER"] = _default_threading_layer()
# Also before importing numba: default the numba and meerkat-beams cache dirs
# to per-user directories so users on a shared host don't collide on ownership
# of a shared cache (#270). Hard-coded /tmp rather than gettempdir(): the
# defaults must match the static /tmp mount hints in the cab definitions, and
# apptainer leaks the host TMPDIR into the container where a TMPDIR-derived
# path may not be mounted. setdefault so an explicit env var (native env,
# stimela backend env) always wins.
os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    f"/tmp/numba-cache-{os.getuid()}",
)
MBEAMS_CACHE_DEFAULT = f"/tmp/mbeams-cache-{os.getuid()}"
os.environ.setdefault("MBEAMS_CACHE_DIR", MBEAMS_CACHE_DEFAULT)
# zarr-python 3 writes the v3 format by default. pfb keeps writing v2, which
# both zarr 2 and 3 read, until moving the stores to v3 is its own change.
# zarr 3 also writes through fsspec for the file:// URIs uri_and_fs hands out,
# and fsspec's local filesystem does not create parent directories unless
# asked, so nested groups (band####_time####/part####) fail to write.
# Both libraries read these variables when they are first imported; if either
# is already imported (an embedding script, or zarr 3's own pytest plugin),
# apply them directly. zarr 2 (python 3.10) has no config and writes v2 anyway.
# setdefault so an explicit env var always wins.
ZARR_ENV = {"ZARR_DEFAULT_ZARR_FORMAT": "2", "FSSPEC_FILE_AUTO_MKDIR": "true"}
for _key, _value in ZARR_ENV.items():
    os.environ.setdefault(_key, _value)
if hasattr(sys.modules.get("zarr"), "config"):
    sys.modules["zarr"].config.set({"default_zarr_format": int(os.environ["ZARR_DEFAULT_ZARR_FORMAT"])})
if "fsspec" in sys.modules:
    # parsed as fsspec parses FSSPEC_<protocol>_<kwarg>: JSON if it can be
    _auto_mkdir = os.environ["FSSPEC_FILE_AUTO_MKDIR"]
    try:
        _auto_mkdir = json.loads(_auto_mkdir)
    except json.JSONDecodeError:
        pass
    sys.modules["fsspec"].config.conf.setdefault("file", {}).setdefault("auto_mkdir", _auto_mkdir)


def thread_env(nthreads, ncpu=None):
    """The thread-count environment variables for ``nthreads`` threads, as strings.

    One list for the job's ``runtime_env`` (``set_envs``) and for a task that
    overrides it: the imager gives pass 2 its own thread counts (#399).

    Args:
        nthreads: threads per process.
        ncpu: physical cores, which cap numexpr's threads; None for no cap.

    Returns:
        Variable name -> value.
    """
    ne_threads = nthreads if ncpu is None else min(ncpu, nthreads)
    return {
        "OMP_NUM_THREADS": str(nthreads),
        "OPENBLAS_NUM_THREADS": str(nthreads),
        "MKL_NUM_THREADS": str(nthreads),
        "VECLIB_MAXIMUM_THREADS": str(nthreads),
        "NPY_NUM_THREADS": str(nthreads),
        "NUMEXPR_NUM_THREADS": str(ne_threads),
    }


def set_numba_threads(nthreads):
    """Cap numba's parallel threads at ``nthreads`` for the calling thread.

    Environment variables cannot do this in a Ray worker: numba fixes its pool
    size at import, and ``NUMBA_NUM_THREADS`` may not change once the pool has
    started. A Ray task claiming ``nthreads`` CPUs calls this first, so its
    ``prange`` kernels (the counts accumulation and weighting) stay within the
    claim (#399 review). ``numba.set_num_threads`` is thread-local, so it is
    called from the thread that runs the kernels.

    Args:
        nthreads: threads the task claimed.
    """
    # deferred: optional heavy runtime (numba); this module is imported by the lightweight CLI install
    import numba

    numba.set_num_threads(max(1, min(int(nthreads), numba.config.NUMBA_NUM_THREADS)))


@contextmanager
def scoped_numba_threads(nthreads: int) -> Iterator[None]:
    """Apply a Numba thread budget for a block of work on the calling thread.

    Restore the previous budget on exit, including when the block raises.

    Args:
        nthreads: Requested thread count, capped by ``NUMBA_NUM_THREADS``.
    """
    # deferred: keep the lightweight CLI usable without Numba
    import numba

    previous = numba.get_num_threads()
    try:
        set_numba_threads(nthreads)
        yield
    finally:
        numba.set_num_threads(previous)


def set_envs(nthreads, ncpu, log=None):
    """Configure the driver process and prepare the worker environment.

    Args:
        nthreads: Threads per process for numerical libraries.
        ncpu: Physical core count used to cap NumExpr threads.
        log: Logger for warnings about the optional TBB threading layer.

    Returns:
        Environment variables for Ray workers, including thread limits and cache paths.
    """
    # Note - do not set NUMBA_NUM_THREADS here.
    # It should be initialised to the maximum and then we use numba.set_num_threads()
    # in the worker processes to set it to the number of threads per worker.
    threads = thread_env(nthreads, ncpu)
    os.environ.update(threads)
    os.environ["JAX_ENABLE_X64"] = "True"
    os.environ["JAX_LOGGING_LEVEL"] = "INFO"  # for th emain process
    os.environ["PYTHONWARNINGS"] = "ignore:.*CUDA-enabled jaxlib is not installed.*"
    threading_layer = _default_threading_layer()
    os.environ["NUMBA_THREADING_LAYER"] = threading_layer
    # gRPC EventEngine pool defaults to ~hw_threads per worker; cap it so we
    # don't blow ulimit -u with many workers. See ray-project/ray#54988.
    os.environ["RAY_worker_num_grpc_internal_threads"] = "1"
    # this is required for numba to use the tbb threading layer
    if threading_layer == "tbb" and _load_tbb(log) is None:
        if log:
            log.warning("Could not initialse TBB threading layer for numba.")
        else:
            logging.warning("Could not initialse TBB threading layer for numba.")

    # these get passed to child processes
    env_vars = {
        **threads,
        "JAX_ENABLE_X64": "True",
        "JAX_LOGGING_LEVEL": "ERROR",  # for the workers
        "PYTHONWARNINGS": "ignore:.*CUDA-enabled jaxlib is not installed.*",
        "NUMBA_THREADING_LAYER": threading_layer,
        "NUMBA_CACHE_DIR": os.environ["NUMBA_CACHE_DIR"],
        "MBEAMS_CACHE_DIR": os.environ["MBEAMS_CACHE_DIR"],
        "RAY_worker_num_grpc_internal_threads": "1",
        **{k: os.environ[k] for k in ZARR_ENV},
    }
    return env_vars


def raise_open_file_limit() -> int:
    """Raise this process's soft open-file limit to its hard limit.

    An open MSv4 tree holds ~140 file descriptors (one per table file of every
    subtable), so the common soft limit of 1024 is exhausted by ~7 open
    measurement sets. hci workers keep each MS they read open for a
    while (the Multiton TTL), and a MeerKLASS tile is thousands of
    single-integration MSs (#358). Raising the soft limit up to the hard one
    needs no privilege. Called in the driver and in every Ray worker.

    Returns:
        The soft limit now in force (unchanged if it could not be raised).
    """
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    # capped: a container's hard limit can be ~1e9, which slows code that walks every fd
    target = 2**20 if hard == resource.RLIM_INFINITY else min(hard, 2**20)
    if soft == resource.RLIM_INFINITY or soft >= target:
        return soft
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ValueError, OSError):  # macOS refuses soft limits above OPEN_MAX
        return soft
    return target


def init_ray(
    nworkers,
    ray_address="local",
    runtime_env=None,
    object_store_memory=None,
    log=None,
    memory=None,
    reap_idle_workers=False,
):
    """Initialise Ray for a pfb-imaging sub-command.

    With ``ray_address="local"`` (the default) a fresh private Ray instance is
    started even if another cluster is running on the node. Any other value
    is treated as the address of an existing cluster to connect to, in which
    case cluster properties (num_cpus, object_store_memory, memory) must not be
    passed to ray.init and are therefore dropped.

    ``memory`` sets the local cluster's Ray ``memory`` resource, which tasks
    claim with ``.options(memory=...)``; the imager uses it as its memory budget
    (#399). None leaves Ray's default.

    ``reap_idle_workers`` sets Ray's worker soft limit to 0, so a worker is
    killed about a second after it goes idle. Otherwise Ray keeps idle workers up
    to ``num_cpus`` of them, and the imager's pass-1 workers sat out pass 2 with
    their retained memory, which no task's memory claim counts: 359 GB between
    the passes on ESO137 (#399). A worker with queued tasks never idles long
    enough to be reaped, so pass 1 does not churn.

    Args:
        nworkers: CPU slots to advertise when starting a private cluster.
        ray_address: ``"local"`` or the address of a running cluster.
        runtime_env: Ray runtime environment for the job.
        object_store_memory: Local object store size in bytes.
        log: Logger for connection messages and warnings.
        memory: Local scheduling budget in bytes for tasks that request memory.
        reap_idle_workers: Release idle processes on the private cluster.
    """
    # deferred: optional heavy runtime (ray)
    import ray

    logger = log or logging
    raise_open_file_limit()  # the raylet and the workers it starts inherit it

    if ray.is_initialized():
        logger.warning("Ray is already initialised. Requested Ray settings will be ignored.")
        return

    if ray_address == "local":
        # _memory is ray.init's (underscored) way to size the memory resource;
        # tests/test_memplan.py pins that it still exists
        extra = {} if memory is None else {"_memory": int(memory)}
        if reap_idle_workers:
            extra["_system_config"] = {"num_workers_soft_limit": 0}
        ray.init(
            address="local",
            num_cpus=nworkers,
            object_store_memory=object_store_memory,
            **extra,
            logging_level="INFO",
            runtime_env=runtime_env,
        )
    else:
        logger.info(f"Connecting to existing Ray cluster at {ray_address}")
        ray.init(
            address=ray_address,
            logging_level="INFO",
            runtime_env=runtime_env,
        )


def setup_ray_worker():
    """Raise the worker file limit, quiet beam logs and load TBB if selected."""
    logger = pfb_logging.get_logger("RAY_WORKER")
    raise_open_file_limit()
    # WARNING, not ERROR: this logger exists for the TBB warning below
    logger.setLevel(logging.WARNING)
    # meerkat-beams logs at INFO to its own stdout handler, and Ray forwards
    # every worker's stdout to the driver, so each pass-1 task printed its
    # "field centre set to ..." lines. The driver keeps them; workers warn only.
    try:
        # deferred: this module is imported by the lightweight CLI install
        from meerkat_beams.utils import set_console_logging_level
    except ImportError:  # meerkat-beams needs Python >= 3.11
        pass
    else:
        set_console_logging_level(logging.WARNING)
    # TBB is optional: it comes with the full extra on x86_64 only (and cannot
    # be installed at all elsewhere). Warn rather than raise: numba falls back to
    # its OpenMP layer on its own, and a worker that threads through libgomp is
    # far better than a worker that refuses to start.
    if _default_threading_layer() == "tbb" and _load_tbb() is None:
        logger.warning(
            "Could not initialise the TBB threading layer for numba in this worker process; "
            "numba will fall back to its default layer. Install pfb-imaging[full] to restore TBB."
        )
