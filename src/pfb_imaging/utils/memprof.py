"""Per-task telemetry and opt-in profiling for Ray workers (#339).

``task_memory`` is the post-gc telemetry the imager prints in its progress
lines. RSS is split into anonymous and shared-memory pages because a Ray worker
maps the plasma object store: every task argument it reads zero-copy and every
large value it returns lands in ``RssShmem``, which ratchets per task without
being a leak in the worker (docs/wiki/memory-and-ray.md).

``memray_task`` wraps a task body in a ``memray.Tracker`` when
``PFB_MEMRAY_DIR`` is set (one capture file per task), and is a no-op otherwise.
``scripts/profiling/memray_report.py`` turns the captures into a text report.

``profile_task`` is what the task bodies use. It adds a cProfile capture per
task when ``PFB_CPROFILE_DIR`` is set, and always measures the task's wall and
CPU time. ``dump_timeline`` writes Ray's task timeline to ``PFB_RAY_TIMELINE``
from the driver. ``scripts/profiling/profile_report.py`` reads both.
"""

import contextlib
import cProfile
import itertools
import os
import resource
import socket
import time
import uuid
import warnings

MEMRAY_DIR_ENV = "PFB_MEMRAY_DIR"
MEMRAY_NATIVE_ENV = "PFB_MEMRAY_NATIVE"
CPROFILE_DIR_ENV = "PFB_CPROFILE_DIR"
TIMELINE_ENV = "PFB_RAY_TIMELINE"

_task_seq = itertools.count()


def task_memory() -> dict:
    """Return this process's memory split, in GiB, plus its lifetime peak.

    Returns:
        dict with ``pid``, ``rss_gb``, ``anon_gb``, ``shmem_gb`` (Linux
        ``/proc/self/status``; zero elsewhere) and ``peak_gb`` (``ru_maxrss``,
        which counts shared pages too).
    """
    vals = {"VmRSS": 0, "RssAnon": 0, "RssShmem": 0}
    with contextlib.suppress(OSError):
        with open("/proc/self/status") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in vals:
                    vals[key] = int(rest.split()[0])  # kB
    return {
        "pid": os.getpid(),
        "rss_gb": vals["VmRSS"] / 2**20,
        "anon_gb": vals["RssAnon"] / 2**20,
        "shmem_gb": vals["RssShmem"] / 2**20,
        "peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }


def format_memory(mem: dict) -> str:
    """Format a process memory snapshot for a progress line.

    Args:
        mem: Snapshot from ``task_memory()``, optionally augmented with
            both ``wall_s`` and ``cpu_s`` from ``profile_task()``.

    Returns:
        Process ID, resident memory split and peak, followed by elapsed
        time, CPU time and average busy cores when timings are available.
    """
    line = (
        f"pid {mem['pid']} rss {mem['rss_gb']:.2f} GB "
        f"(anon {mem.get('anon_gb', 0.0):.2f} shm {mem.get('shmem_gb', 0.0):.2f}) "
        f"peak {mem['peak_gb']:.2f} GB"
    )
    if "wall_s" in mem:
        # cpu/wall is the number of cores the task kept busy on average
        busy = mem["cpu_s"] / mem["wall_s"] if mem["wall_s"] > 0 else 0.0
        line += f" | wall {mem['wall_s']:.1f} s cpu {mem['cpu_s']:.1f} s ({busy:.1f} cores)"
    return line


def cpu_seconds() -> float:
    """Return cumulative user and system CPU seconds across all threads of this process."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def _capture_stem(name: str) -> str:
    # host and a random token because pids repeat across container nodes and
    # reruns into one directory; seq orders a worker's tasks
    return f"{name}-{socket.gethostname()}-{os.getpid()}-{next(_task_seq):04d}-{uuid.uuid4().hex[:8]}"


def memray_env() -> dict:
    """Return the validated allocation profiling settings to forward to Ray.

    Returns:
        A dictionary containing the values of ``PFB_MEMRAY_DIR`` and
        ``PFB_MEMRAY_NATIVE`` present in the environment.

    Raises:
        ImportError: If a capture directory is requested and memray cannot be imported.
    """
    env = {k: os.environ[k] for k in (MEMRAY_DIR_ENV, MEMRAY_NATIVE_ENV) if k in os.environ}
    if env.get(MEMRAY_DIR_ENV):
        try:
            # deferred: optional diagnostic dependency, imported only when profiling
            import memray  # noqa: F401
        except ImportError as e:
            raise ImportError(
                f"{MEMRAY_DIR_ENV} is set but memray is not installed in this environment "
                "(it is in the dev group; in a container, pip install memray)"
            ) from e
    return env


@contextlib.contextmanager
def memray_task(name: str):
    """Track allocations made inside the block when ``PFB_MEMRAY_DIR`` is set.

    Writes ``<dir>/<name>-<host>-<pid>-<seq>-<token>.bin`` in memray's
    aggregated format, which keeps the high-water mark, the allocations still
    live at exit and the RSS/heap snapshots. Host and a random token are in the
    name because pids repeat across container nodes and reruns into one
    directory, and memray refuses to overwrite a capture -- an error that would
    kill the run. Native stacks are recorded unless
    ``PFB_MEMRAY_NATIVE=0``; report on the machine that ran the capture, since
    native symbols resolve against its shared libraries.

    Args:
        name: capture-file prefix, normally the task name.
    """
    out_dir = os.environ.get(MEMRAY_DIR_ENV)
    if not out_dir:
        yield
        return
    # deferred: optional diagnostic dependency, imported only when profiling
    import memray

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{_capture_stem(name)}.bin")
    native = os.environ.get(MEMRAY_NATIVE_ENV, "1") != "0"
    with memray.Tracker(path, native_traces=native, file_format=memray.FileFormat.AGGREGATED_ALLOCATIONS):
        yield


def profile_env() -> dict:
    """Collect profiling settings to forward to Ray tasks and actors.

    Returns:
        The settings from :func:`memray_env` plus ``PFB_CPROFILE_DIR``
        when a cProfile output directory is configured.

    Raises:
        ImportError: If allocation profiling is requested and memray cannot be imported.
    """
    env = memray_env()
    if os.environ.get(CPROFILE_DIR_ENV):
        env[CPROFILE_DIR_ENV] = os.environ[CPROFILE_DIR_ENV]
    return env


@contextlib.contextmanager
def cprofile_task(name: str):
    """cProfile the block when ``PFB_CPROFILE_DIR`` is set, else do nothing.

    Writes ``<dir>/<name>-<host>-<pid>-<seq>-<token>.pstats``. Time inside
    compiled code (ducc0, numba, arcae) is charged to the Python call that
    entered it. Which Python threads are seen depends on the interpreter: on
    3.11 only the thread that enters the block, so work a task hands to a
    Python thread pool (meerkat-beams' ``nthreads``) shows up as a wait; from
    3.12 cProfile is built on ``sys.monitoring`` and records every thread, so
    the self times of concurrent threads add up and can exceed the wall time.

    Args:
        name: capture-file prefix, normally the task name.
    """
    out_dir = os.environ.get(CPROFILE_DIR_ENV)
    if not out_dir:
        yield
        return
    os.makedirs(out_dir, exist_ok=True)
    prof = cProfile.Profile()
    prof.enable()
    try:
        yield
    finally:
        prof.disable()
        prof.dump_stats(os.path.join(out_dir, f"{_capture_stem(name)}.pstats"))


@contextlib.contextmanager
def profile_task(name: str):
    """Wrap a Ray task body: opt-in memray and cProfile captures, always a clock.

    Yields a dict that holds ``wall_s`` and ``cpu_s`` once the block exits;
    merge it into the task's ``task_memory()`` for the progress line. CPU time
    is the whole process's, so it counts the ducc0/numba threads the task
    started, and ``cpu_s / wall_s`` is the cores the task kept busy.

    Args:
        name: capture-file prefix, normally the task name.
    """
    clock = {}
    wall0, cpu0 = time.perf_counter(), cpu_seconds()
    try:
        with memray_task(name), cprofile_task(name):
            yield clock
    finally:
        clock["wall_s"] = time.perf_counter() - wall0
        clock["cpu_s"] = cpu_seconds() - cpu0


class PhaseClock:
    """Measure driver wall time between successive calls to ``lap``.

    Timing starts at construction. Repeated phases, such as the forward
    solve of each major cycle, contribute to one total in the summary.

    Args:
        log: Logger for the per-phase durations and summary.
    """

    def __init__(self, log):
        self.log = log
        self.start = self.last = time.perf_counter()
        self.laps = []

    def lap(self, name: str, mem: bool = False) -> None:
        """Close the current phase and log its duration.

        Args:
            name: the phase that just ended.
            mem: also log this process's ``task_memory()``.
        """
        now = time.perf_counter()
        self.laps.append((name, now - self.last))
        self.last = now
        line = f"{name} took {self.laps[-1][1]:.1f} s"
        if mem:
            line += f" | driver {format_memory(task_memory())}"
        self.log.info(line)

    def summary(self) -> None:
        """Log each phase's total time and share of the elapsed time through the last completed lap."""
        total = self.last - self.start
        totals, counts = {}, {}
        for n, dt in self.laps:
            totals[n] = totals.get(n, 0.0) + dt
            counts[n] = counts.get(n, 0) + 1
        parts = []
        for n, dt in totals.items():
            share = f"{100 * dt / total if total > 0 else 0:.0f}%"
            if counts[n] > 1:
                share += f", {counts[n]} laps"
            parts.append(f"{n} {dt:.1f} s ({share})")
        self.log.info(f"Time by phase: {', '.join(parts)}")


class CallClock:
    """Per-call wall and CPU time of a long-lived actor's methods.

    ``profile_task`` suits a Ray task that runs once. A deconv band worker is an
    actor that serves thousands of millisecond-to-second calls, so it keeps one
    of these instead and hands the record to the driver on request. Set against
    the driver's round trip for the same calls, it separates the work done in
    the worker from the cost of getting arguments and results through Ray.
    """

    def __init__(self):
        self.calls = {}

    @contextlib.contextmanager
    def call(self, method: str):
        """Record wall and process-wide CPU seconds for one call, including failed calls.

        Args:
            method: Method name used to group measurements in ``take()``.
        """
        wall0, cpu0 = time.perf_counter(), cpu_seconds()
        try:
            yield
        finally:
            self.calls.setdefault(method, []).append((time.perf_counter() - wall0, cpu_seconds() - cpu0))

    def take(self) -> dict:
        """Return ``{method: [(wall_s, cpu_s), ...]}`` in call order and start afresh."""
        out, self.calls = self.calls, {}
        return out


class ActorCapture:
    """Opt-in cProfile and memray captures over a long-lived Ray actor's life.

    The actor counterpart of ``profile_task``: one capture per actor rather
    than one per call, because an actor serves thousands of calls. memray
    tracks the whole process from construction until ``stop`` (when
    ``PFB_MEMRAY_DIR`` is set); cProfile is enabled only inside ``call`` blocks
    (when ``PFB_CPROFILE_DIR`` is set), so the actor's idle time between calls
    is not profiled and, on Python 3.11, the thread that runs each call is the
    one profiled. Files are named as ``profile_task``'s are, so
    ``scripts/profiling/profile_report.py`` and ``scripts/profiling/memray_report.py`` read them
    unchanged.

    ``stop`` must run before the actor's process ends: memray writes its
    capture on close and cProfile its stats on dump, and a killed process does
    neither.

    Args:
        name: capture-file prefix; must not contain ``-``.
        enabled: False makes every method a no-op whatever the environment --
            for an in-process worker, which shares the driver's process and
            so whatever profiler the driver itself runs under.
    """

    def __init__(self, name: str, enabled: bool = True):
        self.name = name
        self._stack = contextlib.ExitStack()
        self._prof = None
        if not enabled:
            return
        self._stack.enter_context(memray_task(name))
        self._dir = os.environ.get(CPROFILE_DIR_ENV)
        if self._dir:
            self._prof = cProfile.Profile()

    @contextlib.contextmanager
    def call(self):
        """cProfile the block, accumulating into this actor's single capture."""
        if self._prof is None:
            yield
            return
        self._prof.enable()
        try:
            yield
        finally:
            self._prof.disable()

    def stop(self) -> None:
        """Write the captures; later calls do nothing."""
        if self._prof is not None:
            os.makedirs(self._dir, exist_ok=True)
            self._prof.dump_stats(os.path.join(self._dir, f"{_capture_stem(self.name)}.pstats"))
            self._prof = None
        self._stack.close()


class SectionClock:
    """Accumulate wall time by section across iterations of a solver loop.

    Call ``start()`` at the beginning of each iteration and ``tick(name)``
    at the end of each timed section.

    Args:
        names: Section names in reporting order.
    """

    def __init__(self, names):
        self.totals = dict.fromkeys(names, 0.0)
        self._mark = time.perf_counter()

    def start(self) -> None:
        """Mark the start of an iteration without clearing the accumulated section times."""
        self._mark = time.perf_counter()

    def tick(self, name: str) -> None:
        """Charge the time since the last mark to a section and advance the mark.

        Args:
            name: Section that just finished.

        Raises:
            KeyError: If the name was not registered at construction.
        """
        now = time.perf_counter()
        self.totals[name] += now - self._mark
        self._mark = now

    def summary(self, niter: int) -> str:
        """Format the accumulated timings without resetting the clock.

        Args:
            niter: Number of iterations covered by the totals.

        Returns:
            Total seconds, milliseconds per iteration and each section's
            percentage of the measured time.
        """
        total = sum(self.totals.values())
        parts = ", ".join(f"{n} {100 * dt / total if total > 0 else 0:.0f}%" for n, dt in self.totals.items())
        return f"{total:.1f} s over {niter} iterations ({1e3 * total / max(niter, 1):.1f} ms/iter): {parts}"


def dump_timeline(log=None) -> None:
    """Write Ray's task timeline to ``PFB_RAY_TIMELINE`` when set.

    Call from the driver before shutting down Ray. The Chrome trace JSON
    contains all tasks still recorded on the cluster, including other jobs
    on a shared cluster. Use ``scripts/profiling/profile_report.py`` to
    summarise it. A write failure issues a warning and lets shutdown proceed.

    Args:
        log: Logger for success and failure messages. If omitted, write
            failures use Python warnings and success is silent.
    """
    path = os.environ.get(TIMELINE_ENV)
    if not path:
        return
    # deferred: optional heavy runtime (ray)
    import ray

    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ray.timeline(filename=path)
    except Exception as e:
        msg = f"Could not write the Ray task timeline to {path}: {e!r}"
        if log is not None:
            log.warning(msg)
        else:
            warnings.warn(msg, stacklevel=2)
        return
    if log is not None:
        log.info(f"Wrote the Ray task timeline to {path}")
