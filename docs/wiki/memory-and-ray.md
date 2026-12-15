---
type: Engineering Notes
title: Memory retention and Ray discipline (MSv4 imager + deconv)
description: The three memory-retention layers on the Ray + MSv4 path, the telemetry that separates them, the scheduling/memory rules the imager and deconv band workers must not regress, and the cleanup runbook for interrupted runs.
tags: [ray, memory, xarray, arcae, imager, deconv, telemetry, profiling, runbook]
timestamp: 2026-12-03T15:00:00Z
last_verified_commit: 7aa2028
---

# Memory retention and Ray discipline (MSv4 imager + deconv)

How `pfb imager`'s footprint went from a 932 GB OOM to 87 GB (and 23m36s to
2m24s) on an 8-worker, 80-task MeerKAT 1024-channel run, and the reusable
diagnostics that got it there. Kept for posterity: each of these mechanisms
will bite again in any Ray + xarray + arcae pipeline. The final section covers
the deconv band workers, which inherit this discipline, and `degrid`,
which is the first Ray **Serve** consumer in the repo.

## The core fact

Ray workers are **long-lived processes that run many tasks sequentially**.
Anything a task leaves behind compounds across the run. Three distinct
retention layers were found, each invisible to the tools of the layer above.

### Layer 1 — Python reference cycles

xarray Datasets/DataTrees deserialised from the Ray object store sit in
reference cycles, so refcounting never frees them, and the generational GC
rarely triggers in numeric code (few container allocations). Each completed
task left its fully loaded node behind → +1 node per task → >100 GB/worker
and raylet OOM kills late in the run (at task 72/80 — lateness is the tell
for accumulation vs per-task footprint).

**Fix:** `gc.collect()` at every Ray-task boundary — `try/finally` in
`safe_stokes_vis` and `_BandWorkerImpl.load_band`; after every partition and
at the end of the task in `_grid_image_body` (not exception-safe there; wrap
it if you touch that code).

### Layer 2 — Over-reading and pinned eager inputs

`node.load()` on an MSv4 node reads **every** data variable — `VISIBILITY`,
`CORRECTED_DATA`, `MODEL_DATA`, `TIME_CENTROID`, … — when only the selected
data/weight/flag columns are used (651 GB read vs the 176 GB actually
needed). And the eager Dataset local pins the raw c64/f32 inputs alongside
all derived copies until the function returns; the legacy daskms path never
had this problem because its datasets are dask-backed and hold nothing.

**Fix:** load only the needed variables (`ds = load_detached(node.ds[needed])`;
a bare `.load()` pins the read on the node, see #339 below),
extract everything into plain numpy, then `del` + collect *before* the heavy
conversions (`stokes_vis` is the template).

### Layer 3 — Below-Python caches (the xarray-ms Multiton)

xarray-ms keeps every opened arcae `Table` in a **class-level Multiton cache
with a 300 s inactivity TTL**, swept only on cache access. Each pass-1 task
opens its own partition under a distinct cache key; a busy worker never
idles long enough for anything to expire, and pass 2 never touches the
cache, so the retained tables (holding the casacore read buffers) sit to the
end of the run. Telemetry showed post-gc RSS ratcheting **+3.55 GB/task,
perfectly linearly, identically on all 8 workers** to ~39.5 GB each — the
349 GB machine peak. Strong references: `gc.collect()` cannot touch them.

**Fix, 2026-07:** a `_release_ms_caches()` helper in pass 1 cleared the private
`Multiton._INSTANCE_CACHE` between tasks (cost ~7 MB/task of subtable re-open
churn vs ~3.5 GB/task retained).

**Retired, 2026-10 (#325).** Upstream fixed the layer underneath it, and the
helper is gone from pass 1 and from `degrid`:

1. **The caches are bounded and keyed per MS, not per selection.** xarray-ms
   0.5.8 (its #169) bounded arcae's tiled storage-manager caches and its table
   caches (`driver_kwargs={"cache_size": 256}`); 0.5.9 (#172) closes subtable
   handles. Measured with `scripts/msv4_issues/release_ms_caches_multipartition.py`
   (xarray-ms 0.4.0a12 / arcae 0.4.0a14), which mimics pass 1 exactly --
   imager partition schema, 30 partitions sliced into 120 `isel` task
   arguments, each pickle-roundtripped as Ray does, 240 tasks in one process:
   **post-gc RssAnon 211.2 -> 211.2 MB without any eviction (slope 0.000
   MB/task), and the Multiton cache never above 6 entries.** The per-task keys
   that made the 2026-07 ratchet no longer exist. The +3.55 GB/task figure is
   kept above as history; it has not recurred.
2. **Eviction no longer costs a leak.** Every `MSv2Structure` rebuild a clear
   forced retained ~1.5 MB (an arcae reference leak, ska-sa/arcae#244), and
   open/read/close ratcheted 4.5-8 MB/iter with no plateau. On arcae 0.4.0a14:
   +0.0185 MB/build and +0.03-0.07 MB/iter (`docs/msv4_issues.md` 4).
3. **A keyed eviction exists if one is ever needed again.** The helper was a
   wholesale `_INSTANCE_CACHE.clear()`, so every Multiton the *caller* owned
   was collateral damage: `degrid` keys its `.mds` and region masks on
   Multitons, and the clear reloaded a 633 MB `.mds` on **every work item**
   (6 items, 7 `_load_model` calls). rarg-python-patterns 0.0.5 adds
   `Multiton.clear_cache(instance_type=None, *, where=None)`, which matches on
   the cached instance -- evict one MS's arcae tables and nothing else. Use
   that, never a wholesale clear.
4. **`degrid`'s once-per-run eviction after creating columns** worked around
   handles already open on the MS failing to resync after `addcols`
   (ska-sa/arcae#241). arcae 0.4.0a13 refreshes them;
   `tests/test_degrid.py::test_handles_open_before_a_column_is_added_still_read`
   pins it (it fails on arcae 0.4.0a11 with "another process changed the
   number of columns").

## The diagnostic that separates the layers

Pass-1/2 tasks and `degrid` work items return `utils/memprof.task_memory()` --
`{pid, rss_gb, anon_gb, shmem_gb, peak_gb}` measured **after** the task's
`gc.collect()` -- and the imager and `degrid` log it in their progress lines,
which reach the run's log file as well as the terminal (#348; they were bare
`print`s before, so a cluster or stimela run kept them only in scrollback). The deconv band workers'
`get_mem` returns the same `task_memory()`, and the deconv driver logs it per
worker after every major cycle at `verbosity >= 1`. The task bodies run
under `memprof.profile_task`, which adds the task's `wall_s` and `cpu_s`:

    Gridded: 2 / 4 [pid 3403865 rss 3.68 GB (anon 2.51 shm 0.85) peak 5.40 GB | wall 2.1 s cpu 2.6 s (1.3 cores)]

`anon` is `RssAnon` (the process's private heap); `shm` is `RssShmem`, which
for a Ray worker is **Ray object-store pages** it has touched: every large
task argument it read zero-copy and every large value it returned. Those
pages are shared with the driver and the store, stay counted against the
worker after the objects die, and are not retention in the worker -- so the
two must be read separately. `peak` is `ru_maxrss` and counts both.

Reading it:

- **post-gc `anon` flat per pid, `peak` high** → footprint is per-task
  transients (look at conversion copies, concat doubling, counts grids).
- **post-gc `anon` ratcheting linearly per pid** → retention *below Python*
  (C-level caches, allocator arenas); more gc changes nothing — find the
  cache holding strong references.
- **post-gc `shm` ratcheting per pid** → large arrays travelling through the
  object store as task arguments or return values. The fix is to stop
  shipping them (read/write them through the zarr stores, as D10 does for
  the band workers), not to collect harder. #339 was this: +0.533 GiB/task
  at 3840², exactly one uv-counts argument plus one returned PSF.
- **OOMs late in a run** → accumulation across tasks, not per-task size.

To see *what* is allocated, set `PFB_MEMRAY_DIR` (memray capture per Ray
task) and summarise with `scripts/profiling/memray_report.py`, whose docstring also
covers profiling the driver with `memray run`. Attribute with memray, but
take timings and peaks from a run without it: native tracking slows
everything, and one local run under it hit 26.7 GiB RSS in a pass-1 task with
2.8 GiB tracked -- allocations memray cannot hook (Arrow's mimalloc, most
likely) -- where the same code without memray peaked at 3.5 GB.

## Where the time goes

A run's total wall time says nothing about where it went. Three finer sources,
all read by `scripts/profiling/profile_report.py` (its docstring is the how-to):

- **Driver phases, always on.** `memprof.PhaseClock` ends the imager,
  `degrid` and `deconv` logs with a `Time by phase:` line (a phase that recurs,
  like deconv's per-major-cycle `forward`/`backward`, is totalled). Task
  submission is its own phase because `.remote` pickles each task's datatree
  node in the driver.
- **The Ray timeline, `PFB_RAY_TIMELINE=<file.json>`.** The driver dumps
  `ray.timeline()` before shutting Ray down. Ray already splits each task into
  argument deserialisation, execution and output storage, so the report gives
  per task name the counts, total/p50/p95/max, those overheads, the workers'
  busy fraction and the time with no task running anywhere (driver-bound).
- **Per-task cProfile, `PFB_CPROFILE_DIR=<dir>`.** `profile_task` writes one
  `.pstats` per task, beside memray's `.bin` when both are set; the report
  merges them per task name.

`cpu_s / wall_s` in the progress line is the cores a task kept busy, counted
over the whole worker process, so ducc0 and numba threads are included. cProfile
charges compiled code to the Python call that entered it. On Python 3.11 (the
container) it sees only the task's own thread, so the beam's thread-pool work
(meerkat-beams `nthreads`) appears as a wait; from 3.12 it records every Python
thread, so concurrent threads' self times add up and can exceed the wall time.

On the test MS (`--nworkers 2 --nthreads 2`, 4 images), numba JIT compilation
was 80% of the profiled `stokes_vis` time and 50% of `grid_image`'s (p50 0.27 s
against a 9.3 s first task per worker). It is paid once per worker process, so
on a real run it shrinks to a per-worker constant -- but a small test run's
timings are mostly compilation.

### deconv

`pfb deconv`'s band workers are actors, not tasks, so two more always-on
sources sit between the phase line and the opt-in captures:

- **The backward solver's section clock.** `PrimalDual.solve` and
  `ForwardBackward.solve` log one line per solve (`memprof.SectionClock`):
  ms/iter and the share of each section. With the dual held in the band
  workers (every sara run; deconv-primer, Backward solvers) the sections are
  `dual_step` (both band-worker calls plus the driver's band-summed analysis),
  `grad` (a Ray round trip), `primal`, `convergence`, `reweight` and `copy`;
  a driver-held dual instead splits `dual_step` into `psi_dot`,
  `dual_update`, `extrapolate` and `psi_hdot`.
- **Band-worker call stats.** Every role method runs under a `CallClock` and
  `BandWorkerPool._map` times the driver's round trip for the same call.
  `BandWorkerPool.log_telemetry` prints, per method and per major cycle,
  `round trip`, `slowest band` (execution, summed over calls), `mean band`,
  `Ray overhead` (round trip minus slowest band: argument pickling,
  object-store reads and writes) and worker cores busy. The copy of a result
  into the driver's cube is after the round trip, so it is in the solver's
  clock and not here. `dual_begin` is dispatched without waiting and the
  driver runs its band-summed analysis before the `ray.get`; that work is
  reported as `driver work overlapped` and kept out of the round trip, and the
  line gives no Ray overhead, because the workers may have finished during it.
- **The forward solve's CG outcome.** `HessTreeRay.cg` logs one line per
  solve at `--cg-verbose >= 1`: `CG over N bands: a-b iterations, max eps,
  slowest band` (or `CG (bands coupled): ...` under the frequency prior), plus
  a warning naming any band that hit `--cg-maxit` or stalled. The band workers
  return each solve's `info` (`opt.pcg.log_cg_summary`) because a worker's log
  reaches the console through Ray but never the driver's log file; the solvers
  used to `print` their outcome, so it was not in the log at all. The CG's
  wall time is the `forward` phase and the `cg` call stats (`hess_dot`, one
  call per CG iteration, under the frequency prior).

What moves per primal-dual iteration: the image cube each way for
`dual_begin`/`dual_finish` and for `grad`, plus one broadcast shrink factor
the size of one band's coefficients. Before the dual moved into the workers,
`psi_dot` returned and `psi_hdot` sent an `nbasis`-times-image-sized
coefficient cube per band (~17 GB across 8 bands at 8192² with four bases)
and the driver made three passes over it. Measured at 7 bands × 2048², four
bases, 16 threads on one node: 873 -> 814 ms/iter and driver RSS 8.2 -> 5.9
GB -- on one node the dual passes cost the same memory bandwidth wherever
they run, so the time gain is the object-store copies only. What remained
was band-worker execution: `psi_dot` 95, `psi_hdot` 144, `hess_dot` 202
ms/iter at 2–3 cores per worker. Spilling, when the object store overflows,
shows in no clock; grep the raylet log for `Spilled`.

The opt-in captures work as for the imager, except that each band actor
writes **one** capture for its whole life (`memprof.ActorCapture`):
`PFB_MEMRAY_DIR` tracks the process from actor construction, `PFB_CPROFILE_DIR`
profiles only inside the role methods, and the driver closes both with
`BandWorkerPool.stop_capture` before it exits -- a capture killed with its
process is never written. The in-process `nband == 1` worker never captures;
profile the driver instead. The timeline records every actor call (three per
band per primal-dual iteration), and Ray keeps a bounded number of task events
(`RAY_task_events_max_num_task_in_gcs`), so profile a short run: real image
size, `--niter 2 --pd-maxit 100`.

On the test MS imaged into 2 bands (420², 2 cycles of 30 iterations) the first
cycle's `psi_dot` cost 1.4 s per worker against 0.1 s in the second, even
though `init_psi` warms the jitclass up -- cProfile shows numba compilation. A
plausible cause, not yet confirmed, is a second specialisation for the
read-only arrays Ray deserialises (the warm-up passes writeable ones). It is a
per-worker constant. Under memray (Python frames only) the same calls took
41 s, so take timings from a run without it.

Local repro needs no cluster: pickle-roundtrip a datatree node (that is
exactly what Ray does to task args), `.load()` it, drop it, and watch
`psutil.Process().memory_info().rss` across iterations; then a manual
`gc.collect()`. Growth that gc releases is layer 1; growth that survives gc
is layer 3. The test MS (extract `tests/data/test_ascii_1h60.0s.MS.tar.gz`) works for this — but note
that a single-node MS reuses the same cache keys, so layer 3 only *grows*
when tasks span different partitions (as on real data).

## Baseline numbers (imager; same data, same parameters throughout)

| state | wall | peak mem | reads |
|-------|------|----------|-------|
| initial | 23:36 | 932 GB (OOM kills) | 651 GB |
| + layers 1 & 2 | 6:33 | 373 GB | 284 GB |
| + driver single-open, pass-2 trims, unpinned inputs, streamed counts | 2:24 | 349 GB | ~0 (warm cache) |
| + layer 3 eviction | 2:24 | **87 GB** | ~0 |

Legacy `init`+`grid` reference on the same data: 5:22, 36 GB peak.

### #339 (2026-10): image-size scaling

A different axis from the table above: memory that scales with the *image*
(padded uv grids, PSFs) and with the number of bands per worker, not with the
data. Local, `tests/data/test_ascii_1h60.0s.MS`, 3840² (PSF 5376², padded grid
6528²), 4 bands, Stokes I, double, robust -0.5, `--nworkers 1`, `nthreads=4`.
Worker figures are the post-gc progress-line telemetry and `ru_maxrss`; heap
peaks are memray (`PFB_MEMRAY_DIR`, `scripts/profiling/memray_report.py`).

| change | worker post-gc rss, bands 1->4 | worker peak after 4 bands | pass-2 heap peak | pass-1 heap peak | driver peak |
|---|---|---|---|---|---|
| before | 2.75 -> 4.49 GB (shm +0.533/band) | 6.21 GB | 3.35 GiB | 2.05 GiB | 12.40 GiB (24 pieces) |
| counts via `.scratch`, `cache=False` | 2.76 -> 3.41 GB (shm +0.215/band) | 5.24 GB | 3.35 | 2.05 | 3.71 |
| MFS PSFs read from the `.dt` | 2.46 -> 2.59 GB (shm 0) | 4.31 GB | 3.35 | 2.05 | 2.64 |
| bounded-window `fitcleanbeam` | 2.64 -> 2.78 GB | 3.36 GB | 2.21 | 2.05 | 1.60 |
| single-grid `_compute_counts` | (pass 1 only) | pass-1 peak 2.74 -> 1.90 GB | 2.21 | 1.09 | -- |

A last fix needs multi-piece images to show (`integrations_per_image=10`, 6
pieces per image, same setup): loaded pieces stayed reachable from the open
scratch tree into the next task. Detaching them: still allocated at task end
0.67 -> 0.004 GiB, pass-2 heap peak 2.9 -> 2.4 GiB, worker peak after 4 bands
4.56 -> 3.48 GB. On real data the pieces are vis-sized.

**Never `.load()` a Dataset taken from an open tree; use
`utils.msv4.load_detached`.** A Dataset from `node.ds` / `node.ds[names]`
shares its lazy-array wrappers with the node, and loading caches the data in
them -- in place for `.load()`, and inside any `MemoryCachedArray` in the
chain even for a shallow copy, so `.copy(deep=False).load()` is *not* enough.
xarray-ms opens every partition with xarray's default `cache=True` and does
not forward `cache`, so MSv4 variables always carry such a layer
(`docs/msv4_issues.md` 6). In pass 1 that pinned each task's read on its Ray
argument until the next gc -- ~1.7 GiB per task on a 5120² UHF run, alive
through the next task's peak. `load_detached` indexes with a full-slice
`isel` first; indexing a wrapper returns a new one instead of populating it.

Imaging weights stayed bitwise identical throughout; DIRTY/PSF/PSFPARSN moved
by <= 2.2e-13 relative, which is the run-to-run noise of ducc's threaded
summation. Not yet re-measured at cluster scale. What is left at the pass-2
peak is essential per-image state (counts grid, PSF + PSFHAT, the band sums)
plus zarr encode copies of whatever `to_zarr` is writing (~2.7x the arrays);
for `part####` writes that includes VIS/WEIGHT, so on real data it scales
with the visibilities -- the next thing to measure.

### Pass 2 holds one partition at a time (2026-11, #399)

`_grid_image_body` used to load **every** scratch piece of its output image
before gridding the first partition. It also kept each partition's products
and visibilities (`prod`, and `part_vars`, which shares `part`'s buffers)
alive through the next partition's gridding, because they were only rebound
once `grid_partition` returned. So a task's peak held the whole image's
visibilities plus two partitions' products. Where that peak fell depended on
how many partitions the image had and in what order, which made it hard to
predict.

Now the partitions are grouped from the pieces' attrs alone, a partition's
pieces are loaded only when it is gridded, and each partition is released,
with a `gc.collect()`, before the next one loads. Outputs are byte-identical
with single-threaded gridding: all 96 variables of a 13-node tree, from two
random-data copies of the test MS. With threads, main differs from itself by
~1e-13 relative, as above.

Measured on the ESO137 production command on com08 (1024 channels in 16
bands, 8748² image, PSF ×1.4, `--baseline-groups`, so 3 partitions per image,
`--transfer-model-from`, 24 workers × 4 threads, memray with
`PFB_MEMRAY_NATIVE=0`):

| | before | after |
|---|---|---|
| per-image peak RSS | 30.2-33.9 GiB | 23.6-24.5 GiB |
| per-image heap peak | 28.6-32.2 GiB | 21.6-24.0 GiB |
| saved per image | | 6.6-9.4 GiB (median 8.7): the image's piece volume |
| whole machine, used, peak | 516 GB | 386 GB |
| pass 2 (memray) | 3749 s | 3742 s |

Wall time is unchanged: the change reads the same bytes in another order, plus
one `gc.collect()` per partition. Pass 2 alternated main/change twice on an idle
laptop, test MS ×2, 2048², 2 workers × 4 threads: 8.2/8.2 s and 7.9/8.5 s. An
unprofiled com08 comparison at 8 × 8 is void: another user's jobs held the load
average at ~105-115 through it (3 when the series started), cutting each task to
3.3-4.8 cores from 5.0-5.8.

What is left at a pass-2 peak is the larger of two phases. **Concatenating a
partition** holds two copies of its data (the pieces and their concat). **Gridding
its PSF** holds one copy of the partition, the image-space sums and the
partition's products, and ducc's grid. Both phases also hold the dense applied
density grid (`DENSITY`: one plane under the default counts, one per correlation under
`--weight-density weights`, D71), the transferred model if there is one (cached per
worker, and the largest fixed term on this run, 4.2 GiB), and the worker's
baseline (~1.9 GiB). ducc's grid costs ~26-50 B per pixel of the grid it is
gridding (the PSF's, at the peak), rising with the visibility count. At
these densities it is ~45 B, against 64 B for a complex128 grid at σ = 2
(`ducc0.wgridder` picks its oversampling per call).

## The deconv band workers

`pfb deconv` runs one long-lived `_BandWorkerImpl` actor per band
(`operators/band_worker.py`) co-locating the band's Hessian, wavelet jitclass
and exact-residual inputs. Its memory/scheduling rules:

- **Worker-side loading.** Each worker reads its own band's vis-scale inputs
  (`UVW`/`WEIGHT`/`MASK`/`FREQ`/`BEAM`/`PSFHAT`) straight from the
  `.dt` store (`load_bands`, `cache=False`), layer-2 style (selective load → extract →
  release → gc). Vis-scale data never enters the driver or the Ray object
  store; the driver holds only `(nband, ny, nx)` cubes and attrs. (Exception:
  for `nband == 1` the pool runs in-process, so the one band's data lives in
  the driver by construction.)
- **Deliberate pinning.** The loaded inputs are held for the life of the run
  (no per-cycle re-fetch). This is an RSS-for-work trade; it shows up as a
  *flat* per-worker `rss_gb` in the telemetry — a flat plateau is by design,
  a ratchet is a bug.
- **Nominal CPU claims.** Workers claim `num_cpus=1e-2` because they are
  thread-pool-bound (their parallelism is `nthreads // nband` internal
  threads); real claims that scale with nband can exceed the cluster's CPUs
  and silently deadlock the init `ray.get`. The driver sizes its local
  cluster `num_cpus = max(nworkers, nband+1)` so the raylet's worker-startup
  throttle (`max(1, num_cpus)`) matches true process demand — undersizing is
  harmless but serialises worker startup and triggers the raylet's
  "startup concurrency" warning.
- **Fixed overhead floor.** A deconv session costs ~9 resident processes for
  4 bands (band actors + Ray prestarts) plus the plasma reservation; on small
  test images this dwarfs the data and dominates whole-run memory figures.
  Judge data-scale behaviour by the per-worker `rss_gb` telemetry, not the
  session total.
- **Telemetry.** `BandWorkerPool.log_telemetry` logs each worker's post-gc
  `task_memory()` and its call stats after the solver is built, after every
  major cycle and at the end (see *Where the time goes*). A worker's `shm`
  grows with what the backward step ships per iteration (its band of the
  image cube each way, and the broadcast shrink factor), not its pinned inputs.
- **What one worker holds** (D58): the l21 dual and its analysis buffer
  (`2·nbasis` images), `BEAM` and `|PSFHAT|` per partition, the Hessian's padded
  raster and spectrum, one shared output image and the synthesis' accumulator,
  plus its band's vis-scale inputs. Everything but the vis-scale share is per
  band, so it is what grows when a run uses more imaging bands; `DIRTY`/`BDIRTY`
  are read from the store at each residual rather than held.

## The degrid replicas

`pfb degrid` (#278) is the repo's first Ray **Serve** deployment: one
`Degridder` replica per worker, each degridding a `(time, frequency)` region
and writing that region straight back to the MS (wiki D38). It inherits the
same rules as pass 1: `Degridder.degrid` calls `gc.collect()` in a `finally`
and must never wipe the class-level Multiton cache (see layer 3: a wholesale
clear evicts the deployment's own model/mask Multitons), and returns the same
post-gc `task_memory()` telemetry, logged per item as `Completed:` lines; the
item body runs under `profile_task("degrid")` and the driver forwards
`profile_env()`, so `PFB_MEMRAY_DIR` and `PFB_CPROFILE_DIR` profile replicas as
they do pass 1. The
replica dereferences its model and masks once, on the first work item, and
holds them: the Multiton TTL is *inactivity*-based, so a quiet replica would
otherwise drop and reload a 633 MB `.mds` mid-run.

Five Serve-specific notes:

- **`degrid` is `async def` and hands its body to a one-thread executor, and
  this is load bearing.** Serve runs a *sync* method directly on the replica's
  asyncio loop (`RAY_SERVE_RUN_SYNC_IN_THREADPOOL` defaults to `"0"`), so a
  long item wedges that loop; Serve's watchdog probes it every 60 s with a
  300 s timeout and `ray.kill`s the replica after 3 misses. The driver then
  sees a bare `ActorDiedError` from `drain()` with no user traceback — the
  only hint is a `UserWarning` buried in replica startup. A real `--regions`
  run died this way (772f216) because three regions cost three `dirty2vis`
  passes per item. `max_workers=1` keeps one item per replica and arcae's
  handles on one thread. `max_ongoing_requests=1` belongs in `.options()`,
  **never** in `autoscaling_config`, which is a pydantic model that drops the
  key without complaint and leaves the default of 5 in force; five items then
  queue per replica and serialise behind the wedged loop, so each item's
  latency is five items deep (measured: min 70 s, median 363 s, max 633 s).
  `target_ongoing_requests` must come down to match, or a replica capped at 1
  can never reach a target of 2 and the deployment never scales out.
- **Ray must be at least 2.60.1 (or 2.59.2) on Python 3.14.** A Serve replica is an
  async actor, so Ray runs its tasks on 256 KiB fiber stacks. Older Ray calls into
  CPython on a new fiber before it tells CPython 3.14's stack check where that stack
  is, and the check aborts the replica: `Fatal Python error: _Py_CheckRecursiveCall:
  Unrecoverable stack overflow (used 249 kB)` from a thread with no Python frame, or
  `Check failed: objects_valid` (ray-project/ray#66399, fixed by ray-project/ray#67132;
  2.60.0 lacks the fix). The driver sees a bare `ActorDiedError`. It failed the
  multi-MS degrid acceptance test intermittently on x86_64 3.14 under Ray 2.57.0, and
  Ray's async-actor stress test reproduces it locally on 2.57.0 but not on 2.61.0.
  Python 3.11-3.13 have no such check. The floor is in `pyproject.toml` (`full`).
- **Replicas claim a nominal `num_cpus=1e-2`**, exactly as `BandWorkerPool`
  does and for the same reason: they are ducc thread-pool bound, and a real
  per-replica claim deadlocks scheduling on a small cluster. `max_replicas`
  is what actually caps concurrency. The driver asks `init_ray` for
  `nworkers + 1` CPUs so the Serve controller is not competing for the last
  slot.
- **Region masks are cropped to their bounding boxes before they are shipped**
  (D38 amendment 0f7296f). This is a memory note as much as a speed one: a
  full-grid float64 mask is 361 MB at 6720^2, so three regions put 1033 MB
  through the Multiton rebuild in every replica; cropped, the same three come
  to 353 MB, nearly all of it the remainder mask, which genuinely does cover
  the grid. Note `build_region_masks` itself costs ~93 s on that model (astropy
  `regions` rasterising 6720^2 per region) — it runs once per replica behind a
  Multiton, but a replica that went quiet long enough to drop the Multiton
  would pay it again.
- **Measured (2 replicas, 80 chunks, 6-time x 351-baseline x 1-channel):**
  post-gc RSS rose 0.63 -> 0.89 GB over ~40 items per pid, i.e. ~6.5 MB/task.
  That is three orders of magnitude below the pass-1 pathology this page was
  written about, but it is a ratchet rather than a flat line. The most likely
  source is *not* in this repo: `eval_coeffs_to_slice` runs `parse_expr` and
  `lambdify` on **every** render, so a run pays sympy once per chunk and
  sympy's caches are global. Caching the compiled model expression belongs in
  pfb-model-spec.

## The hci workers and writer

- Workers and the writer claim nominal CPUs (D8 reasoning) and the local cluster is sized
  `nworkers + 2`.
- On a multi-node cluster every path is opened by whichever process needs it -- workers open
  the measurement sets, gain terms and transient spectra, the writer the output store -- so all
  of them must be on a filesystem every node can see. Nothing is shipped through Ray instead.
- Each `HciWorker.image` call returns post-gc `task_memory()` alongside the image; the driver
  logs it as `Imaged: i / n [...]`. `CubeWriter.add` returns its own post-gc telemetry when it
  writes a slab, logged as `Wrote band b block k: writer [...]` -- the line to read for the
  writer's plateau. `CubeWriterImpl.add`/`finalise` and `HciWorkerImpl.image`
  wrap their bodies in `try/finally gc.collect()`, which is cheap only because each actor
  `gc.freeze()`s the imported stack at the end of `__init__`: unfrozen, every collect walks
  ~324k objects for ~0.5 s, a serial ceiling of ~2.5 images/s on the single writer (D60). A
  per-call collect that suddenly costs tenths of a second means something re-grew that heap.
- Gain terms are opened once per process and cached (a Multiton), but only each item's
  `(time, frequency)` region is read, so a term costs coordinates, not data, between calls.
  Reading a whole variable with `.values` would keep the full partition resident for the
  process's life through xarray's `MemoryCachedArray` -- ~30 GB for an 8 h, 8 s,
  4096-channel, 64-antenna data-resolution term (`tests/test_gains.py` pins `_in_memory`).
- A worker's `shm` should stay within a few images (see the writer cap below): images travel to the writer, visibilities
  do not. A ratchet there means arrays are being shipped through the object store.
- The writer's RSS is flat at about `max_simul_chunks` slabs (each `nband x images_per_chunk x nstokes` images) plus the float64 running sums
  `(nstokes, nband, ny, nx)`. Expect a plateau, not a ratchet (D60).
- The prefetch doubles a worker's visibility footprint: two images' data are resident at once.
- Workers are freed when their image is done, so images can queue at the writer: at most
  `2 x nworkers` unacked `add` calls, each pinning one image in the object store, before the
  driver stops dispatching. A worker's `shm` can therefore sit at a few images while the writer
  catches up; the cap bounds it, and a ratchet beyond that is still the signal above.

**Where the hci time goes.** `hci` ends with `Time by phase:` and honours
`PFB_RAY_TIMELINE`/`PFB_CPROFILE_DIR`/`PFB_MEMRAY_DIR`. Each `Imaged:` line adds
the call's `read` (the item's read, usually on the prefetch thread), `blocked` (the part of it
the call waited for, i.e. not hidden behind the previous image) and the `image_item` sections
`prep`/`beam`/`dirty`/`psf`/`post`; each `Wrote band` line carries the slab write's wall/cpu.
After imaging, a `Workers:` line gives the workers' busy fraction and their idle worker-time by
cause -- `writer` (the `2 x nworkers` ack cap was hit), `window` (the next item lies beyond
`--max-simul-chunks`) and `drain` (nothing left to hand out) -- and a `Writer:` line gives the
writer's busy fraction and slab write throughput. The writer is one actor, so while it writes a slab
it accepts no images, and a larger `--images-per-chunk` costs imaging throughput exactly when
`writer` idle time grows. It writes each slab as one-chunk-tall Y strips on a thread pool
(`write_threads`, default 8; disjoint zarr chunks are safe to write concurrently), keeps its
running sums with a numba kernel instead of a float64 copy of every image, and fills only the
times a slab has no image for. On the SGRA run (#358, 3840^2, 128-image slabs) the single-
threaded write was 35 s per slab at 0.39 GB/s and each add 231 ms; the beam reprojection,
not the writer, was then the bottleneck (18 of 28 s per image, now computed once per field).
The worker and writer actors take one `ActorCapture` each (stopped in `close`/`finalise`).

## Runbook: cleaning up after an interrupted run (Ctrl+C, swap thrash)

Verified on a real interrupt 2026-07-16. A single Ctrl+C on the driver
normally takes the whole local Ray cluster down with it (the raylet reaps its
workers when the driver's GCS goes away) — leftovers are the exception, not
the rule, and usually mean the driver died uncleanly (SIGKILL, OOM-killer).
Check before killing anything.

1. **Find survivors.** `pgrep -af 'raylet|ray::|gcs_server|plasma'` plus a
   broader `ps aux | grep -iE 'ray|pfb'`. Ray daemon names don't contain
   "pfb": the ones to know are `raylet`, `gcs_server`, `ray::IDLE` /
   `ray::<task-name>` workers, and the plasma store.
2. **Kill them in order of politeness.** `ray stop` (from the project venv:
   `uv run ray stop`) terminates every Ray process on the machine; add
   `--force` (SIGKILL) if any survive. Last resort:
   `pkill -9 -f raylet && pkill -9 -f 'ray::' && pkill -9 -f gcs_server`.
3. **Reclaim shared memory.** The plasma object store lives in `/dev/shm` and
   counts against RAM while the file exists. After all Ray processes are
   dead, `ls /dev/shm` should show no `plasma*`/`ray*` files; delete any that
   remain.
4. **Clear stale session dirs.** Ray leaves `/tmp/ray/session_*` (logs +
   sockets, a few MB each) behind forever — hundreds of them accumulate to
   ~1 GB. With nothing Ray-related running, `rm -rf /tmp/ray` is safe.
5. **Understand the lingering swap — it is not a leak.** During the thrash
   the kernel swapped out *idle pages of unrelated processes* (browsers, IDEs,
   JVMs), and Linux never proactively swaps pages back in: `free -h` keeps
   showing used swap long after the culprit is dead. Attribute it with
   `awk '/VmSwap/ {print $2, FILENAME}' /proc/[0-9]*/status | sort -rn | head`
   (or `smem -s swap`) — if the holders are desktop apps, the run's memory is
   already gone.
6. **Optionally force swap back to RAM.** Only worth it if the swapped-out
   apps feel sluggish. Check `free -h` first: `available` must comfortably
   exceed swap `used`, then `sudo swapoff -a && sudo swapon -a` (blocks for
   a minute or two while every swapped page is read back). If available RAM
   is tighter than that, leave it — pages fault back in on use.

## Related conventions uncovered along the way

- The MSv4 `time` coordinate (and the `.dt`'s `time_out` attrs) are **unix
  seconds**; MSv2 (and the retired `.dds`) carries **MJD seconds**. Applying the
  MJD→unix shift twice put FITS `DATE-OBS` in 1909 — ERFA "dubious year"
  warnings are the symptom, `utils/fits.set_wcs(time_is_unix=...)` is the
  switch.
- Driver-side counts are reduced **at the applied `weight_grouping`
  granularity** (`counts_key` in `core/imager`), one group at a time by
  `utils/weighting.write_group_counts`, which holds one dense accumulator, adds
  each piece's sparse counts into it (`compute_sparse_counts`; a piece fills ~0.05% of the
  grid) and writes each group's grid to `.scratch` for pass 2 to read;
  natural weighting (`robustness=None`) skips counts entirely. **Open a zarr
  tree whose arrays you read with `.values` using `cache=False`**: xarray's
  default memoises every such read on the open tree. The driver's counts loop
  did this and held every piece's grid to the end of the run (7.62 GiB for 24
  pieces at 3840²; driver peak 12.40 -> 3.71 GiB once fixed, #339), and a
  pass-2 worker's tree, which survives into the next task in a reference
  cycle, would carry its counts grid along. Explicit `.load()` is unaffected.
- **Large arrays never travel as Ray task arguments or return values** in
  the imager: each is a copy in the object store, the pages show up as `shm`
  in every process that touched them, and arguments are copied per call even
  when every task gets the same array. Write them to the store and pass the
  path (counts: #339; the band workers' inputs: D10). Results likewise: pass-2
  tasks return only scalars and telemetry, and the driver reads the band PSFs
  back from the `.dt` for the MFS beam fit. With both gone, a pass-2 worker's
  post-gc `shm` stays at zero and its RSS is flat across bands (3840², 4 bands,
  one worker: lifetime peak 6.21 -> 4.31 GB).
