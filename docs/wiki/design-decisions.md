---
type: Design Ledger
title: Design decisions, known debt and recurring gotchas
description: Context/Decision/Rationale/Consequences ledger for pfb-imaging's load-bearing choices, plus the debt list and the gotchas that have already cost real debugging sessions.
tags: [design, decisions, debt, gotchas, ray, deconvolution, imager]
timestamp: 2026-12-18T08:26:19Z
last_verified_commit: da057dd
---

# Design decisions, known debt and recurring gotchas

Each entry: **Context / Decision / Rationale / Consequences / Source**. Sources are
code, specs, PRs or commits. When you change something that invalidates an entry,
update it (and this page's `last_verified_commit`) in the same session.

## Decisions

### D1 — Protocols, not ABCs, at every algorithmic seam

- **Context:** The first gendeconv draft used ABC template-method inheritance
  (`SARABase`, `L21PrimalDual`, …) — an M×N (algorithm × regulariser) class explosion
  with duplicated reweighting bodies.
- **Decision:** Seams are `typing.Protocol` classes (`LinearOperator`, `PsiOperator`,
  `Regulariser`, `ForwardSolver`, `BackwardSolver`, `DeconvSolver`); implementations
  are plain final classes satisfying them structurally; `PFBSolver` does all wiring.
  Conformance enforced by `operators.require_protocol` (TypeError naming missing
  members).
- **Rationale:** Every regulariser in scope decomposes as `R(x) = g(Ψᵀx)`; both
  backward algorithms derive what they need from `(Ψ, prox_g, ν)`, so pairings are
  wiring, not classes.
- **Consequences:** New algorithm = regulariser + preset factory. Optional fast paths
  (`dual_update`, reweighting trio) are `hasattr`-sniffed, not Protocol members.
- **Source:** issue #185; architecture.md §5; `deconv-primer.md`.

### D2 — (Retired) Legacy code served as the test oracle

- **Was:** rewrites of numerical code were validated against the unmodified legacy
  implementations in a three-tier pyramid (unit rdiff < 1e-10, operator equality, e2e on a real
  MS).
- **Superseded by** ground-truth tests against an injected sky (#277, 0.1.0), which deleted the
  e2e oracles (`core/sara.py`, `core/kclean.py`, `init`+`grid`); the equivalence tests were
  vacuous in CI because the downloaded MS had zero DATA. `fista` and the bare `primal_dual` were
  deleted in #336 after a grep showed zero callers.
- **Still live:** `opt/primal_dual.py::primal_dual_numba` remains a frozen oracle and is **not to
  be modified**; pinned by `tests/test_primal_dual.py::test_l21_matches_primal_dual_numba`.
  `pcg_numba` is not an oracle — it is the live CG in the band workers and `PCG`'s generic
  path (the driver's band-coupled solve uses `cg_inplace`, D58).
- **Source:** issues #277, #336.

### D3 — `nu = nbasis` for the SARA dictionary

- **Context:** PD step sizes divide by `nu = ‖ΨΨᵀ‖`; for a concatenation of `nbasis`
  orthonormal bases that is `nbasis`, but `L21`'s constructor default is the
  tight-frame 1.0.
- **Decision:** `make_sara` passes `nu=len(bases)` explicitly.
- **Rationale/History:** The omission survived a 13-task subagent build with review
  gates AND a tier-3 oracle test, because the unit test passed `nu=1.0` to both sides
  and the e2e ran single-band, which survives on stability margin. On a 4-band tree the
  backward solve diverged at the first reweighted iteration (peak residual ×3.7 per
  major cycle). Fixed in `7879817`.
- **Consequences:** Any new dictionary-style regulariser must set `nu` from its actual
  frame bound. Guard: `tests/test_pfb_solver.py::test_make_sara_sets_dictionary_nu`.
- **Source:** `deconv/presets.py`; legacy `core/sara.py` (`nu=nbasis` to `primal_dual`).

### D4 — Total-wsum normalisation convention

- **Context:** Image-space products are stored raw in the `.dt`; something must divide
  by the weight sum, consistently, across residual, Hessian and eta.
- **Decision:** Normalise by the TOTAL wsum across all bands at point of use:
  `residual/wsum_tot`; each band's `HessianTree` gets `wsum=wsum_tot` override;
  `HessianTree` consumes `abs(PSFHAT)`. **`--eta` is a fraction of the total wsum**:
  a uniform `+eta·x` on every normalised band operator (`eta·wsum_tot` raw), so its
  meaning is invariant to data volume and band count.
- **Rationale:** The wsum normalisation matches legacy sara (`wsums /= wsum;
  abspsf /= wsum`), keeping `rmsfactor` meaningful across paths. The eta scaling
  originally also matched legacy (`eta·wsum_b/wsum_tot` per band) but that made the
  damping shrink as bands were added (same data, more bands → ~eta/nband); with
  legacy sara retired, eta was redefined as a fraction of the total wsum (maintainer
  request, session pfb010). Single-band runs are numerically unchanged. Guard:
  `tests/test_pfb_solver.py::test_build_hess_eta_is_fraction_of_total_wsum`.
- **Consequences:** Feeding raw complex `PSFHAT` (or per-band wsums) into the Hessian
  produces garbage-scale or non-Hermitian operators — both happened during bring-up
  (e2e rdiff 8e7 before `daf94ab`).
- **Source:** `deconv/presets._build_hess`; `operators/band_worker.load_band`;
  `deconv-primer.md`.

### D5 — λ schedule: `init_factor` applies only to the very first iteration

- **Context:** Legacy sara computed `lam = init_factor·rmsfactor·rms` under
  `if iter0 == 0`, i.e. for EVERY iteration of a fresh run (and never on resume) — a
  bug masquerading as a schedule.
- **Decision:** Both drivers now use `iter0 == 0 and k == 0`.
- **Consequences:** Results before/after `52d5fb1` are not comparable at matched
  iteration count (pre-fix fresh runs effectively ran λ halved throughout).
- **Source:** `52d5fb1` (legacy fix); `core/deconv.py` lam line; found by diffing the
  old/new recipe logs (identical Iter 0–1, divergence from Iter 2).

### D6 — `reweight_active` means "stop at convergence"

- **Context:** The driver needs to know whether outer convergence should terminate the
  run or trigger reweighting instead.
- **Decision:** `PFBSolver.reweight_active` returns True when there is nothing left to
  trigger (no reweighting support, `l1_reweight_from < 0`) or when the latest backward
  solve already **ran with** the weights; the driver does
  `if not reweight_active: trigger_reweight() else: break`. `trigger_reweight()` arms the
  weights immediately (from this iteration's update and model) when the threshold has not
  been reached, rather than moving the threshold for the next `last()`.
- **Rationale:** "Armed" and "applied" differ by one major cycle: `last()` arms after the
  backward solve. The original test read "armed" (`L21.reweight_active`), so convergence on
  the arming iteration stopped with weights no solve had used, and `trigger_reweight()`
  only moving the threshold let the next, still unweighted, solve converge and stop the
  same way — #104 again. A production SARA run kept ~14× the nonzero pixels of a
  reweighted one (#427).
- **Consequences:** The name reads inverted ("active" ⇒ stop); do not "fix" the
  polarity without changing both sides. A converged exit always follows at least one
  weighted solve; an exit that does not (`--niter` running out, or divergence, on the
  arming iteration) is reported by a warning off `PFBSolver.reweight_pending`.
- **Source:** `deconv/pfb.py::reweight_active`/`trigger_reweight`; `core/deconv.py`
  convergence block; #427; `tests/test_pfb_solver.py::test_the_driver_contract_never_stops_before_a_weighted_solve`,
  `tests/test_deconv.py::test_deconv_never_converges_before_a_reweighted_solve`.

### D7 — `first()` is the preprocessing hook; `forward()` consumes its cache

- **Context:** The legacy driver applied the beam to the residual in `first()`.
- **Decision:** `DeconvSolver.first(residual)` caches the residual;
  `forward(residual)`'s argument is Protocol-shape only and is NOT read —
  calling `forward` before `first` raises RuntimeError. Since D23 the driver
  passes the **beam-attenuated gradient** (`BRESIDUAL/wsum`) to both.
- **Rationale:** Keeps a seam for cube-level residual preprocessing without
  smuggling it into the forward solver.
- **Source:** `deconv/pfb.py::first/forward`;
  `tests/test_pfb_solver.py::test_forward_requires_first`; Copilot thread on PR #269.

### D8 — Thread-pool-bound Ray workers claim nominal (1e-2) CPUs

- **Context:** Band workers are internally threaded (numba/FFT/gridder pools); Ray
  never preempts a scheduled actor. Real CPU claims that scale with nband exceeded the
  cluster's `num_cpus` and **silently deadlocked** the init `ray.get` (e.g. default
  `nworkers=1` with nband > 1).
- **Decision:** Flat `num_cpus=1e-2` per band worker; the deconv driver sizes its
  local cluster `num_cpus = max(nworkers, nband+1)` so the raylet's worker-startup
  throttle (`max(1, num_cpus)`) matches real demand.
- **Consequences:** Ray's CPU resource is bookkeeping on this path — parallelism is
  the per-worker thread budget (`nthreads // nband`). Guard:
  `tests/test_deconv.py::test_deconv_two_band_smoke` (timeout = deadlock regression).
- **Source:** `afab68e` (nominal claims); `4bbbbbe` (num_cpus sizing);
  `operators/band_worker.BandWorkerPool`; `core/deconv.py` init_ray comment.

### D9 — One band worker co-locates Hessian + Psi + residual

- **Context:** Separate Hessian and wavelet actor pools plus per-cycle
  residual tasks spawned ~3×nband processes (34 observed for nband=4), each with its
  own JIT warm-up, FFT plans and mostly-idle thread pool.
- **Decision:** `operators/band_worker.BandWorkerPool`: one `_BandWorkerImpl` actor per
  band owning all per-band state; `HessTreeRay`/`WaveletDictionaryRay` are thin facades over a
  shared pool; roles initialise on demand.
- **Rationale:** Within a band the three roles never run concurrently (the PD iteration
  and major-cycle phases are sequential per band), so co-location loses no parallelism
  and removes duplicated per-process state. Bands still parallelise fully.
- **Consequences:** 34 → 9 worker processes measured (4 actors + 5 idle prestarts),
  identical numerics. Per-PD-iteration driver↔worker traffic is unchanged (bands couple
  through the prox; that exchange is algorithmic).
- **Source:** `4bbbbbe`; architecture.md §8 band-worker bullet.

### D10 — Band workers read their own vis-scale inputs from the store

- **Context:** The driver (a port of the legacy shape) loaded every band's
  UVW/WEIGHT/MASK/FREQ/BEAM/PSFHAT/DIRTY into driver RSS, then copied it all into the
  Ray object store for the workers — two copies of data the driver never uses.
- **Decision:** `BandWorkerPool.load_bands`: each worker opens the `.dt` and
  selectively loads its own node (load → extract → release → gc). The driver reads only
  image-scale cubes (`RESIDUAL`/`MODEL`/`UPDATE`), `WSUM` and attrs. The in-memory
  construction path survives for tests/standalone (facades accept partitions directly).
- **Consequences:** Driver peak goes from O(vis data) to O(nband·nx·ny) at scale; on
  multi-node clusters workers read shared storage instead of the head node fanning data
  out. `wsums` must be passed to the presets by the driver (partition dicts are no
  longer driver-side).
- **Source:** `f6c8a80`; `tests/test_deconv.py::test_band_workers_load_matches_driver_side`.

### D11 — Copy Ray task arguments before in-place mutation

- **Context:** Ray deserialises task args as read-only zero-copy views;
  `pcg_numba` updates its `x0` in place. Warm-started forward solves crashed with a
  numba readonly-setitem TypingError (only from major cycle 2 — tests warm-start from
  zero and missed it).
- **Decision:** The band worker's `cg` copies `x0` before calling `pcg_numba`.
- **Consequences:** Any new worker method that passes a Ray argument into numba/in-place
  code needs the same treatment.
- **Source:** `5d955b7` (fixed the then-separate hess actor; the code has
  since moved); `operators/band_worker._BandWorkerImpl.cg`.

### D12 — Native DataTree API only for the `.dt`

- **Decision:** Consumers of the imager tree use `xr.open_datatree`,
  `ds.to_zarr(group=…, mode="a")` and `dt.children` directly — no
  `xds_from_url`/`xds_from_list`-style wrappers (the legacy `.dds` ones are gone),
  and no one-level shims over the native API.
- **Gotcha bundled with it:** `to_zarr(mode="a")` replaces a group's **attrs
  wholesale** (variables merge, attrs don't) — write-back must start from the full
  original band attrs (`75d55d1` fixed silent attr loss).
- **Source:** architecture.md §8; `core/deconv.py` write-back comment.

### D13 — Time epochs: `.dt` is unix seconds, MSv2 is MJD seconds

- **Decision:** `utils/fits.set_wcs(time_is_unix=…)` selects the convention.
- **Consequences:** Applying the MJD→unix shift twice puts FITS `DATE-OBS` ~111 years
  off; ERFA "dubious year" warnings are the symptom.
- **Source:** architecture.md §8; `memory-and-ray.md` related conventions.

### D14 — (Retired 2026-07-15) The MSv4 imaging path stayed casacore-free by choice

- **Was:** arcae and python-casacore could not coexist in one process, so the MSv4 imaging path
  deferred every `africanus`/`daskms`/`casacore` import into functions.
- **Superseded by** the coexistence fix (ska-sa/arcae#211, #212). Those imports are now at module
  scope and in-function imports need one of the documented reasons in
  `.agents/rules/architecture.md` §3. No import-placement restriction remains on this path.
- **Still live — the version constraint is "contains #211/#212", NOT "arcae >= 0.5.2".** arcae
  ships a parallel `0.4.0-alpha.*` write-support line cut from *later* commits than 0.5.x, so a
  dependency on write support pins **down** into the 0.4.0 range rather than up. See the
  "version numbers do not order by capability" gotcha below.
- **Source:** ska-sa/arcae#211/#212; ratt-ru/xarray-ms#170.

### D15 — Imager driver accumulates counts at `weight_grouping` granularity

- **Decision:** One counts grid per applied weighting group (`per-band-time` default),
  never per `(band,time)` node; natural weighting skips counts entirely.
- **Rationale:** Bounds driver memory at `ngroups` grids on wide-band runs.
- **Source:** `core/imager.py` (`counts_key`); `utils/weighting.write_group_counts`.

### D16 — Super-uniform weighting is a box-filter preprocessing of counts

- **Context:** Super-uniform (Briggs 1995) normalises each visibility by the counts
  summed over a `(2·npix_super+1)²` uv-box instead of its own cell.
- **Decision:** One function, `utils/weighting.box_sum_counts`, applied between
  `filter_extreme_counts` and `counts_to_weights`; `npix_super=0` is a no-op,
  bit-for-bit identical to standard uniform for any `robustness`.
- **Rationale:** The existing Briggs normalisation inside `counts_to_weights` then
  operates on the smoothed counts, yielding "super-robust" for free when `robustness`
  is set alongside `npix_super`. No changes to the counting or weighting kernels.
- **Source:** `utils/weighting.box_sum_counts`; formerly `core/grid.py`, now
  `utils/weighting` + `core/imager.py`; `tests/test_weighting.py`.

### D17 — weight_data closures hold only plain functions (numba cache safety)

- **Context:** `weight_data`'s `@overload` impl closed over sympy-lambdified njit
  dispatchers built at every overload resolution. A `Dispatcher`'s pickled bytes embed a
  per-process UUID, so the numba disk cache never hit: every fresh Ray worker paid a
  full compile (~3.5 s) *and* appended a new `.nbc`, growing `/tmp/numba` without bound
  (issue #273; #183 wanted the sympy machinery gone).
- **Decision:** Per-Stokes expression functions are pre-generated into
  `radiomesh.generated._stokes_expr` (radiomesh ≥ 0.1.2; diag-jones/minvar variants
  included) and `register_jitable`'d; the overload closure holds **only plain
  module-level functions and ints**; the outer njit is `cache=True`. The Python entry point
  `utils/stokes.weight_data` converts all six arrays to C-contiguous read-only views
  before dispatching to the compiled kernel so
  Ray's per-task readonly/writable mix doesn't multiply compiled signatures. The sympy
  derivation and its oracle test live in radiomesh
  (`radiomesh/tests/test_stokes_expr.py`), not here.
- **Consequences:** Never capture an njit `Dispatcher` in an `@overload` impl closure —
  it silently poisons the cache key. Measured: fresh-process first call 3.5 s → 0.15 s.
  Guard: `tests/test_weight_data_cache.py` (cross-process load-not-recompile).
- **Source:** PR #274; ratt-ru/radiomesh#81; issues #273, #183.

### D18 — Cache dirs (numba, meerkat-beams) default to per-user directories under /tmp

- **Context:** `NUMBA_CACHE_DIR` was hard-coded to `/tmp/numba` (Dockerfile ENV plus
  implicit cab outputs as mount hints). On shared hosts the first user to create it
  owned it; everyone else got cryptic `PermissionError`s (issue #270). Bare `/tmp` is
  no fix: numba nests `<srcdirname>_<sha1(source dir)>` subdirs under the cache root,
  and identical install paths (guaranteed inside containers) collide one level down.
  The meerkat-beams cache (`MBEAMS_CACHE_DIR`) later hit the same shared-ownership
  problem and follows the same pattern.
- **Decision:** `pfb_imaging/__init__.py` sets
  `NUMBA_CACHE_DIR=/tmp/numba-cache-<uid>` and `MBEAMS_CACHE_DIR=/tmp/mbeams-cache-<uid>`
  via `os.environ.setdefault`, and `set_envs` forwards both to child processes
  (including raylets). The Dockerfile ENV is gone. The implicit `numba-cache-dir` and
  `beam-cache-dir` cab outputs remain solely as mount hints (`write_parent` mounts
  `/tmp` read-write).
- **Rationale:** The package `__init__` runs before any submodule import, so the value
  is set before numba can be imported from any entry point — CLI, stimela-called core
  functions, Ray workers, tests — with no numba import deferrals. The cache root is
  hard-coded `/tmp`, **not** `gettempdir()`: the cab mount hints are static
  `/tmp/...` strings, and apptainer leaks the host `TMPDIR` into the container, so a
  `TMPDIR`-derived default can land on a path that is not mounted inside the
  container (a first `gettempdir()`-based iteration failed exactly this way; per-job
  `TMPDIR` isolation was deliberately given up for cab-mount consistency).
  `getuid()` survives containers where `$USER` doesn't; `setdefault` lets an explicit
  env (native export, stimela `backend.*.env`) win. Same-user concurrent runs share
  one numba cache safely (atomic temp-file + `os.replace` writes; stable keys since
  D17), so isolation is per-user only. A user-facing `--numba-cache-dir` option was
  rejected: stimela invokes the core functions directly, so a parameter arrives after
  module-level imports pulled numba in, and a cab default cannot be computed by
  stimela formulas.
- **Consequences:** Overriding a cache location is env-var-only, and `TMPDIR` does
  not move the defaults (pinned by `tests/test_numba_cache_dir.py`). A containerised
  override outside `/tmp` additionally needs its mount expressed on the stimela side
  (backend `env` today; the cab-level env mechanism when it lands).
- **Source:** issue #270; `src/pfb_imaging/__init__.py`; `Dockerfile`;
  `tests/test_numba_cache_dir.py`; commits `61d96f5`, `83be23f`.

### D19 — Image-space arrays on the hci path are (Y, X)-ordered end to end

- **Context:** The `hci` BeamWizard beam path historically carried a transpose+flip "hack to
  get the images to align" (`547458f`), later removed (`330bc5d`), and then bypassed
  reprojection entirely (`a516530`) during the jagged-beam-gain investigation (ratt-ru/breifast#208).
  The hack compensated three real bugs in `reproject_and_interp_scat_beam` (transposed array
  feed, target `crpix` off by one, wrong target `CDELT1` sign) and was only approximately
  correct because the MeerKAT beam is nearly circular — measured errors: 4.3 % of peak
  (circular), 21 % (elliptical), rephasing offsets applied along the wrong axis; it also
  required square images.
- **Decision:** Cube/FITS **(Y, X)** order is canonical for every image-space array on the hci
  path — beam maps (`get_rotation_averaged_beam`, native since meerkat-beams `616906b`;
  `reproject_and_interp_scat_beam`, fixed to the measured reproject semantics with the 1D
  `l_beam`/`m_beam` coords, signed cdelt/crpix, target WCS = the hci output header) *and*
  `image_item`'s working arrays (`residual`/`psf`/`pbeam`) and cube outputs. **No data-moving
  transposes and no flips exist.** ducc's x-major world is confined to the `vis2dirty` call
  sites, which fill the `(ny, nx)` buffers through zero-copy transposed views (`dirty=buf.T`;
  ducc accepts strided output). The other x-major seam is `fitcleanbeam` — shared with the
  imager and restore paths, its PA convention defined by its input axes — called with
  `yx_order=True`, an explicit flag that adapts via an internal zero-copy view and returns
  identical parameters for either order.
- **Rationale:** Every layer keeps the index order its producer defines (astropy/reproject, the
  wizard, the cube and FITS are (Y, X); only ducc and legacy `fitcleanbeam` are x-major), so
  orientation is auditable at two explicit seams instead of smeared across compensating
  transposes and hacks. Conventions were pinned by measurement, not derivation:
  image-and-beam-orientation.md.
- **Consequences:** Non-square images work. The refactor was verified output-equivalent against
  the pre-refactor code on the test MS (cube/psf to single-precision threading noise ~1e-7;
  `psf_pa` bitwise). The `.dt` imager path has since followed (D20), and the legacy `.dds`
  reference code that kept wgridder (X, Y) arrays has been deleted. The zarr-beam branch
  (`reproject_and_interp_beam` + its surviving hack + the feed→sky parity question) was the one
  exception on the hci path; D25 deleted it, so no transpose or flip remains there either.
  Changing any transpose/flip on this path must keep `tests/test_beam_orientation.py` green.
- **Source:** `src/pfb_imaging/utils/beam.py`; `src/pfb_imaging/hci/stokes2im.py`
  (`image_item`, ported verbatim from the retired `stokes_image`, D61);
  `src/pfb_imaging/hci/beam.py` (`beam_for_band`);
  `src/pfb_imaging/utils/gaussian.py` (`fitcleanbeam`);
  `tests/test_beam_orientation.py`; image-and-beam-orientation.md; commits `547458f`,
  `330bc5d`, `a516530`; meerkat-beams `616906b` / PR landmanbester/meerkat-beams#8;
  ratt-ru/breifast#208.


### D20 — The imager+deconv (.dt) path is (Y, X)-ordered end to end

- **Context:** #277 makes (Y, X) canonical everywhere when the legacy subcommands are retired;
  the imager previously stored `.dt` image-space arrays x-major with dims `("corr", "x", "y")`
  and the FITS layer axis-swapped at write time.
- **Decision:** All image-space arrays on the imager+deconv path are `(..., ny, nx)` with `.dt`
  dims `("corr", "y", "x")` / `("corr", "y_psf", "x_psf")` / `("corr", "y_psf", "xo2")`, and
  the scratch `BEAM_SMALL` is `("corr", "m_beam", "l_beam")`, field-centred, and pass 2 places
  each partition's mean on the `("corr", "y", "x")` output image grid (see D21). `nx`/`ny` keep meaning the X/RA and Y/Dec pixel counts everywhere — only array-axis
  order changed. ducc's x-major world exists only behind zero-copy `.T` views at the
  `vis2dirty`/`dirty2vis` call sites (input and output; both accept strided arrays),
  `fitcleanbeam` is called with `yx_order=True`, and `save_fits(yx_order=True)` writes without
  axis swaps. The `.mds` was x-major under spec 0.0.x, owned by pfb-model-spec, with pfb-imaging
  transposing at the `model_to_ds` (deconv) and `.mds`-read (degrid) call sites; spec 0.1
  (landmanbester/pfb-model-spec#17, adopted in #347) made it `(Y, X)` with a Stokes axis, so
  those transposes are gone and the `.mds` is (Y, X) like everything else here. uv-space grids (COUNTS,
  weighting) are untouched.
- **Rationale:** Same as D19 — one canonical order shared with FITS/astropy/reproject,
  auditable at explicit seams. Extending it to the `.dt` was gated on an on-disk schema change,
  which the 0.1.0 breaking release sanctions.
- **Consequences:** **`.dt` stores written by ≤0.0.x must be regenerated** (`pfb imager`) —
  release-notes line required. Old stores are not rejected on open: `x`/`y`/`x_psf`/`y_psf`
  still exist as dim *names*, and every read is positional, so without a guard a square-image
  pre-switch store would deconvolve with silently transposed rasters (model/residual/update
  FITS flipped about the diagonal). `core/deconv.py` therefore asserts `first.DIRTY.dims ==
  ("corr", "y", "x")` on open and raises loudly instead. Verification method: the ground-truth
  tests (WCS positions/fluxes, brute-force DFT oracle, per-Stokes fluxes, deconv recovery — all
  written order-agnostically via WCS and dims names *before* the switch) pass unchanged across
  it, and non-square shapes are pinned in `tests/test_imager_pass2.py` and
  `tests/test_hessian_tree.py`. In #376, crossed wavelet coefficient extents broke
  `sara` on rectangular images. The band factory and cube dictionaries now all take
  `nx` columns and `ny` rows. A band writes `(nbasis, nymax, nxmax)`, and a
  `PsiOperator` writes `(nband, nbasis, nymax, nxmax)`. `tests/test_primal_dual.py`
  checks the same rectangular round trip with `WaveletDictionary` and
  `WaveletDictionaryRay`. `tests/test_wavelets.py` checks packing against PyWavelets.
- **Source:** commits `1a99dfb`, `0aac1d0`, `4b571e9`, `79fca8d`, `tests/test_imager.py`
  (ground truth + DFT oracle), `tests/test_imager_pol.py`, `tests/test_deconv.py`,
  `operators/psi.py`.


### D21 — Mosaics rephase to a common tangent plane; --target is an in-plane offset

- **Context:** On-the-fly mosaicing (#1, #281) needs multiple fields on one grid. Ported from
  the abandoned `imager_rephase_and_interp_beam` branch onto the (Y, X) imager.
- **Decision:** Pass 1 rephases data+UVW to a common phase centre (`--phase-dir`, defaulting to
  the field barycentre for multi-field selections) BEFORE weighting/averaging/COUNTS,
  chgcentre-style (w-difference phase rotation). Both imagers preflight the selected UVW
  engine per measurement set (#280, #451). Auto compares katpoint and available casacore
  measures on the first rephased partition with usable cross baselines. An empty partition
  leaves the choice open. Explicit engines report projection failures. Auto can use the
  other engine if one fails.
  - **Reference frame.** Resolve the telescope from `antenna_xds.overall_telescope_name`
    and send the geodetic reference with the plan. Measures uses the CASA observatory.
    Katpoint uses the katdal MeerKAT array reference (−30°42′39.8″, 21°26′38.0″, 1086.6 m)
    or the CASA observatory for other known telescopes. Both can fall back to station zero.
    The reference sets the frame. Station offsets can use any common origin and avoid
    subtracting geocentric coordinates after projection. Keep the input Unix timestamps
    for katpoint and convert to MJD seconds only at the measures boundary.
  - **Direct synthesis.** Each rotating partition must agree to 10 nm plus 10⁻¹⁰ of
    baseline length on up to twelve cross baselines at each of three spread times.
    If all three are empty, search contiguous blocks for usable times. A mismatch or a
    finite `TIME_CENTROID` over 1 µs from `TIME` selects differential rotation for that MS.
    This preserves the recorded sampling when Earth orientation tables differ or the rows
    were averaged at offset centroids (a 10 s offset gave a 0.65 m w error on the VLA fixture).
    Probe and centroid blocks contain at most 65,536 rows or one complete integration.
  - **Katpoint exceptions.** A rounded MSv2 timestamp can change katpoint's finite-difference
    UV basis at an isolated time. Check one long cross baseline at each remaining integration.
    Use differential rotation at the mismatches and direct synthesis elsewhere. Above 64
    exceptional timestamps use differential mode throughout to bound the plan size. On
    Sgr A scan 42, correcting two of 112 integrations brought the maximum UVW round-trip
    error from 3.72 mm to 2.01 nm.
  - **HCI mosaics.** The single-MS scan knows the selected fields and skips probing a native
    centre. For an implicit centre spanning several MSs, retain compact samples and centroid
    decisions from the initial scans. Resolve only off-centre samples in the same process
    pool once the barycentre is known. No MS needs a second planning open.
- **Target and beam.** `--target` shifts the image centre within the tangent plane via
  the existing `center_x/center_y` machinery. The
  off-centre PSF ramp is predicted adjoint-by-construction (dirty2vis of a unit delta), and
  `set_wcs` carries the offset as a CRPIX shift (CRVAL stays the tangent point — facet
  convention). **Beams are computed in pass 1 and placed on the output image grid in pass 2**
  (#281; placement moved to pass 2, once per partition, in #365): the
  rotation-averaged beam (katbeam, or `BeamWizard.get_rotation_averaged_beam` for MeerKAT band
  names U/L/S0/S4 — signature kept stable so meerkat-beams can grow weighted time/freq
  averaging underneath) is evaluated about the FIELD's own pointing on a small grid, then
  placed on the image grid by meerkat-beams `beam_on_grid` (each `pixel_lm` pixel, target
  offset included, rotated to the pointing and interpolated bilinearly, zero outside the
  small grid; landmanbester/meerkat-beams#60). It replaced a SIN→SIN reprojection, which
  it matches to 4e-13 of the peak and beats by ~30× on one thread. Pass 2 averages a partition's small beams (`wsum_img`-weighted, `_concat_pieces`,
  D28) and places the mean once (`stokes2vis.partition_beam`); `grid_partition` does no beam
  interpolation. A moving `--target` is placed at the partition's gridding offset, where pass
  1 used each piece's own. Verified on 3 MeerKLASS pointings: each partition's wizard beam peaks within half a
  pixel of its field's predicted position in the 5600² mosaic frame.
- **Rationale/pitfalls (hard-won):** (1) The epoch trap (D13): `synthesize_uvw` wants MJD
  seconds, MSv4 time is unix — `to_mjd_time` at the single call site. (2) **Frames about
  different tangent points are mutually rotated** by ~dra*sin(dec) to first order: a full-field
  pixel-wise round-trip comparison CANNOT converge (0.14 px displacement at a 0.5 deg radius
  for a 4 arcmin RA offset at dec 30). The old branch died misdiagnosing this as an "RA-axis
  geometry bug"; measured central-box floor is ~2e-4 of the dirty peak, i.e. the rephasing
  itself is numerically sound. Round-trip tests must compare the central box and WCS-mapped
  source positions, never full-field pixels.
- **Consequences:** `.dt` attrs: band/partition `ra/dec` = tangent point, `ra0/dec0` = the
  field's own pointing (kept for the #281 beam reprojection), `l0/m0` = target offset. Deconv
  consumers are unchanged (HessianTree/residual_from_partitions read the stored beams and l0/m0
  attrs). Acceptance on real data: `scripts/meerklass_mosaic.py --expect-aligned` (3 MeerKLASS
  OTF pointings; ghosts at the pre-rephasing positions collapse to ~1% of source; true
  positions carry the PB-weighted average flux — full mosaic gain needs the #281 beam
  weighting).
- **Source:** commit 502fe90 (port; original work 7dcc892/649c0ce/9bc16cc/ ef9ae6e on the
  abandoned branch); `tests/test_imager.py` (rephase round-trip + stokes_vis rephase unit),
  `tests/test_coords.py`, `tests/test_uvw.py`, `tests/test_uvw_partitions.py`, `tests/test_hci_plan.py`.


### D22 — The wgridder n-term is folded into the stored BEAM; divide_by_n stays False

- **Context:** the measurement equation carries a geometric `1/n(l,m)` Jacobian
  (`n = sqrt(1−l²−m²)`) relative to the phase centre. It was historically ignored on this path
  (`divide_by_n=False` everywhere), biasing the deconvolved model by `n` (~0.2% at a 5° fov edge,
  ~1.5% at 10°) — relevant for wide UHF mosaics. Post-D21 rephasing all partitions share one
  phase centre, so `n` is a single well-defined function on the common grid.
- **Decision:** every `.dt` partition stores the **effective image-plane response `BEAM = B/n`**
  (including the `1/n` when no aperture beam model is set), computed on exactly ducc's pixel
  coordinates (absolute w.r.t. the phase centre, `--target` offset included). Pass 2 folds the
  `1/n` in when it places the partition's beam (`stokes2vis.partition_beam`, #365; pass 1 did
  this per piece before). **Every ducc call on the imager+deconv path keeps
  `divide_by_n=False`.** Partitions carry `beam_includes_n: True`; scratch pieces hold only the
  bare field-centred `BEAM_SMALL`.
- **Rationale** (measured; pinned by `tests/test_hessian_nterm.py`):
  1. **Exact, not an approximation:** under `do_wgridding=True`, ducc's `divide_by_n=True` is
     precisely `diag(1/n)` on either side (verified 2e-14), so `diag(B/n)·GᵀWG·diag(B/n)` with
     `divide_by_n=False` is the *identical* physical operator to flipping the flag with beam `B`.
  2. **Optimal Hessian approximation:** `HessianTree` applies `B̃ᵀ(PSF ⊛ B̃x)` — with `B̃ = B/n`
     the diagonal n-factors ride in the beam slots and are captured exactly, matching the pure
     PSF-convolution baseline to 4 significant digits. Flipping `divide_by_n=True` instead buries
     an image-plane `1/n` envelope inside the gridded PSF, which a convolution cannot represent:
     measured 4-25% worse, growing with fov.
  3. **Trap-immune:** ducc's `divide_by_n` silently no-ops when `do_wgridding=False`; the fold
     divides explicitly, so behaviour is independent of the wgridding flag.
- **Consequences:** the deconvolved MODEL is in **intrinsic** flux (the legacy "reconstructs I/n,
  multiply by n afterwards" correction is gone — `test_deconv_groundtruth` asserts intrinsic
  recovery). DIRTY/RESIDUAL are unchanged. **Consumers must not treat the stored BEAM as the bare
  primary beam** — a PB-corrected quicklook must use `B = BEAM·n`, or check `beam_includes_n`.
  `degrid` is the one path that calls ducc with `divide_by_n=True`: it never folds `1/n` into a
  beam, with or without `--beam-model` (D55). Known residual approximation errors in the
  PSF-convolution Hessian: the w-term and the `abs(PSFHAT)` rectification (Hermitian-positivity
  for CG) — both far larger than the n-term at any fov, sub-percent for realistic decaying PSFs —
  and PSF truncation, below.
- **PSF truncation vs preconditioner rate/stability (issue #287).**
  `nx_psf = good_size(psf_oversize·nx)` (`utils/grid.py`), default `psf_oversize=1.4` — the
  shipped PSF is **not** the `2·nx` that makes the periodic convolution aliasing-exact, so the
  default is already truncated. Truncation degrades **only the preconditioner** (the gradient is
  exact degrid/grid, D23), so it changes convergence rate and stability, never the fixed point.
  Measured (coplanar, isolating truncation; #287 has the table): the exact-Hessian solution is
  recovered to ~1e-13 for every `psf_oversize ∈ [1, 2]`; `κ(M⁻¹H)` grows ~5.5 (2×) → ~8 (1.4×
  default) → ~50 (1×); and once `λmax(M⁻¹H) > 2/γ ≈ 2.1` the fixed `gamma=0.95` outer step (the
  default at the time; `--gamma` now defaults to 1.0 on the CLI) diverges (measured at `psf_oversize ≲ 1.25`). The default is stable but ~1.5× slower
  than an exact 2× PSF. **Lowering `psf_oversize` for memory can silently cross into
  instability** — a step-size guard is proposed in #287.
- **Source:** `tests/test_hessian_nterm.py` (operator identity + accuracy study);
  `tests/test_preconditioner_consistency.py` (fixed-point invariance; issue #287);
  `utils/stokes2vis.py` beam block.

### D23 — The forward solver consumes the beam-attenuated gradient (BRESIDUAL)

- **Context:** The data-term gradient of `½‖V − G(B·x)‖²_W` is `Σ_p B_p·GᵀW(V_p − G(B_p·x))` —
  it carries an **outer per-partition beam** the apparent (once-attenuated) residual lacks. The
  Hessian applies the beam on both sides (`H = B GᵀWG B`), so feeding it the apparent residual
  makes the update over-correct by ~`1/B` where the beam rolls off. Legacy sara did `residual
  *= beam` right before the preconditioner solve; the gendeconv rewrite reduced `first()` to
  cache-only and silently lost it (maintainer-spotted; the ground-truth tests run beam≈1/n and
  could not see it).
- **Decision:** Two residual products, per band. The **apparent** residual `Σ_p r_p` remains
  the user-facing one (FITS, λ/rms schedule, `RESIDUAL`). The **gradient** residual `BRESIDUAL
  = Σ_p B_p·r_p` is what `first()`/`forward()` consume. Because it is not derivable from the
  apparent sum when partitions carry distinct beams (mosaics), pass 2 stores `BDIRTY = Σ_p
  B_p·dirty_p` (the model-free term) and `residual_from_partitions(..., bdirty=…)` accumulates
  both residuals in one sweep; deconv writes `BRESIDUAL` back for resume.
- **Rationale:** Exact per-partition attenuation (not a band-average approximation) at
  negligible cost — pass 2 has each `dirty_p` in memory and the residual loop already visits
  every partition. λ/rms stay on the apparent residual, matching legacy (rms was computed
  before `residual *= beam`).
- **Consequences:** `.dt` trees without `BDIRTY` are refused ("re-run pfb imager"); resuming a
  deconv started before this change needs a restart (`MODEL` without `BRESIDUAL` is refused).
  Debug aid: `pfb deconv --fits-per-partition` writes per-partition
  dirty/residual/apparent-model FITS (re-gridded from the stored `VIS` worker-side, chi2 stats
  in the headers) to localise mosaic misfits to specific partitions; `--debug` additionally
  logs per-partition vis-space chi2 every major iteration and writes the chi2 trajectories plus
  baseline-binned residual profiles to `<fits_oname>_<suffix>_debug.json`. Guards:
  `tests/test_imager_pass2.py::test_residual_gradient_beam_applied_twice`,
  `tests/test_deconv.py::test_band_workers_load_matches_driver_side` (distinct per-partition
  beams), `test_deconv_requires_bdirty`; `tests/test_preconditioner_consistency.py` (with
  `rmsfactor=0`/`positivity=0` the preconditioned cycle's fixed point is the exact-Hessian
  solution — an apparent-vs-beam-attenuated gradient bias would move it, plus an e2e
  noise-floor smoke).
- **Source:** legacy `core/sara.py:280` (`residual *= beam`, 7eb3f1d~1);
  `operators/gridder.residual_from_partitions`; `core/imager._grid_image`; `core/deconv.py`;
  `deconv/pfb.py::first`.


### D24 — hci transient injection: fringe sign, differential rephasing, 1/n, w-term sign

- **Context:** `pfb hci --inject-transients` adds analytic point-source transients into the
  visibilities before imaging (`hci/stokes2im.image_item`). The source is built in the
  ORIGINAL (field-centre) frame at the MS uvw — so a per-field beam can be applied there — then
  carried to the rephased frame when `--phase-dir` is set. Four convention traps live in that
  ~15-line block; each mis-places or mis-scales injected sources and none is caught by imaging
  real data. Two of them independently drove "localisation error grows with distance from the
  phase centre" reports (ratt-ru/breifast#263).
- **Decision — the four conventions:**
  1. **Fringe sign.** The data is rephased by `exp(+freqfactor·w_diff)`
     (`freqfactor = -2πi·f/c`); the injected fringe is applied as `exp(-freqfactor·phase)`, so
     `w_diff` must enter the injection phase with a **minus** (`phase = -w_diff`) to carry the
     source with the *same* rotation the data got. `+w_diff` leaves the source **coherent** but
     displaced by a constant `-2·(field→tangent)` translation — a whole-image shift, not
     decorrelation. In a mosaic each field then shifts by 2× its offset from the common tangent,
     so the error grows with distance from centre: the #263 signature.
  2. **Rephasing** follows the per-MS match in D21. The injection's `uvw_old` always uses
     the original recorded coordinates. Its delay is the same `w_diff` used to rotate the
     observed visibilities in either mode, direct or differential.
  3. **1/n.** The RIME point-source visibility is `I/n·fringe`; injection scales `dspec /= n0t`
     (`n0t = √(1−l²−m²)`, a per-source scalar; imaging is `divide_by_n=True`). Amplitude-only —
     small on-axis, growing towards the field edge and at low declination.
  4. **Source w-term sign.** The source's own w-term is `phase += uvw_old·(n0t−1)` — a **plus**.
     The whole fringe is written in the conjugate convention `exp(-freqfactor·phase)`, opposite
     to `psf_vis`/`explicit_wdegridder`'s `exp(+freqfactor·(…−w(n−1)))`. The l/m terms stay
     consistent because `x0t/y0t` are **non-negated** here (vs `psf_vis`'s negated `x0/y0`), but
     `(n0t−1)` has no coordinate to flip, so it must be **added** to match the wgridder forward
     model. Subtracting it (the original code) leaves the source coherent on-axis but drifts it
     off-axis in proportion to `w·(n−1)`.
- **Rationale:** with full uv coverage the injection lands on the correct pixel *and* the cube's
  `RA---SIN`/`DEC--SIN` WCS maps that pixel back to the injected `(ra, dec)` to <0.2 px out to
  0.5°, for both the sign convention and the differential — so traps 1 and 2 were rephasing-only,
  and a *constant* −2× shift is the fingerprint of the rephasing phase applied with the wrong
  sign. Trap 4 is different: it is coverage-dependent. Full synthesis averages `w·(n−1)` down to
  sub-pixel, but a **single-integration snapshot** (`integrations_per_image=1`) at low declination
  is a nearly coplanar array with large correlated w, where the wrong w-sign drifts an off-axis
  source several pixels, growing with distance from centre.
- **Consequences:** traps 1 and 2 changed only the `--phase-dir`/mosaic path. Trap 4 changes any
  run with significant w — negligible for full-synthesis imaging, multi-pixel for `hci` snapshot
  cubes. **Corollary for downstream debugging (supersedes an earlier version of this entry):**
  offset transients on a *single-field* run are NOT necessarily downstream (breifast/WCS) — a
  growing single-field offset in a snapshot cube *is* this injection. The reliable discriminator
  is coverage, not field count: reproduce with full uv coverage; error vanishes ⇒ injection or
  gridder, error persists ⇒ downstream. Guards:
  `tests/test_hci.py::test_hci_injected_sources_keep_their_sky_position_out_to_the_field_edge`
  and `::test_hci_injected_sources_land_on_their_pixels_when_rephased` (full synthesis;
  traps 1-3), plus
  `tests/test_hessian_approx.py::test_inject_transient_fringe_wterm` (snapshot; trap 4, drifts
  ≥2 px before the w-sign fix).
- **Source:** commits bb76c03 (1/n), 68d7f19 (sign + tests), 1909bfa (differential), plus the
  w-term sign fix and snapshot guard; `hci/stokes2im.image_item`; ratt-ru/breifast#263, #280.

### D25 — `hci` beams are meerkat-beams only (band named separately until #358)

- **Context:** `hci --beam-model` accepted either a MeerKAT band name
  (`U`/`L`/`S0`/`S4`, which built a `BeamWizard`) or a path to an MdV zarr beam cube.
  The zarr branch of `beam_for_band` carried the pre-D19 reproject bugs and the
  transpose+flip hack, its feed→sky parity was unresolved, and the wizard branch of
  the transient-injection beam was an outright `NotImplementedError` — so one option
  selected between one maintained path and one half-correct one.
- **Decision:** `--beam-model` names a *model*, and `meerkat-beams` is the only
  accepted value (anything else raises `NotImplementedError`); the band moves to its
  own `--primary-beam-band` (`U`/`L`/`S0`/`S4`), required when a beam model is given.
  `--beam-model` unset still means no beam correction at all. The zarr branch is
  deleted from both `beam_for_band` and the transient injection, and the transient
  beam is implemented on the wizard path by `beam_gain_for_source`.
- **Rationale:** a deliberate stop-gap. Additional beam models are planned to land
  *inside* meerkat-beams rather than as more branches here, so pfb keeps one beam path
  — one place where orientation, Stokes ordering and parity have to be right (D19) —
  and inherits new models through the wizard. Splitting the band out is what the
  stop-gap needs anyway: overloading a single option for both model and band is what
  made "no beam" and "MeerKAT L-band" indistinguishable to the validation code.
- **Consequences:** callers pass two options instead of one; a beam model with a
  missing or invalid band raises `ValueError` up front rather than deep in a Ray task.
  `utils/beam.reproject_and_interp_beam` became uncalled and was later deleted (in git at
  `12c52aa`). MdV
  feed→sky parity becomes entirely meerkat-beams' question. If a second model ever
  needs a different band vocabulary, `--primary-beam-band` is the option to revisit.
  **Gotcha:** the deprecation branch was first written as
  `if beam_model is not None and beam_model.lower() != "meerkat-beams": raise … else: assert band …`,
  whose `else` also catches `beam_model is None` — it needs three branches, not two.
- **Amendment (#358): `--beam-model` takes the band name again; `--primary-beam-band` is
  gone.** `hci` takes `--beam-model` the way `imager` and `degrid` do: a
  meerkat-beams band (`U`/`L`/`S0`/`S4`, case-insensitive) or unset for no beam. The stop-gap's
  reason no longer holds: the zarr branch is deleted, so a band name can only mean a
  meerkat-beams wizard, and "no beam" is unset rather than a band. Anything else, `katbeam`
  and the old `meerkat-beams` value included, raises `ValueError` before Ray starts. The
  wizard is built with `freq_extrapolation="scale"` like imager's and degrid's, so band-edge
  channels no longer raise. Validation and construction live in `hci.beam.hci_beam_band`
  and `hci_beam_wizard` (shared by both hci drivers while two existed, D61). A recipe passing
  `beam-model: meerkat-beams` with `primary-beam-band: L` must become `beam-model: L`.
- **Source:** `src/pfb_imaging/core/hci.py`; `src/pfb_imaging/cli/hci.py`;
  `src/pfb_imaging/hci/beam.py` (`hci_beam_band`, `hci_beam_wizard`, `beam_for_band`,
  `beam_gain_for_source`); `tests/test_hci_common.py::test_hci_beam_band_*`,
  `tests/test_hci.py::test_hci_refusals_before_ray`;
  image-and-beam-orientation.md §5, §7.

- **Per-window beam selection (#359).** `--beam-model auto` resolves each selected node's
  full spectral window on MeerKAT and MeerKAT+. This precedes frequency cuts because a cut
  can put a UHF or L observation wholly inside their overlap. The passbands (U, L, S0–S4)
  and the matching rules belong to meerkat-beams: `meerkat_beams.bands.identify_band`
  (landmanbester/meerkat-beams#75, its D23). An earlier draft kept them here and refused
  S1–S3 as tunings without a beam; meerkat-beams then published those beams. pfb-imaging
  only reads what the function needs from the MSv4 node: the window's frequency extent, the
  receiver labels in the SPW and frequency-group names, and the absolute widths of its two
  edge channels. Those come from MSv4 `CHANNEL_WIDTH` for irregular channels or frequency
  metadata for regular ones. Consistent labels disambiguate overlaps. A narrow unlabelled
  2.5 GHz SPW fits S0, S1, S2 and S3 and requires a receiver label or an explicit beam.
  A full-width S-band SPW identifies its tuning by frequency alone. Nominal edges take
  priority; a channel centre that overshoots its edge gets up to its own width of tolerance.
  Ambiguous, contradictory or non-MeerKAT metadata raises before imaging or MS
  column creation. A mixed-band job builds one recipe per detected band and baseline group.
  The actual frequencies checked are those used on the selected channels (D28, D59).
  `MEERKAT_BEAM_BANDS` in `hci/beam.py` is meerkat-beams' `cache.SUPPORTED_BANDS`.
  Sources: `utils/beam.detect_beam_band`, `tests/test_beam.py`.

### D26 — `--eta-mode` shapes eta over the image, in the preconditioner only

- **Context:** on a real MeerKAT mosaic (750², 4.6° field, 3 bands/3 fields, `psf_oversize=2`,
  beam on) `scripts/max_gamma.py` measured `lambda_max(M^-1 H_exact) >= 14.5` at the default
  `--eta 1e-3`, so the major cycle diverges for any `gamma > 0.14` and `gamma=0.95` (then the default)
  blows up after three descending cycles (issue #287). The dominant eigenvector is the
  near-Nyquist ripple seen in real images. Its cause is a curvature *mismatch*, not a small
  `eta`: along that mode `v'BCBv/wsum = 3.7e-3` against `v'H_exact v = 6.9e-2`, so **M
  under-estimates the curvature 18x** and **`eta` supplies only 21% of `v'Mv`**. Uniform `eta`
  cannot fix it — reaching `gamma=1` needs 31x more damping *at that mode*, and applying that
  everywhere flattens M into a scaled identity.
- **Decision:** `--eta-mode` (default None = uniform, unchanged) selects a spatially varying
  `e(x)` with dynamic range `--eta-cap` (default 100): `invbeam`/`invbeam2` (`1/B_eff`,
  `1/B_eff²` on the wsum-weighted mosaic of `B_p²`), `radial` (`1 + (cap-1)r²`, `r` in field
  half-widths) and `radial-invbeam`. Every mode is normalised so `e == eta` where the operator
  is trusted, so `--eta` keeps its meaning and **`lambda_min(M)` cannot drop**. `e` enters **`M`
  only** — it is absent from `gridder.residual_from_partitions`, so the fixed point and the flux
  scale are untouched and a profile only damps each forward update. Built inside each band
  worker from that band's own beams (`operators/hessian.eta_profile`), so no `(ny, nx)` array
  crosses Ray.
- **Rationale:** `lambda_max(M^-1 H)` is monotone decreasing in `M` in the PSD order, so raising
  `e` where `M` is untrustworthy lowers it. Measured (same `.dt`, `eta=1e-3`):

  | eta-mode | lambda_max | gamma_max | CG per solve |
  |---|---|---|---|
  | uniform | 14.48 | 0.138 | 20.9 s |
  | `invbeam` cap=100 | 11.47 | 0.174 | 12.2 s |
  | `radial` cap=100 | 3.07 | 0.652 | 9.3 s |
  | `radial` cap=300 | 2.20 | 0.910 | 9.2 s |
  | `radial` cap=1000 | 1.41 | 1.421 | 9.5 s |

  **Beam-shaped profiles barely help and radial ones do**, which is not obvious: uniform `eta`
  already acts like an effective `eta/B²`, so the maximiser has already relocated to where the
  beam is *large* (90% of its power above `B_eff = 0.39`) and `invbeam` spends its dynamic range
  in the skirt where the mode has none — the same 1.3x at cap 10, 100 and 1000. The w-mismatch
  grows with distance from the **tangent point**, which the beam does not oppose, so a radial
  profile is the one aimed at the actual mode.
- **Consequences:** end-to-end at `gamma=0.95` on that mosaic, uniform `eta` reaches rms 2.6e-2
  at cycle 3 then diverges (rms x5.2, x5.7, peak 46); `--eta-mode radial --eta-cap 1000` descends
  monotonically to rms 1.7e-2. **CG gets cheaper, not dearer** (2.2x), because the profile
  compresses M's spectrum where it is smallest. **`lambda_max(M)` rises only 1.68 → 1.98**, so the
  backward step's `hess_norm` barely moves. Costs: `||update||` roughly halves, so the outer field
  cleans more slowly per cycle (bought back by a 7x larger `gamma`); and `r` is measured from the
  image centre, so with `--target` the tangent point is offset by `l0/cell` pixels and the radial
  modes ignore it. This damps the instability; it does not fix `M`. A w-aware or faceted
  preconditioner is the actual fix (#287); `--eta-mode` prices how far damping alone reaches, so a
  better `M` has a number to beat.
- **Band consistency:** `radial` is pure image geometry, so `e` is **bit-identical across bands**;
  beam-driven modes are frequency-dependent and are not. This matters even though `e` cannot bias
  the fixed point: bands couple *only* through the L21 prox (D3), so a band-dependent `e` damps
  some bands' updates more than others and the joint-sparsity decision is taken on a model whose
  spectral shape is still converging — a bias at any finite iteration count. A band-uniform
  profile is the safe default. Pinned by
  `tests/test_eta_profile.py::test_radial_is_identical_across_bands_and_beam_modes_are_not`.
  **Since D30** `M` is a second band-coupling channel: `--gp-length-scale` reads `e(x)` as a
  per-pixel inverse signal variance and couples bands through `D^½C⁻¹ₙD^½`. The workers still
  apply `e(x)` exactly as described here; the coupling is a driver-side remainder.
- **Inspecting it:** with `--eta-mode` set, `deconv` writes `<oname>_<suffix>_eta.fits` once per
  run — a `(band, corr, ny, nx)` cube with `ETAMODE`/`ETA`/`ETACAP` in the header. **It must be
  4D:** `to4d` *prepends*, so a 3D array would land band on STOKES instead of FREQ. The radial
  modes saturate at the cap on the *inscribed* circle (`r = 1`), so corners out to `r = sqrt(2)`
  are clipped to `eta*cap` — at cap=300 that is ~15% of `lambda_max(M)`, heavily damped by design.
- **Source:** `src/pfb_imaging/operators/hessian.py` (`eta_profile`, `ETA_MODES`);
  `src/pfb_imaging/operators/band_worker.py`; `src/pfb_imaging/deconv/presets.py`;
  `src/pfb_imaging/cli/deconv.py`; `scripts/max_gamma.py` (`denominator_report`);
  `tests/test_eta_profile.py`; issue #287.

### D27 — The imager tree is uniformly at `--precision`; ducc allows no dtype mixing

- **Context:** `--precision single` crashed pass 2 with a bare ducc assertion —
  `get_OptNpArr(...) [with T = float]: incorrect data type` — even though pass 1 had
  correctly written `VIS` c4 / `WEIGHT` f4. `grid_partition` allocated its output buffers
  with the builtin `float` (f8), and `_grid_image`'s band accumulators did the same, so a
  single-precision run mixed f4 data with f8 buffers and (once the buffers were fixed)
  still wrote an f8 band node onto f4 partitions.
- **Decision:** Every float array the imager stores follows the requested precision, in
  both the `.dt` and the `.scratch`; **`UVW`/`FREQ` stay f8** (ducc takes those as double
  regardless) and `MASK` stays u1. Buffers are never allocated with a hardcoded dtype:
  `grid_partition` derives `real_type` from the stored `VIS` and `_grid_image` from the
  first scratch piece, so the data is the single source of truth. `--double-accum` is a
  wgridder-**internal** control (its accumulation registers) and must not leak into a
  stored dtype.
- **Rationale:** ducc0's wgridder templates *all* of its real/complex arrays on one type
  `T` — vis, wgt and the dirty/psf buffer must agree, or it raises rather than upcasting.
  Precision is therefore a whole-tree invariant, not a per-array choice: any f8 array
  reaching a wgridder seam alongside f4 data is a hard error, whichever side is "wrong".
  Accumulating the partition sums at the data precision (rather than f8) is what the flag
  asks for, and costs little: single vs double agree to ~1e-6 of peak on `DIRTY`/`BDIRTY`
  and ~2e-6 on `PSF` at `--epsilon 1e-5`, with `WSUM` matching to 4e-8 — well inside the
  gridding accuracy that `epsilon` already concedes.
- **Consequences:** `--precision single` halves the tree on disk and in every downstream
  read. Single precision needs `--epsilon >= 8.09e-7` (ducc's f4 3-D kernels, D48); the FITS path is
  unaffected because `save_fits` casts to f4 anyway. **The deconv consumer is not yet
  single-precision safe** (debt below): `residual_from_partitions` sizes its buffers from
  the band `DIRTY` while the model cube arrives f8, so the same assertion fires at
  `gridder.py`'s exact-residual seam. Read the assertion as "some array in this call
  disagrees with the others" and print the dtypes — the template parameter (`T = float`
  vs `T = double`) tells you which side ducc believed.
- **Source:** `src/pfb_imaging/operators/gridder.py` (`grid_partition`);
  `src/pfb_imaging/core/imager.py` (`_grid_image` accumulators, MFS PSF reduction);
  `src/pfb_imaging/hci/stokes2im.py` (`image_item`'s `real_type`, the pattern this
  restores); `tests/test_imager_precision.py`.

### D28 — `freq_out` is the effective (weighted) frequency, reduced at three levels

- **Context:** `freq_out` was the band-edge midpoint from a `linspace`, but channels are sliced
  *by count* and assigned to the nearest midpoint, so the label was wrong by up to half a channel
  whenever `nband` did not divide `nchan` (#296). Worse, `stokes_vis` evaluated the **primary
  beam** at that value — the beam was *computed* at the wrong frequency, not merely reported at
  one. Flagging compounds it: a fully flagged channel moves a band's centre of mass by a whole
  channel width.
- **Decision:** `freq_out` means the **weight-weighted mean frequency of the channels
  actually gridded**, reduced at three levels:
  1. **piece** (`stokes_vis`, pass 1) — `Σ w·mask·ν / Σ w·mask` over the post-averaging
     channel axis, using **natural** weights. This value evaluates the beam *and* is stored.
  2. **partition** (`_concat_pieces`, pass 2) — mean of the pieces' frequencies, and of
     their field-centred `BEAM_SMALL`s, weighted by each piece's **imaging** wsum as the
     counts reduction predicts it (`wsum_img`, D65); pass 2 then places the mean beam once
     (#365; placement is linear, so this equals the mean of the placed beams).
  3. **band** (`_grid_image`, pass 2) — weighted by the **imaging** `prod["WSUM"]`, which
     makes the whole reduction the imaging-weighted mean over pieces. The driver computes
     it before pass 2 (D65) and pass 2 refuses a disagreement with its gridded `WSUM`.
  The band-edge midpoints keep their sole remaining role, band *assignment*, renamed
  `band_centres` (driver) / `freq_nominal` (parameters and attrs) so one name no longer
  means two things. `freq_nominal` is also the fallback when no weight survives.
- **Rationale:** A band product is the wsum-weighted sum of its partitions, so its effective
  frequency is the wsum-weighted mean of theirs — the identical reduction `beam_sum` already
  performs, which is *why* level 3 must use the imaging weights: `BEAM` and `freq_out` must
  not be weighted by different quantities at the same level. Level 2 used natural weights
  until D65, because it ran before gridding and robust weights did not exist yet, and this
  entry called that mixed basis deliberate. The counts reduction now gives each piece's
  imaging wsum exactly before pass 2, so that reason is gone and both levels use one basis:
  the dirty image is a sum of imaging-weighted visibilities, so to first order in the
  spectrum a source appears at the imaging-weighted mean frequency, the one the transferred
  model is rendered at. A per-channel imaging weighting within a piece would need a second
  sparse value per cell from pass 1, and the beam could not follow it (it is evaluated once
  per piece), so it is not done. `freq_out` stays scalar, reduced with corr-summed weights, matching what
  `dt2fits` already does for `freq_mfs`; per-correlation flagging differences are
  second-order for continuum and a per-Stokes frequency axis has no home in FITS.
- **Consequences:** Band frequencies **change value** for uneven splits — measured on
  `tests/data/test_ascii_1h60.0s.MS` at `--channels-per-image 3`: +16.5, +99.9 and
  +33.2 MHz on 100 MHz channels (the middle band dominated by one fully flagged channel).
  Anything comparing against an older `.dt` or FITS will see it. Frequency accumulators are
  **f8 regardless of `--precision`** (f4 resolves 1e9 Hz only to ~64 Hz — cf. D27, where
  everything else follows the data dtype). `dt2fits` orders cube planes by `bandid`, not
  `freq_out`, because data-dependent frequencies could otherwise invert and silently
  reorder planes. `_concat_pieces` also fixes a latent bug independent of #296: the
  partition used to inherit piece 0's `BEAM` wholesale, which was already wrong for
  `BeamWizard` (evaluated with the piece's own timestamps). It is exercised whenever a
  partition spans several scans: with `--integrations-per-image -1` on ESO137-006 every
  partition reduces 24 per-scan pieces, whose beams differ by up to ~0.05 in the main lobe
  (`docs/experiments/beam_time_gradient.md`).
  **Still open (#302):** FITS cubes keep a linear `CRVAL3`/`CDELT3` and so cannot represent
  a non-uniform frequency axis; per-plane `FREQ%04d` cards (or `--fits-split-bands`) are a
  separate follow-up.
  **Amended by D72:** under L2 reweighting a partition's `freq_out` adds the shift tau
  causes to this frequency, and a partition's `BEAM` stays on the pieces' weights before
  tau, because it is placed before the degrid that tau depends on. The band's `BEAM` and
  `freq_out` are reduced with the reweighted partition wsums, as before.
- **Source:** issue #296; `src/pfb_imaging/utils/stokes2vis.py` (`stokes_vis`);
  `src/pfb_imaging/core/imager.py` (`_concat_pieces`, `_grid_image`, `band_centres`);
  `src/pfb_imaging/utils/fits.py` (`dt2fits` sort key); commits 44bfbab, 090711e, 39cfb6c,
  5111b13; `tests/test_imager.py::test_stokes_vis_beam_follows_effective_freq`,
  `::test_imager_effective_freq_uneven_bands`,
  `tests/test_imager_pass2.py::test_concat_pieces_weighted_beam_and_freq`.

### D29 — Restore names its flux scale; the MFS clean beam is fitted to the MFS PSF

- **Context:** porting `restore` to the `.dt` (#303) exposed two latent errors. The band `MODEL`
  is intrinsic flux (the forward solve fits `V ≈ G(B·m)`, D22/D23) while the band `RESIDUAL` is
  apparent, once-attenuated flux; legacy `restore_image` added them directly, correct only where
  `B ≈ 1`. And with one PSF per data partition the restoring beam was undefined — the MFS beam
  was the *mean of the per-band fitted Gaussians*, a value with no referent when bands are not
  homogenised.
- **Decision:** Restore emits three separately-named products, selected by CLI letter and
  stored as distinct band variables: `BIMAGE` (`a`/`A`) `= (B̄·m) ⊗ G + r/wsum`, apparent
  throughout; `IMAGE` (`i`/`I`) `= m ⊗ G + r/(wsum·B̄)`, intrinsic throughout and zeroed
  below `--pb-min`; and `KIMAGE` (`k`/`K`) `= m ⊗ G + r/wsum`, the legacy mixed product,
  kept for visualisation and left as the default. The restoring beam is `PSFPARSN` per
  band — already the fit to the wsum-weighted average of the band's partition PSFs — and
  `fitcleanbeam(Σ_b PSF_b / Σ_b WSUM_b)` for the MFS.
- **Rationale:** `Σ_p dirty_p / Σ_p wsum_p` has effective response exactly `B̄`, the stored
  band `BEAM`, so `BIMAGE / B̄ = IMAGE` is an identity rather than an approximation and
  neither product misstates its scale. For the MFS beam, `r_mfs` *is* the wsum-weighted
  sum of the band residuals, whose effective PSF is the wsum-weighted sum of the band
  PSFs; fitting that sum makes the FITS `BMAJ`/`BMIN` exact with no cross-band
  homogenisation. Averaging band beams is wrong because it is a mean of fits to
  *different* PSFs, a quantity nothing in the image is shaped like — and it is
  **weight-blind**: a band contributing 1% of the weight moves it as much as a band
  contributing 99%. Measured on two circular PSFs at 6 and 18 px FWHM with weights 100
  and 1, `clean_beam` returns ≈6.07 (the heavily-weighted band dominates the summed PSF,
  correctly) while the mean of the per-band fits returns 12.
  **Do not "demonstrate" this with equally weighted Gaussians.** For those the two agree
  closely (6/18 equally weighted gives 12.33 vs 12.0), because `fitcleanbeam` is an L2 fit
  over an `nsigma=10` window, area-dominated at large radius — *not* a half-power width.
  The half-power width of that sum is ≈9.4, which is what makes the naive argument look
  compelling and why it was wrong in the original spec. The divergence that matters comes
  from weighting and from real PSFs with sidelobes.
- **Consequences:** The MFS restored image is **not** the weighted sum of the per-band
  restored images (different resolutions), so `dt2fits` cannot produce it and the driver
  computes it directly — the one place restore does not reuse `dt2fits`. `--drop-bands`
  must filter the `G_mfs` PSF sum, not merely the image sum, or a dropped band still sets
  the restoring beam; the same applies to fully flagged bands, which are skipped
  altogether because `RESIDUAL / WSUM` on a zero wsum puts inf/NaN into the stored products
  *and* into the MFS accumulators. `--outputs i`/`I` changes meaning: same letter,
  intrinsic product; the default moved to `kK` so a default run is unchanged. Restore no
  longer uses Ray (the work is FFT-bound and the driver holds the cubes for the MFS
  anyway), so `--nworkers` and `--ray-address` are gone. `convolve2gaussres` gained
  `yx_order` because `gaussian2d`'s position angle is not transpose-invariant and the `.dt`
  is `(corr, y, x)` (D19/D20). Dropped bands are omitted from cubes rather than zeroed,
  which can leave a non-uniform FITS frequency axis — restore warns and defers to #302.
- **Source:** issue #303; `src/pfb_imaging/core/restore.py`;
  `src/pfb_imaging/utils/restoration.py`; `src/pfb_imaging/utils/gaussian.py`
  (`convolve2gaussres`); `src/pfb_imaging/utils/fits.py` (`dt2fits` `drop_bands`,
  `psfpars_var`); commits 84dd88b, 8501dee, 4b41d26, a4a6b08, 7b66502, d0bdd6b;
  `tests/test_restore.py`, `tests/test_convolve2gaussres.py`, `tests/test_fits_tree.py`.

### D30 — The preconditioner's frequency prior generalises `--eta` to an nband×nband precision

- **Context:** on a real wide-field mosaic the primary beam tapers the *forward update* at the
  edges of the field, worst at the top of the band, and structure visible in the residual never
  reaches the model (issue #307). The forward step already solves `B†HB + K⁻¹` with `K⁻¹ = η·I`
  (`HessianTree.dot`), so exploiting smoothness in frequency replaces that scalar with a matrix —
  not a new mechanism.
- **Decision:** `--gp-length-scale` (default None = off, unchanged behaviour) and `--gp-cap`
  (default 10). The preconditioner becomes

      M x = M_data x + D^½ C⁻¹ₙ D^½ x

  with `D = diag_b(e_b(x))` the existing `eta`/`eta_mode` profile and `C⁻¹ₙ` an `nband×nband`
  normalised precision. `e(x)` is read as the **per-pixel inverse signal variance**, so
  `K = diag(σ)(C ⊗ I)diag(σ)` with `σ² = 1/e` and `K⁻¹_{bb'}(x) = sqrt(e_b e_b') C⁻¹_{bb'}`.
  Applied through the identity

      D^½C⁻¹ₙD^½ = D + D^½(C⁻¹ₙ − I)D^½

  so the **band workers are untouched** and the driver adds only the remainder. Squared
  exponential on a **linear** frequency metric, length scale a fraction of the band span.
  Zero-`wsum` bands take part (at their `freq_nominal` fallback, D28) and are interpolated by
  the prior.
- **Rationale — the normalisation is the load-bearing part.** `prec = min(λmax/λ, cap)` then
  `prec /= prec.max()`, anchoring `η` to the **roughest frequency mode present** and relaxing
  smoother modes by up to `cap`. Three alternatives were rejected, each on a number:
  - *Uniform `(K⁻¹ − ηI)` coupling on top of `diag(e)`.* Under `--eta-mode radial --eta-cap 1000`
    the diagonal is `1000η` against a coupling of `≈100η` — **10× more white than correlated
    exactly at the corners where it is needed**, backwards. It is also not any GP's precision
    matrix, so the hyperparameter has no interpretation.
  - *"Tighten" (`[η, η·cap]`, `η` on the smoothest mode).* Makes the field-edge update *smaller*,
    the wrong direction for the reported symptom, and `λmax(P) = 100` against `λmax(M) ≈ 1.98`
    (D26) — a 50× `hess_norm` inflation and `√50 ≈ 7×` the CG iterations.
  - *Dividing by `cap` instead of `prec.max()`.* A white kernel has a flat eigenspectrum, every
    ratio is 1, and the result is a uniform `I/cap` — silently weakening `eta` everywhere instead
    of degrading to today's behaviour at `ℓ → 0`.

  A **log-frequency metric was also rejected**: `log ν_i − log ν_j ≈ (ν_i−ν_j)/ν̄`, so linear *is*
  the first-order expansion of log, and over a full 2:1 band the two differ by 4%
  (`log 2 = 0.6931` vs `2/3 = 0.6667`) — far inside the ambiguity in `ℓ`. A real power-law prior
  needs a GP over `log S` vs `log ν`, which is nonlinear and unavailable: the operator must stay
  linear and PSD for CG.
- **Consequences:**
  - **The forward CG moves from band-parallel in-worker to cube-level on the driver**
    (`HessTreeRay.cg` branches on the prior). The FFT work is unchanged and still happens in the
    workers; only `cg_maxit` round trips are added. **Measured cost of turning the prior on:**
    one forward solve **5.8 s → 20.0 s (3.44×)** on `subset_withbeam_I.dt`, and that figure is a
    **floor** — CG hit `cg_maxit`. After the `eta_freq_mul` kernel below it is **2.03×**.
  - **Slower CG is the designed behaviour, not a bug.** The prior only ever *removes* curvature
    from `M` (the roughest mode is anchored at `η`, smoother ones relax toward `η/cap`), so
    `cond(M)` rises by up to `gp_cap` and CG needs ~`√gp_cap` more iterations. It shows up only
    where the data term has no curvature of its own: on a fully sampled toy the same prior costs
    20 → 22 iterations, on one with unsampled uv cells 72 → 240. This is the **opposite** of
    `eta_profile`, which is normalised so `λmin(M)` cannot degrade — the two knobs pull opposite
    ways on CG. Pinned by `test_prior_lowers_lambda_min_only_where_the_data_lacks_curvature` and
    `test_prior_needs_more_cg_iterations_and_that_is_expected`.
  - **The coupling term is `operators/gauss.eta_freq_mul`, a fused numba kernel — never numpy.**
    numpy's BLAS spreads a memory-bound `matmul` over every core; those threads then busy-poll
    ~100 ms through the *next* `ray.get` while the workers need the cores, and its two
    `(nband, ny, nx)` scratch buffers are 7.6 GB at 8 × 8000². The kernel holds no scratch cubes.
    **Its shape is load-bearing, not incidental:** band-major inside a **2048-pixel tile** —
    band-major makes the inner loop unit-stride and vectorisable, and the tile keeps a band slice
    of `out` in L2 across the `(b,c)` loops. Without the tile the kernel re-streams `out` `nband`
    times and **loses to numpy above ~1024²**. At 8 × 4096² numpy takes 287 ms on 11.5 cores
    against 83 ms on 15.6. `rarg_numba_patterns.load_data` was tried and **rejected**: gathering a
    pixel's band column into a tuple blocks vectorisation, and the result neither vectorises nor
    parallelises.
  - **At production size the binding cost is transfer and driver memory, not arithmetic.** A
    150-iteration cube-level solve moves **1.12 TB** through the object store (the worker's read
    is zero-copy; the return path is not) and `pcg_numba` holds 7 cubes = **26.7 GB** at
    8 × 8000², against 3.3 GB per worker band-parallel. (The coupled solve now runs
    `cg_inplace`: four cubes, D58.)
  - `λmax(D^½C⁻¹ₙD^½) = λmax(D)` **exactly**, so the prior's contribution to `M`'s spectrum has
    the same ceiling as the `η·I` it replaces. This **bounds** `λmax(M)`, it does not fix it:
    `C⁻¹ ⪯ I` gives `M_gp ⪯ M`, so `λmax` can only fall, and it does — `M`'s top mode is
    frequency-flat, precisely the mode relaxed to `1/gp_cap`. The drop is at most
    `η(1 − 1/gp_cap)`, ~9e-4 against `λmax(M) ≈ 1.98`, so `hess_norm` and the primal-dual step
    sizes move <0.1% and in the conservative direction. Pinned by
    `test_prior_stats_report_the_spectrum_and_its_contribution_to_m`.
  - `λmin(M)` drops by up to `gp_cap`, eroding the stable `γ`, bounded by the `η` fraction of
    `v'Mv` along the maximising direction — D26 measured 21%, predicting 24% at `gp_cap=10`, not
    10×. **Measured** on `subset_withbeam_I.dt` (`--eta 1e-3 --gp-length-scale 0.5 --gp-cap 10`):
    `λmax(M⁻¹H_exact)` **14.48 → 17.15 (+18.5%)**, so `γ` shrinks 15.6% (**0.124 → 0.105**);
    `λmax(M)` unchanged (1.654 → 1.667) — the empirical confirmation of the `prec.max()`
    normalisation. **Measure with `scripts/max_gamma.py` before raising the cap.**
  - **The erosion lands in a mode the solver does not travel in, and the step it does take gets
    longer.** The update rotates **28.8°**, its norm grows **1.62×**, per band 1.54 / 1.57 /
    **1.74** ascending in frequency — largest at the top of the band, exactly #307's symptom. Net
    of the `γ` cut, **≈1.37× effective step overall, ≈1.47× in the top band.** Rough spectra are
    approached *more slowly*; by D22 a rate effect, never a bias.
  - The driver-side remainder is **negative** semi-definite (`C⁻¹ₙ`'s eigenvalues are in `(0, 1]`);
    the total operator is still SPD, so CG applies, but nothing may assume that term alone is PSD.
  - Interpolated flux in zero-`wsum` bands enters L21's 2-norm over bands, so a joint-sparsity
    decision can be taken partly on a band with no data. Accepted: the `.mds` fit renders into
    those bands too (though since D49 its refit never re-enters the loop).
  - **The fixed-point test cannot guard the prior's sign.** Flipping `dot`'s `+=` to `-=` is still
    SPD, so D22 says it reaches the same fixed point — and it does. The sign is pinned by
    `test_prior_term_matches_the_dense_congruence` and structurally by
    `test_prior_matches_the_kronecker_spectrum`, whose closed form `α_k + η·p_j` also catches a
    one-sided congruence, a missing `−I`, and a band/pixel axis mix-up.
  - `hess_norm` is cache-keyed on the M-defining options (`eta`, `eta_mode`, `eta_cap`,
    `gp_length_scale`, `gp_cap`), fixing a **pre-existing bug**: changing `--eta` between runs on
    one `.dt` silently reused a stale norm. A tree written before the key re-estimates once, logged.
  - Second band-coupling channel in `M` (bands previously coupled only through the L21 prox, D3).
  - **Attribution:** when this was written, `--nbasisf < nband` also smoothed the model in
    frequency every major cycle. Since D49 the `.mds` fit (`--fit-mode`, `--nbasisf`) is output
    only, so the prior is the loop's sole frequency coupling besides L21.
- **Source:** issue #307; `src/pfb_imaging/operators/hessian.py` (`freq_correlation`,
  `freq_precision`, `HessTreeRay`); `src/pfb_imaging/deconv/presets.py`;
  `src/pfb_imaging/core/deconv.py` (`_M_OPTS`, `_m_signature`, `_cached_hess_norm`);
  `src/pfb_imaging/cli/deconv.py`; `tests/test_freq_precision.py`, `tests/test_hess_tree_ray.py`
  (including the Kronecker-spectrum, band-vs-pixel coupling, spatially-varying-eta congruence and
  CG-iteration guards), `tests/test_deconv_hess_norm_cache.py`, `tests/test_pfb_solver.py`,
  `tests/test_preconditioner_consistency.py`,
  `tests/test_deconv.py::test_deconv_driver_runs_with_the_frequency_prior`;
  `scripts/max_gamma.py --gp-length-scale/--gp-cap`;
  `scripts/profiling/profile_freq_correlated_hessian.py`; `src/pfb_imaging/operators/gauss.py`
  (`eta_freq_mul`), `tests/test_eta_freq_mul.py`.

### D31 — Resolution changes use the closed-form Gaussian transform ratio, never a sampled division

- **Context:** `convolve2gaussres` took an image from resolution `gausspari` to `gaussparf`
  by FFT-ing both sampled `gaussian2d` kernels and dividing (`convkernhat[msk] =
  gausskernhat[msk] / thiskernhat[msk]`, masked only by `> 0.0`). Issue #312 found this
  displacing sources: a delta at (170, 260) restored to (146, 260), with −0.81 of peak in
  ringing. It reaches users through `restore_products` whenever a restoring resolution is
  asked for — `pfb restore --gausspar` and the lowest-resolution mode.
- **Decision:** the ratio of two Gaussian transforms is itself a Gaussian, so write it
  down: `Kf(k)/Ki(k) = sqrt(|Σf|/|Σi|)·exp(−2π²·kᵀ(Σf−Σi)k)`, evaluated directly on the
  padded rfft grid (`gauss_cov`, `_gauss_ratio_hat`). `gaussian2d`'s support returns to
  `nfwhm` major-axis FWHMs, and the parameter is renamed from `nsigma` to say so. A
  non-positive-semi-definite `Σf − Σi` now raises `ValueError` instead of being applied.
  The `gausspari=None` path (a plain convolution by the sampled kernel) is untouched.
- **Rationale:** there were two independent error sources and the support width only fixes
  one. (1) Truncating at 5 σ leaves a step of `exp(−12.5) = 3.7e-6` of peak, whose spectral
  ripple dwarfs the transform's own ~1e-14 floor near Nyquist; at 5 FWHM (11.8 σ) the step
  is ~4e-31 and the ripple is gone. This is the half issue #312 diagnosed, and the half
  spimple fixed (`landmanbester/spimple@27a4bc8`). (2) A *sampled* Gaussian's DFT sinks
  into FFT round-off before Nyquist regardless of support, so past that point the quotient
  is noise over noise — and unbounded, since pfb's mask is `> 0.0`, not spimple's `> 1e-10`.
  Source (2) gets *worse* as the beam is better sampled: measured on a band-limited sky at
  `--super-resolution-factor` 2/3/4 with a matched 2·srf px beam, the two-step invariant
  (`sky→gi→gf` vs `sky→gf`) broke by 4.0e-10, 1.8e-3 and 1.4e-4 of peak. The closed-form
  ratio has neither problem (8.1e-10 at srf 2, ~6e-16 above — a kernel-aliasing floor),
  conserves flux exactly (the sampled division was off by +6% at a 6 px beam and −25% at
  12 px), and costs two FFTs less per plane.
- **Consequences:** the support width no longer carries correctness for the deconvolution
  path — the remaining `gaussian2d` callers only ever *multiply*, where a 3.7e-6 truncation
  step is harmless — but it is kept wide for spimple parity and because nothing gains from
  narrowing it. The new check immediately exposed that `restoration.lowest_resolution`
  had been producing invalid targets all along — rewritten in D32. `nsigma` survives
  in `fitcleanbeam`, where it does mean standard deviations.
- **Source:** issue #312; landmanbester/spimple#50 and `landmanbester/spimple@27a4bc8`
  (where the same regression was found first); the `gaussian2d` regression entered in
  `1bde45d` (#218), which fixed a genuine width bug and narrowed the support in passing;
  `src/pfb_imaging/utils/gaussian.py` (`gauss_cov`, `_gauss_ratio_hat`, `convolve2gaussres`,
  `gaussian2d`); `src/pfb_imaging/utils/restoration.py`;
  `tests/test_convolve2gaussres.py::test_convolve2gaussres_preserves_position_when_deconvolving`,
  `…_conserves_flux_through_a_resolution_change`, `…_two_step_matches_direct_across_srf`,
  `…_refuses_to_sharpen`, `…_rejects_xy_ordered_grids`.

### D32 — The common restoring resolution is a Loewner envelope, not a max of axes

- **Context:** `--gausspar 0 0 0` homogenises every band to a common resolution — the
  input a spectral-index fit needs (spimple). `restoration.lowest_resolution` built that
  target as `nanmax(emaj)`, `nanmax(emin)`, `nanmean(pa)`. D31's semi-definiteness check
  turned what had been silent corruption into a visible failure, and it fires on real
  data: of six representative band sets, only the one with perfectly aligned position
  angles produced a valid target.
- **Decision:** the target is the smallest ellipse that dominates every input in the
  **Loewner order** (`Σf − Σj ⪰ 0` for every input `j`), which is the exact condition for
  `convolve2gaussres` to be a convolution from all of them. Candidate shapes are formed
  from the max axes at each of several orientations (the circular mean of the input PAs,
  plus each input's own PA) crossed with five axis ratios from the widest input's to
  circular; each is inflated by the smallest scalar that makes it dominate — the largest
  generalised eigenvalue of the pencil `(Σj, shape)`, closed form for 2×2 — and the
  smallest resulting ellipse wins. `resolution_deficit` exposes the same quantity so the
  explicit `--gausspar` branch can fail early with the viable floor instead of failing
  inside an FFT. The MFS native beam is now part of the input set.
- **Rationale:** "at least as wide as every input" is a statement about covariances, not
  about the axes separately — a rotated ellipse pokes out diagonally, so matching axis by
  axis is necessary but **not sufficient**. (Concretely: eigenvalues 4 and 1 at 45° project
  to 2.5 on both coordinate axes, and `2.5·I` does not dominate it.) Three separate
  defects were in that one line. (1) Rotation, above. (2) `nanmean` on position angles,
  which are defined mod π: PAs of 0.05 and π − 0.05 are near-identical orientations that
  average to π/2, orthogonal to both — the circular mean on the doubled angle fixes it.
  (3) The MFS beam is `fitcleanbeam(Σ_b PSF_b)`, a fit to the summed PSF and not an
  average of the band fits (D29), so nothing bounds it by the per-band envelope, yet it is
  reconvolved to the same target. The candidate sweep matters because neither extreme is
  right alone: with aligned PAs the max-axis ellipse is exactly optimal (bit-identical to
  the old answer, area ratio 1.000), while over a ~1.5 rad PA spread a *circular* beam is
  tighter than any scaling of the elongated one (2.00× the old area rather than 2.79×).
- **Consequences:** with aligned PAs nothing changes. Otherwise the restoring beam grows —
  measured at 1.02× to 2.0× in area over the six cases — which is a real resolution cost
  and the honest price of a target every band can actually reach. A `1 + 1e-6` margin on
  the scale keeps the binding input inside D31's tolerance. The search is
  `(n + 1) × 5 × n` 2×2 eigenproblems per correlation, microseconds. `--gausspar` with an
  impossible value now raises before any FFT, naming the shortfall factor and the floor.
- **Source:** issue #312; `src/pfb_imaging/utils/restoration.py` (`lowest_resolution`,
  `resolution_deficit`, `_mean_pa`); `src/pfb_imaging/core/restore.py`;
  `tests/test_restore.py::test_lowest_resolution_dominates_every_input` (the six cases),
  `…_averages_position_angles_modulo_pi`, `…_takes_max_axes_when_the_angles_agree`,
  `test_restore_zero_gausspar_handles_bands_at_different_angles`,
  `test_restore_gausspar_sharper_than_the_data_raises`.

### D33 — `CRESIDUAL` records what the resolution change did to the residual

- **Context:** the restored image is `MODEL ⊗ G + (RESIDUAL/WSUM) ⊗ [G/PSFPARSN_b]`, and the
  second term is computed inside `restore_products` and discarded. Nothing in the tree
  records it, so "what did homogenisation do to the residual" could only be answered by
  redoing the convolution with the exact `G` and `PSFPARSN_b` of that run — which is what
  `scripts/check_spi_ripples.py` has to do, and why it needs a rebuild-vs-`IMAGE` check at
  all. The question matters because that term is the leading suspect for the ripples left in
  a per-pixel spectral index fit (#312).
- **Decision:** `--outputs s`/`S` stores it as band variable `CRESIDUAL`, **apparent**
  (pre-beam-division) and at the restoring resolution. Off by default — it is another cube
  per band. The `C` prefix means convolved, alongside the tree's existing `B` for
  beam-attenuated.
- **Rationale:** apparent because image-plane noise is flat on that scale and `BEAM` is
  already on the node, so the intrinsic form is one divide away; the reverse is not true
  where the beam is small. Storing it makes the tree self-describing: `MODEL ⊗ G + CRESIDUAL`
  reproduces `KIMAGE` exactly, which is the property the tests pin. It also gives
  `spifit` the array its SNR cut is actually applied to — the rms currently comes from
  `std(RESIDUAL/WSUM)`, the *raw* residual, while the image being thresholded contains the
  convolved one, whose rms differs by a band-dependent factor because the broadening needed
  to reach `G` does. That is tidiness rather than a ripple source: the mask is a single
  min-over-bands cut, so it shifts which pixels are fitted, not their spectra.
- **Consequences:** `restore` still never writes `RESIDUAL` — only `PSFPARSF` and the
  `PRODUCT_VARS` entries, so the raw residual survives untouched and `--outputs F` keeps
  FFT-ing the raw array. The MFS `CRESIDUAL` FITS is written from the direct MFS path, not
  by summing bands, for the same reason the restored MFS image is (D29): with no
  homogenisation the per-band `CRESIDUAL` sit at different resolutions. When `gaussparf`
  equals a band's own resolution the convolution is skipped and `CRESIDUAL` is that band's
  residual — correct, since the restoring resolution *is* native there.
- **Source:** issue #312; `src/pfb_imaging/utils/restoration.py` (`PRODUCT_VARS`,
  `restore_products`); `src/pfb_imaging/core/restore.py`; `src/pfb_imaging/cli/restore.py`;
  `scripts/check_spi_ripples.py`; `tests/test_restore.py::test_restore_cresidual_completes_the_restored_image`,
  `…_is_apparent_and_not_the_raw_residual`, `test_restore_without_s_writes_no_cresidual`.

### D34 — `--eta-in-grad` moves the prior from the preconditioner into the objective

- **Context:** the `eta` term (and, since D30, the whole frequency prior) entered `M` only,
  never `residual_from_partitions`. That is what makes it a *preconditioner*: preconditioned
  Richardson converges to `A⁻¹b` for any nonsingular `M` (D22), so the prior reshaped every
  forward update while leaving the fixed point and the flux scale exactly where they were
  (`test_frequency_prior_does_not_move_the_fixed_point`). Issue #310 asked what happens when
  it enters the objective instead.
- **Decision:** `--eta-in-grad` (default **off**, so nothing changes unasked). The objective
  gains `½ mᵀK⁻¹m`, whose gradient is `K⁻¹m`, and in pfb's sign convention (`residual =
  −grad`) both the apparent and beam-attenuated gradients lose that term. `K⁻¹` is applied by
  `HessTreeRay.prior_dot`, which is the *same* term `dot` adds — never a re-derived `eta*x`,
  which would drift the moment `--gp-length-scale` or `--eta-mode` is on.
- **Rationale — two things the correction deliberately does not do.** (1) **No beam.**
  `bresidual` carries the outer per-partition beam because the data Hessian is `B GᵀWG B`
  (D23), but the prior acts on the *intrinsic* model, so `K⁻¹` has no beam on either side and
  the identical term comes off both gradients. (2) **No rescaling.** The residuals reaching
  the solver are already divided by the total wsum, which is the operator `prior_dot` is
  defined on (`--eta` is a fraction of the total wsum, D4).
- **Consequences:** with the flag, "converged" means the *regularised* gradient is small, and
  `--rmsfactor`'s λ is derived from it — so the L1 threshold shifts too. `RESIDUAL`/`BRESIDUAL`
  keep storing the **pure data term** whatever the flag: a resumed run reads `BRESIDUAL` and
  applies the prior itself, so an eta-inclusive stored gradient would double-count on every
  restart. The flag therefore changes what is *reported* (FITS, rms, λ), not what is stored.
  Combined with D30 this is the knob that makes the frequency prior actual regularisation
  rather than preconditioning — the two are different experiments.
- **Source:** issue #310; `src/pfb_imaging/core/deconv.py` (`_grad_with_prior`);
  `src/pfb_imaging/operators/hessian.py` (`prior_dot`, `_prior_s`);
  `tests/test_hess_tree_ray.py::test_prior_dot_is_exactly_the_non_data_part_of_m`,
  `tests/test_deconv.py::test_eta_in_grad_changes_the_update_once_the_model_is_nonzero`,
  `…_is_a_no_op_on_the_first_step_from_a_zero_model`, `test_grad_with_prior_subtracts_the_prior_term_on_the_normalised_scale`.

### D35 — `--mop` stores the near-perfect-residual model, solved fresh at the final model

- **Context:** a prior necessarily makes the residual look worse — that is what a prior does.
  But `A(m + M⁻¹r) = Am + AM⁻¹r ≈ Am + r = data` wherever `M ≈ A`, so `m + M⁻¹r` is the model
  whose residual is near perfect. Issue #311 asked for that pair as a stored product.
- **Decision:** `--mop` (default **on**) writes `MODEL_MOPPED`/`RESIDUAL_MOPPED` to each band
  node plus `_model_mopped`/`_residual_mopped` MFS FITS. The update is **solved fresh** after
  the loop, not taken from the loop's last forward step: that update was computed at the
  *pre-backward* model, so `model + update` is the near-perfect point only if the prox barely
  moved — true at convergence, false on a `niter` or divergence exit. `bresidual` is already
  the gradient against the final model, so the extra cost is one CG solve and **no** extra
  gridding for the gradient (one sweep is still needed for `RESIDUAL_MOPPED` itself).
- **Rationale:** `restore` is already parameterised on its input variables, so
  `pfb restore --model-name MODEL_MOPPED --residual-name RESIDUAL_MOPPED` builds restored
  images — and thence a spectral index map — with **no restore change at all**
  (`test_restore_consumes_the_mopped_products` keeps that true). This is also where D30's
  frequency prior reaches the *output*: the deconvolved model's fixed point is
  prior-independent without D34, but the mop update **is** `M⁻¹r` and therefore carries the
  band coupling directly.
- **Consequences:** `MODEL` is untouched — the mopped model is `MODEL` plus a least-squares
  update, so it is neither sparse nor a component model, and it does **not** go through
  `model_to_ds`; there is no `.mds`/`degrid` path for it.
  **The mop right-hand side is the pure data gradient, never the `--eta-in-grad`-corrected
  one.** "Near perfect residual" means the *data* residual is near zero, so the direction
  wanted is `M⁻¹r_data`. Solving against `r_data − K⁻¹m` instead collapses the mop to nothing
  exactly where it is wanted: at a regularised fixed point that gradient is ~0, so
  `MODEL_MOPPED → MODEL`. It also keeps `MODEL_MOPPED` meaning the same thing with and
  without D34, which is what makes the two comparable
  (`test_mop_uses_the_data_gradient_not_the_eta_corrected_one`). The mop write goes to the band nodes
  *after* the major-cycle write, and `to_zarr(mode="a")` replaces attrs wholesale, so it
  extends the attrs the loop last wrote (`final_attrs`) rather than the band's original ones —
  building it from `band_attrs` silently dropped `niters`/`rms`/`hess_norm`/`hess_norm_opts`,
  which would restart a resumed run from iteration 0 (caught by
  `test_mop_preserves_the_run_attrs`). **Interpretation warning:** the mopped residual is
  near zero by construction, which removes the D33 ripple source (a residual reconvolved from
  a Gaussian fit to a non-Gaussian dirty beam) — so a cleaner spectral index map off mopped
  products is *not* by itself evidence about the prior.
- **Source:** issue #311; `src/pfb_imaging/core/deconv.py`; `src/pfb_imaging/cli/deconv.py`;
  `tests/test_deconv.py::test_deconv_groundtruth` (the residual-reduction claim, on
  consistent data — see the note there on why the synthetic tree cannot carry it),
  `…test_mop_writes_mopped_products_by_default`, `…test_no_mop_writes_neither_product`,
  `…test_mop_leaves_the_deconvolved_model_alone`, `…test_mop_preserves_the_run_attrs`,
  `tests/test_restore.py::test_restore_consumes_the_mopped_products`.

### D36 — hci's zarr coords are quantised to 1e-12 deg because `region="auto"` demands bitwise equality

- **Context:** `hci --output-format zarr` writes a full-cube scaffold from the driver
  (`make_dummy_dataset` → `to_zarr(mode="w", compute=False)`), then each Ray worker writes its
  own `(TIME, FREQ)` slab back with `to_zarr(region="auto")` (`batch_stokes_image`). Both sides
  compute the `X`/`Y` pixel-centre coordinates *independently*, from the same formula
  `ref_deg + arange(...) * cell_deg`. `region="auto"` resolves the target slice by **looking
  the incoming coordinate values up in the stored coordinate arrays**, so it needs exact
  float64 equality — a 1-ulp difference is `KeyError: Not all values of coordinate 'Y' in the
  new array were found in the original store`. Issue #155 recorded the rounding needed to make
  them match and asked why it was ever necessary.
- **Decision:** both sides quantise with `np.round(..., decimals=12)` before building the
  coords (`utils/hci_common.py::build_scaffold`, `utils/stokes2im.py`), **and** the driver
  mirrors the worker's conversion arithmetic exactly — `np.rad2deg(np.deg2rad(coord.ra.value))`,
  not `coord.ra.value` (`utils/hci_common.py::image_centre_deg`, the `phase_dir is not None`
  branch; shared by `hci` and `hci-msv4`).
- **Rationale:** the divergence was an arithmetic asymmetry in how the reference coordinate
  reached degrees. The driver took astropy's degrees directly; the worker went
  degrees → radians (`np.deg2rad`) → degrees (`np.rad2deg`), because everything between
  (rephasing, `synthesize_uvw`, `radec_to_lm`, the wgridder) works in radians. That round trip
  is `fl(fl(x·π/180)·180/π)`: the two constants multiply to exactly 1.0 in float64, but the
  intermediate rounds, so the composition is **not** the identity for all `x` — it is off by
  1–2 ulp for whichever mantissas do not cancel. Measured over 4000 random phase centres, the
  pre-fix driver path disagreed with the worker for **13%** of them, worst case 1.42e-14 deg at
  |dec| ≈ 64°. That is the "sometimes" in the original TODO: it is a property of the
  coordinate's bit pattern, not of the observation, so it reproduces perfectly on one field and
  never appears on another. `decimals=12` is a quantum of 1e-12 deg — ~70× the float64 ulp at
  |coord| ~ 100 deg, so it absorbs the divergence, and 3.6e-9 pixel at 1 arcsec cells, so it
  costs nothing astrometrically. (`decimals=13` is already too fine to absorb it.)
- **Consequences:** the rounding is now **belt-and-braces**, not load-bearing: with the
  `deg2rad`/`rad2deg` symmetry in place, and with the `phase_dir is None` branch passing the
  driver and the worker the *same* `radecs[ms][idt]` float64, the two sides agree bitwise by
  construction, and `tests/test_hci.py` passes in full with both `np.round` calls deleted.
  Keep it anyway — it is two array ops per image against a silent-to-write, loud-to-debug
  failure mode, and it re-arms automatically if a future path reintroduces an asymmetry.
  **Do not "fix" the driver's redundant-looking `rad2deg(deg2rad(...))` back to
  `coord.ra.value`** — that is the bug, restored. Any new consumer that computes these coords
  a third way must round the same way. Quantisation alone cannot save a path whose reference is
  *genuinely* different, which is what D37 was: `--target` moved the worker's grid a whole
  degree away from the scaffold, and no rounding reaches that.
- **Source:** issue #155; `src/pfb_imaging/core/hci.py` (`make_dummy_dataset`);
  `src/pfb_imaging/utils/hci_common.py` (`build_scaffold`, `image_centre_deg`);
  `src/pfb_imaging/utils/stokes2im.py` (`batch_stokes_image`'s `region="auto"` write and
  `stokes_image`'s coord construction); xarray `to_zarr` region resolution;
  `tests/test_hci.py::test_hci_zarr_coords_survive_an_ulp_hostile_phase_centre`.
- **Amendment (D60):** `hci-msv4` writes integer regions, so the 1e-12 deg quantisation is kept
  there for coordinate parity with `hci` only, not for a region lookup.
- **Amendment (D61):** the dask hci, its `make_dummy_dataset`, `batch_stokes_image`'s
  `region="auto"` write and the ulp-hostile-centre test are gone. Nothing now looks coordinates
  up, so the quantisation and `image_centre_deg`'s `rad2deg(deg2rad(...))` survive only to keep
  `X`/`Y` bit-identical to cubes the old command wrote. The **Source** above is historical.
  The current scaffold and centre calculation live in `hci/cube.py`.

### D37 — `--target` recentres hci's grid, so one resolver serves the driver and the worker

- **Context:** on the hci path `--target` is not a label — it is passed to ducc as
  `center_x`/`center_y`, so the **image centre moves off the tangent point** and
  `stokes_image` labels its `X`/`Y` coords (and historically its FITS `CRVAL`) from the target
  rather than the phase centre. `make_dummy_dataset` never looked at `target` at all, so the
  scaffold stayed on the phase centre: a whole-degree disagreement, and by D36 that is a hard
  `KeyError` out of `region="auto"`. Behind that sat a second, earlier failure —
  `radec_to_lm(tcoords, radec_new[None, :])` passed a `(1, 2)` `phase_centre` to africanus,
  whose implementation unpacks it as two scalars (`pc_ra, pc_dec = …`), so the whole path died
  in numba type inference before ever reaching the coords. `--target` had no test coverage on
  this path.
- **Decision:** one resolver, `coordinates.resolve_target_radec(target, obs_time) ->
  (ra, dec, moving)`, called by **both** `stokes_image` and `make_dummy_dataset`; the driver
  sets both the scaffold coords and the header `CRVAL` from it. `stokes2im` now uses the
  repo's own pure-numpy `coordinates.radec_to_lm` (identical formula, 1-D `(2,)` convention, already
  what the imager path uses) instead of africanus's numba version, at both call sites.
- **Rationale:** the reference coordinate is exactly the quantity D36 shows must not be
  computed twice. Making it one function removes the possibility of the two sides drifting
  rather than papering over a drift that already happened. Dropping africanus's `radec_to_lm`
  here also removes the `(1, 2)`-vs-`(2,)` trap that caused the numba failure: the numpy
  version takes and returns plain pairs, so the shape confusion cannot recur.
- **Consequences:** the **ephemeris form** of `--target` (a bare body name, resolved at the
  image's own `time_out`) moves between output images, but `X`/`Y` is a *single axis shared
  across `TIME`*, so no one labelling is correct for a multi-bin cube. The driver resolves the
  target at every output time and **raises** if the positions differ, naming the drift in
  degrees and pointing at the two ways out (one time bin, or the explicit
  `'HH:MM:SS,DD:MM:SS'` form). A single time bin is allowed and works, because the driver and
  the worker average the *same* time slice and so resolve the same position. Recording the
  per-image centre as a `TIME`-indexed variable would lift the restriction; not done.
  Two further notes: the header keeps `CRPIX` at the image centre and moves `CRVAL` to the
  target, which declares the SIN projection tangent at the target while the image was gridded
  tangent at the phase centre — an `O(θ²)` error in the offset, negligible for the arcminute
  offsets this is used for but not for a body tens of degrees away (the exact form is D21's
  `CRPIX` shift, as used on the imager path; the zarr `X`/`Y` ramp is equally approximate, so
  the two are at least self-consistent). And `integrations_per_image < 1` makes the driver's
  time loop (`range(tlow, tlow + tcounts, integrations_per_image)`) empty, which used to
  surface as an `IndexError` on `out_times[0]` while building the WCS; it now raises where it
  is caused. The CLI help still advertises `-1` as "dataset per scan", which that loop does
  not implement.
- **Source:** issue #155 (found while documenting D36); `src/pfb_imaging/utils/astrometry.py`
  (`resolve_target_radec`); `src/pfb_imaging/core/hci.py` (`make_dummy_dataset`);
  `src/pfb_imaging/utils/hci_common.py` (`image_centre_deg`, which calls the resolver for the
  driver); `src/pfb_imaging/utils/stokes2im.py`;
  `tests/test_hci.py::test_hci_target_recentres_the_grid` (astrometry: sources injected about
  the target land at their predicted pixels about the image centre),
  `…::test_hci_rejects_a_moving_target_across_multiple_time_bins`,
  `…::test_hci_accepts_a_moving_target_in_a_single_time_bin`.
- **Amendment (D61):** with the dask hci gone the worker side is `hci/stokes2im.image_item`
  (centred on `resolve_target_radec`), and the driver side `hci.cube.image_centre_deg`. The
  three tests were ported: `tests/test_hci.py::test_hci_target_recentres_the_grid`,
  `…::test_hci_rejects_a_moving_target_across_several_images`,
  `…::test_hci_accepts_a_moving_target_in_a_single_image`.

- **Current resolver.** Both commands use `utils/coordinates.resolve_target_radec` with MJD
  seconds. The imager's `target_offset` converts Unix seconds at this seam. Fixed targets
  require exactly two fields. Named targets use `utils/astrometry.get_coordinates` with
  explicit MeerKAT longitude and latitude (#459, `tests/test_uvw.py::test_moon_direction_from_meerkat`).

### D38 — degrid writes its own regions; no load/compute/write split

- **Context:** ratt-ru/tricolour#106 is the reference MSv4 + Ray region-write implementation,
  by the xarray-ms author, and it separates loading, computing and writing into three Ray Serve
  deployments. `degrid` (#278) had to decide whether to copy that.
- **Decision:** adopt tricolour's *vocabulary* — `WorkItem(ms_index, node_path, region)`, a
  `region` dict driving both `isel` and the write, `Multiton` so each replica rebuilds its own
  `DataTree` rather than receiving a pickled one, a bounded in-flight queue — and **fuse the
  write into the `Degridder` replica**.
- **Rationale:** tricolour is read-heavy and write-light; degrid is the exact inverse. It reads
  only `UVW`, and its *output* is the whole data volume (~413 MB of `complex64` for a 100-time ×
  2016-baseline × 64-channel × 4-correlation chunk). Routing that through a separate writer costs
  an object-store copy per item and forces a low in-flight cap, and buys nothing: concurrent
  multi-process region writes are verified correct and `xarray_ms.multithreaded_writes()` is True.
  The driver is an ordinary synchronous function for the same reason — with the write fused there
  is one hop, so a `deque` drained oldest-first gives the backpressure without asyncio.
- **Consequences:** degrid does **not** demonstrate the IO/compute isolation #279 wants for `hci`;
  that goal is better served on the `hci` path, where the read is the expensive side.
- **Amendment (#331) — bind paths, not objects.** The `.mds` and the region masks are
  `Multiton`s too. Serve cloudpickles a deployment's init args into the GCS internal KV store,
  whose gRPC cap is **512 MiB**; a real model (8.8M components = 633 MB) plus an all-ones 6720²
  mask (361 MB) exceeds it and the run dies before degridding anything. Two consequences: paths
  must be absolute before binding (a Ray worker's cwd is its own session directory), and
  nothing in a replica may wipe the whole class-level Multiton cache (the retired
  `_release_ms_caches()` did) — it would reload the `.mds` per work item (`memory-and-ray.md`,
  layer 3); use the keyed `Multiton.clear_cache(where=...)` if an eviction is ever needed.
- **Amendment (772f216) — the replica method is `async def` on a one-thread executor.** Serve runs
  a *sync* method on the replica's asyncio loop (`RAY_SERVE_RUN_SYNC_IN_THREADPOOL` defaults to
  `"0"`), and its watchdog kills a replica whose loop misses three 300 s probes — which a
  multi-region item does, reaching the driver as a bare `ActorDiedError`. The one-thread executor
  keeps the invariant the fused write depends on: one item per replica, arcae's handles touched
  from one thread only. Relatedly, `max_ongoing_requests` must be an `.options()` argument —
  inside `autoscaling_config` pydantic drops it silently and five items queue per replica.
- **Amendment (0f7296f) — each region is degridded on its own bounding box.** `dirty2vis` costs
  what the grid it is handed costs, not what the flux on it costs. Masks are cropped in
  `build_region_masks` and carry their origin (`RegionMask`); the sub-grid is degridded with a
  shifted `center_x`/`center_y` (`crop_phase_centre`). Measured on the real GC model: gridder
  **18.84 s → 6.19 s (3.04×)**, the two paths agreeing to 2.2e-8 relative, masks shipped per
  replica 1033 MB → 353 MB. **Two traps, order-unity wrong rather than slightly off when missed:**
  each axis's offset sign is its own flip convention (`-1 if flip_u else +1`, likewise `flip_v`),
  and ducc asserts an even grid extent, so an odd bounding box must grow by a pixel *into real
  model pixels* — zero-padding would misplace the window. Pinned over all four flip combinations
  by pfb-model-spec's `test_crop_phase_centre_reproduces_the_full_grid_degrid`.
- **Open question (2026-09-23): does the fused write survive concurrent writers?** ratt-ru/tricolour#106
  has since gone the other way — a *single* `DataWriter` replica — because concurrent writers
  block on the CASA table lock and one eventually wedges, fails its health check and is
  force-killed (`4872aa0c`). That is a throughput and liveness argument, not a correctness one,
  and it does not transfer: tricolour writes flags (~160 MB) so serialising costs it little,
  whereas degrid's output is the whole data volume. Retesting the sequential path found no leak
  and no deadlock over 200 writes (`scripts/msv4_issues/to_msv2_write_loop.py`), which does
  **not** cover the concurrent case. Do not resolve this from first principles — it wants a
  measurement under lock contention, and upstream expects arcae deadlock fixes shortly.
- **Future:** per-region evaluation probably belongs in pfb-model-spec (landmanbester/pfb-model-spec#27) —
  QuartiCal consumes all regions simultaneously, so a multi-region entry point that renders once
  and degrids N cropped sub-grids serves both consumers. Filed, not scheduled.
- **Source:** `src/pfb_imaging/core/degrid.py`, `src/pfb_imaging/utils/degrid.py`,
  ratt-ru/tricolour#106, issue #278, PR #331, landmanbester/pfb-model-spec#27.

### D39 — the degrid chunk's representative time and frequency are unweighted means

- **Context:** D28 defines the imager's band frequency as a wsum-weighted effective
  frequency. A degrid chunk also needs one `(time, freq)` at which to evaluate the model.
- **Decision:** use plain unweighted means of the chunk's `time` and `frequency` axes.
- **Rationale:** degrid reads no weights at all — it loads only `UVW` — so D28's rule is not
  even computable here without a second pass. An unweighted mean is also the better quantity:
  it is reproducible across tools regardless of their flagging, so two consumers cannot
  disagree about where the model was evaluated. The per-channel phase is exact either way,
  since `dirty2vis` receives the full `freq` array; the only approximation is the model's
  spectral variation *across* a chunk, which is what `--channels-per-chunk` controls.
- **Consequences:** D28 is an imager rule, not a repo-wide one. Do not "unify" them.
- **Amendment (D59, #387):** the time is still the unweighted mean, but the frequency no
  longer is. Flat mode holds the model and the beam at the weighted frequency of the band
  holding the chunk (`flat_freq`), which is the `freq_out` deconv used for that band (D28).
  That is just as reproducible, because the `.mds` records it in `freqs`, and it makes a
  flat prediction over one band deconv's own forward model. A chunk centred outside every
  band, or a model without `freq_bounds`, still uses the unweighted mean. Spectral accuracy
  across a chunk is `--spectral linear`'s job.
- **Source:** `src/pfb_imaging/utils/degrid.py::degrid_region`, issue #278.

### D40 — the model is evaluated at unix-second times, and the legacy `degrid` was wrong here

- **Context:** a `.mds`'s `texpr` is fitted against whatever time axis it was given. For a
  model written by `deconv` that axis is the `.dt`'s `time_out`, i.e. **unix seconds** (D13).
- **Decision:** `degrid` passes the MSv4 `time` coordinate — also unix seconds —
  straight through to `render_model_region`, with no conversion.
- **Rationale / Consequences:** the old `degrid` passed MSv2 `TIME`, i.e. **MJD seconds**,
  into the same expression: wrong by ~111 years of offset. It never bit because `deconv`
  writes a single-time `.mds` and `fit_image_cube` sets `tfunc = t` with one time basis
  function when `ntime == 1`, making the model constant in time so the value is discarded.
  The moment a multi-time `.mds` exists the old behaviour is wrong and the new one is right.
  Do not "restore parity" here.
- **Source:** `pfb_model_spec.utils.modelspec.fit_image_cube`,
  `src/pfb_imaging/utils/degrid.py::degrid_region`, issue #278.

### D41 — `--product` must match the model's `stokes` attr, and may name only one product

- **Historical, superseded by D51** (#347): the rule below no longer holds; the model now has a
  Stokes axis and the rule is subset, not equality. Kept as the record, and for the reasoning on
  silent wrong output.
- **Context:** the `genesis` `.mds` spec stores a single Stokes plane, but `--product` is a
  free-form string.
- **Decision:** refuse `len(product) > 1`, and refuse a product that disagrees with the
  `.mds`'s own `stokes` attr. Derive the Stokes label from the `.mds`, using `--product`
  only for output naming and this cross-check.
- **Rationale:** the old `degrid` set `nstokes_out = len(product)` and degridded the *same*
  single-plane image into every Stokes slot, so `--product IQ` emitted `XX = 2I, YY = 0` —
  silently wrong output rather than an error.
- **Consequences:** a deliberate, documented behaviour change from `degrid`. Revisit when
  landmanbester/pfb-model-spec#19 and landmanbester/pfb-model-spec#20 add a Stokes axis to the spec.
- **Source:** `src/pfb_imaging/core/degrid.py::check_model`,
  `tests/test_degrid.py::test_check_model_refuses_a_multi_stokes_product` (removed with the
  rule, D51), issue #278.

### D42 — no beams in `degrid` v1: upsampling and a per-band beam are in tension

- **Context:** beam application was the headline addition proposed in #278, and the `.dt`
  stores one beam per `(band, partition)`.
- **Decision:** v1 ships no beam support at all — no `--beam`, no Mueller, no
  `--project-missing-corrs`.
- **Rationale:** a degrid chunk is defined by `--channels-per-chunk` on the MS frequency
  axis and need not align with imaging band edges. Every resolution is unsatisfying: nearest
  band puts a discontinuity at every band edge in a quantity that *multiplies* the model;
  interpolating two bands invents a beam that was never the gauge calibration solved
  against; forcing chunk boundaries onto band edges couples the upsampling knob to the
  imaging channelisation and defeats the point of having it. Upsampling *within* a band is
  already inconsistent, since the model varies with frequency and the band's single stored
  beam does not — at exactly the level of detail upsampling exists to capture.
- **Consequences:** the resolution is a **frequency-resolved** pinned beam, which is #324's
  job, not something degrid can paper over. Two findings worth keeping for whoever picks it
  up: (1) the `.dt` holds only **diagonal** Mueller elements — `stokes2vis` evaluates
  `get_rotation_averaged_beam(var="nstokes", i=p, j=p)` — so a pinned `.dt` beam can never
  predict leakage, which needs `M[Q,I]`, `M[U,I]`, `M[V,I]`; (2) the `.dt` and meerkat-beams
  sources are fidelity levels, not competitors — gauge-exact but diagonal and per-band,
  versus full-Mueller and frequency-resolved but not gauge-exact.
- **Amendment (#353) — degrid now applies a beam, from the other source.** `--beam-model` evaluates
  a meerkat-beams full-Mueller beam per chunk at the chunk's own mean frequency, so the band
  tension above does not arise: nothing is read from the `.dt`. The "no beam" decision now
  holds only for the `.dt`'s pinned beam, which #324 still owns. Degrid now always lets ducc
  divide by `n`, beam or not; before #353 the no-beam path did not (D55).
- **Source:** `src/pfb_imaging/utils/stokes2vis.py`, issues #324, #278, #353.

### D43 — (Retired) the MSv2 `degrid` was retired outright rather than aliased or deprecated

- **Was:** the dask-ms `degrid` ran alongside `degrid-msv4` as its parity oracle.
- **Superseded by** #330 (2026-09-25), which deleted it and gave its name to the MSv4 command
  with **no alias and no deprecation period** — the option surfaces are incompatible, so an old
  recipe fails at parse time rather than silently meaning something else.
- **What fell out with it:** `distributed` left the dependency set entirely, `operators/gridder.py`
  became dask-free (the `comps2vis` stack had no other importer), and `core/degrid` joined the
  casacore-free entry points. D70 lists the remaining measures and target options that
  need the `[casacore]` extra.
- **Current option contract** (names not integer ids; `_per_chunk`; `--ray-address`):
  `.agents/rules/architecture.md` §6.
- **Source:** issues #278, #330.

### D44 — Shared session fixtures are load-bearing, not an optimisation

- **Context:** the fast loop had grown to ~156 s, and `--durations` showed the cost was not
  arithmetic but **Ray actor startup**, paid again by every test that built a `BandWorkerPool`,
  plus whole imager/deconv pipeline runs repeated per test (#336).
- **Decision:** `conftest.band_pool` hands out one `BandWorkerPool` per `(nband, nthreads)` for
  the session; `gt_dt`/`gt_deconv_dt` image and deconvolve the ground-truth sky once; `sky_truth`
  is session-scoped to allow that; `manage_ray` runs `ray.init(num_cpus=2)`.
- **Rationale and the constraints that come with it** — each was established by breaking it:
  - **Two `HessTreeRay` facades on one pool must share their `init_hess` args, or be used
    strictly sequentially.** A second facade's `init_hess` overwrites the first's in-worker
    state, and both parametrisations then fail loudly. `freq_prec` is driver-side and safe to
    differ.
  - **`num_cpus=2` is required.** Session-scoped pool actors starve a 1-CPU cluster and hang
    `test_hci` to its 300 s timeout.
  - **`keep_ray_alive=True` is mandatory** for any test calling `imager_core`/`hci_core`, or the
    driver calls `ray.shutdown()` and tears down the session cluster and every cached actor. The
    pool rebuilds its cache if Ray is down, but without the session's `num_cpus`/`runtime_env`.
  - **`nband == 1` call sites must not be converted.** That branch runs in-process and never
    imports Ray, so a pool buys nothing and costs a process.
  - **`manage_ray` must stay autouse.** It pre-seeds `ray.init` with a specific `runtime_env`
    (`worker_process_setup_hook`, and the `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0` hang workaround)
    that the source-level `ray.init(ignore_reinit_error=True)` then attaches to. Opt-in means a
    test that forgets it silently gets a differently-configured cluster, or hangs. The same
    reasoning rules out `pytest-xdist`: each worker would stand up its own Ray cluster.
- **Consequence — the session MS is shared, and that is order-dependent.** `sky_truth` writes
  DATA/FLAG into the test MS once per session instead of once per test, so it no longer re-heals
  the MS between modules. **Any test that writes to it must take the `writable_ms` fixture (a
  function-scoped copy) and use it for *every* access in that test.** This includes writes
  a grep for `putcol` does not find (dask-ms `xds_to_table` then, casacore's write API through
  the `pctable` fixture now) — five such writers
  existed (the dask hci's `test_hci.py`, and `test_imager_pol.py`; both now write through
  arcae) and the bug they caused predated the branch,
  activated only by making `sky_truth` session-scoped. A forgotten writer passes in the fast loop
  and the slow loop *separately*, and fails only under `-m ""`.
- **Measured (#336):** the fast loop fell 31% and the slow set 25%. Current absolute figures
  live in `.agents/rules/testing-and-ci.md` §1 and nowhere else, so they cannot drift apart.
- **Source:** PR #336; `tests/conftest.py`; `tests/test_band_pool.py` (pins the reuse
  equivalence); `src/pfb_imaging/operators/band_worker.py` (`BandWorkerPool.shutdown`).

### D45 — A test is `slow` when its *cheapest* parametrisation costs ≥ 2 s

- **Context:** `pyproject.toml`'s `addopts` carries `-m "not slow"`, so the marker decides what
  the local loop runs. The obvious rule — mark whatever `--durations` reports as expensive —
  makes the suite slower, not faster.
- **Decision:** the threshold is applied to a test's **cheapest** parametrisation, not its most
  expensive or its mean.
- **Rationale:** several functions look expensive but are only carrying a one-off warm-up — JIT,
  beam-model load, Ray spin-up — attributed to whichever parametrisation happened to run first.
  `test_beam` measures 4.40 s then 11 × 0.00 s; `test_psi` 4.15 s then 23 × ~0.01 s. That cost is
  sticky to the *run*, not to the test, so marking a warm-up carrier evicts the test without
  removing the time, which simply reattaches to whatever runs next. **Confirmed in practice:**
  deselecting `test_hci_channels_per_bin_invariance_no_beam` pushed the hci warm-up onto
  `test_hci_produces_expected_output_structure`, which went from cheap to 10.19 s. Chasing those
  is whack-a-mole.
- **Consequences:** a test may sit in the fast loop although one parametrisation is slow. That is
  intended. `--durations=10` is in `addopts` so a genuinely newly-slow test surfaces in the fast
  loop's own output rather than rotting there.
- **Source:** PR #336; `.agents/rules/testing-and-ci.md` §1.

### D46 — the cross-group beam is stored as `Re(B)`

- **Context:** On a mixed MeerKAT / MeerKAT+ array the primary beam depends on
  which pair of dishes forms a baseline. `meerkat-beams` serves `MM`, `MPM` and
  `MPMP` beams, but a mixed baseline has no single Jones matrix, so `MPM`'s
  Stokes variables come back **complex64** (its `jones`/`njones` are absent
  entirely). The stored `.dt` `BEAM` is real everywhere, and
  `H = Σ_p B_pᵀ G_pᵀ W_p G_p B_p`, `BDIRTY = Σ_p B_p·dirty_p` and the beam FITS
  path all assume a real `B`.
- **Decision:** store `Re(B)` for the cross group. `utils/stokes2vis.real_beam_maps`
  takes the real part explicitly and records `max|Im|/max|Re|`. That number is
  carried out of the scratch store deliberately, because it is the decision's
  only mitigation: `_concat_pieces` reduces it across a partition's pieces as a
  **max** (piece 0's value is not representative), pass 2 writes it to every
  `.dt` partition as the `beam_imre_ratio` attr, and the driver logs the
  run-level maximum once after pass 2 when it is non-zero.
- **Rationale:** the imaginary part is the antisymmetric response, which
  integrates to zero for a real sky over conjugate baseline orderings. Taking
  it keeps every image-space operator, the uniform-`--precision` invariant (D27)
  and the `B/n` convention (D22) exactly as they are. The alternatives were
  worse: `|B|` discards the sign of a genuinely negative off-axis response,
  precisely in the far-sidelobe regime that motivates per-group beams; a complex
  `BEAM` end to end breaks D27 and touches every image-space operator; and
  dropping cross-group baselines costs a large fraction of the array's uv
  coverage.
- **Consequences:** this is an approximation, not a derivation. The explicit
  `np.real` is load-bearing — numpy assigns complex into a float array with only
  a `ComplexWarning` (verified, numpy 2.4.6), so the same result would otherwise
  be reached by accident and `beam_imre_ratio` would never be computed. **Watch
  that attr on real MeerKAT+ data**; a large ratio means this decision needs
  revisiting.
- **Measured (meerkat-beams 0.1.0, staged MdV-2026 products, real MeerKAT+ MS):**
  `MM` and `MPMP` come back real (`float32` `nstokes`, `jones`/`njones` present);
  `MPM` is `complex64` with `jones`/`njones` absent, exactly as upstream
  documents. At 1.28 GHz the discarded part is **`max|Im|/max|Re| = 2.1e-2`** —
  about 2% of peak, not a rounding error. A full `pfb imager --baseline-groups
  --beam-model L` run over a 20 MHz slice of a 37-antenna MeerKAT+ observation
  wrote `beam_imre_ratio` 0.0 / 2.1287e-02 / 0.0 for `MM` / `MPM` / `MPMP`, and
  the band `BEAM` stayed finite and within [0.738, 1]. So the approximation is
  now quantified rather than assumed, and 2% is the number to argue about.
- **Since #365 (D64)** the ratio is measured over the run's field-centred beam grid, which
  reaches only the image's farthest pixel, not the whole cube; values from earlier runs are
  not comparable.
- **Scope:** imager gridding only. The argument needs a sum over conjugate baseline orderings,
  which an image has and a single visibility row does not, so `degrid` predicts the cross group
  exactly as `Re + i·Im` (D55).

### D47 — the baseline-group telescope guard keys on the beam model

- **Context:** `--baseline-groups` needs per-group MeerKAT beams, which exist
  only for MeerKAT, only for L band, and only from staged MdV-2026 products. A
  non-MeerKAT array has no group beam at all.
- **Decision:** the telescope and band guards fire when a group-capable
  `BeamWizard` is required — i.e. whenever `--beam-model` is set — not on
  `--baseline-groups` alone. They run **before** `init_ray`, so a bad request never stands
  up a cluster: the option checks in `utils/baselines.preflight_baseline_groups`, the
  telescope check in `check_group_telescope` on the MS tree the driver opens anyway (it was
  a second open of every MS until #365 measured it at ~180 s on ESO137).
- **Rationale:** with no beam model there is no group beam to get wrong, and the
  split degenerates to pure data partitioning whose summation is algebraically
  identical to not splitting (imaging weights are reduced per band, not per
  partition, so both runs see identical weights and gridding is linear in rows).
  That is also what lets the grouped-equals-ungrouped equivalence test run on
  the VLA test MS on every CI leg, with no MS mutation and no python-casacore.
- **Consequences:** a non-MeerKAT user passing `--baseline-groups` with no beam
  model gets a pointless-but-harmless three-way split instead of an error. The
  guard reads `antenna_xds.attrs["overall_telescope_name"]`, which xarray-ms
  broadcasts from `OBSERVATION::TELESCOPE_NAME` — it identifies the array but
  **cannot** discriminate dishes, which is what `ANTENNA_DISH_DIAMETER` is for.
  That is not an xarray-ms bug and there is nothing to file: checked with
  python-casacore on a real MeerKAT+ MS, `OBSERVATION` has one row whose
  `TELESCOPE_NAME` is `"MeerKAT"` (correct — in MSv2 the telescope names the
  *observation*), and the MSv2 `ANTENNA` table has **no** telescope column at
  all (`DISH_DIAMETER, FLAG_ROW, MOUNT, NAME, OFFSET, POSITION, STATION, TYPE`).
  MSv4's per-antenna `telescope_name` has no MSv2 source, so broadcasting is the
  only available imputation — it is just a confidently-wrong one on a
  heterogeneous array. On that same MS `STATION` duplicates `NAME`, and `MOUNT`
  and `TYPE` are uniform, so `ANTENNA_DISH_DIAMETER` is the **only** per-antenna
  discriminator MSv2 carries. See `docs/msv4_issues.md`.

### D48 — one `--epsilon` default for both precisions, checked up front

- **Context:** ducc0's wgridder picks its gridding kernel from
  `(epsilon, dtype)` and has no float32 kernel below ~1e-6, so the old
  `--epsilon 1e-7` default made `--precision single` impossible: every run died
  on a bare C++ assertion ("No appropriate kernel found"). In the imager it died
  in **pass 2**, after pass 1 had written the whole scratch store, relayed
  through a `RayTaskError` that named neither `--epsilon` nor `--precision`
  (#340).
- **Decision:** the default is `1e-5` for every command (`imager`, `deconv`,
  `degrid`, `hci`), rather than branching the default on `--precision`. An
  explicit `--epsilon` is additionally checked against the measured floor by
  `utils/grid.check_gridder_epsilon`, called before `init_ray` in both
  `core/imager` and `core/hci`.
- **Rationale:** a precision-dependent default makes the same command line mean
  two different accuracies, which is worse than one honest number — and 1e-5 is
  already the accuracy every single-precision run in this repo asked for. The
  floors are measured, not derived, and they are **exact boundaries rather than
  safe round numbers** — each is accepted and the next representable double
  beneath it is refused. ducc indexes its kernel table by dtype *and* kernel
  dimension, which is 3 with w-gridding on and 2 with it off, so the guard is
  keyed on `(precision, do_wgridding)`. Bisected over `vis2dirty` against
  **ducc0 0.41.0**, independent of npix, nrow and nchan:

  | | 3-D (`--do-wgridding`) | 2-D |
  |---|---|---|
  | float32 | 8.0898294e-07 | 4.4514883e-07 |
  | float64 | 1.6277483e-14 | 7.1866641e-15 |

  Note that float32's floor is ~6.8x **above** `np.finfo(f4).eps`
  (1.1920929e-07), so "below float32 resolution" is the right intuition but the
  wrong number — the kernel table, not the representable epsilon, is the limit.
  The first cut of this guard used the first known-good probe point (1e-6 /
  1e-12) as the floor, which refused accuracy ducc would have delivered;
  `tests/test_imager_precision.py::test_gridder_epsilon_floor_is_duccs_boundary`
  pins each value in both directions so a ducc upgrade that moves the table
  fails loudly with the real number instead of leaving the guard quietly wrong
  in one direction. A non-finite `--epsilon` is rejected *before* the
  comparison, because every comparison against NaN is False and a NaN would
  otherwise sail through to the late failure the guard exists to replace.
- **Consequences:** double-precision runs grid two orders of magnitude less
  accurately than before unless they pass `--epsilon` explicitly. That is the
  trade the default change buys, and it is well inside what every pipeline here
  tolerates — but any test whose tolerance is tied to the gridder's accuracy
  must now **pin** epsilon rather than inherit it. Three did not and failed
  under `-m ""`: `test_baseline_groups_sum_to_the_ungrouped_image`,
  `conftest.GT_IMAGER_KW` (whose imager gridding is compared against a deconv
  re-gridding that pins 1e-7) and `test_degrid_writes_the_whole_ms` (whose
  reference is `utils/degrid.degrid_region`). The library-level kwarg defaults
  in `operators/` and `utils/` deliberately stay at 1e-7 -- the driver always
  passes epsilon explicitly, so they are only ever seen by a test that calls a
  helper directly, and that test should state the accuracy it asserts. Single
  precision now works out of the box and costs ~30% less peak memory in pass 2
  (4.06-5.18 GB double vs 3.05-3.62 GB single, nx=ny=2560, 4 bands,
  `--nworkers 2`), which is the reach when a large image will not fit (#339).
- **Source:** `src/pfb_imaging/utils/grid.py`
  (`GRIDDER_EPSILON_FLOOR`, `check_gridder_epsilon`);
  `src/pfb_imaging/core/imager.py`, `src/pfb_imaging/core/hci.py` (the guards);
  `tests/test_imager_precision.py`; issue #340.

### D49 — `deconv`'s `.mds` write was dead code; the fit is an output, not an input

- **Context:** `core/deconv.py` writes the component model each major cycle with
  `model_to_ds`, whose input and output were then both x-major `(nband, nx, ny)` while
  pfb-imaging's cube is `(nband, ny, nx)` (spec 0.1 removed that mismatch, #347). The call transposed in with
  `model.transpose(0, 1, 3, 2)` — a four-axis transpose of a three-axis array,
  which raises unconditionally — and assigned the result back to `model` through
  a `.T` that reverses all three axes rather than swapping the last two. The
  whole block sat inside a bare `except Exception` logging at INFO, so **no run
  of `pfb deconv` had ever written a `.mds`**.
- **Decision:** fix the inbound transpose to `(0, 2, 1)`, pass the real
  `(l0, m0)` to `wgridder_conventions` (#326), log the swallowed exception at
  **warning** naming the consequence ("no .mds written this cycle"), and
  **discard `model_to_ds`'s return value**: the fit is an output of the cycle,
  never an input to the next one.
- **Rationale:** the symptom of the raise was a *missing file*, which no test
  asserted and no log line made conspicuous, so it survived the pfb-model-spec
  migration (#277) unnoticed. #326 was reported as a wrong `center_x`; it was
  really a wrong `center_x` in code that never ran. Reviving the assignment is
  not a neutral act, for two separate reasons. First it cannot work:
  `PFBSolver.backward()` returns `self._model` *itself*, so rebinding the
  driver's `model` name leaves the solver's own model at the pre-fit array — the
  residual, the stored `MODEL`, the `eps` convergence metric and `best_model`
  would all come off the fitted cube while the next cycle's `forward()` builds
  `xtilde`, and `reg.update_weights`, off the raw one. Second, even done
  correctly (an in-place mutation or a solver setter) it changes the algorithm:
  the fit is pfb-model-spec's parametrisation of the band cube (a Legendre
  series with `nbasisf` terms when this was decided), not the cube itself, so
  feeding it back makes the iteration's fixed point depend on the component-model
  parametrisation. That is a deliberate choice to make on its own evidence, not
  one to acquire as a side effect of fixing a transpose.
- **Consequences:** deconvolution results are **unchanged** — the loop sees
  exactly the model it saw before, and the only new behaviour is that the file
  exists. `pfb degrid` and `pfbspec model2comps` consumers get a `.mds` at all
  for the first time, carrying the correct grid centre. The open question left
  on the table is whether the stored `MODEL` *should* be the re-rendered fit, so
  that what `deconv` reports matches what `degrid` will predict from the `.mds`;
  that is the case for feeding it back, and it needs its own measurement.
- **Source:** `src/pfb_imaging/core/deconv.py` (the `model_to_ds` block);
  `src/pfb_imaging/deconv/pfb.py` (`backward` returning `self._model`);
  `tests/test_deconv.py::test_mds_is_written_with_the_image_centre_offset`,
  `::test_the_model_fit_does_not_re_enter_the_solver`; issues #326, #277.

### D50 — the `.mds` records sampling, and `deconv` is its only writer

- **Context:** a `.mds` stores a frequency fit, so on its own it cannot say which band edges,
  integration windows or weights the fit was made from. `degrid` needs the band width to pick a
  chunk (D53) and the imager transfer needs the frequency coverage (D52).
- **Decision:** pfb-model-spec 0.1 adds optional `freq_bounds (f, bound)`, `time_bounds (t,
  bound)`, `weights (stokes, t, f)` and the attr `flux_scale`, read back with `model_sampling`.
  `deconv` writes them from the `.dt` (band `freq_bounds`/`time_bounds` attrs, `weights` as the
  per-band wsum fractions `wsums / wsum`,
  `flux_scale="intrinsic"`) and omits the bounds for a `.dt` that predates them. Provenance (which
  `.dt`, which run) stays out of the `.mds`. The imager writes no `.mds`.
- **Rationale:** two writers would couple their naming and the fit would be refitted lossily
  from a model that was itself already a fit. One writer keeps the file a pure output of the
  solve.
- **Consequences:** an older `.mds` has no bounds; `degrid` then refuses its default chunk (D53)
  and the transfer coverage check falls back to the min/max of the fitted frequencies, which
  understates the sampled extent; its extrapolation warning says so in that case. That
  fallback is exact for a re-run with the same band settings: `deconv` fitted the model at the
  bands' effective frequencies, which is where pass 2 renders it (D28, D52).
- **Source:** `src/pfb_imaging/core/deconv.py`, `src/pfb_imaging/core/imager.py` (band
  attrs), commits `49be858`, `7e22638`; issue #327; landmanbester/pfb-model-spec#31.

### D51 — `--product` must be a subset of the model's Stokes

- **Context:** D41's single-product rule came from the genesis spec storing one Stokes plane.
  Spec 0.1 stores a Stokes axis.
- **Decision:** `utils/degrid.check_stokes_subset(product, model_stokes)` refuses a product
  naming a Stokes the model lacks. `degrid` and `imager --transfer-model-from` share it, and
  `degrid_region` selects and orders the model planes to match the product.
- **Rationale:** a missing plane would otherwise be silently zero (the failure D41 prevented);
  a multi-Stokes product is now well defined.
- **Consequences:** the transfer refuses before Ray starts. The check is on names only; it
  says nothing about flux scale (D54).
- **Source:** `src/pfb_imaging/utils/degrid.py`, `tests/test_degrid.py`,
  `tests/test_imager_transfer.py`; issue #347.

### D52 — transfer geometry: one tangent point, any cell

- **Context:** `imager --transfer-model-from` renders a `.mds` onto this run's grid. The
  original render resampled bilinearly and multiplied by the pixel-area ratio, which inflates a
  point component's flux when coarsening (x4 at x2; landmanbester/pfb-model-spec#23), so the
  transfer first refused any run whose cell was coarser than the model's.
- **Decision:** refuse only when the tangent points differ by more than 1e-9 rad. Any cell and
  image size are accepted: pass 2 renders with `render_model_region(..., kernel="box")`, the
  flux-conserving remap of landmanbester/pfb-model-spec#32, and the driver logs when the cells
  differ. Warn after pass 2 if any band's effective `freq_out` -- the frequency the model was
  actually rendered at -- falls outside the model's coverage (the fit is extrapolated).
- **Rationale:** the box remap conserves flux refining, coarsening and shifting, and is the
  identity on the same grid. A different tangent point would need reprojection, which no
  remap provides. The refusal runs after the MS metadata read but before Ray starts, so a bad
  request costs neither a cluster nor any gridding. `"tent"` is not used: it is smoother only
  when refining extended emission, and peaked at ~10x its output in memory against ~4x for box
  (4096^2, landmanbester/pfb-model-spec#32 review).
- **Consequences:** flux outside the run's footprint is dropped, never wrapped. Because pixel
  centres sit at `n//2`, a coarser grid of half the pixels does not cover the model's last
  half-row and half-column (2.4e-4 of a uniform model's flux at 4096^2). On a coarser grid the residual does
  not null: each component lands on its coarse pixel's centre, up to half a coarse cell from its
  true position (8.7% of the dirty peak at x2 on the ground-truth sky). The coverage check uses
  `freq_bounds` when present and otherwise the fitted frequencies' extent (D50). It cannot run
  upfront: it first compared the nominal band centres, and since a legacy model's fitted
  frequencies are effective ones lying inside the nominal bands, a re-run with identical settings
  warned spuriously that the outer bands were extrapolated.
- **Source:** `src/pfb_imaging/core/imager.py` (`check_transfer_geometry`,
  `transfer_coverage_warning`, the pass-2 render), `tests/test_imager_transfer.py`
  (`test_transferred_truth_nulls_the_residual` covers the x2 coarsening); issues #309,
  landmanbester/pfb-model-spec#23, #32.

### D53 — `degrid`'s default chunk is one band in Hz

- **Context:** `--channels-per-chunk` had no default tied to the model, and a chunk that
  straddles bands disagrees with how the fit was made.
- **Decision:** default per MS to `max(1, round(min_band_width / |chan_width|))`, converting
  the model's narrowest band from its `freq_bounds` using that MS's own channel width. Refuse the
  default when the `.mds` lacks `freq_bounds`; an explicit value still works.
- **Rationale:** band width in Hz is the model's natural resolution and is MS-independent;
  channel counts are not.
- **Consequences:** `time_bounds` is recorded but drives nothing yet.
- **Amendment (D59):** chunks are now cut at the model's `freq_bounds` and each band's run is
  split into near-equal chunks of at most this width, so no chunk straddles two bands. The
  imager records each band's real channel extent as `freq_bounds`, so with uneven bands the
  narrowest band sets the width and wider bands are split.
- **Source:** `src/pfb_imaging/core/degrid.py`; commit `3717aef`; issue #327.

### D54 — `flux_scale` and the intrinsic-model warning

- **Context:** `deconv` solves for the intrinsic sky (D22/D23), so its `.mds` is intrinsic, but
  `degrid` applied no beam before #353 (D42).
- **Decision:** `deconv` writes `flux_scale="intrinsic"`; `degrid` without `--beam-model` warns
  (via `flux_scale_warning`) that the predicted visibilities are intrinsic, not apparent, and
  points at `--beam-model`.
  `imager --transfer-model-from` refuses an `"apparent"` model before Ray starts, and accepts
  `"intrinsic"` and a legacy `None`.
- **Rationale:** without a beam, a warning is honest; refusing would block legitimate use
  (a field small against the beam). The transfer is different: pass 2 applies `BEAM` to the rendered model,
  so an apparent model would be attenuated twice, which is wrong rather than merely unbeamed.
- **Consequences:** #353 added beam application to `degrid` (D55). The warning stays, but is
  logged only when `degrid` runs without `--beam-model`; with a beam, an apparent model is
  refused and a model with no `flux_scale` warns that it is assumed intrinsic.
- **Source:** `src/pfb_imaging/utils/degrid.py::flux_scale_warning`, `src/pfb_imaging/core/degrid.py`,
  `src/pfb_imaging/core/imager.py` (the pre-Ray transfer checks),
  `tests/test_imager_transfer.py::test_transfer_refuses_an_apparent_model_before_ray`.

### D55 — degrid applies the bare primary beam, and ducc always divides by `n`

- **Context:** #353 adds the primary beam to `degrid`, with `--baseline-groups` parity with the
  imager. The imager folds `1/n` into its stored beam and calls ducc with `divide_by_n=False`
  (D22); degrid has no stored beam to fold into. Before #353 degrid also passed
  `divide_by_n=False`, with no beam at all, so it dropped `1/n` entirely. The imager's no-beam
  `BEAM` is `1/n`, so degrid and `imager --transfer-model-from` disagreed off-axis on the same
  model.
- **Decision:**
  - **`1/n` is never folded into a degrid beam, so every prediction passes `divide_by_n=True`,
    beam or not.** ducc divides. `degrid_region` hard-codes it. The beam is the bare `B` from
    meerkat-beams' `BeamWizard.partition_mueller`: one beam convention per caller, and
    pfb-model-spec passes `divide_by_n` through untouched (landmanbester/pfb-model-spec#22).
  - **The beam is the full Stokes Mueller block** from the model's Stokes to the requested
    product, so leakage (`M[Q,I]` and friends) can be predicted, which the `.dt`'s diagonal beam
    cannot do (D42). **Leakage is opt-in:** with a beam, `--product` names apparent planes and
    may name ones the model lacks, so an I-only model with `--product IQUV` predicts I->Q/U/V.
    The default `--product I` predicts `M[I,I]` only. Each extra output plane is another
    gridding pass per beam term, and the cost is to be measured before leakage becomes a
    default (#357; `test_degrid_region_predicts_leakage_when_the_product_asks_for_it`).
  - **The MPM cross group is predicted exactly**, as `V = degrid(Re A) ± i·degrid(Im A)`, with
    `-` (the conjugate) on rows whose antenna1 is MeerKAT+. D46's `Re(B)` argument needs a sum
    over conjugate baseline orderings, which an image has and a single visibility row does not.
  - **Evaluation:** `chunk_beam_terms` evaluates the beam at the chunk's own times and at
    `chunk_eval_freqs` (flat: the band's weighted `freq_out`; linear: the end channels; D59), pointing at the model's tangent point. `partition_mueller`
    returns **one** Mueller block per chunk, averaged without weights over the parallactic
    angles of those times, so `--integrations-per-chunk` sets the beam's time resolution. At
    the default `-1` a partition gets one rotation-averaged beam, the same approximation as the
    imager's per-partition `BEAM`; only shorter chunks follow the beam's rotation. `_coarse_axes` puts
    it on a coarse `(l, m)` grid at half a beam-cube pixel, and pfb-model-spec interpolates it
    onto the model grid (`pixel_lm`, `interp_mueller`).
  - **Guards, all before Ray:** katbeam is refused (no Stokes Mueller block; `partition_mueller`
    refuses it). An `apparent` model is refused, since it would be attenuated twice. A model
    with no `flux_scale` warns and the beam is applied. `--antenna-groups` without
    `--baseline-groups` is refused, as is a malformed pattern. `--baseline-groups` without a
    beam warns and predicts one group.
  - **Wizards are built once on the driver**, which warms meerkat-beams' cache single-process
    and stops a staging error before Serve starts. The model columns are added only after
    that, so a failed guard or beam leaves every MS untouched
    (`test_degrid_beam_failure_leaves_the_ms_untouched`). Replicas get `Multiton(BeamWizard, ...)`
    recipes, never loaded objects (D38). Groups are classified per node with
    `utils/baselines.node_baseline_groups`, sharing the imager's preflight
    (`utils/baselines.preflight_baseline_groups`, `check_group_telescope`).
- **Rationale:** ducc's `divide_by_n=True` is exactly `diag(1/n)` under w-gridding (D22), so
  degrid gets the right physics without inventing a second beam convention. D22's reasons for
  folding (the PSF-convolution Hessian) do not apply to a forward prediction. Evaluating on a
  coarse grid costs a few thousand beam points instead of the model's millions, and the beam is
  smooth on that scale.
- **Consequences:**
  - **The no-beam output changed by the `1/n` factor.** That is the fix, not a regression.
    Measured on the test MS by `test_imager_degrid_nulls_the_residual`: residual peak
    2.725368e-02 before and 2.725156e-02 after, against a dirty peak of 2.514.
  - **`--do-wgridding False` is an accepted caveat:** ducc then skips the `1/n` division (D22's
    "trap"). That is fine for narrow fields, where `n ≈ 1`, and is not guarded.
  - **No FLAG is ever fed into a ducc mask.** The model is predicted on every real row, so
    flagging can be rerun against it. The only masks are structural: xarray-ms's NaN padding
    (#287) and a beam term's rows. A group set that leaves a baseline uncovered raises rather
    than predicting zeros.
  - Cost on a tiny 64x32 model: `degrid_region` 14 ms without the beam, 24 ms with the L beam.
  - `flux_scale_warning` is logged only without `--beam-model` (D54).
  - **The imager's single-field beam was stored mirrored east-west until #355.** The
    non-offset branch of `utils/stokes2vis.py` evaluated the beam at
    `l = +(j - nx/2)·cell`, but under the wgridder conventions (`flip_u=False`) East is at low
    x. A beam of `1 + 30·l_deg + 10·m_deg` on a 64² grid at 1e-5 rad gave 0.519 at the East
    pixel j=4, where the reproject branch and `pixel_lm` give 1.481; m was right. That branch
    (`beam_on_image_grid`) now evaluates on `pixel_lm`, the same pixel->(l, m) map degrid uses,
    so `imager --transfer-model-from` and `degrid --beam-model` agree. Pinned by
    `test_single_field_beam_orientation_matches_pixel_lm`, which compares it with
    `pixel_lm` on an asymmetric beam (it also compared hci's `BeamReprojection` until D69
    made that path the same function). **Single-field `.dt` stores
    written before the fix carry a mirrored `BEAM`; re-image them.** Circular beams hide the
    difference, but the rotation-averaged MeerKAT beam and the `MPM` cross group (D46) do not.
  - **Multi-node runs need a shared `MBEAMS_CACHE_DIR`.** The driver warms only its own node's
    beam cache, and replicas rebuild wizards from their node's `MBEAMS_CACHE_DIR`. A multi-node
    `--ray-address` run therefore needs `MBEAMS_CACHE_DIR` on shared storage, with any
    hand-staged MdV-2026 group products in it. The imager's ungrouped wizard has the same
    requirement.
- **Amendment (D59):** wizards are built with `freq_extrapolation="scale"`, and the driver
  checks every beam frequency with `check_freqs` before any column exists. A flat chunk
  evaluates the beam at its band's weighted frequency, a linear one at its two end channels.
- **Source:** issues #353, #355; `src/pfb_imaging/utils/degrid.py` (`chunk_beam_terms`,
  `_coarse_axes`, `degrid_region`), `src/pfb_imaging/core/degrid.py`,
  `src/pfb_imaging/utils/baselines.py`; landmanbester/pfb-model-spec#27 (`pixel_lm`, `interp_mueller`,
  `BeamTerm`, `model_to_apparent_vis_for_regions` and the crop helpers moved there in
  landmanbester/pfb-model-spec#36); landmanbester/pfb-model-spec#22; landmanbester/meerkat-beams#31, #33. Tests in
  `tests/test_degrid.py`: `test_degrid_region_divides_by_n_without_a_beam`,
  `test_degrid_region_with_a_beam_lets_ducc_divide_by_n`,
  `test_degrid_region_attenuates_by_the_beam_at_the_source`,
  `test_degrid_region_groups_take_their_own_beam_and_conjugate`,
  `test_beam_terms_must_cover_every_baseline`, the `test_degrid_refuses_*` guards, and
  `test_degrid_with_a_real_beam_matches_the_in_process_region` (slow; staged, runs with
  `PFB_TEST_BEAM_L=1`). The spec's imager-vs-degrid round trip was replaced by this staged
  real-beam Serve test because of the east-west inconsistency above.

### D56 — The deconv driver reuses its cubes and does its arithmetic in numba

- **Context:** profiling `pfb deconv` on com08 (8 bands × 8748², three baseline-group
  partitions per band, GP frequency prior) put a primal-dual iteration at 47.3 s, of which
  `grad` was 27.9 s against a 15.6 s `hess_dot` round trip. The other ~12 s was the driver:
  `-hess.dot(xtilde - x) / gamma` and `xout += ...` allocate three fresh 4.9 GB cubes per call
  and run four single-threaded numpy passes, and `BandWorkerPool.hess_dot` allocated a fourth.
  A fresh allocation pays first-touch page faults over the whole cube, measured locally at ~3×
  the cost of a parallel numba pass into a reused buffer. The power method (26 s per iteration)
  and the prior's driver-side CG (25 s per iteration) applied the operator through the same
  allocating path.
- **Decision:**
  - `HessTreeRay.dot` and `BandWorkerPool.hess_dot` take `out=`. Loops that consume each
    result before the next call apply the operator through `deconv.pfb.reusing_dot`, which owns
    one buffer and falls back to plain `dot` for operators without `out`. Those loops are the
    gradient closure, the power method, and the prior's driver-side CG in `HessTreeRay.cg`.
  - The cube arithmetic on those paths goes through `utils/inplace` (`copy`, `add`, `scale`,
    `axpby`), which writes into caller-owned buffers in parallel. That includes the result
    copy out of the object store, the gradient, `PrimalDual`'s `xout +=` and copies,
    `pcg_numba`'s copies, and the power method's norm, normalise and copy, which are now one
    pass plus one write.
  - **The gradient closure returns a cube it reuses on the next call.** Both backward solvers
    consume it immediately (`PrimalDual` adds it into `xout`, `ForwardBackward` folds it into
    the step), and `test_grad_is_minus_hess_of_the_gap_over_gamma` pins the reuse.
- **Rationale:** the arithmetic is bandwidth-bound, so the wins are touching each cube fewer
  times, never faulting in fresh pages, and using every core. No algorithm changes.
- **Consequences:** measured locally, 7 bands × 2048² with the prior, 50 primal-dual
  iterations: 894 → 813 ms/iter (cycle 1) and 817 → 744 ms/iter (cycle 2). The driver's share
  of `grad` went from ~130 to ~55 ms. The page-fault cost grows with the cube, so the com08
  gain should be proportionally larger; that is to be measured.
- **The same rule inside the band workers.** `HessianTree.dot` takes `out=` and reuses its FFT
  scratch. The worker's Hessian role returns one persistent image, which Ray copies into the
  object store as the call returns. Only the first `ny` rows of the padded raster can be
  nonzero, so the real FFT runs per axis: the forward `r2c` covers those rows, a `c2c` handles
  the columns, and the inverse `c2r` produces only those rows. That spares ~30% of each
  row-transform stage. The inverse transform writes back into the padded input raster (one
  real buffer, D58), so `_pad_product` rewrites its zero padding every call, and the
  beam, PSF and accumulate passes are fused parallel kernels. Pinned against the full-raster
  numpy convolution by `test_tree_dot_matches_the_full_raster_numpy_form`. Measured: one band
  at com08's size (8748², PSF grid 12250², three partitions, complex `PSFHAT`, 8 threads) went
  3.50 → 2.09 s. Per call at 7 bands × 2048² it went 207 → 119 ms on 2.1 → 3.3 cores.

### D57 — `PrimalDual`'s step uses `nu` as `‖Ψ‖²`, and what limits its convergence

- **Context:** `nu` is the squared frame bound `‖ΨΨᵀ‖`, measured at exactly 4.0 for
  `self,db1,db2,db3` (any `nlevel`), and documented as such since D3. `PrimalDual.setup` set
  `tau = 0.98/(hessnorm/(2γ) + sigma·nu²)`, squaring it again, so at the default σ the primal
  step was 2.5× smaller than the Condat–Vũ bound `τ(L_f/2 + σ‖Ψ‖²) < 1`
  (`L_f = hessnorm/γ`) allows. com08 runs stalled at `eps ~ 6e-4` after 100 iterations.
- **Decision:** `tau = 0.98/(hessnorm/(2γ) + sigma·nu)`. The frozen `primal_dual_numba` keeps
  `nu²`; its equivalence test runs at `nu = 1`, where the two agree.
  `test_steps_use_nu_as_the_squared_frame_bound` pins the bound and that the solution matches
  the old step's.
- **Measured** on the local repro's backward subproblem (7 bands × 2048², same start, scored
  by the objective, not `eps`): F after 50 iterations 4.436 → 4.273; the old step needs ~120
  iterations to get there. At the bound σ also matters: σ/10 and σ/100 reach in 100 iterations
  what the old steps need 400 for; σ/1000 is slower again (the dual cannot follow).
  On com08's own subproblem (8 × 8748², cycle 7, same start F0 = 2.2186e-3) the objective at
  k = 25/50/100 was 2.2111/2.2078/2.2043e-3 for the old step, **2.2062/2.2034/2.2001e-3** at
  the default σ with the corrected τ, 2.2086/2.2042/2.2011e-3 at σ/10 and
  2.2083/2.2049/2.2017e-3 at 2σ: the correction does in 50 iterations what the old step did
  in 100, and the default σ is the best of the four there -- the local optimum (σ/10) does
  not transfer, so the default stands.
- **`eps` cannot compare step sizes.** It is the relative change per iteration, so a smaller τ
  makes it smaller at the same distance from the solution. Compare objectives.
- **What bounds the rate is `M`'s conditioning, and it lives in Fourier space.** On com08
  (band 0) the data part of `M`'s diagonal is ≤ 0.008 (PSF peak × B²) under η = 2e-2, so the
  diagonal is nearly flat, while `‖M‖ = 3.46` comes from `|PSFHAT|` peaking ~110× above its
  mean (short spacings). The GP prior floors `M` at η/`gp_cap` = 2e-3: κ ≈ 1700. Ruled out:
  a per-pixel (diagonal) primal step, which has nothing to equalise, and the strongly convex
  accelerated variant, whose momentum schedule only engages after ~1/(μτ) ≈ 2000
  iterations at these numbers. A Fourier-diagonal step would match the spectrum but does not
  compose with the positivity prox.

### D58 — Where `pfb deconv`'s memory lives, and what grows with the band count

- **Context:** at 8 bands × 8748² (com08) the driver peaked at 141–150 GB, ~29 cubes of 4.9 GB,
  and each band worker held ~24 GB. More imaging bands multiply both: the driver's cubes and
  the per-band image-scale state in the workers. The vis-scale inputs only redistribute.
- **Decision — the driver holds each cube once, and only while it is live:**
  - the `.dt` is opened with `cache=False` (xarray otherwise keeps every variable read alive in
    the tree, four cubes for the run);
  - the gradients are kept wsum-normalised and filled in place from the workers; raw values are
    recovered per band on write. The apparent residual lives from its computation to the write
    (it is only summed and stored), and both are freed while the backward step runs;
  - `PFBSolver` installs the gradient (`xtilde`, the gap, its image under `hess`) for the
    length of one solve, reports `model_change` from `xtilde − γ·update` so the driver needs
    no model copy for eps, and drops the forward step's rhs once consumed;
  - `PrimalDual` holds no copy of the iterate: `x` is the previous iterate at the top of
    each iteration, and the primal step parks it in `xout` for the convergence test;
  - l1 reweighting reads only `Σ_b Ψᵀx_b = Ψᵀ(Σ_b x_b)` (`WaveletDictionaryRay.dot_sum`), so the
    `(nband, nbasis, …)` `L21._outvar` cube is gone;
  - the band-coupled CG is `opt.pcg.cg_inplace`: `pcg_numba`'s iterates in `x`, `r`, `p` plus the
    operator's output, using `‖x − xp‖ = |α|‖p‖`;
  - `MODEL_BEST` is written when a cycle improves on `best_rms`, never held;
  - `PFBSolver` owns the `model`/`update` it is given instead of copying them. **numba's type
    inference keeps the caller frames of a jitclass compile alive for the life of the
    process** (a list of typing errors holds their tracebacks), and jitclasses are never
    cached, so the compile of the driver's band-summed dictionary -- reached from
    `PFBSolver.__init__` through `setup → reset_dual → init_dual` -- pinned the frames of
    `PFBSolver.__init__` and `make_sara`, and with them the caller's two cubes, while the
    solver held copies. Counted from `/proc/self/smaps` mid-solve: 8 → 6 cube-sized mappings.
    Any large array that is a local on the path to a first jitclass call is held for the run;
    find such retention with `gc.get_referrers` on the frames, not with memray's
    high-watermark stacks (which attributed these cubes plausibly but could not say why).
    `core.deconv` also calls `operators.psi.compile_band_dictionary()` before any cube
    exists, so the driver's jitclass compile has nothing large to pin;
  - after each cycle's band writes, and before the FITS rendering, the driver runs
    `gc.collect()` (the written Datasets sit in reference cycles holding per-band
    temporaries and views of the cubes) and, before FITS, drops the solver and every cube.
    Two cubes stay reachable through a closure cell that no gc referrer, frame or thread
    stack reaches; it is not the peak, and the hunt stopped there;
  - `utils.fits.dt2fits` fills its cube one band at a time in the output dtype, accumulates
    the MFS image alongside, and opens the tree with `cache=False`; `save_fits` requires C
    order, so with one correlation the cube is written without a copy (with more, the
    `(corr, band)` transpose is copied once). It held ~3.5 cubes, which made the final
    FITS phase the driver's peak on com08 (~58 GiB anon against ~38 GiB in the solve).
- **Decision — a band worker holds only what its hot loops touch:** the l21 dual in two
  coefficient buffers (`ṽ` lives in the analysis buffer between `dual_begin` and
  `dual_finish`); one padded raster in `HessianTree.dot` (the inverse FFT writes back into
  it); one output image shared by the Hessian and Psi roles; synthesis in place
  (`hdot_inplace`, no coefficient-sized working copy); `DIRTY`/`BDIRTY` read from the store
  once per residual instead of pinned.
- **Consequences:** the local repro (7 × 2048², `hess_norm` pinned) peaks at 5.2 GB in the driver
  against 9.2 GB, and its outputs agree with the old code to 1e-10 at the old τ. On com08,
  with the first half of these changes (through `f4dd8bc`), the driver peaked at 55 GB in the
  backward step against 103 GB, and the workers held 20.5–22 GB against 22.8–24.6 GB. What a
  band worker holds per band at 8748² × 4 bases now: the dual and analysis buffers 4.9 GB,
  BEAM 1.8 GB and |PSFHAT| 1.8 GB over three partitions, Hessian scratch 2.1 GB, two images
  1.2 GB, plus that band's share of the vis-scale inputs (WEIGHT/MASK/UVW, 7.9 GB here). The
  driver's floor is four cubes (model, update and the two gradients, one of them freed
  outside its window) plus ~9 GB of band-summed dictionary state, which does not grow with
  the band count.
- **Option — `--single-precision-dual`** (off by default) stores each band's dual `v` in
  float32, saving half of the dual buffer (1.2 GB per band at 8748² × 4 bases). The analysis
  buffer, the driver's band sum and the update arithmetic stay float64, so only the stored
  dual rounds: on the local repro MODEL moved ~3e-9 relative after two cycles at the same
  speed. It is opt-in because it changes the numerics; the held-vs-driver equivalence test
  runs at 1e-10 for float64 and 1e-6 for float32
  (`test_worker_held_dual_matches_the_driver_held_dual`). The rounding also separates the
  driver's float64 band sum `_vsum` from `Σ_b v_b` — the dual is warm-started for the whole
  run, so unchecked the gap grows (~1e-4 relative after 5000 iterations in a simulation of
  these updates) — so `L21.sync_dual` re-forms `_vsum` from the workers at the start of every
  solve, one band in flight at a time (1.2 GB of object store per band, once per major
  cycle). The option only applies to `sara` with `--opt-backend primal-dual`; elsewhere it
  logs that it is ignored. The driver compiles the wavelet jitclass up front only for `sara`
  (the compile is ~7 s).

### D59 — `degrid --spectral`: flat is deconv's forward model, linear interpolates the chunk ends

- **Context:** a degrid chunk predicts every channel from a model rendered at one frequency,
  so the spectrum is held flat across the chunk. For α = −0.7 over one 53.5 MHz L-band chunk
  that is a ~2% error at 900 MHz at the chunk edges. The beam is held flat too: meerkat-beams
  D19 measured ~0.9% RMS on `I→I` within 1° over a 53.5 MHz chunk. Separately, the MdV-2026
  beam products stop one 13.375 MHz channel short of each receiver band edge, so a band-edge
  chunk raised.
- **History (#385, #387):** the first linear mode expanded about the chunk mean with the
  model's slope image and a chord beam slope (pfb-model-spec `frequency_kinks`,
  `render_model_slope`, `BeamTerm.dmueller`, landmanbester/pfb-model-spec#40). Staying exact
  meant parsing the stored spectrum with sympy to cut chunks at its kinks, which raised on
  any spectrum shape it did not recognise. The ESO137-006 artefacts it was built for turned
  out to be calibration errors, and on a two-scan split linear and flat agreed once
  calibration was matched. It was replaced by the design below.
- **Decision:**
  - **`--spectral flat`** (the default) holds the model *and* the beam at `flat_freq`: the
    `.mds` `freqs` value of the band whose `freq_bounds` hold the chunk's centre. That is the
    band's weighted `freq_out`, where deconv rendered the band and evaluated its beam (D28),
    so over one band's channels flat mode is deconv's own forward model. A chunk centred
    outside every band, or a model without `freq_bounds`, uses the chunk's unweighted mean
    (D39).
  - **`--spectral linear`** predicts the apparent model `B·S` at the chunk's lowest and
    highest channels, each through the existing flat kernel, and interpolates each channel
    linearly between them (`degrid_region`). A one-channel chunk is predicted at its channel.
  - **Chunks follow the model's bands** (`frequency_chunks`, `band_labels`): the axis is cut
    wherever the band holding a channel changes, and each run is split into
    `ceil(n / --channels-per-chunk)` near-equal chunks. Channels outside every band form runs
    of their own, and the driver warns how many there are. A model without `freq_bounds`
    gets fixed blocks from channel 0.
  - **The imager records each band's real channel extent as `freq_bounds`**
    (`core/imager.py`, `band_extent`): the outer channel edges of the blocks assigned to the
    band, not the equal-width edges used to assign them.
  - **`chunk_eval_freqs` is the single source** of the frequencies a chunk evaluates, used
    by the replicas and by the driver's preflight alike.
  - **Every degrid and imager `BeamWizard` uses `freq_extrapolation="scale"`**
    (`utils/beam.BEAM_FREQ_EXTRAPOLATION`; landmanbester/meerkat-beams#42): up to one BDS
    channel past the cube, the edge plane is evaluated with offsets scaled by ν/ν_e. Linear
    chunks evaluate the beam at band-edge channels, which needs it. hci follows in
    ratt-ru/pfb-imaging#358.
  - **The degrid driver checks every beam frequency with the wizards' `check_freqs`**
    before any column is created and before Ray starts, iterating the work items themselves.
    The imager's driver checks every selected channel the same way before Ray starts: a
    piece evaluates its beam at a weighted mean of its own channels, so the channels bound
    it. A beam that cannot cover the data used to fail inside a pass-1 worker.
- **Rationale:**
  - **Flat at the band frequency makes the residual comparable.** With no beam, imaging
    `DATA-MODEL_DATA` then reproduces deconv's `RESIDUAL` to gridder precision, provided no
    chunk straddles two bands (`test_imaged_residual_matches_deconv`, on uneven bands), so
    imaging the difference is a direct check of degrid against deconv's forward model.
    With a beam, time matters as well as frequency. At the default `--integrations-per-chunk`
    degrid's beam is a per-partition rotation average like deconv's (D55), so the imaged
    residual should match deconv's closely. Only shorter chunks resolve the beam's rotation
    and can improve on it.
  - **Why the imager's bounds had to change.** The imager assigns `channels_per_image`
    blocks to the nearest of `ceil(range / (cw · cpi))` equal-width bands. When the bands do
    not divide the channels evenly the equal-width edges fall inside blocks: for 4096
    channels at 300 per image, fixed degrid chunks held 637 channels (15.6%) at a
    neighbouring band's frequency.
  - **Interpolating the chunk ends needs no knowledge of the spectrum's form.** It is exact
    wherever `B·S` is linear across the chunk, and it carries the model's and the beam's
    slope at once, with no slope image and no `M₀·S₁ + M₁·S₀` cross terms, entirely on the
    released flat kernel. The chord is also meerkat-beams D19's most accurate linear fit to
    the beam (1.5e-3 against 9.4e-3 flat on legacy L over 53.5 MHz).
  - **But a tent model is not linear across a band-aligned chunk.** Its knots sit at the
    band frequencies, inside every such chunk, so linear mode's error there is that of the
    chord over a kink, about `|x₍b−1₎ − 2x_b + x₍b+1₎| / 4` at the knot. That can be
    comparable to flat's for a band that stands out from its neighbours. Flat, unlike linear,
    reproduces deconv's band value at the band frequency. Linear wins with chunks narrower
    than a band, and for smooth spectra.
  - The preflight exists because a range error used to surface inside a Serve replica after
    the whole setup had run.
- **Consequences:**
  - **Cost.** Linear mode doubles the renders, the beam evaluations and the gridding passes
    per chunk, and holds two sets of chunk visibilities at once; the interpolation runs in
    place on the second.
  - **Flat output changed.** A chunk used to sit at its unweighted mean; it now sits at its
    band's weighted frequency. A chunk narrower than a band therefore no longer samples the
    spectrum more finely in flat mode. That is linear mode's job.
  - **A `.mds` from an older imager has equal-width `freq_bounds`.** Degrid follows them, so
    with uneven bands it still misassigns the channels near band edges. Re-image to fix.
  - **Measured on real data (ESO137-006, full MeerKAT+ L-band MS, 14 model bands).** Self-cal
    (QuartiCal K+G+A, flags frozen) against the linear prediction (64-channel chunks) instead of
    the flat one cut the median gain step across model-band edges from 0.0164 to 0.0063 (within
    a band: 0.0045 vs 0.0039). The steps that remain sit at RFI-adjacent edges, where the tent
    fit's slopes are poorly constrained (landmanbester/pfb-model-spec#42). Per-band residuals in
    the source region fell by about 7% (1.42e-4 to 1.32e-4; 16% at a band's low edge). **The MFS
    residual is unchanged** (source region 8.27e-5 vs 8.31e-5): the staircase error flips sign
    across each model band and cancels in the band sum, so do not expect linear mode to improve
    an MFS image. Whether linear should become the default, and how coarse its frequency
    sampling can go, are open in #387.
- **Source:** `src/pfb_imaging/utils/degrid.py` (`flat_freq`, `chunk_eval_freqs`,
  `degrid_region`), `src/pfb_imaging/core/degrid.py` (the driver's preflight),
  `src/pfb_imaging/utils/beam.py`, `src/pfb_imaging/core/imager.py`; #385, #387;
  landmanbester/meerkat-beams#41/#42 (D19). Tests in `tests/test_degrid.py`:
  `test_flat_freq*`, `test_degrid_region_flat_holds_the_band_frequency`,
  `test_frequency_chunks*`, `test_band_labels`,
  `test_work_items_follow_the_model_bands_and_shift_by_chan0`,
  `test_degrid_chunks_follow_the_model_bands`,
  `test_chunk_eval_freqs`, `test_degrid_region_linear_is_exact_for_a_linear_spectrum`,
  `test_degrid_region_linear_across_a_kink_beats_flat`,
  `test_degrid_region_linear_beam_matches_per_channel`,
  `test_degrid_region_linear_evaluates_the_beam_at_the_end_channels`,
  `test_degrid_checks_beam_frequencies_before_ray`,
  `test_degrid_flat_checks_only_the_frequencies_it_evaluates`,
  `test_degrid_linear_runs_through_the_driver`, and the slow
  `test_linear_degrid_beats_flat_on_a_tent_model`;
  `tests/test_imager.py::test_one_beam_wizard_is_built_per_baseline_group`,
  `::test_freq_bounds_span_the_bands_own_channels` and
  `::test_imager_checks_beam_frequencies_before_ray_init`.

### D60 — hci-msv4 writes through one actor writer

> **Names (D61):** written while both commands existed. Below, `hci` means the retired dask-ms
> command and `hci-msv4` the MSv4 one, which is now `pfb hci` (`core/hci.py`). Statements
> about what "`hci`" does describe the retired command.

- **Context:** legacy `hci` has every Ray worker write its own `(TIME, FREQ)` slab with
  `to_zarr(region="auto")` into a scaffold, relying on a node-local lock for chunk safety.
  zarr 3 has no `ProcessSynchronizer`, and the lock never spanned nodes (#279, #257 item 4).
  Workers also read visibilities as task inputs. `hci-msv4` must run on MSv4 for long
  observations (breifast) where TIME chunks are long.
- **Decision:** `HciWorker` actors read and image one image per call, prefetching the next item
  on a thread, and return only the image to a single `CubeWriter` actor. The writer assembles
  `(band, time-block)` slabs, so each slab is one set of zarr chunks with exactly one writer, and
  writes each once to integer regions (`core/hci.py`, `hci/actors.py`). No
  synchronizer, no `region="auto"`. The driver kills all actors in its `finally`, on success and
  on failure, and shuts Ray down unless `keep_ray_alive`; it does not `ray.cancel`, because Ray
  rejects `force=True` for actor tasks ("Only `force=False` is allowed for an Actor Task" in
  `ray.cancel`'s docstring), so killing the actor, which fails its pending tasks, is the way out. Worker errors reach the driver as
  `RayTaskError(<OriginalType>)` with a `while imaging <item>` note. A worker is freed when its
  own image call finishes, not when the writer acks the image: Ray runs an actor's calls in
  submission order, so gating on writer acks makes every worker wait behind every earlier
  `add` (head-of-line blocking). Acks drive only the slab accounting that bounds open time
  blocks, with at most `2 x nworkers` outstanding (`_dispatch`). A worker is promised its next
  item (the prefetch) only when the allowed window still holds one for every other idle,
  unpromised worker; otherwise a window narrower than the pool (say one band, four images per
  block, two blocks open, eight workers) hands two items each to half the workers and idles the
  rest (`tests/test_hci_dispatch.py::test_narrow_window_keeps_every_worker_busy`).
- **Rationale:** one writer per chunk removes the need for a lock that does not exist in zarr 3
  and does not cross nodes. Visibilities stay out of the object store (D10, #339), and only
  images travel -- worker to writer as Ray refs, the one deliberate exception to "large arrays
  never travel as task arguments" (architecture §8), because the writer is what assembles the
  slabs. Long TIME chunks (`--images-per-chunk`, default 128) keep chunk counts small.
- **Consequences:**
  - **Memory.** Writer RAM is `max_simul_chunks x nband x images_per_chunk x nstokes x image
    bytes`, the knob for 128 GB nodes (`--max-simul-chunks`, default 2). Workers no longer
    cache beam reprojection maps (they held two float64 `(2, ny*nx)` maps, ~236 MB each at
    3840^2, even on OTF data that missed every time): D69 places the beam with
    `beam_on_grid`, which needs no map.
  - **Writer threads.** "One writer per chunk" means one process: the writer writes a slab as
    one-chunk-tall Y strips on `write_threads` (default 8) threads, each strip owning disjoint
    chunks, which zarr's directory store writes safely without a lock.
  - **gc.** Both actors `gc.collect()` at every method boundary as §8 requires, but first
    `gc.freeze()` the imported stack at the end of `__init__`: it is ~324k tracked objects and a
    full collect costs ~0.5 s, which the single writer paid per `add` -- a serial ceiling of
    ~2.5 images/s whatever `--nworkers`. Frozen, a collect costs ~2.5e-5 s.
  - **Gains.** A partition matches a node when every wanted channel is a gain channel (so channel
    subsets and descending `gain_freq` work), on `FIELD_NAME` and `SCAN_NUMBER` when the term
    records them, then on time overlap. Only the item's region is read from the store (axes by
    name, sorted-unique indices) so nothing of a term stays resident in the process-lifetime
    Multiton. A term sharing no antenna name with the data is refused; antennas absent from it
    are flagged, with a driver warning. The driver runs the same selection and alignment on
    coordinates only (`gains.check_node_grid`) for every node before Ray starts, so a bad term
    fails in seconds rather than in a worker hours in. Gain flags are honoured.
  - **Input noise** (#374, #458). HCI now accepts `--sigma-column SIGMA_SPECTRUM` with
    or without a gain table. The pinned xarray-ms exposes either a stored spectrum or
    broadcast row sigmas under that name (see `docs/msv4_issues.md` issue 8).
  - **Refused before Ray** and before `--overwrite` deletes an existing cube are missing
    columns, `--transfer-model-from`, `nworkers < 1`, `--weight-grid-out` without robustness,
    `--natural-grad` without a PSF twice the image size (its Hessian assumes it), explicit
    measures rephasing or `--target` without python-casacore, and correlations in a non-canonical order.
  - **Behaviour that differs from `hci`, and will show in the side-by-side runs:**
    - Two partitions mapping to one output image raise.
    - `FLAG_ROW` is ignored: xarray-ms reads it only when `FLAG` is absent, so a row flagged only
      through `FLAG_ROW` enters `hci-msv4` images but not `hci`'s, which ORs it in itself
      (`docs/msv4_issues.md` issue 7). Documented, deliberately not worked around.
    - `--integrations-per-image` of -1 or 0 means one image per scan; `hci` refuses values < 1.
    - Antennas are indexed in `antenna_xds` order. `hci` renumbers ANTENNA1/2 to the antennas
      present in the chunk, then indexes the full-table positions and gains with those
      renumbered ids, so on an MS where some antenna has no rows in a partition its rephasing
      and gain application use the wrong antenna; `hci-msv4`'s are correct.
    - The PSF size is the driver's throughout. `hci`'s worker recomputes it with a 128 px floor,
      which no longer matches its scaffold when `--psf-relative-size` x n < 128.
    - `--model-column` and `--l2-reweight-dof` work; in `hci` both die on a broadcast error
      (`(nrow, nchan, ns)` against an `(nrow, nchan)` mask). The l2 variance is per Stokes, and a
      Stokes with an exactly-zero residual keeps its weights. HCI later retired L2 reweighting (#444).
    - `--temp-dir` is dropped and `--check-ants` is removed.
  - **Numerics.** Zero-weight images keep NaN `psf_maj`/`psf_min`/`psf_pa` exactly as `hci`; the
    only deliberate numerical deviation is in `cube_mean`, which excludes unreceived images and
    is 0 where the masked weight sum is 0. `TIME` stays MJD seconds for parity.
    `test_hci_msv4_matches_hci` enforced `atol = 1e-5 * max|hci|` per variable; the agreement
    measured by that test when it was added is at most 2.4e-7 (`cube_mean`, of 2.4; cube 8.5e-8,
    `psf2` 1.2e-7). `test_matches_stokes_image` held one image to `1e-6 x max` against
    `stokes_image`, the legacy side reading its phase centre and antenna positions from MSv2.
    Both went with the dask hci (D61).
  - **Tests.** Every end-to-end `hci-msv4` run is `slow` under D45, as are the equivalence,
    model-column and l2 tests (numba compiles); the fast set has the refusals and the unit tests
    of the gain reader, writer, worker refusals and dispatch loop.
- **Source:** #279, #257, #320 (fix 77978ce); `src/pfb_imaging/core/hci.py` (was `hci_msv4.py`),
  `src/pfb_imaging/hci/actors.py`, `src/pfb_imaging/utils/gains.py`,
  `tests/test_hci_writer.py`, `tests/test_hci_dispatch.py`, `tests/test_gains.py`,
  `tests/test_hci.py::test_hci_refuses_off_grid_gains_before_ray`, `…::test_hci_refusals_before_ray`,
  `…::test_hci_overwrite_keeps_the_cube_when_validation_fails`;
  review of PR #358 (L2 test retired in #444).

### D61 — The dask-ms `hci` was retired, and `hci-msv4` took its name

- **Was:** two high-cadence imagers side by side: the dask-ms/MSv2 `pfb hci` (`core/hci.py`,
  `utils/stokes2im.batch_stokes_image`/`stokes_image`, `misc.construct_mappings`) and its MSv4
  successor `pfb hci-msv4`, run together until they were "shown to agree up to chunking".
- **Evidence that they agree:** on MeerKLASS tile 21 (residuals, 7594 images at 5760^2,
  `--channels-per-bin 256`) the first 1696 images the legacy run finished before the node was
  rebooted matched hci-msv4 with per-image `max|d| / max|cube|` median 2.8e-6, 99th percentile
  4.7e-6, worst 2.8e-4 (one image, at an image corner where `beam_weight` is 7.6e-4); coords and
  attrs equal, scalars to <= 1.7e-6. hci-msv4 ran 3.7x faster there (0.16 vs 0.043 images/s) and
  ~2x on SGRA. The test-MS equivalence tests (D60) passed throughout.
- **Decision:** delete the dask hci outright and give its name to the MSv4 command, with **no
  alias and no deprecation period** -- D43's reasoning for `degrid`: the option surfaces are
  incompatible, so an old recipe fails at parse time instead of silently meaning something
  else. `utils/stokes2vis.py` (the MSv2 imager's, imported by nothing since the MSv4 imager) went
  in the same change, and the `_msv4` suffix was dropped from the survivors:
  `core/hci_msv4.py` -> `core/hci.py`, `utils/stokes2im_msv4.py` -> `utils/stokes2im.py`,
  `utils/stokes2vis_msv4.py` -> `utils/stokes2vis.py`, and their tests.
- **Current layout.** The driver remains in `core/hci.py`. The `hci/` package holds
  `stokes2im.py` for one image, `actors.py` for the reader and slab writer, and `xradio.py`
  for the storage adapter. The former `utils/hci_common.py` responsibilities now live in
  `hci/cube.py`, `hci/beam.py`, `hci/weights.py` and `hci/transients.py`.
- **Current option contract** of `pfb hci` (all from `hci-msv4`): selection by
  `--field-names`/`--spw-names`/`--scan-names`; `--temp-dir` and `--check-ants` gone;
  `--sigma-column` supported since #458, `--transfer-model-from` refused, gain flags honoured,
  `FLAG_ROW` not (D60's list of differences is the full one).
- **Storage order** (#412). The default legacy layout keeps existing consumers' axis names
  and order. `--output-format xradio` writes the breifast-compatible 0.0.2 scaffold directly
  in `(time, frequency, polarization, l, m)` order. The writer maps each slab and each
  flagged-plane read to the store's order. Only small coordinate arrays are materialised
  during scaffolding. See `docs/wiki/image-and-beam-orientation.md` for the native axes.
- **Optional HCI products.** Both are off by default; most runs need only the residual.
  `--dirty` computes and writes the data before any model subtraction as `dirty` in the same
  pass (#414): `A` of `--data-column A-B` (already loaded for the difference), or the
  observed data before subtracting the gain-corrupted `--model-column`. Both images apply the same
  Jones correction and read each input column once. With nothing subtracted it
  is the residual itself, with a warning and no extra gridding. A nonfinite `A` makes `A-B`
  nonfinite, so the residual's mask covers it. The two cubes share their sample mask, imaging
  weights, PSF, beam correction and BEAMS table. Only the main
  cube feeds RMS flagging and the mean. `--weight-grid-out` with `--robustness` writes
  the factor applied by `counts_to_weights` on the padded uv grid (#360). Sampled cells
  carry `1 / D` for a positive Briggs divisor, or 1 when a nonpositive divisor leaves the
  natural weight intact. Empty cells carry 0. At robustness -2, a positive divisor is the density.
  Folding fills only one half of v, so only that half (`ny_pad // 2` rows) is stored.
  Its `(V, U)` coordinates label physical,
  folded u and v (image-and-beam-orientation.md §1). The writer adds one float32 plane per
  dirty image and one half-padded plane per weight grid to its slab estimate.
- **Tests:** the legacy suite's shared-behaviour tests were ported onto the MSv4 command
  (transient injection and its astrometry, rephasing, `--target`, moving targets,
  channels-per-bin invariance, weighting modes, the FITS-header and beam units). The two
  equivalence tests that used the old code as their reference were dropped rather than frozen
  into golden files: the absolute tests (analytic injection, ground-truth sky, gain scaling)
  pin correctness without a reference that could never be regenerated. Not ported, as
  legacy-only: the means-pass `psf2` rechunk regression and D36's ulp-hostile-centre test.
- **What fell out with it:** `misc.construct_mappings`, the last dask-ms reader in `src/`;
  conftest's dask-ms helpers and `collect_ignore`; `tests/test_hci.yml`. dask-ms itself stayed
  declared under `[casacore]` until the dependency follow-up, #395, removed it (D62).
- **Source:** PR #358 (the port and the MeerKLASS comparison), PR #393 (this retirement); D43.

### D62 — zarr-python 3, still writing the v2 format

- **Was:** `zarr<3`, kept only because dask-ms pinned it. Once #395 dropped dask-ms from
  `[casacore]` (meerkat-beams 0.3.0's `[full]` no longer asks for it either), nothing in the
  resolution pinned zarr below 3 except pfb itself.
- **Decision:** require `zarr>=3` (python >= 3.11; the CLI-only install still resolves on 3.10)
  and keep **writing v2** for now. `pfb_imaging/__init__.py` sets two env defaults, `ZARR_ENV`,
  before zarr or fsspec is imported, and applies them directly if either already is:
  `ZARR_DEFAULT_ZARR_FORMAT=2`, and `FSSPEC_FILE_AUTO_MKDIR=true`. `set_envs` forwards both to Ray
  workers. An explicit env var wins (`setdefault`).
- **Why the fsspec setting:** `uri_and_fs` hands out `file://` URIs, and zarr 3 writes those
  through fsspec's local filesystem, which does not create parent directories unless
  `auto_mkdir` is set. Every nested-group write (`to_zarr(group="band####_time####/part####")`)
  then fails with `FileNotFoundError` on the group's metadata file, **in either format**. It
  broke every imager test.
- **Why v2:** both zarr 2 and 3 read it, as does every tool still on zarr 2. Existing stores are
  v2, and appends to them stay v2 regardless. Moving the stores to v3 is its own change, with
  its own reader audit. `tests/test_imager_pass2.py::test_write_partition_reads_back_identically`
  asserts `.zgroup` (not `zarr.json`) on disk.
- **Consequences:** test fixtures standing in for third-party v2 writers must say so
  (`tests/test_gains.py` writes its fake QuartiCal tables with `zarr_format=2`, since QuartiCal
  writes v2). zarr 3 allows numcodecs >= 0.16 (python >= 3.11), whose aarch64 wheels end the
  numcodecs source build on arm. Python 3.10 installs no zarr at all since D70 (every extra
  line is marked off 3.10), so the `zarr<3` line that kept 3.10 off the zarr 3.0.0a5 alpha is
  gone. The `hasattr(..., "config")` guard in `pfb_imaging/__init__.py` that skipped zarr 2
  now only skips a process that has not imported zarr.
- **Source:** PR #395.

### D63 — one `weight_data`, on the (time, baseline) grid

- **Was:** two Stokes kernels in `utils/weighting`. `weight_data` took MSv2 rows
  `(row, chan, corr)` plus a `tbin_idx`/`tbin_counts` row -> time mapping and a jones of
  `(time, ant, chan, dir, corr)`; `weight_data_msv4` took `(time, baseline, chan, corr)`.
  The imager's pass 1 reshaped its MSv4 arrays to rows, built the mapping and a full
  `(ntime, nant, nchan, 1, 2)` identity jones just to call the row kernel.
- **Decision:** one `weight_data(data, weight, flag, jones, ant1, ant2, pol, product, nc,
  wgt_mode)`. Data, weights and flags are `(time, baseline, chan, corr)` as xarray-ms opens
  them, `ant1`/`ant2` are per baseline, and the jones is QuartiCal's native
  `(time, chan, ant, dir, corr)` with `corr` 1 or 2, or `(time, chan, ant, dir, 2, 2)`. Its
  time and channel axes are the data's own, or length one. The output is
  `(stokes, time, baseline, chan)`. `utils/gains.NodeGains.jones` has the same layout, so
  the loader no longer duplicates a scalar gain into two hands.
- **Consequences:** there is no row -> time mapping anywhere: `misc.chunkify_rows` and the
  `time_chunks`/`gain_cholesky` fixtures went with it. Rows still exist downstream of the
  kernel, where they have to: `stokes_vis` drops padded and flagged rows and africanus'
  averaging and ducc take `(row, chan)`. The kernel refuses a jones with other than one
  direction, a time or channel axis that is neither length one nor the data's, and
  correlation axes that are not 1, 2 or 2x2, rather than misreading it. The antenna axis
  is not checked against `ant1`/`ant2`.
- **Source:** `utils/stokes.weight_data`; `tests/test_weight_data.py`, which simulates
  `V_pq = J_p B J_q^H` and checks the kernel returns the Stokes parameters of `B`.

### D64 — The pass-1 beam grid is sized per run, and images past the beam cube are refused

*Amended by D66: the axis now reaches `--max-field-of-view` rather than the image, and the
image checks are split in two. The cell, the cube limit and its margin are unchanged.*

- **Context:** pass 1 evaluated every piece's wizard beam on a fixed 1024² grid over the whole
  beam cube, whatever the image, and placed it on the image grid per piece (#365). Moving the
  placement to pass 2 (D21) left the grid's size and cell as the remaining cost, and the beam
  cube's extent as an unchecked limit.
- **Decision:** the driver sizes one field-centred axis per run
  (`core/imager.field_beam_axis`): it reaches the image pixel farthest from any pointing,
  `--target` offsets included, at the cell `utils/beam.beam_grid` gives,
  `h = sqrt(BEAM_CELL_TOL) · λ_min / D_max` with `BEAM_CELL_TOL = 1e-4` and `D_max` the
  largest dish any of the run's beams describes (`BEAM_DISH_DIAMETER`: 13.5 m for `MM` and
  ungrouped, 15 m for `MPM`/`MPMP`). An image whose bilinear nodes reach past the cube's
  largest centred disk, less two cube pixels, is refused before Ray starts. The disk is read
  from each wizard's `bds.X`/`bds.Y`, and the smallest over the run's cubes binds. *(D66: katbeam
  now shares this axis, rotating coordinates instead of the image.)* katbeam
  keeps its own Nyquist grid over `--max-field-of-view`, because its `ndimage.rotate` makes
  the beam depend on the grid, so katbeam pieces still carry an image-scale beam.
- **Rationale:** the bilinear placement error in the main lobe was measured at
  `(h / (λ_min/D))²` with prefactors 0.92–1.03 per group (`scripts/profiling/beam_cell_study.py`,
  `docs/experiments/beam_time_gradient.md`), and meerkat-beams' own study against its exact
  path finds the same law (landmanbester/meerkat-beams#60). The cross group needs `D = 15 m`:
  with 13.5 m its prefactor is 1.13, because its beam is narrower than `MM`'s. Coverage is a
  different failure: the rotation average turns the field with parallactic angle, so only the
  cube's inscribed disk is covered at every angle, and beyond it the error does not converge
  with the cell (up to 9e-3 measured). A finer cell cannot fix that, so the run refuses
  instead of silently using an edge-extrapolated beam. The margin is there because the
  farthest pixel interpolates from nodes up to one diagonal cell further out, and the cube's
  cubic spline is pulled towards its zero fill within about two cube pixels of its edge. The
  inscribed radius is 1.94° for the MdV-2026 group cubes (`MM`/`MPM`/`MPMP`, ±2° at 0.0625°)
  and 3.94° for the ungrouped L cube (−4..3.94°), so the limits are 1.81° and 3.81°.
- **Consequences:** measured on ESO137-006 (MeerKAT+ L band, 1.8° field, group cubes): a 387²
  grid on the coarse command and 385² on the production one, both at 24.1″ and reaching
  1.28°. Against the fixed 1024², the stored `BEAM` moved by 2.5e-5 (lowest
  band) to 8.3e-5 (highest), rising with frequency because the cell is set by the top one;
  DIRTY and PSF did not move. Together with D21's pass-2 placement, the production command
  went from 9445 s to 4992 s, pass 1 from 5811 s to 1846 s, and per-task peak memory roughly
  halved in both passes (11.0 → 5.3 GB in pass 1, 59 → 27 GB in pass 2). Under
  `--baseline-groups` an image reaching more than 1.81° from its pointing (the farthest
  corner, not the field-of-view radius) cannot use `--beam-model L` until wider group cubes
  exist. The `MPM` group's `beam_imre_ratio` (D46) is now measured over this grid rather than
  the whole cube, so it is not comparable with values from earlier runs.
- **Source:** #365; `src/pfb_imaging/utils/beam.py` (`beam_grid`, `BEAM_CELL_TOL`,
  `BEAM_DISH_DIAMETER`); `src/pfb_imaging/core/imager.py` (`field_beam_axis`);
  `tests/test_beam.py::test_beam_grid_cell_bounds_the_placement_error`,
  `::test_field_beam_axis_reaches_the_requested_distance_unless_the_cube_caps_it`,
  `::test_check_beam_reach_measures_from_each_pointing_and_refuses_past_the_axis`;
  `tests/test_imager.py::test_stokes_vis_wizard_beam_is_placed_on_the_image_pixels`.

### D65 — Pass 2's reductions are predicted from the counts, so the residual is formed in pass 2

- **Context:** the image's effective frequency (D28) is a reduction over every piece's
  imaging wsum, which pass 2 only knew after gridding every partition. With
  `--transfer-model-from` the model could therefore only be rendered after the gridding
  loop, and the residual took a second sweep that read every partition's
  UVW/WEIGHT/MASK back from the `.dt` (12% of pass 2 on ESO137, #365). Splitting the
  imager into two passes exists precisely so that reductions needing a full scan of the
  data are done between them.
- **Decision:** the counts reduction predicts each piece's imaging-weight sum exactly
  (`weighting.piece_imaging_wsum`): the imaging weight is `w_nat / D[cell]`
  (`briggs_denominator`, shared with `counts_to_weights`), so a piece's samples in a cell
  sum to `N[cell] / D[cell]`, plus the natural weight of samples beyond the padded grid,
  which are in neither. The pass-1 scatter sums that off-grid weight directly in float64
  (`wsum_offgrid`) and, under `--double-accum`, accumulates the cells in float64 before
  storing them at `--precision`. Deriving the off-grid term as `wsum_nat − Σ N` instead
  cancelled catastrophically with float32 counts: 1.3e-3 relative error at 2e8 samples on a
  256² grid at robust −2, against 2e-9 recorded directly. The driver reduces every image's `freq_out`
  from these before pass 2, also using them to weight `_concat_pieces` (D28). Pass 2
  renders the model first and `grid_partition(model=…)` grids each partition's residual
  visibilities. Pass 2 recomputes the partition `WSUM` (rtol 1e-4, checked before the
  partition is written) and the image `freq_out` (rtol 1e-6, from a float64 accumulator)
  from its gridded products and raises on a disagreement.
- **Rationale:** the prediction needs one new pass-1 scalar, `wsum_offgrid`, beside the
  `COUNTS_INDEX`/`COUNTS_VALUE` already stored, and the extra sparse read is cheap beside the
  dense grid. Gridding `V − G(B·x)` rather than subtracting `GᵀWG(B·x)` from the dirty image is
  the same number of degrids and grids, minus the read-back, and puts ducc's relative
  `epsilon` on the residual. It also forms the per-visibility residual that per-partition
  diagnostics (`--fits-per-partition`) and robust reweighting (#304) need, and is where a
  complex cross-group beam would enter on the imager side (#408). Deconv's major cycles
  keep the image-space `residual_from_partitions`, since switching them would mean
  reading VIS every cycle; both share `gridder.degrid_apparent`.
- **Consequences:** the frequency-coverage warning for a transferred model fires before
  pass 2. A logic error in the prediction cannot silently move a model's frequency: the
  pass-2 check raises. A pass-2 task with a transferred model holds three extra images
  (the model, `RESIDUAL` and `BRESIDUAL` sums) through its gridding loop rather than after it.
  `freq_out` and `BEAM` follow the imaging basis (D28), so they
  differ slightly from earlier `.dt`s wherever a partition's pieces differ in flagging or
  beam.
  **Amended by D72:** under L2 reweighting the checks compare the weights before tau, which
  the prediction still describes exactly; the model is rendered at the prediction and the
  band records it as `model_freq`.
- **Source:** #365; `src/pfb_imaging/utils/weighting.py` (`briggs_denominator`,
  `piece_imaging_wsum`, `write_group_counts`); `src/pfb_imaging/core/imager.py`
  (`effective_frequency`, `_check_prediction`, `_grid_image`);
  `src/pfb_imaging/operators/gridder.py` (`grid_partition`, `degrid_apparent`);
  `tests/test_weighting.py::test_predicted_imaging_wsum_matches_the_applied_weights`,
  `::test_float32_prediction_holds_with_many_samples_per_cell`;
  `tests/test_imager_pass2.py::test_pass2_residual_matches_the_image_space_residual`;
  `tests/test_imager_transfer.py::test_transferred_truth_nulls_the_residual`.

### D66 — `--max-field-of-view` is a radius that bounds every image, so pass 1 need not know the image

*Built in steps on the #354 branch: the beam bound below, then the counts grid.*

- **Context:** a scratch is only reusable across image settings (#354) if pass 1 does not
  depend on them. After D21/D64 pass 1 still did twice: the beam axis reached the image's
  farthest pixel, and the COUNTS were gridded on the padded image grid. `--max-field-of-view`
  meant three things: a radius to africanus' BDA (`max_lm = deg2rad(max_fov)`), the full
  width of the katbeam grid, and nothing at all to the image.
- **Decision:** `--max-field-of-view` is a radius `R` about the phase centre (the image
  tangent point) and means that everywhere. Set-up refuses, before Ray starts, an image
  whose farthest corner, `--target` offsets included, lies beyond `R`
  (`core/imager.check_image_extent`). Beams are described out to `R` plus the farthest
  field's distance from the tangent point (`pointing_reach`), on the `beam_grid` axis for
  both wizards (`field_beam_axis`) and katbeam. katbeam's rotation average now rotates the
  coordinates of its analytic beam rather than the gridded image (`ndimage.rotate`), which
  is exact on any grid, so its Nyquist grid is gone. The wizard axis is capped one diagonal
  cell inside the cube's limit (D64), and only then can an image within `R` still be refused
  for reaching past the beam (`check_beam_reach`, also before Ray). `--min-padding` (default
  1.7, previously hard-coded) sets the padded uv grid of the counts. Pass 1 grids the counts
  whatever the weighting (natural used to skip them). `--weight-on-image-grid` (the default)
  grids them on the padded image grid as before; `--no-weight-on-image-grid` grids them on
  `counts_grid`: uv cell `1/(min_padding · √2 · R)`, the padded cell of the largest square
  image within `R` (side `√2 R`), reaching one cell past the longest baseline, with an even
  size so cell edges fall on multiples of the cell whatever the extent. The longest
  baseline is the 3D `max |uvw|`, because rephasing (`--phase-dir`, a mosaic barycentre)
  rotates `uvw` before pass 1 grids the counts and `max |uv|` would let the longest spacings
  fall off the grid, keep their natural weight and so be up-weighted under robust weighting
  (`wsum_offgrid` keeps the D65 prediction consistent, so nothing would have failed). The
  `.dt` root records the counts grid as `counts_nx`/`counts_ny`/`counts_cell`.
- **Rationale:** one meaning per option, and the one BDA already used. The image-grid
  default is kept because a counts cell set by `R` is finer than a smaller image's own, so
  its robust weights lean towards natural: the same recipe would give a different image,
  and the main reuse case (changing robustness, later robust L2 reweighting) does not need
  it. A bound checked at
  set-up means a run never fails halfway, which matters more once a scratch can outlive the
  run that wrote it. Measuring beam reach from the tangent point means it does not move
  with the image.
- **Consequences:** the beam axis now reaches 3° (the default) plus the field offset whatever
  the image, capped by the cube: on ESO137-006's group cubes about 543² at 24.1″ out to 1.80°,
  against 385² out to 1.28° under D64, so pass 1 does roughly twice the beam work and stores
  twice the beam per piece. Measured on the production command (com08, 1152 pieces), pass 1
  took 1406 s and 1544 s in two runs against 1285 s, 10–20% of pass 1 and 2–4% of the run;
  set-up, the counts reduction, pass 2 and per-task peaks did not move, the beams are about
  1.6 GB of a 68.9 GB scratch, and DIRTY, PSF, WSUM, BEAM and `freq_out` agree with `main`
  to rounding. An uncapped cube grows more: the ungrouped L cube (3.81°) serves
  the full 3°, 811² against about 195² for a 1° image, some 17× the beam work and storage per
  piece. A smaller `--max-field-of-view` brings either back. katbeam got cheaper, not dearer:
  `ndimage.rotate` erred by 1.3e-3 of the peak on the 26.8″ `beam_grid` cell against a 4.7″
  Nyquist reference, while the coordinate rotation places within 7e-5 there; at R = 3° its
  811² grid costs 0.67 s per correlation, against about 44 s for the 4608² Nyquist grid it
  would otherwise have needed (1.4 GB per worker). It previously covered only `±R/2`, so its
  beam was zero beyond 1.5°. **Images whose half-diagonal exceeds the default 3° are now
  refused** where `--max-field-of-view` used to be ignored with BDA off (a 4.3° square UHF
  image, for instance): raise it. Under `--baseline-groups --beam-model L` the 1.81° group-cube limit is
  below the default `R`, so set-up warns and images reaching further from a pointing are
  refused as before. Gridding the counts under natural weighting costs pass 1 the scatter
  and the sparse store it used to skip. With `--no-weight-on-image-grid` every piece
  scatters into a transient dense grid of `(1.7 · √2 R / cell_N)²` cells (`cell_N` the
  Nyquist cell), whatever the image: at R = 3° and an 8 km baseline at 1.7 GHz about
  11 400², 1 GB in float64 per correlation, and four times that at twice the baseline. That
  transient is the cheap one, since only touched pages cost anything. Each pass-2 task reads
  its group's dense grid and copies it (`counts_to_weights` mutates it), so 2 GB per
  correlation per concurrent task, and the driver's `write_group_counts` holds the
  accumulator plus, with `npix_super > 0`, the box sum. Relative to a 1° image that is about
  18×. `npix_super` and `--filter-counts-level` also act on the finer cells: the same
  `npix_super` is a smaller box in uv, and the filter's median is over a different set of
  occupied cells.
- **Source:** #354; `src/pfb_imaging/core/imager.py` (`pointing_reach`,
  `check_image_extent`, `counts_grid`, `field_beam_axis`, `check_beam_reach`);
  `src/pfb_imaging/utils/stokes2vis.py` (katbeam rotation average);
  `tests/test_beam.py::test_field_beam_axis_reaches_the_requested_distance_unless_the_cube_caps_it`,
  `::test_pointing_reach_adds_the_farthest_field_to_the_radius`,
  `::test_check_image_extent_refuses_an_image_past_the_max_field_of_view`,
  `::test_check_beam_reach_measures_from_each_pointing_and_refuses_past_the_axis`;
  `tests/test_imager_pass2.py::test_counts_grid_cell_and_reach`,
  `::test_weights_on_the_max_fov_grid_match_the_image_grid_of_the_largest_image`;
  `tests/test_imager.py::test_no_weight_on_image_grid_matches_the_image_grid_for_the_largest_image`,
  `::test_imager_refuses_an_image_past_the_max_field_of_view_before_ray`,
  `::test_katbeam_axis_reaches_the_max_field_of_view_and_matches_the_analytic_average`.

### D67 — A scratch is reused when its pass-1 record matches the run

- **Context:** pass 1 is the expensive half of `pfb imager` (on ESO137-006, 647 s of set-up
  reading the MS and 1285 s of pass 1, against 1953 s of pass 2), yet re-imaging at another
  robustness, or against a new `--transfer-model-from` model, re-ran it from the MS. An
  existing `.scratch` was refused without `--overwrite` and deleted with it (#354). D66 made
  pass 1 independent of the image wherever the counts allow.
- **Decision:** pass 1 ends by writing a record into the scratch root attrs (`pass1`, JSON):
  `SCRATCH_SCHEMA`, the canonical pass-1 inputs (`pass1_inputs`: selection, columns,
  chunking, product, precision, averaging, BDA, `--max-field-of-view`, beam model, baseline
  groups, rephasing, `--target`, weighting mode, `--double-accum`,
  `--weight-on-image-grid`, `--flag-column`, `--model-column` and the resolved gain terms
  and revisions), the MS-derived geometry from `scan_ms`, the counts grid, the bands'
  channel extents and the beam axis. Sorting selection names and parsing `--freq-range`
  make equivalent spellings match. The next run compares, before any MS is
  opened: inputs first, then the counts grid its own image settings imply. A match is
  reused; a mismatch is refused, listing every differing field. No record is a mismatch.
  `--rebuild-scratch` runs pass 1 again and replaces the scratch, whether or not it matches.
  `--overwrite` governs only the `.dt`, now refused before anything runs rather than after
  pass 1. The scratch is neither removed nor created until every set-up
  refusal has passed, just before pass 1, so a refused run cannot delete hours of pass 1 or
  leave an empty scratch that blocks the next run.
- **Rationale:** reuse must never be silent about staleness, and must never cost a pass-1
  rerun the user did not ask for, so it is decided from values rather than file times. MS
  contents are not fingerprinted: casacore rewrites table files in place and directory
  mtimes do not track it, so the rule is that rewriting a column in place means
  `--rebuild-scratch`. The package version is recorded but not compared, so a release does not discard
  every cache (a reuse across versions warns); `SCRATCH_SCHEMA` is bumped when what pass 1
  writes changes. A beam model
  passed as an object (tests) cannot be compared and never matches. Automatic beam selection
  has a distinct, case-normalised pass-1 key (#359). Explicit measured bands and
  `auto` also record `BeamWizard.flip_y` as `beam_flip_y` (#449). An older record
  without that field cannot establish the orientation of its rendered `BEAM_SMALL`.
  A per-input check preserves existing scratch for `katbeam` and no-beam runs.
  As with any input edited in place,
  changing the MS receiver metadata requires `--rebuild-scratch`. Under
  `--weight-on-image-grid` (the default, D66) the counts follow the image, so a change of cell
  or field of view rebuilds, while robustness, `--filter-counts-level`, `--npix-super`,
  `--weight-grouping`, `--concat-row`, `--transfer-model-from` and product selection reuse.
- **Consequences:** the record is written last, after consolidation, so an interrupted pass 1
  leaves a scratch that is refused rather than half-reused. The scratch's own flag exists
  because the `.dt` and the scratch share a basename: re-imaging into the same output needs
  `--overwrite`, and when that also rebuilt a mismatched scratch (the first version of this
  decision) the per-field refusal could only fire for a new or deleted `.dt`, so a typo in a
  pass-1 option silently cost a pass-1 rerun. A reuse skips `scan_ms`, the
  baseline-group masks, the wizards and pass 1; the R bound and, for a cube-capped axis, the
  beam reach are still checked against the record before Ray starts. Measured on ESO137-006
  (com08, production command): a full run 1:14:31, a reuse at the same settings 40:18 and a
  reuse at another robustness 41:22. Set-up fell from 648 s to 14 s and pass 1 (1406 s)
  was skipped, the counts reduction and pass 2 (about 300 s and 2000 s) are unchanged, and
  the driver peak fell from 8.2 to 3.4 GB. The reused products equal the full run's (MODEL,
  BEAM, WSUM identical; DIRTY, PSF ≤ 1e-11, RESIDUAL ≤ 6e-11 of the peak). A changed pass-1
  input was refused in 28 s, before the MS was read, with the scratch kept.
- **Source:** #354; `src/pfb_imaging/core/imager.py` (`SCRATCH_SCHEMA`,
  `read_scratch_record`, `record_diffs`, `pass1_inputs`, `image_geometry`, `scan_ms`);
  `tests/test_imager_reuse.py`.

### D68 — The imager shares one core budget and one memory budget between its passes

- **Context:** `--nworkers` and `--nthreads` applied to both passes, but the passes want
  opposite shapes. Pass 1 is many small tasks that mostly read the MS (on ESO137, 51% of a
  task in xarray-ms reads and 32% waiting on their threads), so it wants many tasks with
  few threads. Pass 2 is one task per output image and mostly gridding (74% in ducc), so it
  wants few tasks with many threads. The two options also multiplied: `--nthreads` defaulted
  to half the logical cores *per worker*, so `--nworkers 8` oversubscribed eightfold. With
  `--nworkers` gone, nothing would bound pass 2's memory, which grows with `nband` (~24-34
  GiB per 8748² image here).
- **Decision:** `pfb imager` takes `--ncpu` (the core budget, by default every logical core
  the process may use) and `--mem-limit` (GiB, by default 80% of the memory available at
  start-up), and drops `--nworkers`/`--nthreads`. `deconv`, `degrid` and `hci` keep theirs.
  The defaults honour the process's CPU affinity and any cgroup CPU quota and memory limit
  (`memplan.available_cpus`/`available_memory`): psutil reports the host's, which would
  overcommit a SLURM job, a container or a `taskset` run. Each pass shares the budgets out
  afresh (`utils/memplan.plan_pass`):
  - pass 1 runs `P1_THREADS = 2` threads per task and `ncpu // 2` tasks at once;
  - pass 2 runs as many images at once as the budgets allow (at most one per image, and
    at most `ncpu`), with `ncpu // n` threads each. It was capped at `nband`, which
    serialised time-resolved runs (`--no-concat-row`: nband × ntime images); the cap was
    lifted in the review of PR #424.

  Every task claims its threads as Ray CPUs and its estimated peak RSS as Ray `memory`
  (`.options(num_cpus=..., memory=...)`). The local cluster is started with
  `_memory=budget`, so Ray itself keeps each pass within both budgets, per node. The budgets
  are what the cluster has *free* at the start of the run, and a run with no CPU or memory
  free is refused. No claim exceeds the largest node's CPUs, and a task larger than the
  largest node's memory is refused: Ray would leave it pending forever. Each task caps
  numba's threads at its claim (`set_numba_threads`), since environment variables cannot
  resize numba's pool once it has started. Pass 2 is submitted with its own `runtime_env` (its thread counts), so Ray
  starts fresh workers for it rather than reusing pass 1's. The local cluster runs with Ray's
  `num_workers_soft_limit` at 0 (`init_ray(reap_idle_workers=True)`), so each worker is killed
  about a second after it goes idle. The cluster is never rescaled between the passes.
- **Rationale:** measured on com08 (48 cores, 96 logical; ESO137 production command):

  | | pass 1 | pass 2 |
  |---|---|---|
  | 8 tasks × 8 threads (the old setting) | 1519 s | 1985 s |
  | 48 × 1 | 982 s | |
  | 24 × 2 | 1074 s | |
  | **48 × 2** | **796 s** | |
  | 16 × 3 | | 2246 s |
  | **16 × 6** | | **1789 s** |

  Pass 1 gains from running more tasks at once, and the second thread uses each core's
  hyperthread. ducc's CPU per image is nearly constant in its thread count, so pass 2 wants
  every logical core busy. 16 × 3 left half of them idle and lost.

  Rescaling the cluster between passes would break `keep_ray_alive` (the test sessions)
  and is impossible under `--ray-address`; changing the per-task claim does the same job
  without either problem. A task-level `runtime_env` keeps the job's env and its
  `worker_process_setup_hook` (checked), which is what lets pass 2 start fresh workers.

  The estimates (`pass1_task_bytes`, `pass2_image_bytes`) are computed from shapes alone,
  from terms that follow the allocations alive at each task's peak, with constants
  measured with memray. These are pass 1's loaded bytes (×3.49), one further product
  (complex visibilities and real weights) per output correlation beyond the first, its
  dense counts accumulator (one per output correlation) counted whole, and a 1.6 GiB
  worker baseline; and, for pass 2, which holds one
  partition at a time (PR #423), the larger of its concatenate and PSF-grid phases, with
  ducc's grid at 45 B per PSF pixel, the dense counts grid, 1.07 × the transferred model
  (cached per worker) and a 1.9 GiB baseline. `MARGIN = 1.12` covers every task measured
  (the ESO137 run plus five 2-scan configurations: baseline groups and beam on and off, a
  model or none, three image sizes).
- **Consequences:**
  - Too small a `--mem-limit` is refused before pass 1 if even an empty image cannot fit,
    and before pass 2 against the measured piece sizes. A pass-1 refusal comes before the
    previous scratch is deleted (#354).
  - The per-correlation product term is code-derived, not measured: every memray
    measurement was Stokes I. It matches what `stokes_vis` holds at `weight_data`, where
    the loaded columns, their casts and one product per output correlation are alive.
  - `--mem-limit` is refused with `--ray-address`: the cluster's own memory resource (`ray
    start --memory`) is the budget there.
  - The estimates are bounds, not predictions. The median overestimate is 1.00-1.41 in pass
    2 and 1.16-1.79 in pass 1, where the counts accumulator is counted whole because a task
    touches as much of it as its uv coverage reaches. A pass whose concurrency the memory
    budget caps therefore runs a little below what it could.
  - The constants are tied to the code: a change to what `stokes_vis` or `_grid_image_body`
    holds at its peak must re-measure them (`tests/test_memplan.py` pins the production
    peaks), and #416's sparse counts would shrink the counts terms.
  - Pass-1 tasks heavier than the ones measured (much longer time blocks) are covered only
    by the margin.
  - At one thread per task the outputs are byte-identical to the old options.
  - Idle workers are reaped because no memory claim counts them. Ray's default soft limit
    is `num_cpus`, so it kept pass 1's 48 workers through pass 2 (63 workers < 96). On
    ESO137 they held 359 GB between the passes with nothing running, and the machine
    peaked at 561 GB against a 594 GiB budget. A worker with queued tasks never idles long
    enough to be reaped, so pass 1 does not churn (checked: same distinct workers, same
    time). Under `--ray-address` the cluster's own setting applies.
- **Source:** #399; PR #423 (pass 2 one partition at a time); PR #424 and its review;
  `utils/memplan.py`, `tests/test_memplan.py`; measurements on com08 (ESO137-006),
  2026-11-26/27, and on bob (the raw ESO137 MS, 377 GB RAM), 2026-11-29, where memory
  capped pass 1 at 20 tasks and pass 2 at 6 images and every peak stayed within its
  estimate.

### D69 — hci's wizard is BDS-only and every beam is taken about the image's own pointing

- **Context:** `hci_beam_wizard` attached the output cube to the `BeamWizard`, so the wizard's
  pointing silently defaulted to the cube centre. Two calls relied on that default. The
  transient-injection gain (`beam_gain_for_source`) was attenuated about the cube centre, so
  on OTF data (a new pointing every snapshot) injections came out with a constant gain: 12.9
  mJy instead of 28.5 at a beam gain of 0.36 (#417, measured on MeerKLASS data). The
  rotation-averaged beam's parallactic angles were also taken at the cube centre, wrong
  whenever `radec != radec_new` (#402). Separately, `beam_for_band` never passed the
  `--target` offset to `BeamReprojection`, so the beam stayed centred on the tangent point.
- **Decision:** the hci wizard is BDS-only, as the imager's and degrid's are, so a forgotten
  pointing raises instead of falling back. `beam_gain_for_source` takes the chunk's pointing and
  passes it per call (`get_time_variable_beamgain(pointing_centre=)`,
  landmanbester/meerkat-beams#64). `beam_for_band` evaluates the rotation-averaged beam on the
  BDS grid with `pointing_centre` and `phase_centre` both set to the pointing, then places it
  with `utils/beam.beam_on_image_grid` (meerkat-beams `beam_on_grid`), the imager's placement,
  with the `--target` offset. `BeamReprojection`, its per-worker cache and the `reproject`
  dependency are deleted.
- **Rationale:** a default pointing is the failure. Every hci image knows its pointing, so the
  wizard should not guess one. A per-call argument also beats `set_pointing_centre`, which
  mutates the wizard and logs at INFO every time. `phase_centre` must be the pointing too: on
  a wizard that still had an image attached, passing only `pointing_centre` would map the grid
  from the cube centre to the pointing, and the placement would then map it again. One
  placement function for both front-ends means one place where orientation has to be right
  (D19), and it handles the offset `BeamReprojection` dropped.
- **Consequences:**
  - The placement interpolates bilinearly on the BDS's own grid, as `BeamReprojection` did,
    so accuracy is unchanged: about 0.3% of the beam 0.4 deg out on the L cube at its native
    step (meerkat-beams #60's `(h / (lambda/D))^2`).
  - Smoke run on the test MS (`--beam-model L`, a steady source injected 0.4 deg off the
    pointing). The `beam_weight` peak landed on the pointing pixel centred, rephased by
    (0.25, -0.15) deg, and rephased with a (-0.1, 0.05) deg `--target`. Per channel,
    `cube / (S B^2 / (B^2 + eta))` was 1.0015-1.0038 centred, 1.0012-1.0043 rephased and
    0.9999-1.0008 with the `--target`.
  - Those numbers need meerkat-beams `193dddb`, which applies the interim `flip_y` in
    `get_source_coordinates` as well as in the renders (landmanbester/meerkat-beams#64).
    Before it the injection gain sampled the unflipped pattern and the centred case was
    0.986-1.036: the time-mean point gain and the exact rotation average differed by 3%
    at 1300 MHz 0.4 deg out (image-and-beam-orientation.md §7).
  - degrid already passed `pointing_centre` to a BDS-only wizard and keeps
    `check_tangent_point`. #402 suggested the beam's `phase_centre=` would let degrid drop
    it, but the guard is about the w-phase (D21): predicting a model on another tangent
    point needs per-row rephasing, which degrid does not do.
- **Source:** `src/pfb_imaging/hci/beam.py` (`hci_beam_wizard`,
  `beam_gain_for_source`, `beam_for_band`), `src/pfb_imaging/hci/stokes2im.py`
  (`image_item`), `src/pfb_imaging/utils/beam.py` (`beam_on_image_grid`);
  `tests/test_hci_common.py::test_beam_for_band_places_the_beam_about_pointing_and_target`,
  `::test_hci_wizard_has_no_default_pointing`, `::test_injection_gain_follows_the_snapshot_pointing`,
  `::test_beam_for_band_stokes_order`; #402, #417, landmanbester/meerkat-beams#64.

### D70 — Two extras, and Python 3.10 gets the lightweight install only

- **Context:** pfb had four extras: `full`, `casacore`, `x86` (tbb) and `all` (the other three
  plus `meerkat-beams[full]`). Two defects hid in the split:
  - `full` took bare meerkat-beams, so a `[full]`-only install had no gdown and
    `BeamWizard(band=...)` could not download a beam cube that was not already staged;
  - `requires-python` was `>=3.10, <3.14`, but only some `full` requirements were marked off
    3.10. A 3.10 `[full]` install got ray, ducc0 and jax but not meerkat-beams, xarray-ms or
    arcae, so some commands imported, ran natively and failed part-way.
  hip-cargo 0.5.0's template has one `full` extra, a lightweight-only 3.10, and CI on 3.11 and
  3.14 plus one arm64 job (#404).
- **Decision:** two extras. `full` takes tbb under its `platform_machine == 'x86_64'` marker and
  `meerkat-beams[full]`; `casacore` stays separate. `requires-python = ">=3.10"`, with no upper
  cap, and every requirement in either extra carries `python_version >= '3.11'`.
- **Rationale:**
  - `x86` added nothing the marker did not already do.
  - `casacore` has to stay optional: python-casacore has no aarch64 release, and only explicit measures rephasing and the target options below need it. Auto can use
    katpoint without casacore (#280).
  - Packaging has no per-extra `requires-python`: PEP 508 markers apply to single
    requirements. So the marker goes on every line. A single-marker inner extra
    (`full = ["pfb-imaging[full-deps] ; ..."]`) was rejected: it shows users a third extra,
    and installing it directly on 3.10 still gives the partial stack.
  - The cap protected no one, because a full install that cannot run falls back to the
    container. All it did was stop stimela users on 3.14 from installing the lightweight CLI.
- **Consequences:**
  - Installs are `pfb-imaging[full]`, or `[full,casacore]` on x86_64. The image follows CI's
    legs: amd64 installs both, arm64 `full` only. An arm64 image with casacore was tried and
    is broken: python-casacore's source build links Debian's `libcasa_python3`, built for
    Debian's Python 3.13 (`libboost_python313`, `libpython3.13`), so in the image's 3.14
    `import casacore.tables` segfaults. Measured on a DGX Spark, image `08f9560`. On arm64 the
    casacore options therefore fail with the pre-flight's message, even in the container.
    CI runs `Tests (3.11)` and `Tests (3.14)` on x86_64 with both, `Tests (3.14, arm64)` with
    `full` only (which also keeps the casacore-free boundary tested), and
    `Lightweight install (3.10)`.
  - On 3.10, `pip install "pfb-imaging[full,casacore]"` installs exactly the lightweight set.
  - The options that need casacore declare it in their cab metadata
    (`StimelaMeta(metadata={"requires_extra": "casacore"})`, landmanbester/hip-cargo#132):
    `hci`'s `--target`. hip-cargo's
    pre-flight checks the extra before any work when such an option is set, so
    `--backend auto` falls back to the container and `--backend native` stops with a message
    naming the extra. `imager`'s `--target` declares nothing, because a coordinate target is an
    offset and needs no casacore.
  - What the metadata cannot see is still checked inside the core call, before Ray starts,
    and raises an `ImportError` naming the extra: a named `imager --target`, and explicit
    measures rephasing. Being inside the core call, it is an error, not a
    container fallback.
  - Requirements added to an extra must carry the marker.
- **Source:** `pyproject.toml` (`[project.optional-dependencies]`),
  `tests/test_extras.py::test_no_extra_installs_anything_on_python_310`,
  `tests/test_optional_extras.py::test_options_declare_the_casacore_extra`,
  `tests/test_imager.py::test_rephasing_without_casacore_names_the_extra_before_ray`,
  `src/pfb_imaging/cli/imager.py`, `src/pfb_imaging/cli/hci.py`,
  `src/pfb_imaging/core/imager.py`, `src/pfb_imaging/core/hci.py`, `.github/workflows/ci.yml`;
  #404, #280, landmanbester/hip-cargo#132, landmanbester/hip-cargo#141.

### D71 — Robust weighting counts samples by default, and the weight sums are a switch

- **Context:** the Briggs density of a uv cell was the sum of its samples' natural weights,
  stored as `COUNTS` although it was not a count. Weights were summed because counting the
  visibilities left after BDA made robust images drastically more natural: BDA leaves fewer
  samples at short spacings. L2 reweighting (#432) multiplies the natural weights by a
  per-visibility factor in pass 2. A density built from the weights would then either be stale
  or need recomputing after the factor, which needs a pass to compute the factor before the
  counts reduction.
- **Decision:** pass 1 records two quantities per cell in one scatter at the averaged uv
  positions. The **counts** are the unflagged raw samples behind each averaged visibility,
  carried through channel averaging and BDA. The **weight sums** are the natural weights. Both
  are stored on one sparse index: `COUNTS_INDEX` (cells only), `COUNTS_VALUE` (int64) and
  `WSUM_VALUE` `(corr, counts_cell)`. `--weight-density {counts,weights}` (default `counts`)
  picks the **density** in the counts reduction, which writes `DENSITY (plane, u, v)`: one plane
  for the counts, shared by every correlation, and one per correlation for the weight sums.
  africanus' averagers return the count as `counts` and take it back in, so channel
  averaging chains into BDA (ratt-ru/codex-africanus#364, ratt-ru/codex-africanus#367). A
  fully flagged output bin counts all its inputs, as the other outputs do, and pass 1 zeroes
  it with the mask. This replaced `averaged_sample_counts`, which averaged an all-ones
  `weight_spectrum` with the same flags in a second averager call.
- **Rationale:**
  - Counts taken before averaging are unchanged by channel averaging and BDA, which fixes the
    problem the weight sums were introduced for.
  - The counts depend only on the flags, so the density is fixed for the life of a scratch, and
    a reweighting of the natural weights never touches it. L2 reweighting therefore needs no
    extra pass.
  - Scattering at the averaged positions, not the raw ones, has four consequences:
    - no averaged sample lands in a cell that received no raw sample, where `counts_to_weights`
      would leave it at its natural weight (a large outlier under uniform weighting);
    - the scatter runs over the averaged arrays, not the larger raw ones;
    - `--weight-density weights` keeps the imaging weights of before this decision;
    - the D65 prediction stays exact.
  - Raw positions would also shift by many cells under `--chan-average`: 16 × 208 kHz at 8 km
    spans about 88λ, against a cell of about 5.6λ.
  - The density is chosen in pass 2 so one scratch serves both (as D66 does for natural and
    robust weighting).
  - `briggs_denominator` is unchanged: `ssq ∝ Σd/Σd²` makes `ssq·d` independent of the
    density's scale.
- **Consequences:**
  - Uniform and Briggs weighting change meaning under the default. In the uniform limit a
    cell's total imaging weight is the mean natural weight of its samples rather than 1, so
    noisier cells get less. Every robust image changes at the same robustness, including the
    robustness-0 test session fixture (`conftest.GT_IMAGER_KW`).
  - `--weight-density weights` restores the previous imaging weights. The predicted
    `freq_out` sums the same terms in a different order, so it can differ at rounding level.
  - At constant raw weight the two densities give the same image: the imaging weights agree
    exactly for robustness above -2, and differ only by that constant at uniform. The test MS
    has constant weights and is imaged without averaging, so **no end-to-end test can see the
    change of default**. Imaged at robustness 0 on it, `WEIGHT` and `DIRTY` are byte-identical
    to `main` under either density, and `PSF` differs by 3e-15 of its peak, as `main` differs
    from itself between runs (ducc's threaded accumulation). The difference is pinned by the
    unit tests instead.
  - Natural weighting is unaffected.
  - `pfb hci` still builds its density from the weight sums and has no switch, so at the same
    robustness `hci` and `imager` weight differently (a TODO at `stokes2im`'s
    `_compute_counts` call).
  - The counts include unflagged samples with zero weight, because they depend on the flags
    alone. Weights zeroed without a flag therefore still enter the density, and through `ssq`
    and the `filter_extreme_counts` median the weighting of every other cell.
  - `SCRATCH_SCHEMA` 2, so older scratches are refused.
  - The band nodes carry a `weight_density` attr under robust weighting.
  - `COUNTS_VALUE` is an exception to D27.
  - Pass 1 holds a dense int32 counts plane beside the weight-sum accumulators (0.9 GB at the
    14872² production grid) and 16 bytes per visibility for the carried counts. With averaging
    on, it makes one extra single-correlation, weights-only averaging call per averager.
    `memplan.pass1_task_bytes` counts both; this is code-derived and has not been re-measured
    with memray in production.
  - Pass 2 holds one density plane under the default (`pass2_image_bytes(counts_planes=)`).
  - `scripts/compare_wsclean.py` runs pfb with `--weight-density weights`, because wsclean's
    density sums the weights.
- **Source:** #432, ratt-ru/codex-africanus#364; `src/pfb_imaging/utils/weighting.py`
  (`_accumulate_counts`, `compute_sparse_counts`, `write_group_counts`, `counts_to_weights`),
  `src/pfb_imaging/utils/stokes2vis.py` (`stokes_vis`),
  `src/pfb_imaging/core/imager.py`, `src/pfb_imaging/utils/memplan.py`;
  `tests/test_weighting.py::test_counts_and_weight_sums_agree_at_constant_weight`,
  `::test_compute_sparse_counts_equals_the_dense_grid_made_sparse`,
  `::test_predicted_imaging_wsum_matches_the_applied_weights`,
  `tests/test_stokes2vis.py::test_averager_counts_conserve_the_raw_samples_through_both_averagers`.

### D72 — L2 reweighting: a Student-t factor per visibility, against the weights the model was fitted with

- **Context:** the robust (L2) reweighting the retired `grid` worker did was lost with it
  (#304, #432). Pass 2 already forms each partition's residual visibilities under
  `--transfer-model-from` (D65), and since D71 the density of robust weighting does not
  depend on the weights, so a reweighting can happen inside pass 2 with no extra pass and no
  change to the counts. A deconvolution under robust weighting tapers the over-sampled short
  spacings and so under-fits them: the residual there holds sky the model does not have.
- **Decision:** `--l2-reweight-dof ν` (requires `--transfer-model-from`, refused before Ray
  otherwise) multiplies each visibility's imaging weight by
  `τ = (ν + 2) / (ν + |r|² w_fit) / g_ν`, per Stokes, before anything is gridded, so DIRTY,
  PSF, RESIDUAL, WSUM and the stored WEIGHT all carry it and deconv needs no change.
  - `r` is the residual against the transferred model, from the scratch's natural weights
    and data, never a previous run's: the factor is not cumulative.
  - `w_fit = D_min / (D · NOISE_SIGMA²)` scales the propagated precision by the fit taper. `D` is the Briggs
    divisor of the sample's uv cell, rebuilt on this run's counts grid with the robustness
    and density type the `.mds` records (`weighting`, `robustness`, `weight_density`;
    landmanbester/pfb-model-spec#57). `deconv` writes them from the `.dt`'s band attrs
    (`core/deconv.fit_weighting`): no `robustness` is natural weighting, and a robust `.dt`
    without `weight_density` predates #436, so its density was the weight sums. `D_min` is the smallest divisor over the occupied cells
    (`weighting.briggs_floor`), so the sparsest cells keep their natural weight and the
    correction is the fit's taper relative to them. Below robustness 0, `D` itself is well
    above 1 even on a cell with one sample (about 28 at robustness -1 in the tests), and
    unnormalised it would switch off outlier detection on the long baselines.
  - Missing fields follow the legacy rules: a recorded robustness with no `weighting` is
    Briggs, and Briggs with no `weight_density` summed the weights, as every imager before
    #436 did.
  - A model fitted with natural weights (or robustness > 2) uses `w_fit = 1 / NOISE_SIGMA²`. A `.mds`
    that does not record its weighting (an older one, or `model2comps`' WSClean model) does
    the same, with a warning; it is not refused. An unknown `weighting` value is refused.
  - Where the fit taper comes from: the same Briggs divisor lookup as this run's imaging
    weights when the run uses the fit's robustness and density type; this run's density grid with the fit's robustness
    when only the density type matches; otherwise a second density grid, reduced by the
    driver from the same pass-1 counts into the scratch's `l2fit/` groups
    (`write_group_counts(prefix="l2fit")`). A naturally weighted run against a robust fit
    therefore runs the counts reduction it otherwise skips. Every other setting of the
    density (grid size, `--filter-counts-level`, `--npix-super`, grouping) is this run's,
    on the assumption that it matches the run that fitted the model, as in a self-cal loop.
  - `NOISE_SIGMA` is the per-component thermal standard deviation of the averaged Stokes
    sample. The MS weights are inverse complex noise powers. With unit gains and independent
    circular noise in XX and YY, each component of Stokes I has variance
    `v = (1/w_xx + 1/w_yy)/8`. The same propagation applies to each sum or difference
    of two correlations. For DI gain correction, let `c_k` be the complex response of
    a Stokes component to a unit perturbation of observed correlation `k` after applying
    the inverse Jones pair. Its real and imaginary components each have variance
    `0.5 sum_k |c_k|² / w_k`. A missing input weight with a nonzero coefficient gives
    infinite uncertainty. Flagged or singular antenna solutions flag their baselines.
    `tests/test_stokes2im.py::test_calibrated_residual_and_noise_from_a_real_gain_table`
    checks all four Stokes against an independent matrix calculation, including diagonal
    Jones with minvar weighting. Radiomesh uses the same calibrated Stokes visibility
    estimator in L2 and minvar. For an average with the imager's actual weights `a_i`,
    including any inner uv taper, propagate
    `sum(a_i² v_i) / sum(a_i)²` through channel averaging and BDA by averaging the companion
    `a_i v_i` alongside each visibility with the same weights. Neither the chosen Stokes imaging weights nor the Briggs density
    changes. Before tapering, `|r|² / NOISE_SIGMA² ~ χ²₂` for a pure thermal residual.
    New scratches store the standard deviation even for a plain run so they can serve later L2 runs.
    Rebuilding a schema-2 scratch supplies the propagated uncertainty for L2. A scratch
    written before #419 also lacks the flag-selection record and needs a one-time rebuild.
    `g_ν = E[(ν + 2) / (ν + y)]`, `y ~ χ²₂`, is `τ`'s Gaussian mean
    (`l2reweight.gauss_mean_tau`; 1.062 at ν = 5), so `τ` averages 1 over clean data and
    reaches at most `(ν + 2) / (ν g_ν)` (1.32 at ν = 5). Without `--weight-column` or
    `--sigma-column` the natural weights are all 1, and the imager warns.
  - Masked samples, zero fit weights, and exact-zero or non-finite residuals keep their
    weights.
- **Rationale:**
  - **Only the fit's taper is protected.** L2 should not down-weight flux the model lacks
    because the imaging weights tapered it away. Measuring each residual against the weight
    it was fitted with does exactly that, and nothing more: flux the model lacks because the
    deconvolution was incomplete is still down-weighted, and so is anything else the model
    cannot explain. True outliers on the tapered scales are down-weighted more slowly (a 30×
    outlier on a 1% taper keeps about 0.3 of its weight at ν = 5); that is accepted.
  - **Why the median noise scale per baseline-length bin was dropped.** The first merged-for-
    review version (#438, fd68b8f) took `s_b = median(|r|² w_nat) / (2 ln 2)` over
    equal-count baseline-length bins, a discretised form of resolve's `α(|b|)` (Arras et al.
    2021, arXiv:2008.11435, eq. 6), which itself replaced a Student-t EM fixed point that
    breaks down when RFI fills `2/(ν + 2)` of a bin. On real MeerKAT data (a bright extended
    source, robust 0, #438 review) it down-weighted about 95% of the visibilities below
    300 λ in every band and scan: their residual was sky the deconvolution had tapered, not
    RFI, and it rose too steeply inside the shortest bin for that bin's median to absorb it.
    Bins and the taper correction also cancel: dividing by a bin's own median removes any
    taper that is roughly constant across the bin. The bins, `UVLEN_HIST`, image-mode
    pooling and their options (`--l2-nbins`, `--l2-scale-per`, `--l2-piece-stride`) went with it.
  - **The cost of having no scale:** miscalibrated natural weights shift every `τ`, so the
    reweighting is only as good as the weights. On pure noise, the most tapered samples have
    `x` well below χ²₂, so their τ rises towards 1.32 at ν = 5: the reweighting gives
    the densely sampled cells back some of the weight the robust weighting took.
  - Per Stokes, as the old `grid` worker and `hci` did; a joint factor from the summed
    Stokes would let noise-dominated Q/U/V dilute it.
- **Consequences:**
  - The counts never see τ (D71): a down-weighted sample still counts towards the density.
  - The model is rendered at the prediction (D65), before τ exists. The band records it as
    `model_freq`; each partition's `freq_out` is D28's plus the shift τ causes to the
    channel-weighted frequency of its imaging weights, and the band reduces those. With
    τ ≡ 1 everything reduces to a run without L2. The D65 checks run on the weights before τ.
    A partition's `BEAM` stays on its pieces' weights before τ; the band's `BEAM` and
    `freq_out` are reduced with the reweighted wsums (D28 amended).
  - With ν = 5 and calibrated weights, about 1.7% of purely Gaussian samples fall below
    τ = 0.5 (`x > 8.2`): the Student-t's own tails.
  - Each partition stores the attr `l2_down`, the fraction of its reweighted samples below
    τ = 0.5. The band attrs record `l2_reweight_dof`, `l2_fit_weighting` (`natural`,
    `briggs` or `unknown`) and, under a Briggs fit, `l2_fit_robustness` and `l2_fit_density`.
  - `grid_partition` grids each Stokes' residual first, then DIRTY and the PSF; without L2
    the products are bitwise unchanged. Under L2 it keeps the natural weights beside the
    imaging weights, and a third weight-sized array when the fit's weights are rebuilt from a
    density grid. Memory estimates are a follow-up.
  - `hip-cargo>=0.5.0`, so the lock has one hip-cargo for every Python.
  - HCI retired its residual-based reweighting (#444). A real transient can have a large residual.
- **Source:** #432, #304, #438; landmanbester/pfb-model-spec#57;
  `src/pfb_imaging/utils/l2reweight.py`, `src/pfb_imaging/core/deconv.py` (`fit_weighting`),
  `src/pfb_imaging/utils/weighting.py`
  (`briggs_floor`, `write_group_counts`), `src/pfb_imaging/operators/gridder.py`
  (`grid_partition`), `src/pfb_imaging/core/imager.py` (`_grid_image_body`, the `l2fit`
  groups); `tests/test_l2reweight.py`,
  `tests/test_imager_pass2.py::test_l2_measures_the_residuals_against_the_fit_weights`,
  `::test_l2_reweighted_residual_matches_the_image_space_residual`,
  `::test_l2_reweights_each_stokes_and_the_psf_sees_it`,
  `tests/test_imager_transfer.py::test_l2_reweighting_suppresses_corrupted_visibilities`,
  `::test_l2_reads_the_fit_weighting_before_ray`, `::test_l2_refusals_before_ray`,
  `tests/test_deconv.py::test_fit_weighting_reads_the_band_attrs`.

### D73 — AIRI is a regulariser inside the backward solve, calibrated from the Hessian norm

- **Context:** #174 (Tariq Blecher, with a forward-backward design by Yassine Mhiri on the
  `airi` branch) added an `airi` driver that applied a shelf of AIRI denoisers once to
  `x̃ = model + γ·update`. Its noise heuristic was `rms(residual)/sqrt(2·hessnorm)`. It ran
  torch through onnx2torch, and it denoised the band mean and copied the result to every band.
  A single denoise of `x̃` drops the Hessian metric that makes the backward step
  preconditioned. Since #269, `pfb deconv` composes `PFBSolver(hess, forward, backward, prox)`
  from presets, and `ForwardBackward` with an `IdentityPsi` regulariser reduces to
  `x = prox(x − τ∇(x))`.
- **Decision:**
  - AIRI is a `Regulariser`, `prox.airi.AIRI`, whose `prox` is the denoiser. `make_airi`
    pairs it with `ForwardBackward(acceleration=False, step_factor=1)`, so the denoiser is
    the prox of an FB solve of `min_x ½γ⁻¹‖x − x̃‖²_H + R(x)`.
  - Each band steps `γ/hessnorm_b`, from a per-band power method that `PFBSolver` runs for a
    calibrating regulariser, unless a frequency prior couples the bands.
  - Each band is denoised with its own noise level, denoiser and scale.
  - Its strength comes from an optional regulariser hook, `calibrate(x̃, hessnorm, step)`,
    which `PFBSolver.backward` calls before each solve. The noise level is BASP's heuristic
    `1/sqrt(2·L_b)` scaled by `NOISE_SCALE = 0.25`:
    `σ_b = rmsfactor·0.25·sqrt(step_b / (2·hessnorm_b·wsum))`, where `wsum` is the total
    weight sum that normalises the Hessian, so `L_b = hessnorm_b·wsum` is band `b`'s Lipschitz
    constant with whitened visibilities. `step_b` is band `b`'s FB step in units of
    `γ/hessnorm_b`, which is 1 under `make_airi`. The driver's λ is ignored.
  - The denoisers run under onnxruntime, which is in the `full` extra.
- **Rationale:**
  - The regulariser seam needs no new driver, and the forward step, exact residual, mop,
    `.mds` writing and resume all come for free. Only the prox changes, which is what AIRI is.
  - The denoiser has to remove the noise left in the solve's fixed point, which is set by the
    operator, not by the data. BASP's heuristic is the noise of the least-squares image of a
    perfectly conditioned operator with norm `L_b`. Tested on a synthetic MeerKAT-like
    observation (the 1 h test MS with a radio galaxy, ring, faint halo and 40 point sources
    added, 2 bands of 4 channels, natural weights, 512², 12 major cycles, the BASP
    `v1_airi_astro-based_oaid` shelf), with residuals compared against the noise-only dirty
    image:

    | σ_b | residual rms / noise rms | model flux / truth |
    |---|---|---|
    | `γ·mad_rms(update_b)` (first design) | about 100× the per-step noise; with an ℓ1 stand-in shelf the model stayed zero | — |
    | `τ_b·mad_rms(residual_b)` | 0.30, 0.30 | 3.2, 4.7 |
    | `τ_b·rms(noise dirty_b)`, the noise one gradient step adds | 0.32, 0.36 | 3.3, 3.9 |
    | `1/sqrt(2·L_b)` | 1.71, 2.00 | 0.90, 0.74 |
    | `0.5/sqrt(2·L_b)` | 1.36, 1.19 | 1.03, 0.84 |
    | `0.25/sqrt(2·L_b)` | 1.05, 1.04 | 1.37, 0.92 |
    | SARA at `rmsfactor 1`, 15 cycles | 2.06, 1.25 | 0.85, 0.82 |

    The per-step noise is smaller than the heuristic by `sqrt(L_b/psf_peak_b)`, 32× on this
    sparse coverage, and a denoiser at that level fits the noise. A residual-based σ is worse:
    it is 13× the noise while sidelobes dominate the first residual and falls as the model
    absorbs noise, which lowers σ further. `0.25` puts `rmsfactor 1` at noise-like residuals
    here; band 0's flux overshoot suggests the knee is near 0.3.
  - A shared step `1/L` would give band `b` only `h_b/L` of a step, and the solve would land
    at noise `σ_b·sqrt(L/h_b)`: low-weight bands over-regularised (found in review of #468).
  - At step `1/L_b` and `H_b ≈ hessnorm_b·I` the first FB iteration is one denoise of `x̃`
    at exactly σ_b. A learned denoiser acts like an MMSE denoiser at a fixed σ, not a prox,
    so at the default step 2 it would be fed about twice the noise it is told to remove.
    The `sqrt(step)` factor keeps the fixed point at other steps for a true prox. The
    derivation is in `deconv-primer.md`.
  - FISTA momentum on a denoiser that is not an exact prox can diverge.
  - onnxruntime takes and returns numpy, has wheels for every CI leg (x86_64 and aarch64,
    cp311–cp314) and needs only flatbuffers, protobuf and packaging. torch with onnx2torch is
    a much heavier stack for the same inference. It went into `full` rather than a new extra
    because a separate extra would need its own pre-flight declaration, Docker build
    argument and CI install flag for one wheel of about 17 MB.
- **Consequences:**
  - `PFBSolver` refuses a calibrating regulariser on a backward solver without a gradient
    step (`step_factor`), so `PrimalDual` cannot run AIRI.
  - AIRI always runs the per-band power method; a cached or user `--hess-norm` is not used.
    `solver.hess_norm` stays `1.05·max_b hessnorm_b`, the meaning the driver's cache expects.
  - With `--gp-length-scale` all bands share the largest norm, and the preset warns that
    low-weight bands then get the highest-weight band's noise level.
  - `--opt-backend`, `--acceleration`, l1 reweighting and the SARA dictionary options do
    nothing under `airi`. The preset warns about the ones a user is likely to set.
  - The heuristic assumes natural weights (`1/σ²` per visibility). Other imaging weights
    change the noise for the same `wsum`, and `rmsfactor` has to absorb the difference.
  - GPU inference needs `onnxruntime-gpu[cuda,cudnn]` installed in place of `onnxruntime`.
    Both provide the same module. Version 1.32 has CUDA 13 wheels for aarch64 too. On the
    DGX Spark (GB10) one 512² DnCNN denoise takes 59 ms against 446 ms on 16 CPU threads.
    `--airi-device cuda` calls `onnxruntime.preload_dlls()`, asks for NHWC convolutions
    (`prox.airi.CUDA_OPTIONS`, 47 ms per denoise, a backward iteration 106 ms against 130 ms)
    and retries with the defaults if the build refuses them, and warns when a session falls
    back to the CPU. The `[full]` pre-flight still wants the `onnxruntime` distribution
    (landmanbester/hip-cargo#180).
  - The shelf is trained on white noise, while the noise in the backward solve is shaped by
    the PSF. `NOISE_SCALE` and `rmsfactor` absorb the mismatch.
  - In the container, the shelf's networks are visible only when they sit under the CSV's
    directory, which is the directory that gets mounted. Relative paths in the CSV resolve
    against it.
- **Source:** `src/pfb_imaging/prox/airi.py`, `src/pfb_imaging/deconv/presets.py`
  (`make_airi`), `src/pfb_imaging/deconv/pfb.py` (`PFBSolver`),
  `src/pfb_imaging/opt/power_method.py` (`band_power_method`),
  `src/pfb_imaging/opt/forward_backward.py` (`step_factor`, per-band `setup`), `tests/test_airi.py`;
  supersedes #174.

## Known debt

- **Dense counts grids are twice the size they need to be.** `_accumulate_counts` folds
  every sample to `v ≥ 0`, so half of each `(ncorr, counts_nx, counts_ny)` grid is always
  empty: the pass-1 transient, the driver's group accumulator and the pass-2 read and copy.
  It mattered little on the padded image grid; under `--no-weight-on-image-grid` these are the
  largest grids in the run (D66). **Follow-up:** store and reduce a half plane, and give pass
  2 the Briggs denominator (`write_group_counts` already forms it) instead of the counts, so
  it needs no copy. Raised in the review of #354.

- **Gain calibration uses independent per-hand thermal weights.** The real-table test in
  `tests/test_stokes2im.py::test_calibrated_residual_and_noise_from_a_real_gain_table`
  exercises the reader, Stokes conversion and paired residual/dirty images with complex
  per-antenna solutions, a reversed antenna axis, and flagged or singular solutions.
  The image-level gain tests in `tests/test_hci.py` cover time and channel alignment (#358).
  Explicit covariances between input correlations and direction-dependent gains remain
  outside the current data model.

- **`HessTreeRay.cg`'s two branches have opposite `x0` aliasing.** The uncoupled branch
  allocates a fresh `out` and leaves `x0` untouched; the coupled branch hands `x0` to
  `cg_inplace`, which mutates it in place, so the returned array *is* `x0`. The one caller
  (`PFBSolver.forward`) is correct either way but only by accident; a second caller that kept
  its `x0` would get branch-dependent behaviour with no error. Both docstrings warn — mitigation,
  not a fix. **Follow-up:** make the coupled branch copy (matching `_BandWorkerImpl.cg`) and drop
  the warnings. Found reviewing #308; wants its own PR with a test pinning both branches.
- `opt/primal_dual.py::primal_dual_numba` contains two `pdb.set_trace()` breakpoints
  (zero-model and NaN-eps paths) — hangs unattended runs if triggered. Kept because the
  function is a frozen oracle; remove if it ever stops being one.
- Very large nband on small clusters: band-worker claims (1e-2 each) plus the
  `num_cpus = max(nworkers, nband+1)` sizing are untested beyond ~tens of bands;
  revisit scheduling at nband ≳ 50.
- v1 driver limits: single time node and single correlation asserted
  (`core/deconv.py`); joint-pol and dynamic models are future work.
- kclean is designed for (OneShot backward + Clark/Hogbom-as-prox fits the Protocols)
  but not implemented; `PRESETS` has `sara`, `ista` and `airi`.
- The PD inner loop round-trips the driver per iteration (grad + 2 Psi calls per band);
  visible overhead on small images (~3 s/major-cycle at 308²). Acceptable at production
  scale; an in-worker backward loop would change the prox's band coupling and is NOT
  planned.
- **Phase-centre comparison, to re-land with mosaicing (issue #1).** `core/init.py`'s
  single-field guard (`_phase_dirs_agree` + `tests/test_phase_dir_agreement.py`) went with the
  legacy retirement (#277); commit `6be3ea7` is the only copy. Do **not** port it back as a
  rejection — it refused multiple phase centres, which is exactly what mosaicing does (D21). What
  must survive is the *comparison technique* (see the wrapped-magnitude gotcha below). Its future
  home is the field-identity test in `core/imager.py`, currently
  `np.unique(np.round(field_centres, 12))` — exact equality in disguise, survivable today but
  load-bearing once mosaicing must decide which fields group together. Give it a real tolerance
  then, as a wrapped magnitude, lifting the helper and tests from `6be3ea7`.
- **`deconv` cannot read a single-precision tree (D27).** `gridder.residual_from_partitions`
  sizes `convim`/`tmp` from the band `DIRTY` while the driver hands it an f8 model, so ducc
  rejects the mixed call at the exact-residual seam; `--fits-per-partition` allocates f8 the same
  way, and `HessianTree` survives only by accident (f8 scratch silently upcasts a c4 `psfhat`).
  The fix is casting at the ducc seams while image-space cubes stay f8 — deferred, since the
  second-order schemes want double anyway. Until then a single-precision tree is imager/FITS-only.
- Raw MdV zarr beams have no reader. `utils/beam.reproject_and_interp_beam`, uncalled since
  D25 deleted the zarr-beam branch, was removed in the dead-code sweep (last in git at
  `12c52aa`) with the pre-D19 reproject bugs it was written against. If raw MdV beams come
  back, rewrite it along D19 lines and settle the feed-plane→sky parity question first
  (image-and-beam-orientation.md §5).

## Recurring gotchas

- **`pfb` repoints the meerkat-beams cache, so hand-staged beams go missing.**
  `pfb_imaging/__init__.py` sets `MBEAMS_CACHE_DIR=/tmp/mbeams-cache-<uid>` by
  `setdefault` (#270: Ray workers and containers need a shared, mountable path).
  meerkat-beams' own default is `~/.cache/meerkat-beams`, so MdV-2026 group
  products staged by hand land where `pfb` will not look. `/tmp` is also RAM-backed
  on many hosts, so even products staged there are gone after a reboot. `imager`
  and `degrid` check the products the data's groups need before building any
  wizard or starting Ray (`utils/baselines.resolve_group_beam_cache`). If the cache
  in use is pfb's default and lacks one, and `~/.cache/meerkat-beams` holds *every*
  unpublished product needed (so switching cannot lose one only `/tmp` had), the
  run repoints `MBEAMS_CACHE_DIR` there, logs it, and carries on; the imager also
  refreshes the `env_vars` it hands `init_ray`. An explicitly exported
  `MBEAMS_CACHE_DIR` is never overridden -- the error names the missing products,
  the cache, and the `export` that fixes it. Before the check, the run died inside
  meerkat-beams with "beam product ... is not yet published". The fallback only
  helps native runs: a container sees `/tmp` (the cab's mount hint), not `~/.cache`.
- **`to_msv2`'s `region` default silently corrupts.** `region="auto"` expands every dimension
  to `slice(0, ds.sizes[d])`, so an `isel`'d chunk is written to the *start* of the array
  rather than where it came from. Always pass `region` explicitly, and only slices — an
  integer index raises `MismatchedWriteRegion`.
- **`to_msv2` writes every data variable it is handed.** Handing it an `isel`'d node rewrites
  `UVW`, `DATA`, `FLAG` and `WEIGHT` along with your column. Build the write dataset as
  `ds.drop_vars(set(ds.data_vars)).assign(...)`, which also preserves the `ds.encoding` the
  MSv2 store needs (`common_store_args`, `partition_key`).
- **`sync_msv2` would not create a canonical MAIN column that is absent** — fixed in
  xarray-ms 0.4.0a8 (ratt-ru/xarray-ms#171), which the pins now floor at. Before that,
  `MODEL_DATA`, `CORRECTED_DATA` and `DATA` were validated against
  `ms_descriptor("MAIN", complete=True)` and then skipped with no warning and no error,
  while non-canonical names (`MODEL_DATA1`) were created normally. The
  `_create_missing_columns` fallback that covered it is gone. Its removal is why the
  floor is load bearing: on an older xarray-ms, `degrid` would silently write nothing
  to `MODEL_DATA`. Note the fix routes canonical columns through `addcols` too, which is
  what exposed ska-sa/arcae#241 on the default column.
- **Creating a column poisons table handles already open on that MS** (ska-sa/arcae#241).
  Any read through one then raises `Table::lock cannot sync table …; another process changed
  the number of columns`; handles opened afterwards are fine, and `getcol` never recovers on
  a poisoned one. Fixed in arcae 0.4.0a13, which resyncs open handles, so `degrid` no longer
  evicts the table cache after creating columns (memory-and-ray.md, layer 3; pinned by
  `tests/test_degrid.py::test_handles_open_before_a_column_is_added_still_read`). On an older
  arcae an in-process `imager → degrid → imager` chain fails deterministically.
- **`sync_msv2` silently drops a variable that is not on every correlated node.** It compares
  each variable's node count against the number of nodes it visited in `dt.subtree` and warns
  rather than raising. Declare new columns tree-wide — which is also correct, since a CASA
  column belongs to the whole MAIN table, not a partition.
- **A newly created column is invisible to other processes until the tree is closed.** Close
  the `DataTree` between `sync_msv2` and dispatching any Ray work. A CTDS property, not an
  xarray-ms quirk.
- **Create columns through a tree with ONE MAIN instance.** xarray-ms opens MAIN with 8
  casacore instances by default. arcae adds a column on instance 0 (`SpawnWriter`, upstream
  comment: adding columns is "non-syncable") but routes reads to the least busy instance, so
  `sync_msv2`'s own follow-up `columns()` intermittently lands on an instance that has not seen
  the new column and either throws `Table::lock cannot sync table …; another process changed
  the number of columns` or returns a stale list that trips its assertion. Timing dependent:
  0/25 locally in isolation, yet it failed CI on #329 (Python 3.12). Open the column-creation
  tree with `get_engine(..., main_ninstances=1)` (ska-sa/arcae#241); measured 0 failures in every stressed run
  against 22-44% of calls with 8. xarray-ms 0.4.0a8 routes canonical columns through the same
  path, so this matters more once that pin is raised.
- **ducc's `mask` must be `uint8`.** A `bool` mask has identical memory layout and raises
  `RuntimeError: incorrect data type` from the pybind layer. `~np.isnan(...)` gives bool.
- **Declaring a column must not materialise one.** `xr.zeros_like(node.VISIBILITY)` — the
  obvious placeholder, and the one xarray-ms's own test uses — reads the entire
  correlated-data column purely to declare a name. `sync_msv2` reads only dims, shape and
  dtype, so a zero-strided `np.broadcast_to(np.array(0, dtype), shape)` works and costs
  8 bytes.
- **A casacore column descriptor's `shape` is FORTRAN ordered**, the reverse of the numpy
  trailing shape, and getting it wrong does not raise — casacore SIGABRTs and takes the
  interpreter with it. A variable-shape (`ndim: -1`) descriptor is also unusable for region
  writes: its cells have no array until written whole, so a partial write fails with
  `SSMIndColumn::getShape: no array in row 0`. Use fixed-shape `TiledColumnStMan`.
- **`fit_image_cube` cannot fit a single (time, band), and `deconv` hides it.** With
  `ntime == 1 and nband == 1` it takes an early branch that never assigns `xfit`, raising
  `UnboundLocalError`; `core/deconv.py` wraps the `model_to_ds` call in a bare
  `except Exception` that only logs, so a single-band `deconv` run writes **no `.mds` at
  all**, silently, and the next `degrid` fails with "No mds at …". Use ≥ 2 bands when a
  component model is wanted.

- **arcae and xarray-ms version numbers do not order by capability.** Both run a parallel
  `0.4.0-alpha.*` write-support line cut from commits *later* than their 0.5.x releases,
  precisely so that consumers resolving `>= 0.5.0` stay on read-only. `0.4.0-alpha.8` is
  newer than `0.5.4`. Never infer "lower version, therefore lacks feature X" here — compare
  ancestry (`gh api repos/<repo>/compare/<merge-sha>...<tag>` → `behind_by: 0` means the tag
  contains it). This cost a wrong conclusion on ratt-ru/xarray-ms#170: D14's "arcae >= 0.5.2"
  was read as excluding the 0.4.0-alpha line, which in fact has the coexistence fix.
- **`primal_dual_numba` takes `psih=synthesis, psi=analysis`** -- the inverse of what the
  names suggest, and the inverse of the `primal_dual` function that was deleted in
  `ec5e7f7`. Read call sites, not names.
- **`pcg_numba` mutates `x0` in place** (returns the same buffer).
- **`psf_oversize` truncates the preconditioner PSF** (`nx_psf =
  good_size(psf_oversize·nx)`, default 1.4, not 2). It only affects the
  preconditioner rate/stability, never the fixed point (D22, issue #287), but a
  *low* value inflates `λmax(M⁻¹H)` past `2/γ` and the fixed-`gamma` outer step
  **diverges** (the `diverge_count` terminator fires only after the fact). A
  `gamma=1` / low-`psf_oversize` divergence is a preconditioner-conditioning
  symptom, not a bug in the operator.
- **Generated CLI annotations lie about optionality.** An optional cab input with
  `choices` round-trips through hip-cargo to `Literal["…"] = None` — a type that
  excludes the value it defaults to (landmanbester/hip-cargo#90; writing the honest
  `Literal[…] | None` currently crashes `generate-cabs`). Branch on `is None` first;
  do not trust the annotation to tell you a value cannot be `None`.
- **Compare phase centres as wrapped magnitudes, never signed differences.**
  `np.any((a - b) > tol)` only fires when `a` is larger on *every* axis, so it silently
  accepts half of all mismatches — two fields 1.1 rad apart passed the `init` guard
  this way for as long as it existed (`6be3ea7`). A naive `np.abs` is not the fix
  either: hci's planner (`core/hci.py`) normalises ra into [0, 2pi), so a pair straddling
  RA = 0 reads as ~2pi apart when it is 2e-9. Wrap first, then take magnitudes:
  `np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)`. Dec never wraps, so applying it
  elementwise to the (ra, dec) pair is safe.
- **`convolve2gaussres` reads the pixel size off `xx`/`yy` on the `gausspari` path,**
  so the grids must be `np.meshgrid(x, y, indexing="ij")`. numpy's *default* is
  `indexing="xy"`, which transposes both, makes the inferred spacings zero and every
  frequency infinite — an all-NaN image. It now raises instead; before the closed form
  (D31) the kernel was evaluated on the grids themselves and the mistake was invisible.
- **Never divide two sampled kernels' FFTs.** A sampled Gaussian's DFT sinks into
  round-off before Nyquist, so the quotient is noise over noise there — and the
  error grows as the kernel is *better* sampled, which is the opposite of the
  intuition. When the quotient has a closed form (Gaussians do), evaluate it; see
  D31. The same reasoning applies to any "divide by the transform of a model
  kernel" step, and widening the kernel's support only fixes the truncation half.
- **Warm-cache timing:** back-to-back runs on the same MS read from page cache and
  hardly touch the disk; only compare wall times at matching cache state.
- **deconv's process memory on small tests is dominated by fixed Ray overhead**
  (plasma reservation + resident worker processes), not data — don't chase them below
  ~1 GB/process.
- **Transient-injection checks must read the raw `cube`, not `cube_mean`.** With zeroed
  base data (`data_column="DATA-DATA"`), hci's per-bin RMS flag (`rms > 1.5·median_rms`,
  median ≈ 0) flags exactly the bright transient bins and suppresses them in
  `cube_mean`; the raw `cube` is unaffected. (`hci/transients.py`;
  `tests/test_hci.py::test_hci_injected_transient_has_the_analytic_dynamic_spectrum`.)
- **Never write the skip-checks tag into a commit message you want tested.** Every
  `ci.yml` job greps the head commit's message for the literal tag and sets
  `SKIP_CHECKS=true` on a hit — it does not care *where* in the message it appears. A
  commit whose body merely *describes* the mechanism ("Honours ...,  so cab regeneration
  does not run it") skips the entire matrix, and every leg reports green in ~5 s, which
  reads exactly like a fast pass. Quote it as "the skip-checks tag" in prose, or check
  `gh api .../actions/jobs/<id> --jq '[.steps[].conclusion]'` for a wall of `skipped`.
- **A resumed deconv run continues from the tree's MODEL/UPDATE/niters.** After a
  crashed or diverged run, reset by deleting `MODEL`/`MODEL_BEST`/`RESIDUAL`/`BRESIDUAL`/`UPDATE`
  arrays (and `MODEL_MOPPED`/`RESIDUAL_MOPPED`) and the
  `niters`/`rms`/`rmax`/`best_rms`/`best_rmax`/`hess_norm` attrs from each band group (zarr),
  then `zarr.consolidate_metadata`. A stored `BRESIDUAL` is read even without a `MODEL`,
  so leaving it resumes from a stale gradient. `rms`/`rmax` are the written `MODEL`'s;
  `best_rms`/`best_rmax` are `MODEL_BEST`'s and carry over a resume when `MODEL_BEST` is
  there (#380). On a `.dt` written before #380, `rms`/`rmax` held the best of the *last* run
  only, and a resume reads them as the best. That can be worse than a `MODEL_BEST` kept from an
  earlier run, so such a store is better protected than before but not fully.
