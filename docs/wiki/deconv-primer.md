---
type: Domain Primer
title: Deconvolution primer — the PFB framework, math to code
description: Maps the preconditioned forward-backward algorithm, the SARA and AIRI priors and their numerical conventions onto the pfb deconv code, including the constants that break convergence when wrong.
tags: [deconvolution, sara, airi, primal-dual, forward-backward, protocols, conventions]
timestamp: 2026-12-18T13:57:15Z
last_verified_commit: 6d163c5
---

# Deconvolution primer — the PFB framework, math to code

Read this before touching `deconv/`, `opt/`, `prox/` or `core/deconv.py`. It maps the
math to the code and records the conventions that are load-bearing: several constants
here have "diverges when wrong" status, discovered the hard way.

## The problem and the major cycle

Interferometric imaging solves `V = R x + noise` for the sky image `x`, where `R`
degrids an image to visibilities and `W` are the imaging weights. The data-fidelity
Hessian `H = Rᵀ W R` acts, to good approximation, as convolution by the PSF. `pfb deconv`
minimises `½‖V − Rx‖²_W + λ R(x)` with a preconditioned forward-backward (PFB) major
cycle (`core/deconv.py`):

1. **first(bresidual)** — per-iteration preprocessing hook; caches the
   beam-attenuated gradient residual the driver passes (D23). `forward()` consumes
   this cache, NOT its own argument — calling `forward()` without `first()` raises.
2. **forward** — `update ≈ H⁻¹ bresidual` by per-band conjugate gradients
   (`opt/pcg.PCG` → in-worker CG on `HessianTree`). **Band-parallel only when no
   frequency prior is set**: `--gp-length-scale` couples the bands through `M`, and
   `HessTreeRay.cg` then runs a cube-level CG on the driver instead (D30). The rhs is the
   **beam-attenuated gradient** `BRESIDUAL/wsum = Σ_p B_p·r_p / wsum` — the
   Hessian applies the beam on both sides, so the data-term gradient carries an
   outer per-partition beam (legacy sara's `residual *= beam`; D23). The
   apparent residual never enters the solver.
3. **backward** — `model = argmin_x ½γ⁻¹‖x − x̃‖²_H + λ R(x)` with
   `x̃ = model + γ·update`, solved by primal-dual or forward-backward against the grad
   closure `∇(x) = −H(x̃ − x)/γ` (`deconv/pfb.PFBSolver.forward` builds it).
4. **exact residual** — degrid/grid of the model against the stored per-partition
   inputs (`operators/gridder.residual_from_partitions`), never a PSF convolution and
   never recomputing the PSF. One sweep returns both the apparent residual
   (FITS, λ/rms, `RESIDUAL`) and the gradient residual (`BRESIDUAL`, next
   iteration's forward rhs); the model-free term of the latter is the imager's
   stored `BDIRTY = Σ_p B_p·dirty_p`.
5. **last()** — arms/refreshes ℓ1 reweighting once past `l1_reweight_from`. It runs
   *after* the backward solve, so weights it arms are first used by the next one.

**λ schedule:** `lam = rmsfactor · rms(residual_mfs)` each major iteration, with
`init_factor` (default 0.5) applied **only at the very first iteration of a fresh run**
(`iter0 == 0 and k == 0`, `core/deconv.py`). Legacy `core/sara.py` had `if iter0 == 0`,
which silently applied the factor to every iteration of a fresh run; fixed in `52d5fb1`.
Old sara results predate that fix — expect its residuals to be *lower* at matched
iteration count (it ran with λ effectively halved).

**Preconditioner consistency (the λ=0 diagnostic).** The forward/backward split is a
*preconditioned* scheme: the forward CG solves against the PSF-convolution `HessianTree`
(the preconditioner M), while the gradient `bresidual` it consumes is the **exact**
degrid/grid gradient (D23). So with `rmsfactor=0` and `positivity=0` the backward step is
the identity and the major cycle collapses to preconditioned Richardson
`m ← m + γ·M⁻¹(bdirty − H_exact·m)`, whose fixed point is the exact-Hessian solution
`H_exact⁻¹·bdirty` — **independent of M** (the preconditioner sets only the convergence
rate). Since `bdirty ∈ range(H_exact)` and, noiseless, the true sky solves the normal
equations exactly, the image residual → 0 with **no floor above gridder epsilon** (the
image space is under-determined, but that only makes the *model* non-unique, not the
residual). Two consequences: (1) the residual keeps descending toward that floor iff the
forward model is self-consistent — a *plateau* above it flags a beam/rephasing
inconsistency; this is a forward-model diagnostic, not a regularisation one, and its rate
is limited by the weakly-measured large-scale (short-baseline) modes; and (2) a *poor* M
(the `abs(PSFHAT)` preconditioner underestimates curvature — off-axis, via the w-term, and
via **PSF truncation**: `nx_psf = good_size(psf_oversize·nx)`, default 1.4 not 2, so the
convolution is not aliasing-exact) needs `γ < 2/λmax(M⁻¹H_exact)`, which can drop below the
default step (`--gamma` is 1.0 on the CLI, 0.95 when `deconv_core` is called directly), so the unregularised diagnostic — or a low-`psf_oversize` run —
may diverge at full step where a regularised run (prox stabilised) does not. Truncation
degrades this rate/stability but **never the fixed point** (measured to ~1e-13 across
`psf_oversize ∈ [1, 2]`; κ(M⁻¹H) ~5.5 at 2× → ~8 at the 1.4× default → ~50 at 1×). Guarded
by `tests/test_preconditioner_consistency.py`; full table and codification proposals in
issue #287 (D22).

## The SARA prior and the constants that matter

The conventional mixed norm `‖W Ψᵀ x‖_{2,1}` uses a Euclidean norm over bands.
The SARA preset's `L21` uses **the magnitude of the signed band sum** in
`prox/prox_21m.py`. The dual update forms `u = v_prev + σ Ψᵀ x` and scales
each band by the same factor when `|Σ_b u_b| > λw`. Opposite signs can
cancel. For example, `[1, −1]` has zero band sum and the dual update leaves
it unchanged. The corresponding primal shrinkage gives zero for that group
(`tests/test_regularisers.py::test_l21_shrinks_by_absolute_band_sum`).

Ψ concatenates `nbasis` orthonormal bases (`self` and Daubechies, selected
by `bases`). Each basis is orthonormal, so `Ψ Ψᵀ = nbasis · I`.

- **`nu = nbasis` — not 1.0.** `nu` is the squared frame bound `‖ΨΨᵀ‖ = ‖Ψ‖²`
  (measured 4.0 for `self,db1,db2,db3`). `PrimalDual`'s step sizes are
  `sigma = hessnorm/(2γ)/nu` and `tau = 0.98/(hessnorm/(2γ) + sigma·nu)`, the Condat–Vũ
  bound `τ(L_f/2 + σ‖Ψ‖²) < 1` with `L_f = hessnorm/γ`. The frozen `primal_dual_numba`
  still uses `sigma·nu²`, a τ 2.5× smaller at four bases (D57). With the tight-frame default
  `nu=1.0` the dual step is
  ~nbasis× too large and the backward solve **diverges on multi-band data** (single-band
  can survive on stability margin, which is why tests missed it). `deconv/presets.py`
  `make_sara` passes `nu=len(bases)` to `L21`, as the retired `core/sara.py` passed
  `nu=nbasis` to `primal_dual`. Guarded by
  `tests/test_pfb_solver.py::test_make_sara_sets_dictionary_nu`.
- **`hess_norm`** is the spectral norm of the *cube* Hessian (max over bands).
  If neither a supplied norm nor a matching band-node cache entry is available,
  the power method starts from a Gaussian vector drawn with a fresh local seed
  of 42. The solver multiplies this estimate by 1.05. The driver caches the
  result in the band-node attrs. A regenerated tree needs a fresh estimate.

## Normalisation conventions (total-wsum)

All image-space products in the `.dt` are stored **raw** (un-normalised); normalisation
by the TOTAL weight sum happens at the point of use. The pieces must agree:

- `wsum_tot = Σ_bands Σ_partitions wsum_p`; `residual = RESIDUAL_raw / wsum_tot`;
  `bresidual = BRESIDUAL_raw / wsum_tot` (the forward rhs; D23).
- Each band's `HessianTree` gets `wsum=wsum_tot` as an explicit override (not its own
  band's sum) — `deconv/presets._build_hess`, mirroring legacy `abspsf /= wsum`.
- Tikhonov: `--eta` is a **fraction of the total wsum** — on the total-wsum-normalised
  band operators the term is a uniform `+eta·x` (raw units `eta·wsum_tot`), identical
  for every band and invariant to how the data is split into bands. (The earlier
  legacy-matching `eta_b = eta·wsum_b/wsum_tot` weakened the damping as band count
  grew; retired with legacy sara — see D4.) `--eta-mode` makes the term a spatially
  varying `+e(x)·x` instead, with `e == eta` where `M` is trustworthy and up to
  `eta·eta_cap` where it is not; `e` enters `M` only, never the gradient, so the fixed
  point is unchanged. On a real wide-field mosaic this is what makes `gamma ≈ 1` stable
  (D26).
- `HessianTree` consumes `abs(PSFHAT)`: the stored `PSFHAT` is the raw complex FFT of
  the PSF; without `abs()` the "Hessian" carries a phase, is not Hermitian-positive,
  and CG breaks. The `abs()` happens worker-side in
  `operators/band_worker._BandWorkerImpl.load_band`.

## Backward solvers

Both are concrete, final classes in `opt/` sharing the lifecycle
`__init__(options) → setup(prox, hessnorm) → set_grad(grad) → solve(x, lam)` with
internal warm-started state and `reset()`.

- **`PrimalDual`** (`opt/primal_dual.py`): owns its dual `self._v` (warm-started across
  major cycles). Dual update prefers the regulariser's fused `dual_update` fast path
  (sniffed via `hasattr`; `L21` wraps `dual_update_numba_fast`), else generic Moreau:
  `v = ṽ − σ·prox_{g/σ}(ṽ/σ)`.
  **Exception — the dual held in the band workers.** When the regulariser's
  `holds_dual` is true (`L21` over `WaveletDictionaryRay`, i.e. every `pfb deconv` sara run),
  `PrimalDual` holds no dual: each band worker keeps its band's `v_b`, and the dual
  half of an iteration is one `reg.dual_step(xp, xout, lam, σ)`. It rests on the l21
  coupling being only the **band sum** of `ṽ_b = v_b + σΨᵀx_b`, and Ψ being one linear
  map for every band: `Σ_b ṽ_b = Σ_b v_b + σΨᵀ(Σ_b x_b)`. The driver keeps `Σ_b v_b`
  and analyses the band-summed image (while the workers analyse their own bands),
  turns that into the band-independent shrink factor `min(1, λw/|Σ_b ṽ_b|)`
  (`prox_21m.l21_dual_scale`), and broadcasts it once; each worker shrinks, extrapolates
  and synthesises its own band, holding `ṽ_b` in its analysis buffer between the two
calls, so the dual costs one coefficient buffer per band on top of that one. Same
iterates as the driver-held path to rounding
  (`tests/test_primal_dual.py::test_worker_held_dual_matches_the_driver_held_dual`); the
  `(nband, nbasis, nymax, nxmax)` dual cubes never exist on the driver or in the object
  store.
- **`ForwardBackward`** (`opt/forward_backward.py`) applies the tight-frame
  primal prox `x + (1/ν)·Ψ(prox_g(Ψᵀx) − Ψᵀx)` through the Regulariser Protocol.
  **Step-size caveat (#460).** With the exact Hessian norm, the PFB gradient
  has Lipschitz constant `L = hessnorm / γ`. The step `2γ / hessnorm = 2/L`
  is at the unaccelerated stability boundary and twice the standard FISTA
  bound. Supplying `--hess-norm` bypasses the default 1.05 multiplier on the
  power estimate. With an accurate estimate the default step is about
  `1.905/L`, still above the FISTA bound. There is no backtracking or restart.
  Changing γ in the preset scales the gradient and step reciprocally.
  FISTA is enabled by default when selecting the forward-backward backend
  for SARA. SARA defaults to primal-dual, and the ISTA preset disables
  acceleration.
- **Positivity** is a plain in-place callable (`prox/positivity.positivity_prox(mode)`,
  modes 0/1/2 → None/`positivity`/`positivity_band`) passed as `primal_prox` to the
  backward solver's constructor.

## AIRI: a learned denoiser as the prox

`--minor-cycle airi` (`presets.make_airi`) keeps the major cycle and the backward problem
above, and swaps the regulariser for `prox.airi.AIRI`: a shelf of ONNX denoisers, run with
onnxruntime on the driver, over an `IdentityPsi` with `nu = 1`. So `ForwardBackward`'s
tight-frame step reduces to `x = D(x − τ_b∇(x))` with a per-band step `τ_b = γ/hessnorm_b`
(`step_factor = 1`, the step `1/L_b`). The denoiser
iterates **inside** the backward solve, against the Hessian metric. #174 denoised `x̃` once
instead, which drops the metric, and it denoised the band mean and copied it to every band.
That is why AIRI is a regulariser and not a driver (D73).

- **One step per band.** For a calibrating regulariser `PFBSolver` runs
  `opt.power_method.band_power_method`, which finds every band's Hessian norm `hessnorm_b`
  from one Hessian application per iteration, and hands the norms to
  `ForwardBackward.setup`. With one shared step `1/L`, band `b` takes `h_b/L` of a full step,
  and the solve lands at the prox of noise `σ_b·sqrt(L/h_b)`: a low-weight band would be
  over-regularised by that factor. A user `--hess-norm` is not used. A frequency prior
  (`--gp-length-scale`) couples the bands (`HessTreeRay.couples_bands`), so then every band
  shares the global norm. `solver.hess_norm` is still `1.05·max_b hessnorm_b`, because the
  driver caches it for later runs of any preset.
- **Strength comes from the Hessian norm, not λ.** `PFBSolver.backward` calls the optional
  regulariser hook `calibrate(x̃, hessnorm, step)` before each solve, with each band's norm
  and `step_b = τ_b·hessnorm_b/γ` (1 for `make_airi`). Band `b` gets BASP's heuristic
  `1/sqrt(2·L_b)` scaled by `prox.airi.NOISE_SCALE = 0.25`:
  `σ_b = rmsfactor · 0.25 · sqrt(step_b / (2·hessnorm_b·wsum))`. The Hessian is normalised by
  the total weight sum `wsum`, which `make_airi` passes to `AIRI`, so `L_b = hessnorm_b·wsum`
  is the band's Lipschitz constant with whitened visibilities (natural weights). The heuristic
  is the noise of the least-squares image of a perfectly conditioned operator with norm
  `L_b`: what survives in the fixed point, not what one gradient step adds. The per-step noise
  `τ_b·rms(noise dirty_b)` is smaller by `sqrt(L_b/psf_peak_b)` (32× on sparse coverage),
  and a denoiser at that level fits the noise. So does a σ from the residual's MAD, which
  falls as the model absorbs noise. The 0.25 is from a synthetic test (D73), where
  `rmsfactor 1` then left residuals at 1.05× the noise. With `H_b = hessnorm_b·I` and
  `step_b = 1`, one FB iteration lands on `x̃`, so the solve is one denoise of `x̃`. That is
  why `make_airi` runs at `step_factor = 1`: a learned denoiser behaves like an MMSE denoiser
  at a fixed σ, not a prox. At other steps σ scales with `sqrt(step)`, which keeps the fixed
  point for a true prox of σ² times the denoiser's implicit prior. The driver's
  `lam = rmsfactor·rms(residual)` still reaches `prox`, which ignores it, and the driver
  still logs it.
- **Denoiser selection** keeps the BASP rule from #174: the largest shelf σ_s at or below
  `σ_b / peak_b`, where `peak_b = max|x̃_b|`. The image is divided by `σ_b/σ_s` before the
  network and multiplied back after it, so it reaches the network at its training noise with
  a peak of at most one. Past the shelf's dynamic range the smallest σ_s is used. Selection
  happens every backward step. Sessions are cached, so a switch costs no reload. #174's
  peak-tolerance hysteresis was dropped.
- **No FISTA.** A learned denoiser is not an exact prox. `make_airi` always builds
  `ForwardBackward(acceleration=False)` and ignores `--opt-backend` and `--acceleration`.
  `PFBSolver` refuses a calibrating regulariser on a backward solver without a gradient
  step (`step_factor`), so it refuses `PrimalDual`.
- **Networks load at construction.** Every shelf network is loaded and checked when `AIRI`
  is built: one float32 `(1, 1, ny, nx)` input, and a fixed spatial size only if it matches
  the image or the tile (`--airi-tile-size + 2·--airi-tile-margin`). Inference uses
  `nworkers·nthreads` threads with spinning off, since the band workers idle during it.
- **Checks.** An identity denoiser makes AIRI unregularised FB. On a synthetic tree it
  reproduced `ista` at `rmsfactor = 0` iterate for iterate. With `H = d·I`, the default step
  2 and `D(z) = z/2` the solve converges to `2x̃/3`
  (`tests/test_airi.py::test_backward_step_uses_the_denoiser_as_its_prox`). With per-band
  Hessians `4·I` and `I` at step 1 it gives `x̃/2` in both bands
  (`test_each_band_steps_by_its_own_hessian_norm`). Tiling with
  `--airi-tile-size` is exact when `--airi-tile-margin` covers the network's receptive-field
  radius, which a zero-padded 3×3 network pins
  (`test_tiled_denoising_matches_whole_image_denoising`). Real AIRI networks have far wider
  receptive fields than the default margin of 16, so tile seams are an approximation.
- **Caveat:** the shelf was trained on white Gaussian noise, while the noise in the backward
  solve is shaped by the PSF, and other imaging weights change the noise for the same
  `wsum`. `NOISE_SCALE` was fitted on one synthetic observation; `rmsfactor` is the knob.
- **GPU:** `--airi-device cuda` needs `onnxruntime-gpu[cuda,cudnn]` in place of
  `onnxruntime`. On a GB10 one 512² denoise takes 59 ms against 446 ms on 16 CPU threads,
  and 47 ms with the NHWC layout that `prox.airi.CUDA_OPTIONS` requests.

## Reweighting

`L21` owns all reweighting state. `PFBSolver.last()` — once `_iter ≥ l1_reweight_from`
— calls `init_reweighting(update)` then `update_weights(model)` (`prox/l21._l1_weights`,
`w = (1 + rmsfactor) / (1 + (|c|/rms_comps)^alpha)`). `init_reweighting` re-estimates the
coefficient rms (`rms_comps`) **every major iteration**, matching legacy sara. The default `--coefficient-rms-per basis` uses **one
value for every basis**: the std of the band-summed update's nonzero pixels, or
`1.4826·MAD` of them under `--robust-rms` (`prox/l21.mad_rms`). Both modes use the fallback rule below.
It used to be the std of each basis's coefficients, which needed an analysis of
the update. The bases are orthonormal, so each basis carries the image's energy and those
stds agreed with the image's to ~1% (logged on 8748² MeerKAT runs to four digits); the
image value replaced them. A MAD per basis would be wrong: the finest wavelet level holds
most of a basis's coefficients but little of the PSF-correlated noise, so its median reads
the noise several to ~30× low
(`tests/test_regularisers.py::test_l21_image_rms_matches_every_bases_coefficient_std_on_psf_correlated_noise`).

Why the estimator matters: every coefficient below the coefficient rms is penalised at up
to `(1 + rmsfactor)` times the unweighted threshold, so an inflated value over-penalises
faint emission, and unsubtracted bright structure pulls the std far above the noise in the
update (3.6× at iteration 3 on a MeerKAT field, #434; 1.2× by the end of a run). One value
for the whole image is itself an approximation. Measured per wavelet level and orientation,
the noise in a late update spans 13× within one basis (approximation to finest level) and
16× across one level's orientations, which a coefficient rms per basis, level and
orientation can follow (#440).

With `--coefficient-rms-per level`, the driver analyses the band-summed update and
uses the dictionary’s packed slices to estimate one rms for each of the three detail
orientations at each level, one for the final approximation and one for `self`.
A two-level dictionary with `self,db1,db2,db3` has 22 estimates. Both modes use the
nonzero entries and select std or Gaussian-consistent MAD with `--robust-rms`. An
unusable MAD (zero or nonfinite) falls back to the group's std. The scale is 1.0
when the group has no nonzero samples, its nonzero samples are identical, or its
std is zero or nonfinite. The standalone `IdentityPsi` supplies one group covering
the image. Custom operators used in level mode must supply `coefficient_groups()`. `--debug`
logs the group values on each estimate. Only the slices and scalars persist after
analysis. The global λ schedule and the imager's visibility-domain L2 weights are
independent of this option.

`update_weights` reads only the band sum of the coefficients,
`Σ_b Ψᵀx_b = Ψᵀ(Σ_b x_b)`, so `L21` asks `psi.dot_sum` for one analysis of the band-summed
image (`WaveletDictionaryRay` does it with the driver's own dictionary) and never allocates the
`(nband, nbasis, ...)` coefficient cube; a `psi` without `dot_sum` gets the per-band
analysis summed. Inside the backward solve, `ReweightOnConverge` (`deconv/pfb.py`) fires on
inner convergence: reweight and continue, up to `maxreweight` consecutive times.

**Semantics trap:** `PFBSolver.reweight_active` means "the driver should STOP at
convergence" — it returns True when there is nothing to trigger (plain regulariser or
`l1_reweight_from < 0`), or when the **latest backward solve ran with the weights**. Armed
is not enough: it once deferred to `L21.reweight_active` ("armed"), and because `last()`
arms after the solve, a run converging on the arming iteration stopped on the
un-reweighted model (#427, D6). The driver contract is
`if not reweight_active: trigger_reweight() else: break` (`core/deconv.py`);
`trigger_reweight()` arms the weights on the spot when the threshold has not been reached,
so the very next solve is weighted. A run that ends with weights armed but unused (`--niter`
ran out, or divergence, on the arming iteration; `PFBSolver.reweight_pending`) logs a
warning. Pinned by `tests/test_pfb_solver.py::test_the_driver_contract_never_stops_before_a_weighted_solve`
and `tests/test_deconv.py::test_deconv_never_converges_before_a_reweighted_solve`.

## Composition: Protocols and the code map

Seams are `typing.Protocol` classes satisfied structurally — **never introduce ABCs**
(architecture.md §5; issue #185; design-decisions.md D1).
Conformance is enforced at the seams by `operators.require_protocol` (TypeError naming
missing members).

| Seam | Protocol | Implementations |
|------|----------|-----------------|
| Hessian | `operators.LinearOperator` (`dot`/`hdot`, allocating) | `HessTreeRay`, `HessianTree`, `HessPSF` |
| Dictionary | `operators.PsiOperator` (in-place `dot`/`hdot` + shape attrs) | `WaveletDictionaryRay`, `IdentityPsi`, `WaveletDictionary` |
| Regulariser | `deconv.Regulariser` (`psi`, `nu`, in-place `prox(v, vout, lam, sigma)`) | `prox.L21`, `prox.L1`, `prox.airi.AIRI` |
| Forward | `opt.ForwardSolver` (`solve(hess, residual, x0)`) | `PCG` |
| Backward | `opt.BackwardSolver` (`setup/set_grad/solve/reset`) | `PrimalDual`, `ForwardBackward` |
| Whole solver | `deconv.DeconvSolver` (`first/forward/backward/last`) | `PFBSolver` (escape hatch: implement directly) |

`deconv/presets.py` holds the registry (`{"sara", "ista", "airi"}`); a new algorithm = a
regulariser + a factory (see `deconv/README.md`).

## Ray topology

Bands couple only through the prox, so everything else is per-band: one
`operators.band_worker.BandWorkerPool` worker process per band co-locates the band's
`HessianTree` (with in-worker CG — one Ray dispatch per forward solve, not per CG
iteration), the wavelet jitclass, and the pinned gridding inputs for the exact residual.
Workers read their own band's vis-scale data straight from the `.dt` store
(`load_bands`); the driver handles image-scale cubes only. The backward loop runs
cube-level in the driver: each PD/FB iteration fans out one `hess.dot` (grad) and two
Psi calls per band — on small images this dispatch overhead is visible (~ms per call ×
`pd_maxit` inner iterations); at production image sizes compute dominates. Scheduling and
memory discipline: see `memory-and-ray.md`.

## Legacy code: oracles, not dead code

`opt.primal_dual.primal_dual_numba` is the unit-level validation oracle for the new
framework (pinned by `tests/test_primal_dual.py::test_l21_matches_primal_dual_numba`) —
**do not modify its behaviour**. (`fista` and the bare `primal_dual` were deleted as
uncalled; `opt.pcg.pcg_numba` is not an oracle, it is the live CG in the band workers and
`PCG`'s generic path; the driver's band-coupled solve runs `opt.pcg.cg_inplace`, the same
iterates in three cubes, D58.) (The e2e oracles `core/sara.py`/`core/kclean.py` were retired with the
legacy pipeline in 0.1.0 (#277, D2); e2e correctness is now pinned by the ground-truth
tests against an injected sky in `tests/test_imager*.py`/`tests/test_deconv.py`.)
Traps when reading them:

- Argument naming in `primal_dual_numba` is inverted: `psih` is SYNTHESIS and `psi` is
  ANALYSIS (both in-place, two-arg). Check the call sites, not the names.
- `pcg_numba` (and `cg_inplace`) bind `x = x0` and update it **in place** — callers see
  their `x0` mutated (the Ray band worker copies before calling for exactly this reason).
- `primal_dual_numba` contains `pdb.set_trace()` breakpoints on its zero-model and
  NaN-eps paths — it will hang unattended runs if those trigger.
