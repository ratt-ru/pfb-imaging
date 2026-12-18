# Changelog

All notable changes to pfb-imaging are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Generate the command, Python API and glossary reference from the installed
  package and repository sources. The command reference includes implicit
  Stimela outputs.

### Fixed

- Resolve named targets at MeerKAT's longitude and latitude (#459).
- Preserve the full image when convolving to a Gaussian resolution without padding.
- Load the optional TBB wheel for direct Python calls before Numba starts.
- `pfb deconv --bases` now sizes wavelet buffers from the actual filter length.
  Some bases, including `db10`, `coif1` and `bior2.2`, could corrupt memory and crash the process.
- Local multiband transforms honour the requested Numba thread count per band.
  Single-band workers restore the caller's Numba settings, including on errors,
  and leave the driver's DUCC thread pool size unchanged.
- Fresh Hessian norm estimates use the same initial vector for a given shape.
  Existing cached norms and explicit `--hess-norm` values still take precedence.

### Changed

- **Breaking** Replace imports from `pfb_imaging.utils.misc` with
  `utils.coordinates` for time and sky coordinates, `utils.grid` for image
  sizing and gridder checks, and `utils.gaussian` for beam fitting and
  convolution. High-cadence imaging now lives under `pfb_imaging.hci`,
  including `actors`, `cube`, `beam`, `weights`, `stokes2im`, `transients`
  and `xradio`.
- **Breaking** Use `WaveletDictionary` for local transforms and
  `WaveletDictionaryRay` for worker pools. These replace `PsiNocopyt` and
  `PsiNocopytRay`. For a single band, replace `psi_band_maker_nocopyt`
  with `make_band_dictionary`.
  The transposing `Psi`, both public band classes, their old factories and
  `copyt` have been removed.
- **Breaking** All dictionary constructors take `nx` columns then `ny` rows.
  Reverse the old positional dimensions for `PsiNocopyt`, `IdentityPsi` and
  `psi_band_maker_nocopyt`. Ray already used this order. Image cubes have
  shape `(nband, ny, nx)`.
- **Breaking** The low-level `dwt2d` and `idwt2d` names now refer to the
  image-order kernels formerly suffixed `_nocopyt`. Use `idwt2d_inplace`
  if synthesis may overwrite the coefficients. Convert externally saved
  transposing `Psi` coefficients with `coeffs.swapaxes(-2, -1).copy()`,
  even for square images. Existing `PsiNocopyt` and Ray coefficients and
  saved imaging runs need no conversion.
- Removed the unused `opt.power_method.power` helper and Euclidean `prox.prox_21`
  module. SARA still uses the magnitude of the signed band sum in `prox_21m`.

## [0.1.0rc1] - 2026-12-10

### CI

- Run the slow set before tagging, not in the publish workflow

### Dependencies

- Lift the security fixes Dependabot cannot reach on Python 3.10


## [0.1.0rc0] - 2026-12-10

### Added

- **hci**: Write BEAMS tables with the HCI FITS exports
- **deconv**: Estimate l1 scales per wavelet level and orientation
- **deconv**: Record the fit weighting in the .mds
- **imager**: Measure L2 residuals against the model's fit weights
- **deconv**: Estimate rms_comps once, from the band-summed image
- **deconv**: --robust-rms estimates the l1 reweighting scale with the MAD
- **imager**: Median noise scale for L2 reweighting
- **imager**: Equal-count L2 bins placed by the driver; drop smoothing
- **imager**: L2 reweighting of the natural weights by their residuals
- **imager**: Count raw samples for robust weighting by default
- **cli**: Declare the casacore extra on the options that need it
- **BREAKING:** **imager**: --ncpu and --mem-limit replace --nworkers and --nthreads (#399)
- **imager**: Per-task memory estimates and per-pass sizing (#399)
- **imager**: Add --rebuild-scratch; --overwrite governs only the .dt
- **imager**: Reuse a .scratch whose pass-1 record matches the run
- **imager**: Grid counts always, optionally on a grid set by max FoV
- **imager**: Bound every image by --max-field-of-view as a radius
- **imager**: Write per-partition residual FITS under --fits-per-partition
- **imager**: Reduce a partition's pieces on imaging weights
- **imager**: Know each image's effective frequency before pass 2
- **hci-msv4**: --spatial-chunk sets the cube's Y/X chunk
- **hci**: --beam-model takes the meerkat-beams band, as imager does
- **imager**: --transfer-residual keeps an imaged residual through deconv
- **degrid**: Drop --chunk-freq; flat holds the band's weighted frequency
- **degrid**: Experimental --chunk-freq mean|anchor
- **degrid**: --spectral and --beam-slope, with a beam-frequency preflight
- **beam**: Evaluate band-edge frequencies by lambda/D extrapolation
- **degrid**: Predict linear in frequency with a chord beam slope
- **degrid**: Cut linear-mode chunks at the model's frequency kinks
- **deconv**: Log the forward solve's CG outcome on the driver
- **deconv**: --single-precision-dual holds the workers' l21 dual in f32
- **deconv**: Opt-in cProfile/memray captures for the band actors
- **deconv**: Band-worker call clocks against the Ray round trip
- **opt**: Per-section timers in the primal-dual and FB loops
- **deconv**: Time the driver's phases with PhaseClock
- Per-task wall/CPU telemetry, Ray timeline and cProfile capture
- **hci-msv4**: Log writer memory telemetry when a slab flushes
- **hci-msv4**: Refuse a gain term that misses the data grid before Ray
- **hci-msv4**: Add the MSv4 hci command with worker actors and an actor writer
- **hci-msv4**: Image worker with one-item read prefetch
- **hci-msv4**: Actor writer assembling time slabs with running means
- **hci-msv4**: Plan one work item per output image
- **hci-msv4**: Per-image MSv4 read and imaging functions
- **weighting**: Add weight_data_msv4 in MSv4 (time, baseline, chan, corr) order
- **gains**: Read QuartiCal gain terms onto MSv4 nodes without dask-ms
- **degrid**: Opt into beam leakage through --product
- **degrid**: --beam-model, --baseline-groups and --antenna-groups
- **degrid**: Apply a meerkat-beams Mueller beam per baseline group
- **deconv**: Choose the .mds frequency fit with --fit-mode
- **imager**: Transfer a model onto a coarser grid
- **imager**: Write the transferred RESIDUAL to FITS
- **imager**: Render --transfer-model-from and take the exact residual in pass 2
- **imager**: Add --transfer-model-from with upfront checks
- **degrid**: Default channels-per-chunk from the .mds band width
- **deconv**: Write band freq/time bounds into the .mds
- **imager**: Record band freq_bounds and time_bounds on .dt nodes
- **imager**: Split task RSS telemetry, add opt-in memray capture
- **imager**: Expose --baseline-groups and --antenna-groups
- **imager**: Per-group beams, storing Re(B) for the cross group
- **imager**: Partition pass 1 by baseline group
- **imager**: Guard baseline-group requests before Ray init
- **imager**: Add antenna classification and baseline-group masks
- **BREAKING:** Retire the MSv2 degrid and give its name to the MSv4 one
- **degrid-msv4**: Add --auto-corrs parameter to degrid-msv4
- **cli**: Register the degrid-msv4 sub-command
- **degrid-msv4**: Add the Ray Serve degridder and driver
- **degrid-msv4**: Add pre-flight model and tangent-point guards
- **degrid-msv4**: Degrid a model into one time/frequency region
- **degrid-msv4**: Build x-major region masks from a region file
- **degrid-msv4**: Create model columns, working around sync_msv2
- **deconv**: Add --mop for the near-perfect-residual products
- **deconv**: Add --eta-in-grad to put the prior in the objective
- **hessian**: Expose the preconditioner's prior term as prior_dot
- **restore**: Store the convolved residual as CRESIDUAL
- **scripts**: Settle the ripple question in the uv plane
- **scripts**: Diagnose the spectral index ripples on a remote datatree
- **scripts**: Profile the frequency prior's Hessian and solve cost
- **scripts**: Measure the frequency prior's gamma cost in max_gamma
- **deconv**: Report the frequency prior spectrum per run
- **deconv**: Add --gp-length-scale and --gp-cap options
- **deconv**: Run cube-level CG when a frequency prior couples bands
- **deconv**: Couple bands in HessTreeRay via a frequency prior
- **deconv**: Add frequency-correlation kernel for the preconditioner
- **cli**: Restore options for the .dt products, drop ray options
- **restore**: Reinstate the clean-beam and fft-residual outputs
- **restore**: Render restored cubes and MFS images to FITS
- **restore**: Read the .dt and write restored products to band nodes
- **fits**: Add drop_bands and psfpars_var to dt2fits

### Build

- **release**: Chore(release) bump commits, and the locked hip-cargo
- **hooks**: Run the locked hip-cargo, and install both hook stages
- **container**: Install the image from uv.lock with a pinned uv
- Split the dev group into dev and test, as the template does
- **BREAKING:** Lightweight-only Python 3.10, and no upper Python cap
- Build the arm64 container on python 3.12
- Split casacore, distributed and x86-only deps into extras

### CI

- Limit Dependabot to security updates, run the locked ruff in pre-commit
- **publish**: Gate a release on ci.yml's three legs
- Drop the actions/cache steps on ~/.cache/uv
- **container**: Take hip-cargo's publish-container workflow
- **acceptance**: Run the slow set on ci.yml's newest Python
- The template's matrix, a lightweight 3.10 job, no skip-checks gate
- Bump the github-actions group across 1 directory with 2 updates
- Make feature-branch container builds opt-in
- Run tests on PRs only; make acceptance opt-in
- Run acceptance on the degrid/residual changes
- **acceptance**: Keep plain PR comments out of the run's group
- Scope the acceptance job read-only and fix its concurrency key
- Run the slow set in acceptance.yml, not on every CI leg
- **docs**: Measure test counts instead of pinning them
- Install BLAS for the casacore leg and actually test the threading layer
- Test aarch64 natively and publish a multi-arch image
- Stop dependabot raising routine version-update PRs
- Stop duplicating runs on dev-* integration branches
- Cache measures data under a constant key, fetch over ftp (#298) ([#298](https://github.com/ratt-ru/pfb-imaging/pull/298))

### Changed

- **imager**: Count raw samples with africanus' own counts output
- **cli**: Regenerate the wrappers with hip-cargo 0.5.0rc2
- **BREAKING:** **deps**: Two extras, full and casacore
- Delete BeamReprojection and the reproject dependency
- Move beam_on_image_grid into utils/beam
- **imager**: Grid each pass-2 partition from its own pieces only
- **gridder**: Form the pass-2 residual in the model visibilities' buffer
- **imager**: Emit pass-1 counts as occupied cells, without a grid scan
- **imager**: Open each MS once in the driver
- **imager**: Form the transfer residual in pass 2 from residual vis
- **beam**: Drop the resamplers beam_on_grid replaced
- **imager**: Place partition beams with meerkat-beams beam_on_grid
- **imager**: Size the pass-1 beam grid per run, refuse past the cube (#365)
- **imager**: Place each partition's beam once, in pass 2 (#365)
- One weight_data kernel on the (time, baseline) grid
- Drop optional_dependency and reduce_counts, test-only now
- Delete dead code; experiments kept out of tree
- **BREAKING:** Rename hci-msv4 to hci; drop the _msv4 module suffix
- **BREAKING:** Retire the dask-ms hci and the dead stokes2vis
- **hci-msv4**: Read flagged images back in parallel Y strips at finalise
- **hci-msv4**: Plan many measurement sets in a process pool
- **hci-msv4**: Write slabs in concurrent strips; cheaper writer adds
- **hci**: Compute the beam reprojection map once per field
- **hci**: Phase clock and per-task telemetry for the legacy driver
- **hci-msv4**: Opt-in cProfile/memray captures of the worker and writer actors
- **hci-msv4**: Per-image worker and writer telemetry, utilisation summary
- **hci-msv4**: Time the driver's phases and dump the Ray timeline
- **imager**: Extract beam placement into beam_on_image_grid
- **imager**: Remove --transfer-residual
- **degrid**: Linear mode interpolates between the chunk's end channels
- **psi**: Build the driver's band-sum dictionary without synthesis scratch
- **deconv**: Band workers read DIRTY/BDIRTY from their own group
- **deconv**: Compile the wavelet jitclass up front only for sara
- **deconv**: Compile the driver's jitclass early, free state for FITS
- **fits**: Dt2fits builds the cube band by band in the output dtype
- **deconv**: PFBSolver owns its model and update instead of copying
- **deconv**: Band workers read DIRTY/BDIRTY per residual, not pinned
- **deconv**: Band workers synthesise in place, without a working copy
- **deconv**: Hold the apparent residual only until it is written
- **deconv**: Scope the gradient to one solve; no PD iterate copy
- **deconv**: One output image shared by the band worker's roles
- **deconv**: One padded raster in HessianTree.dot
- **deconv**: Free the gradients while the backward step runs
- **deconv**: Hold each of the driver's cubes once
- **deconv**: Lean in-place CG for the band-coupled forward solve
- **deconv**: Reweight l21 from one analysis of the band sum
- **deconv**: Hold each band's dual in two coefficient buffers
- **deconv**: Fused kernels and pruned FFTs in HessianTree.dot
- **deconv**: Reuse the driver's cubes and do its arithmetic in numba
- **deconv**: Hold the l21 dual in the band workers
- **imager**: Keep one BeamWizard per worker; robustness > 2 is natural
- **imager**: Skip pass-1 uv counts under natural weighting
- **imager**: Store pass-1 uv counts sparse ([#364](https://github.com/ratt-ru/pfb-imaging/pull/364))
- Thread and merge angles in the meerkat-beams rotation average
- **hci-msv4**: Freeze gc in the actors so per-call collects are cheap
- **hci-msv4**: Plan one measurement set at a time
- **hci-msv4**: Read each flagged time block once in finalise
- **hci-msv4**: Free a worker when its image is done, not when stored
- **hci**: Move dask-ms-free helpers to utils/hci_common
- Share the baseline-group preflight between imager and degrid
- **gridder**: Free each partition before the next is streamed in
- **imager**: Write pass-2 partitions in row slabs
- **gridder**: Let pass 2 compute imaging weights in place
- **imager**: Detach loaded scratch pieces from the open tree
- **weighting**: Accumulate uv counts into a single grid
- **imager**: Retire the wholesale MS cache eviction
- **misc**: Fit the clean beam on a bounded window
- **imager**: Read MFS PSFs from the .dt, not task returns
- **imager**: Stream uv counts through the scratch store
- **imager**: Compare dish diameters exactly, drop the clustering tolerance
- Delete the two opt oracles nothing calls
- Replace DaskMSStore with plain fsspec
- **degrid-msv4**: Degrid each region on its own bounding box
- **msv4**: Share node selection between imager and degrid-msv4
- **msv4**: Lift get_engine and add shared node selection
- Keep the deconv path free of optional dependencies
- **hessian**: Apply the frequency prior with the fused numba kernel
- **gauss**: Add a fused numba kernel for the frequency congruence
- **restoration**: Pure .dt restoration functions, three flux scales

### Dependencies

- Require the pfb-model-spec 0.2.0 and codex-africanus 0.4.6 releases
- Use the merged africanus averaging counts on master
- Bump the python-security group across 1 directory with 4 updates
- Lock pfb-model-spec at landmanbester/pfb-model-spec#58's head
- Add smoove to the full extra and require hip-cargo 0.5.0
- Bump astral-sh/uv from 0.13.9 to 0.13.10 in the docker group
- Meerkat-beams>=0.4.0rc2, the first without a <3.14 cap
- Xarray-kat>=0.0.9 replaces the katpoint<1 cap
- Hip-cargo 0.5.0rc2 and the meerkat-beams/pfb-model-spec rcs from PyPI
- Python-casacore 3.8.1, the first with a cp314 wheel
- Pin meerkat-beams at #64 with flip_y in point gains
- Pin meerkat-beams at #64 and declare numba
- Cap katpoint below 1.0 for xarray-kat
- Depend on meerkat-beams' flip_y branch
- Test meerkat-beams main (#60) and follow its renames
- Lift zarr<3, keep writing the v2 format
- Require python>=3.11
- Drop dependencies nothing imports
- Bump the python-security group across 1 directory with 3 updates
- Pfb-model-spec >=0.1.0 from PyPI instead of the git source
- Meerkat-beams >=0.3.0 from PyPI instead of the issue41 branch
- Track pfb-model-spec issue39 and meerkat-beams issue41
- Bump certifi
- Bump aiohttp
- Require meerkat-beams 0.2.0 and drop the issue39 git source
- Lock meerkat-beams issue39 at the hardened speed options
- Pick up pfb-model-spec's multi-region beam terms
- Bump the python-security group across 1 directory with 2 updates
- Pick up pfb-model-spec's tent frequency fit
- Pick up pfb-model-spec's flux-conserving remap
- Track pfb-model-spec main
- **BREAKING:** Adopt pfb-model-spec 0.1 (.mds spec 0.1, (Y, X), Stokes axis)
- Bump the python-security group across 1 directory with 6 updates
- Bump xarray-ms/arcae for the #177 and arcae#241 fixes
- Require meerkat-beams 0.1.0 and test the real group beam path
- Move to xarray-ms/arcae 0.4.0a11 and drop the column fallback
- Pin xarray-ms write support and track pfb-model-spec main
- Unify the nine open dependabot PRs into one lock update

### Documentation

- Record shared FITS header location and regression coverage
- Clarify coefficient scale fallbacks and grouping
- **deconv**: Describe subband thresholds and refresh test counts
- **imager**: Document the L2 kernel and its return value
- D72 records equal-count bins and why smoothing was dropped
- Record L2 reweighting (D72) and its glossary terms
- Record the counts density (D71) and its glossary terms
- **agents**: Never write the acceptance command in a passing comment
- The arm64 image has no casacore
- Drop references to the 3.10 zarr<3 line and the `all` extra
- **readme**: Python support, release candidates and pip on 3.14
- **examples**: Drop the examples for removed recipes and commands
- **wiki**: Record the two extras and the lightweight-only 3.10 (D70)
- **wiki**: Name the lightweight and full installs in the glossary
- **rules**: Count the real-beam hci skips on full-only installs
- **wiki**: Hci's injection gain takes flip_y too (D69)
- **wiki**: Record hci's per-image pointing and the shared placement (D69)
- Record the #424 review's budget fixes (D68)
- Record the imager's core and memory budgets (D68)
- **wiki**: Record pass 2 holding one partition at a time
- Record the com08 measurements in D66 and D67
- Follow the review fixes in D65 and mark the pre-D65 experiment
- **wiki**: Record the pre-pass-2 reductions (D65) and revise D28
- **wiki**: Note the interim flip_y beam orientation
- **wiki**: Restamp three pages after the beam_on_grid swap
- **wiki**: Restamp design-decisions and imager-pipeline after the review fixes
- **wiki**: Restamp design-decisions and imager-pipeline after #365
- **experiments**: Time partitions pass step 0 at a deconvolved model (#401)
- **experiments**: Measure the time-averaged beam in the gradient (#401)
- Built-in profiling in the agent docs; salvage experiments
- **wiki**: Restamp design-decisions after #376/#380
- **wiki**: Verify and restamp all five pages
- Make the branch container tag opt-in, maintainer-set
- Drop stale spi/.dds/s3fs references found in review
- Retire the remaining legacy .dds references
- Transient-injection end-to-end test is done
- Cite #393 in D61
- One hci; record the retirement as D61
- **hci-msv4**: Which entry points the spawned planning pool is safe under
- D60 reprojection cache memory and writer threads; help text; counts
- Msv4_issues 9, secondary-column probe cost on open; test counts
- --spatial-chunk in the hci-msv4 architecture note
- Test counts
- Test counts
- Reading the hci and hci-msv4 timing telemetry; test counts
- D55 beam evaluation frequency, D59 real-data result
- Record the #355 beam-orientation fix in D55 and the orientation page
- **degrid**: --integrations-per-chunk sets the beam's time resolution
- Restamp the degrid and imager pages after the review fixes
- D60 records --transfer-residual; stamp the degrid and imager pages
- D59 records the one-channel rule and the exact beam preflight
- D59 linear-in-frequency degrid; amend D39, D53, D55
- Fix the CG docstring's D-number and the coupled-path CG stat
- D58 on the float32 dual re-sync, its scope and the FITS copy
- D58 on --single-precision-dual; test counts
- D58 on the FITS phase and the early jitclass compile
- D58 on numba keeping jitclass-compile frames alive
- D57 with the com08 step-size sweep
- Deconv memory layout (D58) and the PD step size (D57)
- How to profile pfb deconv
- Re-stamp the imager pipeline page at the beam-caching change
- Re-stamp the imager and memory wiki pages at the review fixes
- SIGMA as msv4 issue 8, the gains-test debt, D56 promise rule
- **wiki**: D56 differences from hci and the review fixes
- **wiki**: D56 and memory notes for the hci-msv4 fix wave
- **hci-msv4**: Rewrite stale worker help, state the shared-filesystem need
- **hci-msv4**: Record that FLAG_ROW is ignored when FLAG exists
- **wiki**: Cite hci-msv4 agreement source, fix cancel and RAM wording
- Hci-msv4 architecture, writer decision and memory notes
- **rules**: Correct collected test counts
- D55 cites #355 and pfb-model-spec#36
- D55 consequences, stale citations, branch image tag
- D55, degrid applies the primary beam
- Deconv's model-fit comment no longer assumes a Legendre series
- D52 for transfers onto any cell size
- Imager-pipeline notes the transferred RESIDUAL FITS
- Transfer coverage is checked after pass 2
- Wiki for the Copilot review fixes on #352
- Link the degrid beam follow-up issue (#353)
- Wiki for the transfer memory fix, apparent refusal and coverage wording
- Correct D50-D54 coverage-check and weights wording
- Wiki and rules for .mds spec 0.1, sampling fields and model transfer
- **wiki**: Progress lines are logged, not printed
- Take timings and peaks from runs without memray
- **wiki**: Record the scratch-piece detach measurement
- **wiki**: Record the #339 image-size memory measurements
- Record baseline-group partitioning decisions D46 and D47
- Restore measured bounds and kernel invariants to D30
- Close the review findings and harden the gates
- State the layering contract in the wiki index
- Drop the completed look-ahead item and collapse a fixed MSv4 issue
- Remove the msv4-memory-patterns redirect stub
- Cut CLAUDE.md to routing and always-on lessons
- Dedupe the Typer section and repair a corrupted line
- Cut architecture.md sections 6 and 8 to imperatives
- Move test-suite rationale to D44/D45, sharpen the rules
- Tombstone D2, D14, D43 and tighten Known debt
- Reflow D19-D23 and trim D28, D29
- Cut narrative from D22, D24, D26, D38
- Cut investigation narrative from D30
- Add consistency gates for the wiki and agent files
- Correct test counts after the dot-segment cases
- Restamp design-decisions after citation fix
- Correct stale rule, wiki and pyproject test-loop references
- Record the measured suite timings and fixture discipline
- Fold deleted primal_dual's nu note into primal_dual_numba
- Stamp wiki pages verified at ec5e7f7
- Update test count and add .superpowers to .gitignore
- Explain why [casacore] fails on aarch64, with a reproducer
- State exactly what still requires python-casacore
- **wiki**: Stamp the pages touched by the degrid retirement
- **wiki**: Record region-bbox cropping in D38 and memory-and-ray
- **wiki**: Stamp last_verified_commit for the D38 writer question
- Retest tricolour's to_msv2 deadlock on a11; record writer question
- Record the Serve event-loop watchdog trap
- Record that closing does not reach dropped-but-unclosed handles
- Record upstream's close-and-reopen advice on arcae#241
- Cite ratt-ru/xarray-ms#177 for the structure leak and eviction gap
- Re-measure the MSv4 open/close ratchet and localise it
- **wiki**: Stamp last_verified_commit for the a11 bump
- Cite ska-sa/arcae#241 for the addcols resync bug
- Make the handle-poisoning reproducer pure arcae
- Track upstream MSv4 issues with runnable reproducers
- **wiki**: Stamp last_verified_commit for the column-creation gotcha
- **wiki**: Stamp last_verified_commit for the degrid cache fix
- Cite ratt-ru/xarray-ms#171 in the column-creation workaround
- Correct suite timings to the measured 722-test run
- **wiki**: Record the degrid-msv4 decisions and MSv4 write gotchas
- **wiki**: Correct D14's arcae version claim to a commit constraint
- Document the extras and the aarch64 install
- Correct the fast-loop test count after #321
- Explain why hci's zarr coords need rounding (#155)
- Deconv/ is the composable solver, not SARA/Hogbom/Clark
- **wiki**: Stamp design-decisions at the issue310-311 tip
- Note that gh issue view and gh pr edit need gh api here
- **wiki**: Stamp design-decisions at the issue312 tip
- Cite the driver-level frequency prior test in D30
- Record the frequency-prior preconditioner as D30
- Record restore's flux scales and MFS clean beam as D29
- Link D28's open FITS item to #302
- Record effective freq_out and beam frequency as D28

### Fixed

- **hci**: Fit mean beams from contributing PSF chunks
- **fits**: Accept any Stokes subset and name unevenly spaced planes
- **hci**: Validate FITS Stokes before replacing the output cube
- **fits**: Centre cropped and padded HCI PSF products
- Label FITS polarization planes from the stored Stokes products
- Validate grouped L1 reweighting at construction
- Preserve the unit L1 scale for constant coefficients
- **container**: Install git for locked source dependencies
- **imager**: Propagate Stokes noise through averaging for L2 reweighting
- **deconv**: Take the robust l1 scale from the image, once for all bases
- **imager**: Recut L2 bins to stay equal-count; histogram weighted samples
- **deconv**: Harden the reweighting guard and the unused-weights warning
- **deconv**: Require a reweighted solve before converging
- **container**: The arm64 image installs `full` only
- **cliff**: Keep the (#N) references, drop the tags
- **container**: Let non-root runs read the measures and cache matplotlib
- **container**: Keep uv.lock in the Docker build context
- **recipes**: Spotless passes --ncpu/--mem-limit to the imager
- **imager**: Re-read Ray's free resources until the view settles
- **imager**: Name the casacore extra before Ray starts when rephasing
- **hci**: Evaluate every beam about the image's own pointing
- Move the imager's callers to --ncpu and --mem-limit
- **imager**: Budgets the #424 review found unsafe (#399)
- **imager**: Cap numba threads at each task's claim; collect on failure
- **imager**: Reap idle workers so pass 1's do not sit out pass 2 (#399)
- **hci**: Silence the xarray-ms warnings as imager and degrid do
- **imager**: Touch the scratch only after every set-up refusal
- **imager**: Size counts grid on |uvw|, and follow-ups from review
- **imager**: Rotate katbeam coordinates on the shared beam axis
- **imager**: Check pass-2 predictions in float64 and before writing
- **weighting**: Record the off-grid weight in the counts scatter
- **imager**: Keep the beam grid two cube pixels inside the cube (#365)
- **deconv**: Carry best_rms over a resume only beside a MODEL_BEST
- **deconv**: Store best_rms so a resume cannot regress MODEL_BEST (#380)
- **opt**: Refuse maxit < 1 in PrimalDual and ForwardBackward (#377)
- **deconv**: Sara on non-square images (#376)
- Address the #395 review
- Loose ends from the adversarial review of #393
- Keep test_hci collectable without [casacore]; pin hci casacore-free
- Cap hci-msv4 planning processes and the open-file target
- **hci**: Rechunk psf2 to the PSF's own chunk in the means pass
- Raise the soft open-file limit in the driver and every Ray worker
- **hci**: Clip the cube's spatial chunk to the image, not the PSF
- **imager**: Stop storing the single-field beam mirrored east-west
- **imager**: Check beam frequencies on the driver before Ray
- Address the adversarial review of the degrid/residual changes
- **degrid**: Keep the anchor on the chunk's side of a clamp kink
- **degrid**: Predict one-channel chunks flat; check only evaluated beam frequencies
- **deconv**: Write the band workers' captures when a run raises
- **deconv**: Keep the driver's overlapped work out of dual_begin's round trip
- **opt**: Refuse non-C destinations in the ravel-writing kernels
- **hessian**: Allocate HessianTree.dot's output C-ordered
- **deconv**: Clock load_band again, not the _image_out helper
- **deconv**: Warn when --single-precision-dual has no dual to hold
- **deconv**: Re-sync the band-summed dual from a float32 held dual
- **deconv**: PD primal step uses nu as the squared frame bound
- Address the adversarial review of the profiling branch
- **degrid**: Silence Ray Serve's start-up and lifecycle logging
- **degrid**: Drop meerkat-beams' BDS-only warning and replica chatter
- **degrid**: Silence Ray Serve's per-request access log
- **baselines**: Fall back to meerkat-beams' own cache for group beams
- **hci-msv4**: Keep every worker busy when the block window is narrow
- **hci-msv4**: Register the cab, check correlation order, tidy tests
- **hci-msv4**: Refuse bad options before I/O; per-Stokes l2 reweighting
- **hci-msv4**: Match gains by field, read only the region, refuse no antennas
- **hci-msv4**: Validate max_simul_chunks, keep the original error on kill
- **gains**: Match gain partitions for channel subsets and any order
- **hci-msv4**: Wrap field RA, validate chunking, full spw for transients
- **hci-msv4**: Gc.collect in finally at writer method boundaries
- **hci-msv4**: Keep NaN PSF parameters for zero-weight Stokes
- **hci**: Dedupe pointings as (ra, dec) pairs for the default phase centre
- **degrid**: Add model columns only after the beam preflight
- **degrid**: Refuse --antenna-groups that would be ignored
- **degrid**: Let ducc divide by n, through pfb-model-spec's multi-region API
- **degrid**: Log like the imager -- telemetry, memray, xarray-ms filters
- **imager**: Check transfer frequency coverage at the rendered frequencies
- **imager**: Take time_bounds from each row's own integration edges
- **imager**: Start Ray after the transfer geometry checks
- **imager**: Say when the coverage warning falls back to band centres
- **imager**: Refuse an apparent-flux transfer model
- **imager**: Stop pinning a partition through the transfer sweep
- **imager**: Release pass-2 vis buffers before the transfer residual
- **ray**: Let the worker hook's TBB warning through
- **imager**: Explain missing baseline-group beams before building them
- **ray**: Keep meerkat-beams' INFO lines out of worker output
- **logging**: Open the run log before imager/deconv validation
- **logging**: Render progress telemetry verbatim on the console
- **misc**: Log the fitcleanbeam fit warning instead of printing it
- **logging**: Send progress lines and uncaught errors to the log file
- **imager**: Load MSv4 and scratch data detached from their trees
- **memprof**: Make memray captures safe for cluster runs
- **deconv**: Keep the .mds fit an output, and drop bad recovery advice
- **deconv**: Write the .mds, with the real image-centre offset
- **imager**: Refuse --gain-table instead of silently ignoring it
- Use ducc0's exact epsilon boundaries, and refuse non-finite ones
- Default --epsilon to 1e-5 so --precision single works
- **imager**: Build only the beam wizards the data needs; refuse NaN diameters
- **imager**: Surface the Re(B) diagnostic and refuse an ignored option
- **tests**: Give MS-writing tests a private copy of the session MS
- **tests**: Image a sky that was actually injected
- **degrid-msv4**: Stop Ray Serve binding a port we never use
- **degrid-msv4**: Act on review findings before merge
- **degrid-msv4**: Drain one below the cap before submitting
- **degrid-msv4**: Tie the in-flight bound to what replicas accept
- **degrid-msv4**: Stop Serve killing replicas on long work items
- **degrid-msv4**: Create columns through a single-instance MAIN table
- **degrid-msv4**: Load the model once per replica, not once per work item
- Quick fix for degrid-msv4
- **degrid-msv4**: Address Copilot review on #329
- **degrid-msv4**: Build the work list before starting Serve
- **arm**: Choose numba's threading layer from what is installed
- **hci**: Make --target recentre the scaffold, not just the workers
- **deconv**: Mop against the data gradient, not the eta-corrected one
- **deconv**: Close four review gaps in the frequency prior
- **convolution**: Reject xy-ordered grids instead of returning NaN
- **scripts**: Self-check the statistic that is reported, not the worst bin
- **scripts**: Fail loudly when the ripple cutout has no pixels
- **restore**: Make the common restoring resolution a Loewner envelope
- **convolution**: Use the closed-form Gaussian transform ratio
- **deconv**: Invalidate cached hess_norm when preconditioner options change
- **restore**: Keep every correlation in the clean-beam images
- **misc**: Google-style docstring and gausspari shared-triple test
- **misc**: Add yx_order to convolve2gaussres and fix gausspar branch
- **scripts**: Score the uv grid transform on support when weights are flat
- **scripts**: Wsum-weight the eigenvector FITS frequency in max_gamma
- **scripts**: Compare band centres against freq_nominal, not freq_out
- **fits**: Order .dt cube planes by bandid
- **imager**: Reduce band freq_out over partitions by wsum
- **imager**: Weight partition BEAM over all concatenated pieces
- **imager**: Evaluate the beam at the effective band frequency

### Miscellaneous

- Ignore per-developer agent setup
- Make AGENTS.md the canonical agent guide
- **cliff**: Mark breaking commits and drop doubled PR numbers
- Qualify the meerkat-beams PR reference in pyproject
- **imager**: Move --max-field-of-view to the Imaging help panel
- **scripts**: Move profiling scripts to scripts/profiling and fix them
- Set the container tag to the branch name
- Set the container tag to the branch name
- Set the container tag to the branch name
- Configure agent skills
- Ignore docs/qcal_issues.md
- Point the container image at the profiling branch
- Drop the inert .rayignore and its runtime_env plumbing
- **scripts**: Rename test_spi_ripples.py to check_spi_ripples.py

### Other

- Evaluate injection beam about each snapshot's pointing (OTF)
- Revert "deps: require python>=3.11"

### Testing

- **imager**: Use inverse complex variance in the L2 transfer fixture
- Loosen the robust-scale tolerance; note the orthonormal assumption
- Pin L2's frequency shift and image mode's histogram path
- Pin --weight-density end to end, and note hci and zero weights
- Adopt hip-cargo 0.5.0rc2's test_roundtrip.py and test_extras.py
- **memplan**: Allow for host memory moving between two samples
- Pin the pre-commit ruff to the locked ruff (template test)
- **hci**: Skip the real-beam tests where the L cube cannot be fetched
- Let the pass-1 stub take .options, as pass 1 now submits through it
- Pin init_ray's memory budget and idle-worker reaping
- Pass radec_to_lm plain (ra, dec) pairs in the injection test
- Port the shared hci coverage to hci-msv4; imager tests to arcae
- **hci-msv4**: Ramp images so a misplaced read-back strip fails finalise
- **hci-msv4**: Dispatch stubs report the worker and writer telemetry
- Drop the flaky timing band from the ActorCapture test
- **degrid**: Imaging DATA-MODEL_DATA reproduces deconv's residual
- **degrid**: Linear prediction beats flat on a tent model
- **imager**: Group wizards are built with lambda/D extrapolation
- Check the worker-held l21 dual on 3 bands, not 2
- Request sky_truth wherever a test asserts on DATA
- Extract a pristine test MS per session and guard its writers
- **hci**: Fill the columns the model-column test subtracts
- **hci-msv4**: Guard the hci-msv4 import path itself against dask-ms
- **hci-msv4**: Cover data-resolution gains and several bands
- **degrid**: Use the plural kernel wrapper
- **degrid**: Serve wiring with a real L-band beam (staged)
- **imager**: Assert the transferred BRESIDUAL nulls too
- **degrid**: Run the driver with the derived channel chunk
- **degrid**: Pin Stokes plane selection in degrid_region
- **hci**: Request sky_truth in test_hci_writes_cube
- Restore dot-segment coverage and harden shared fixtures
- Share one imager run between the gt and per-partition tests
- Run test_naming on installs without dask-ms
- Warn that mop_ds is lazily backed and must not be written
- Share the identical default-mop driver run
- Share one imaged ground-truth tree across the e2e tests
- Share the band pool across the remaining Ray consumers
- Restore pool monkeypatches in test_hess_tree_ray
- Share one BandWorkerPool across test_hess_tree_ray
- Pin BandWorkerPool.shutdown killing its actors
- Add a session-scoped BandWorkerPool fixture
- Treat a broken casacore as broken dask-ms, and xfail it on arm
- Probe casacore for real, so a broken one fails once
- Check ducc0 numerically, and give aarch64 real imaging coverage
- **degrid-msv4**: Add legacy parity and end-to-end null tests
- Cover the extras split and skip MS tests without casacore
- **hessian**: Pin the frequency prior's effect on M's spectrum
- **deconv**: Cover the deconv driver with the frequency prior enabled
- **deconv**: Keep the frequency-prior tests off the fast dev loop
- **deconv**: Pin that the frequency prior cannot move the fixed point
- Split fast and slow tests so the dev loop runs in 93s
- **restore**: End-to-end imager-deconv-restore ground truth
- **restore**: Guard that the apparent product beams before convolving


## [0.0.11] - 2026-07-28

### Added

- Add eta-mode and eta-clip parameters
- **scripts**: Report M's spectrum and adjointness in max_gamma
- **cli**: Loud deprecation banners for v0.1.0-retired subcommands
- **scripts**: Decompose transient localisation error along the chain
- **scripts**: Katpoint vs measures UVW check against an MS
- Use pfb-model-spec model_to_ds in core.deconv
- **scripts**: Deconv_qa.py -- diagnostic plots for deconv --debug output
- **deconv**: Per-iteration chi2 and uv-binned residual profiles (--debug)
- **deconv**: Per-partition debug FITS (--fits-per-partition)
- **imager**: Store the beam-attenuated dirty BDIRTY per band (D23)
- **gridder**: Beam-attenuated gradient residual (D23)
- **BREAKING:** **deconv**: Eta is a fraction of the total wsum
- **cli**: Imager product-selection options
- **imager**: Fits-per-partition sanity-check FITS
- **imager**: Beam FITS output
- **imager**: Psf compute toggle with a deconv guard
- **imager**: Band-level BEAM; drop the redundant RESIDUAL
- **imager**: Fold the wgridder n-term into the stored BEAM (D22)
- **imager**: Pass-1 primary beams on the image grid (#281)
- **imager**: Rephase to a common phase centre; --phase-dir/--target
- **scripts**: MeerKLASS joint-imaging mosaic harness
- Add a similar fix for the beams cache as used for the numba cache
- **hci**: Accept MeerKAT band names for --beam-model

### Build

- Keep pfb-imaging[full] out of the dev group
- Install meerkat-beams from PyPI
- Update hip-cargo>=0.3.0
- Add stimela to dev dependencies. add transient astrometry test recipe
- Depend on pfb-model-spec>=0.0.2

### CI

- Run CI on dev-* integration branches
- Authenticate app token with client-id

### Changed

- Let the wgridder choose sigma_min and sigma_max itself
- **BREAKING:** **hci**: Support only meerkat-beams, band given separately
- **BREAKING:** Migrate model-spec functionality to pfb-model-spec (#286)
- **BREAKING:** Retire init/grid/kclean/sara/fluxtractor subcommands
- **deconv**: (Y, X) Hessian, band workers and driver; e2e green
- **imager**: (Y, X) scratch beam, .dt dims and FITS write-out
- **gridder**: (Y, X) image order in grid_partition and residual
- **hci**: Make image-space arrays (Y, X)-ordered end to end
- Hoist deferred imports to module scope; document the rest

### Documentation

- **wiki**: Stamp the merged pages at the merge commit
- **wiki**: Carry the phase-centre comparison fix into mosaicing
- **wiki**: Record D20 and retire the zarr-beam debt
- **wiki**: Stamp D24 at the w-term fix commit
- **wiki**: D24 hci transient-injection rephasing convention
- Update wiki with preconditioner consistency notes
- **wiki**: Stamp design-decisions after the #286 migration
- **wiki**: D23 beam-attenuated gradient; D7/primer/tree-layout updated
- **wiki**: Imager product selection and band-level BEAM
- **wiki**: D21 rephasing decision; feat(scripts): acceptance mode fixes
- Single-front-end pipeline docs after legacy retirement
- **wiki**: Record (Y, X) canonical order on the imager path (D20)
- Add instructions for cleaning up after an interrupted run
- **wiki**: Record per-user numba cache default (D18)
- **cli**: Describe the per-user numba cache default
- Retire the casacore lazy-import exception from the rules
- Unify .dt placeholder; require documented lazy imports
- Fold specs/plans into the LLM wiki, make them ephemeral (#275) ([#275](https://github.com/ratt-ru/pfb-imaging/pull/275))

### Fixed

- Fix single precision output for imager command
- **imager**: Drop NaN-padded and fully flagged rows in pass 1
- **gridder**: Mask degrids against xarray-ms NaN row padding
- **hci**: Only create the FITS folder when FITS are written
- **init**: Compare phase-centre offsets by magnitude, with RA wrap
- **fitcleanbeam**: Stop warning on the correctly-handled emaj/emin axis swap in fitcleanbeam
- **hci**: Correct w-term sign in transient-injection fringe
- **hci**: Differential rephasing to cancel measures-vs-MS systematic
- **hci**: Correct w_diff sign in rephased transient injection
- **hci**: Scale injected transients by 1/n
- **hci**: Correct w-term sign in transient-injection fringe
- **fitcleanbeam**: Stop warning on the correctly-handled emaj/emin axis swap in fitcleanbeam
- Params in claude recipe
- Params in claude recipe
- **hci**: Differential rephasing to cancel measures-vs-MS systematic
- **hci**: Correct w_diff sign in rephased transient injection
- **hci**: Scale injected transients by 1/n
- Correct default fits path in test_imager.py
- Test oversampling beam patterns before reprojection
- **BREAKING:** **deconv**: Feed the forward solver the exact beam-attenuated gradient
- Post-review wave -- old-.dt guard, doc corrections, orphan sweep
- Default numba cache dir to a per-user temp directory (#276) ([#276](https://github.com/ratt-ru/pfb-imaging/pull/276))
- Also pass MBEAMS_CACHE_DIR into raylets
- Normalise negative phase-centre RA into [0, 2*pi)
- **hci**: Eagerly compute mappings and release MS handles per MS
- **hci**: Reinstate beam reprojection with measured axis conventions
- **build**: Use rev-kind hip-cargo source; add .dockerignore
- **docker**: Drop baked-in shared numba cache dir
- Default numba cache dir to a per-user temp directory
- **model2comps**: Replace dead log_inputs decorator with log_options_dict

### Miscellaneous

- Point container image at the dev-0.1.0 branch tag
- **scripts**: Add split_ms.py MS subset helper
- Record origin/main as merged (content already present)
- Merge scatbeams into imager-rephase-and-reproject
- Change defaults in transient injection reproducer
- Add a couple of clarifying comments
- Sensible default fits and log directories
- **wiki**: Point last_verified_commit at a pushed sha
- Merge in main

### Other

- Use `suricat-beams` to construct the beam cubes in `hci` (#237) ([#237](https://github.com/ratt-ru/pfb-imaging/pull/237))
- Radiomesh-backed weight_data: stable numba cache across processes (#274) ([#274](https://github.com/ratt-ru/pfb-imaging/pull/274))
- Add minimal LLM wiki (#271) ([#271](https://github.com/ratt-ru/pfb-imaging/pull/271))
- Generalise deconvolution interface and define operator/algorithm protocols (#269) ([#269](https://github.com/ratt-ru/pfb-imaging/pull/269))
- Combine functionality of `init+grid` into separate `imager` sub-command that produces a unified `xarray.DataTree` intermediary data product (#252) ([#252](https://github.com/ratt-ru/pfb-imaging/pull/252))
- Pass --ray-address "local" by default (#255) ([#255](https://github.com/ratt-ru/pfb-imaging/pull/255))

### Testing

- Add a script to compare imager to wsclean
- Guard NaN-UVW padding out of degrids and the .dt
- Print expected vs detected positions of injected transients in the check_injected_transients script
- **pfb**: Add a test for preconditioner consistency
- Point deconv tests at the fits/ output subdir (35c5c39)
- N-term Hessian study -- fold 1/n into the beam, don't flip ducc
- **deconv**: Bands with unequal partition counts run end to end
- Legacy tests clear persistent fixture flags before imaging
- Deconv ground-truth recovery; drop legacy-sara oracle
- Port per-Stokes flux coverage from init+grid to imager
- Brute-force DFT oracle for the imager dirty image
- Ground-truth imager test via WCS; drop init+grid oracle
- Deterministic predicted-sky + flags fixture for the imager
- Pin cache-dir defaults to /tmp; align docs with hard-coded root


## [0.0.10] - 2026-06-02

### Added

- **hci**: Add original phase dir to cds
- **hci**: Change --cube-to-fits flag to --fits-vars list to write out multiple data products
- **hci**: Add channels-per-bin parameter to allow finer freq resolution when correcting for beam
- Default to barycenter for phase-dir when imaging multiple fields

### Build

- Allow python 3.10 for lightweight installs (#249) ([#249](https://github.com/ratt-ru/pfb-imaging/pull/249))
- Update hip-cargo dependency

### CI

- **deps**: Bump idna from 3.11 to 3.15 (#246) ([#246](https://github.com/ratt-ru/pfb-imaging/pull/246))
- **deps**: Bump urllib3 from 2.6.3 to 2.7.0 (#240) ([#240](https://github.com/ratt-ru/pfb-imaging/pull/240))

### Dependencies

- Bump the python-major group across 1 directory with 3 updates (#248) ([#248](https://github.com/ratt-ru/pfb-imaging/pull/248))
- Bump the python-minor-patch group across 1 directory with 5 updates (#247) ([#247](https://github.com/ratt-ru/pfb-imaging/pull/247))
- Depend on uritypes branch of hip-cargo
- Add distributed dependency back in (still needed for degrid)

### Fixed

- Don't set NUMBA_NUM_THREADS in set_envs() (#250) ([#250](https://github.com/ratt-ru/pfb-imaging/pull/250))
- Comment reprojection block
- **tests**: Don't set NUMBA_NUM_THREADS in set_envs and remove hardcoded env vars from CI
- **hci**: Remove beam flipping hack that aligns reprojected suricat beam with output fits files
- **init**: Make sure ra lies in [0, 2*pi) and enforce single phase dir over all datasets. Make time ordering optional (only really required when applying gains)
- **hci**: Negate sign of phase when injecting transients
- Make sure numba cache dir is always mounted in container
- Set must_exist to false for log-directory
- Pass computed and possibly rounded phase-dir through to stokes2im
- **hci**: Pass mean freq to beam_for_band. test(hci): Add basic hci tests
- **mappings**: Don't re-use nchan for each SPW across different MS's
- Make out_ra/out_dec size 1 after computing barycenter

### Miscellaneous

- Merge in main
- Comment some todos
- Update hip-cargo in uv.lock and regenerate cli definitions

### Other

- Fatalii Busy Week hot fixes branch (#243) ([#243](https://github.com/ratt-ru/pfb-imaging/pull/243))
- Support reading directly from the MeerKAT archive + transition to MSv4 format (#245) ([#245](https://github.com/ratt-ru/pfb-imaging/pull/245))
- Reverse dependency constraint. (#242) ([#242](https://github.com/ratt-ru/pfb-imaging/pull/242))
- Add super-uniform/robust weighting (#236) ([#236](https://github.com/ratt-ru/pfb-imaging/pull/236))

### Testing

- **CI**: Update measures mirror
- Write all test outputs to tmp directory
- **hci**: Assert injected transient flux vs time and frequency
- **hci**: Assert injected transient lands at expected pixel
- Session scope MS reads, prune parameterisations (#235) ([#235](https://github.com/ratt-ru/pfb-imaging/pull/235))


## [0.0.9] - 2026-04-17

### Added

- Hci running through with suricat-beams

### Build

- PEP 639 compliance

### Other

- Add log-directory and fits-output-folder outputs (#234) ([#234](https://github.com/ratt-ru/pfb-imaging/pull/234))
- Correct Directory types (#233) ([#233](https://github.com/ratt-ru/pfb-imaging/pull/233))


## [0.0.9rc1] - 2026-04-13

### Build

- Update africanus and hip-cargo (#228) ([#228](https://github.com/ratt-ru/pfb-imaging/pull/228))

### CI

- **deps**: Bump docker/build-push-action from 6 to 7 (#187) ([#187](https://github.com/ratt-ru/pfb-imaging/pull/187))
- **deps**: Bump actions/cache from 4 to 5 (#173) ([#173](https://github.com/ratt-ru/pfb-imaging/pull/173))
- **deps**: Bump actions/checkout from 4 to 6 (#169) ([#169](https://github.com/ratt-ru/pfb-imaging/pull/169))

### Fixed

- Using python3.11 in actions to fix update-cabs workflow (#227) ([#227](https://github.com/ratt-ru/pfb-imaging/pull/227))

### Miscellaneous

- Reset changes from last release attempt. tell dependabot to ignore distributed and pin back to dask compatible version (#229) ([#229](https://github.com/ratt-ru/pfb-imaging/pull/229))

### Other

- Prepare for 0.0.9 release (#220) ([#220](https://github.com/ratt-ru/pfb-imaging/pull/220))
- Fix #217: Fix (hopefully) PSF fitting code and add tests (#218) ([#218](https://github.com/ratt-ru/pfb-imaging/pull/218))
- Fix flux suppression issue in `hci`  (#215) ([#215](https://github.com/ratt-ru/pfb-imaging/pull/215))
- Remove dirt comment (#208) ([#208](https://github.com/ratt-ru/pfb-imaging/pull/208))
- Useapptoupdatecabs2 (#207) ([#207](https://github.com/ratt-ru/pfb-imaging/pull/207))
- Add ability to dispatch update cabs manually [skip ci] (#205) ([#205](https://github.com/ratt-ru/pfb-imaging/pull/205))
- Fix update cabs workflow (#204) ([#204](https://github.com/ratt-ru/pfb-imaging/pull/204))
- Consolidate dependabot PRs (#202) ([#202](https://github.com/ratt-ru/pfb-imaging/pull/202))
- Transition to `hip-cargo` format (#176) ([#176](https://github.com/ratt-ru/pfb-imaging/pull/176))
- Fix signs of injected transient (#172) ([#172](https://github.com/ratt-ru/pfb-imaging/pull/172))


## [0.0.8] - 2025-10-21

### Other

- Keep dims when converting model to Stokes in stokes2im (#168) ([#168](https://github.com/ratt-ru/pfb-imaging/pull/168))
- Tmpdirout (#166) ([#166](https://github.com/ratt-ru/pfb-imaging/pull/166))
- Make temp-dir an output
- Add temp-dir for synchronizer, remove upper padding limit, make output name explicit (#165) ([#165](https://github.com/ratt-ru/pfb-imaging/pull/165))


## [0.0.7] - 2025-10-06

### CI

- **deps**: Bump actions/setup-python from 5 to 6 (#152) ([#152](https://github.com/ratt-ru/pfb-imaging/pull/152))
- **deps**: Bump abatilo/actions-poetry from 3 to 4 (#134)
- **deps**: Bump pypa/gh-action-pypi-publish from 1.12.2 to 1.12.4 (#133)

### Fixed

- Fix uninitialised variables in restore (#154) ([#154](https://github.com/ratt-ru/pfb-imaging/pull/154))
- Fix reviewers in dependabot (#135)

### Other

- Cubemean (#163) ([#163](https://github.com/ratt-ru/pfb-imaging/pull/163))
- Set hci ext according to stack (#162) ([#162](https://github.com/ratt-ru/pfb-imaging/pull/162))
- Use .zarr or .fds extension depending on whether stack is set in hci (#161) ([#161](https://github.com/ratt-ru/pfb-imaging/pull/161))
- Prefer `obs-label` to `obslabel` (#160) ([#160](https://github.com/ratt-ru/pfb-imaging/pull/160))
- Add OBSLABEL to fits header in stacked cube attributes (#158) ([#158](https://github.com/ratt-ru/pfb-imaging/pull/158))
- Round coords when create dummy ds to avoid roudning errors. change chan_widths -> channel_width and remove attribute (#156) ([#156](https://github.com/ratt-ru/pfb-imaging/pull/156))
- Tweak logging (#149) ([#149](https://github.com/ratt-ru/pfb-imaging/pull/149))
- Bump pypa/gh-action-pypi-publish in /.github/workflows (#147) ([#147](https://github.com/ratt-ru/pfb-imaging/pull/147))
- Set beam type to URI (#148) ([#148](https://github.com/ratt-ru/pfb-imaging/pull/148))
- Add chan_widths (actually band widths) to stacked cube (#146) ([#146](https://github.com/ratt-ru/pfb-imaging/pull/146))
- Separate wsum and beam weights in hci worker (#144) ([#144](https://github.com/ratt-ru/pfb-imaging/pull/144))
- Simple transient simulation functionality (#142) ([#142](https://github.com/ratt-ru/pfb-imaging/pull/142))
- Cast float to array in make_dummy_dataset (#141) ([#141](https://github.com/ratt-ru/pfb-imaging/pull/141))
- Add on the fly rephasing and beam interpolation/reprojection to hci worker (#139) ([#139](https://github.com/ratt-ru/pfb-imaging/pull/139))
- Simplify degrid (#138) ([#138](https://github.com/ratt-ru/pfb-imaging/pull/138))


## [0.0.6] - 2025-07-15

### Other

- V0.0.6 dev (#132) ([#132](https://github.com/ratt-ru/pfb-imaging/pull/132))


## [0.0.5] - 2024-12-13

### Other

- Try again skip ci (#129) ([#129](https://github.com/ratt-ru/pfb-imaging/pull/129))
- Tmp (#128) ([#128](https://github.com/ratt-ru/pfb-imaging/pull/128))
- Tmp (#127) ([#127](https://github.com/ratt-ru/pfb-imaging/pull/127))
- Factions (#126) ([#126](https://github.com/ratt-ru/pfb-imaging/pull/126))
- V0.0.5 (#125) ([#125](https://github.com/ratt-ru/pfb-imaging/pull/125))
- V0.0.5 dev (#122) ([#122](https://github.com/ratt-ru/pfb-imaging/pull/122))
- Changed stimela dependency (#124) ([#124](https://github.com/ratt-ru/pfb-imaging/pull/124))
- Add pyproject.toml and relax dependencies (#117) ([#117](https://github.com/ratt-ru/pfb-imaging/pull/117))
- Clean up schema and dependencies  (#114) ([#114](https://github.com/ratt-ru/pfb-imaging/pull/114))
- Refactor to make all algorithms use the same formats, simplify parallelism, direct pre-conditioning and produce uniformly blurred images (#111) ([#111](https://github.com/ratt-ru/pfb-imaging/pull/111))


## [0.0.3] - 2024-05-02

### Fixed

- Fix div by zero in fitcleanbeam (#96) ([#96](https://github.com/ratt-ru/pfb-imaging/pull/96))

### Other

- Update deploy workflow (#103) ([#103](https://github.com/ratt-ru/pfb-imaging/pull/103))
- V0.0.2 dev (#102) ([#102](https://github.com/ratt-ru/pfb-imaging/pull/102))
- Set min counts to fraction of median (#100) ([#100](https://github.com/ratt-ru/pfb-imaging/pull/100))
- Add high cadence imaging worker and ability to turn frames into movies (#97) ([#97](https://github.com/ratt-ru/pfb-imaging/pull/97))
- Awskube (#91) ([#91](https://github.com/ratt-ru/pfb-imaging/pull/91))


## [0.0.1] - 2023-07-30

### CI

- Ci and pytest (#14) ([#14](https://github.com/ratt-ru/pfb-imaging/pull/14))

### Fixed

- Fix for parsing nworkers (#77) ([#77](https://github.com/ratt-ru/pfb-imaging/pull/77))

### Other

- Newtokens (#90) ([#90](https://github.com/ratt-ru/pfb-imaging/pull/90))
- Add [skip ci] option to workflow (#89) ([#89](https://github.com/ratt-ru/pfb-imaging/pull/89))
- Use actions/checkout v3 (#88) ([#88](https://github.com/ratt-ru/pfb-imaging/pull/88))
- Trigger CI on push with v* (#87) ([#87](https://github.com/ratt-ru/pfb-imaging/pull/87))
- Correct current version (#86) ([#86](https://github.com/ratt-ru/pfb-imaging/pull/86))
- Prepare for v0.0.2 (first public beta) (#84) ([#84](https://github.com/ratt-ru/pfb-imaging/pull/84))
- Depend on qcal main (#85) ([#85](https://github.com/ratt-ru/pfb-imaging/pull/85))
- Add time chunks to gain_chunks dict (#83) ([#83](https://github.com/ratt-ru/pfb-imaging/pull/83))
- Prep main
- Solarkat (#80) ([#80](https://github.com/ratt-ru/pfb-imaging/pull/80))
- Pdfromupdate (#76) ([#76](https://github.com/ratt-ru/pfb-imaging/pull/76))
- Revert "start pd from update if model is zero"
- Start pd from update if model is zero
- New psf convolve (#75) ([#75](https://github.com/ratt-ru/pfb-imaging/pull/75))
- Better FFT's (#74) ([#74](https://github.com/ratt-ru/pfb-imaging/pull/74))
- Refactor model + distributed deconvolution (#68) ([#68](https://github.com/ratt-ru/pfb-imaging/pull/68))
- Add support for single channel measurement sets (#66) ([#66](https://github.com/ratt-ru/pfb-imaging/pull/66))
- Mappings (#63) ([#63](https://github.com/ratt-ru/pfb-imaging/pull/63))
- Awskube (#62) ([#62](https://github.com/ratt-ru/pfb-imaging/pull/62))
- Wait for workers when using distributed scheduler (#61) ([#61](https://github.com/ratt-ru/pfb-imaging/pull/61))
- AWS kubernetes integration (#58) ([#58](https://github.com/ratt-ru/pfb-imaging/pull/58))
- Auto-threshold clean + Dockerfile (#57) ([#57](https://github.com/ratt-ru/pfb-imaging/pull/57))
- Additional tests and improved ss clean (#56) ([#56](https://github.com/ratt-ru/pfb-imaging/pull/56))
- Stimelation (#54) ([#54](https://github.com/ratt-ru/pfb-imaging/pull/54))
- Fix entry point specification in setup.py
- Compute in subiters (#53) ([#53](https://github.com/ratt-ru/pfb-imaging/pull/53))
- The rise of the workers [WIP] (#49) ([#49](https://github.com/ratt-ru/pfb-imaging/pull/49))
- Fix publish gh action (#47) ([#47](https://github.com/ratt-ru/pfb-imaging/pull/47))
- Release again (#46) ([#46](https://github.com/ratt-ru/pfb-imaging/pull/46))
- Add publich action (#45) ([#45](https://github.com/ratt-ru/pfb-imaging/pull/45))
- Spotless (#42) ([#42](https://github.com/ratt-ru/pfb-imaging/pull/42))
- Refactor minors (#39) ([#39](https://github.com/ratt-ru/pfb-imaging/pull/39))
- Spi fitter (#37) ([#37](https://github.com/ratt-ru/pfb-imaging/pull/37))
- Get master up to date (#34) ([#34](https://github.com/ratt-ru/pfb-imaging/pull/34))
- Ssclean (#26) ([#26](https://github.com/ratt-ru/pfb-imaging/pull/26))
- Corrections to default args in test_pfb (#23) ([#23](https://github.com/ratt-ru/pfb-imaging/pull/23))
- L2 reweighting (#21) ([#21](https://github.com/ratt-ru/pfb-imaging/pull/21))
- Streamline test_pfb (#20) ([#20](https://github.com/ratt-ru/pfb-imaging/pull/20))
- Fits mask (#19) ([#19](https://github.com/ratt-ru/pfb-imaging/pull/19))
- Fits mask (#18) ([#18](https://github.com/ratt-ru/pfb-imaging/pull/18))
- Fix minor bug in make_mask (#17) ([#17](https://github.com/ratt-ru/pfb-imaging/pull/17))
- Project init (#16) ([#16](https://github.com/ratt-ru/pfb-imaging/pull/16))
- Setup ci (#13) ([#13](https://github.com/ratt-ru/pfb-imaging/pull/13))
- Initial commit


[0.1.0rc1]: https://github.com/ratt-ru/pfb-imaging/compare/v0.1.0rc0...v0.1.0rc1
[0.1.0rc0]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.11...v0.1.0rc0
[0.0.11]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.10...v0.0.11
[0.0.10]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.9...v0.0.10
[0.0.9]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.9rc1...v0.0.9
[0.0.9rc1]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.8...v0.0.9rc1
[0.0.8]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.7...v0.0.8
[0.0.7]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.6...v0.0.7
[0.0.6]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.5...v0.0.6
[0.0.5]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.4...v0.0.5
[0.0.3]: https://github.com/ratt-ru/pfb-imaging/compare/v0.0.1...v0.0.3
[0.0.1]: https://github.com/ratt-ru/pfb-imaging/releases/tag/v0.0.1

