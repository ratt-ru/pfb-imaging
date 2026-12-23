# pfb-imaging

[Documentation](https://pfb-imaging.readthedocs.io/en/latest/)

Radio interferometric imaging suite based on the preconditioned forward-backward algorithm.
The project follows the [hip-cargo](https://github.com/landmanbester/hip-cargo) package format:
lightweight CLI installation with auto-generated [stimela](https://github.com/caracal-pipeline/stimela) cab definitions and containerised execution.

## Installation

**Python support.** The lightweight install works on Python 3.10 and later. The
full install needs Python 3.11 or later. On 3.10 the extras below install nothing
more, and every command runs in the container (see [Execution backends](#execution-backends)).

pip installs only final releases unless asked. To install a release candidate,
add `--pre`, e.g. `pip install --pre "pfb-imaging[full]"`, or pin the version.

**pip on Python 3.14.** radiomesh, a `full` dependency, declares
`Requires-Python <3.14` up to its 0.1.2 release, so pip refuses `[full]` on 3.14
until a radiomesh release lifts it. uv ignores that bound and installs it, which
is what CI and the container image use. Until then, use uv or Python 3.11-3.13.

**Lightweight (CLI + cabs only):**

```bash
pip install pfb-imaging
```

This installs the CLI and stimela cab definitions without the full scientific stack.
The cabs can be included in stimela recipes using:

```yaml
_include:
  - (pfb_imaging.cabs)imager.yml
```

**Full stack:**

To run every command natively, install the full stack:

```bash
pip install "pfb-imaging[full]"
```

For measures-based UVW synthesis and the target options below, install the casacore extra as well:

```bash
pip install "pfb-imaging[full,casacore]"
```

For maximum performance install `ducc0` in no-binary mode:

```bash
pip install ducc0 --no-binary ducc0
```

**Extras:**

The dependencies are split so the cross-platform stack installs cleanly on
`linux-aarch64` (NVIDIA DGX Spark / GB10, Grace, Graviton) as well as
`linux-x86_64`:

| extra | contents | notes |
|---|---|---|
| `full` | the scientific stack, including `tbb` on x86_64 | every command: `imager`, `deconv`, `degrid`, `restore` and `hci` |
| `casacore` | `codex-africanus[python-casacore]` | measures UVW synthesis and `--target`. No aarch64 wheel — see below |

`pip install "pfb-imaging[full]"` is enough for `imager`, `deconv`, `degrid`,
`restore` and `hci` — every command, on MSv4 **and** MSv2 data, because those
read CASA tables through `arcae` (which vendors casacore and ships aarch64
wheels).

### What still requires python-casacore

Exactly two things need `[casacore]`, and both are options, not commands:

| | needs it for | why |
|---|---|---|
| `--uvw-engine measures` when rephasing | synthesis of baseline coordinates | casacore measures computes the new UVW |
| `hci --target` or a named `imager --target` | target coordinate resolution | the astrometry module requires pyrap |

For rephasing, `--uvw-engine auto` compares katpoint and installed measures against recorded
UVW for each selected MS. An engine that reproduces the sampled baselines can compute the
new UVW directly. Otherwise the workers use the closer engine's change in UVW and retain the
MS's original sampling offsets. `--uvw-engine katpoint` selects katpoint explicitly.

**On linux-aarch64:**

```bash
# ducc0 has no aarch64 wheel and is compiled from sdist; pin the arch flags
# rather than letting its default -march=native guess on a big.LITTLE CPU
sudo apt install build-essential cmake ninja-build
export CMAKE_ARGS="-DDUCC0_ARCH_FLAGS=-mcpu=cortex-x925"   # GB10; or -march=armv8.2-a
pip install "pfb-imaging[full]"
```

#### `[casacore]` on aarch64 needs a NumPy-2 casacore

There has never been an aarch64 wheel for `python-casacore`, so on arm it builds
from sdist and links the **system** casacore. Ubuntu 24.04 ships casacore 3.5.0,
whose `libcasa_python3.so.7` was compiled against NumPy 1.x, so it builds
cleanly and then dies at first use:

```
RuntimeError: PycArray: failed to load the numpy API
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x
```

This is not arm-specific — it reproduces on x86_64 with `--no-binary
python-casacore`. x86_64 escapes it only because the PyPI wheel bundles its own
casacore 3.8 (`libcasa_*.so.8`), built against NumPy 2.

`python-casacore` does not compile against NumPy at all (its CMakeLists has no
`NumPy` component), so no pip/uv build flag can fix this: the ABI comes from the
casacore shared library, not from the build. You need a casacore built against
NumPy 2. Either:

```bash
# conda-forge ships casacore 3.8.1 + python-casacore for linux-aarch64, NumPy 2
conda install -c conda-forge python-casacore
```

or build casacore ≥3.6 from source with NumPy 2 present, then:

```bash
sudo apt install libboost-python-dev libcfitsio-dev wcslib-dev libblas-dev liblapack-dev
pip install "pfb-imaging[full,casacore]"
```

Until then, `[casacore]` — measures rephasing and the target options above — does not work
on aarch64 with the distro casacore. `[full]`, which is the whole main pipeline,
is unaffected.

On x86_64, pfb-imaging makes the TBB wheel available to Numba. Without
the wheel, Numba selects an available backend, typically OpenMP on Linux.
Set `PFB_NUMBA_THREADING_LAYER` before import to request a specific backend.

See the [Development](#development) section for instructions on how to set the package up in development mode and make contributions.

## Quick start

The easiest way to use `pfb-imaging` is via the `stimela` recipes given in the [recipes folder](src/pfb_imaging/recipes/).
Once the package is installed, a recipe can be queried for its input and output parameters using the `stimela doc` command.
For example, to see the inputs and outputs of the `spotless` recipe, simply run

```bash
stimela doc 'pfb_imaging.recipes::spotless.yml'
```

The recipe can then be run with the `stimela run` command:

```bash
stimela run 'pfb_imaging.recipes::spotless.yml' gospotless \
  ms=path/to/data.ms \
  base-dir=path/to/base/output/directory \
  image-name=spotlessout
```

The recipe should contain sensible defaults for MeerKAT data at L-band.

## CLI documentation

The CLI is built with [Typer](https://typer.tiangolo.com/) and provides rich, auto-generated documentation.
To list all available commands:

```bash
pfb --help
```

To get detailed documentation for a specific command including all parameters, types, and defaults:

```bash
pfb imager --help
```

This is often more useful than `stimela doc` as it shows the full parameter documentation with types and defaults directly in the terminal.

## CLI commands

The processing pipeline follows a modular pattern where each step is a separate command:

1. `pfb imager` -- Image measurement sets (MSv4 via arcae) into a unified DataTree
2. `pfb deconv` -- General composable deconvolution of the imager output
3. `pfb degrid` -- Degrid a component model into MSv4 data so it can be subtracted

Additional commands:

- `pfb hci` -- High cadence imaging of MSv4 data (via arcae). It replaced the dask-ms `hci` and took its name; selection is by `--field-names`/`--spw-names`/`--scan-names`, so old recipes need updating
- `pfb restore` -- Restore clean components onto residuals (apparent, intrinsic and mixed products)

The legacy MSv2 pipeline (`init`, `grid`, `kclean`, `sara`, `fluxtractor`) was removed
in 0.1.0 in favour of `imager`+`deconv`. The `model2comps` converter moved to
[pfb-model-spec](https://github.com/landmanbester/pfb-model-spec) (`pfbspec model2comps`).

## Python API

With the full install, each command has a Python entry point in the
corresponding module under `pfb_imaging.core`. For example, import
`imager` from `pfb_imaging.core.imager` to build the image DataTree, then
`deconv` from `pfb_imaging.core.deconv` to fit a model. The Python functions
run in the current environment. Use the CLI for container fallback.

Import `pfb_imaging` before importing Numba so it can configure the threading
layer. For direct operator calls, you can also set BLAS and OpenMP thread
limits before importing NumPy or other numerical libraries. This example
sets two threads per process on a host with eight physical cores.

```python
from pfb_imaging import set_envs

set_envs(nthreads=2, ncpu=8)
```

For lower-level transforms, `pfb_imaging.operators.psi.WaveletDictionary`
takes the number of columns before the number of rows. The arrays follow NumPy
axis order, so an image cube has shape `(nband, ny, nx)`. Multi-band transforms
run bands concurrently and require a thread-safe Numba backend such as TBB
or OpenMP. Numba's `workqueue` backend cannot run concurrent kernels.

## Execution backends

Every command supports a `--backend` option that controls how the command is executed.
This is provided by [hip-cargo](https://github.com/landmanbester/hip-cargo) and enables container fallback execution: when the full scientific stack is not installed locally, commands automatically run inside a container.

Available backends:

- `auto` (default) -- Run natively if the local install can; otherwise fall back to the best available container runtime. Before any work a pre-flight checks that the `full` extra is installed, and the `casacore` extra if an option that needs it (`--target` on `hci`) is set. If either check, or the core module's import, fails, the command runs in the container.
- `native` -- Run natively using the locally installed Python environment. Fails with `ImportError` if dependencies are missing.
- `docker` -- Run inside a Docker container.
- `podman` -- Run inside a Podman container (daemonless, rootless).
- `apptainer` -- Run inside an Apptainer container (HPC-friendly, formerly Singularity).
- `singularity` -- Run inside a Singularity container.

An additional `--always-pull-images` flag forces re-pulling the container image before execution, useful for ensuring you have the latest version.

Example usage:

```bash
# Run natively (requires full install)
pfb imager --ms data.ms --output-filename out --backend native

# Run in a Docker container (any install)
pfb imager --ms data.ms --output-filename out --backend docker

# Auto-detect: native if available, otherwise container
pfb imager --ms data.ms --output-filename out
```

Volume mounts are resolved automatically from the command's type hints: input paths are mounted read-only, output paths read-write.
Docker and Podman run as the current user to avoid root-owned output files.

## Default naming conventions

Output files follow consistent naming patterns using `--output-filename`, `--product`, and `--suffix`:

- Imager DataTree: `{output_filename}_{product}.dt` (plus a `{...}.scratch` cache)
- Deconvolved model: `{output_filename}_{product}_{suffix}.mds`
- Mopped model (opt in with `--mop-mds`): `{output_filename}_{product}_{suffix}_mopped.mds`
- FITS files: same convention with appropriate extensions

By default, `--mop` writes the mopped tree and FITS products for restoration.
Add `--mop-mds` to fit a separate model for subtraction with `degrid`. The final
update includes noise, so the model can fill every pixel and take substantial
memory and disk space. Use the regular model for self-calibration.
Reusing a prefix and suffix clears the previous mopped export even when the new
run skips it. A symbolic link or a model without the `pfb-mopped` marker at the
`_mopped.mds` path is never deleted. A run with both `--mop` and `--mop-mds` stops
on it, so move it or choose a different suffix. Other runs leave it in place. This
protects regular models made with suffixes such as `main_mopped`.

The `--suffix` parameter (default `main`) namespaces the deconvolution outputs.
In `pfb hci`, the sun can be imaged by setting `--target sun --suffix sun`;
`--target` accepts any object recognised by `astropy` or `HH:MM:SS,DD:MM:SS` format.

### Automatic MeerKAT beam selection

Use `--beam-model auto` with `pfb imager`, `pfb degrid` or `pfb hci` to select a measured
beam for each spectral window of a MeerKAT or MeerKAT+ observation. Supported bands are U,
L and S0 to S4; meerkat-beams owns the passbands and the matching rules (`meerkat_beams.bands`).
Detection uses the full window, including channels outside your frequency selection.
A receiver label can distinguish bands in their overlapping ranges, such as UHF and L.
If the metadata leaves the choice ambiguous, supply the receiver explicitly.

## Parallelism settings

`pfb imager` takes two budgets and shares them out afresh in each of its passes:

- `--ncpu` is the core budget: how many cores the imager may use in all.
  It defaults to the logical CPUs the process may use, respecting `taskset`, SLURM and container limits.
- `--mem-limit` is the memory budget in GiB.
  It defaults to 80% of the available memory, within any cgroup limit.

Each pass works out how many tasks to run at once, and with how many threads each, from per-task memory
estimates. On an existing Ray cluster (`--ray-address`) the cluster's own CPU and memory resources are the
budgets, and `--mem-limit` is refused.

The other commands take two settings:

- `--nworkers` controls how many chunks (usually imaging bands) are processed in parallel.
- `--nthreads` specifies threads available to each worker (gridding, FFTs, wavelet transforms).

The product of `--nworkers` and `--nthreads` should not exceed available resources.

## Weighting

Imaging weights control the tradeoff between point-source sensitivity and angular resolution.
`pfb imager` and `pfb hci` share these options under the **Weighting** help panel:

- `--robustness` -- Briggs robustness factor.
  Leaving this unset (the default) applies natural weighting, which simply uses the visibility weights from the measurement set and maximises point-source sensitivity.
  Setting an explicit value switches to Briggs weighting: `-2` is pure uniform (best resolution, lowest sidelobes, highest thermal noise) and larger values (e.g. `0.5`, `2`) taper back toward natural.
  Briggs weights are computed by binning visibilities onto a padded uv grid and then dividing by a per-cell factor derived from the robustness.
- `--npix-super` -- Super-uniform half-size in pixels.
  When non-zero and `--robustness` is set, each visibility is normalised by the sum of counts in a `(2*npix_super+1)^2` box around its uv-cell instead of a single cell.
  `0` (default) gives standard uniform/Briggs weighting; `1` uses a `3x3` box, which smooths sparse uv-coverage and reduces outer sidelobes.
  Combined with a non-default `--robustness`, this yields super-robust weighting.
- `--filter-counts-level` -- Floor cells with extremely low counts at `median / level` before normalising.
  This prevents a handful of nearly empty uv-cells from being up-weighted far above the rest.

`pfb imager --l2-reweight-dof` downweights large visibility residuals relative to a transferred model.
High-cadence imaging preserves bright transient samples.

`pfb hci` computes and writes only the residual `cube` by default.
With `--dirty` it also computes a `dirty` cube from the data before any model subtraction: `A` in `--data-column A-B`, or the data column before `--model-column`.
It shares flags, calibration, beam, injection and PSF with the main `cube`, and costs one extra gridding per image and band.
Use `--weight-grid-out` with `--robustness` to inspect the per-cell Briggs factors on the padded uv grid.
The optional UV taper varies per visibility and is applied after these factors.
Each sample is folded onto one half of the uv plane, so only that half is stored, and its cells are labelled with physical u and v in wavelengths.
Cells that held no weighted sample are 0.
Both `dirty` and `weight_grid` can be exported with `--fits-vars`.

`pfb hci --output-format xradio` writes the cube in XRadio 0.0.2 order
`(time, frequency, polarization, l, m)`, directly readable by breifast.
The default is `--output-format legacy`. For strict XRadio sky-image validation with a PSF,
use `--psf-relative-size 1` and leave `--weight-grid-out` off. Cropped PSFs and padded
UV grids retain their own axes and are reported as extensions by the 0.0.2 validator.

Weights are computed in `pfb imager` pass 2 and written to the `.dt` partitions; the dirty image, the PSF, and every subsequent forward/backward pass in `pfb deconv` grid with that same stored set.
The pass-1 `.scratch` cache is retained on disk for future reuse, but re-running `pfb imager` currently requires `--overwrite` (which deletes and regenerates it), redoing the MS ingestion each time.

## Package structure

The project follows the hip-cargo src layout:

```
pfb-imaging/
├── src/pfb_imaging/
│   ├── cli/          # Lightweight CLI wrappers (Typer)
│   ├── core/         # Core implementations (lazy-loaded)
│   ├── cabs/         # Generated Stimela cab definitions (YAML)
│   ├── deconv/       # Deconvolution algorithms
│   ├── hci/          # High-cadence imaging and cube writers
│   ├── operators/    # Gridding, PSF, wavelet dictionaries and band workers
│   ├── opt/          # Optimization algorithms (PCG, FISTA, primal-dual)
│   ├── prox/         # Proximal operators
│   ├── utils/        # Utility functions
│   └── wavelets/     # Wavelet transform implementations
├── scripts/          # Profiling and automation scripts
├── tests/
├── Dockerfile
└── pyproject.toml
```

**Key separation:** CLI modules (`cli/`) are lightweight with lazy imports so that `pfb --help` and cab generation don't pull in the full scientific stack.
Core implementations live in `core/` and are imported only when a command is executed.

## Container images

Container images are published to GitHub Container Registry at `ghcr.io/ratt-ru/pfb-imaging`,
for linux/amd64 and linux/arm64. The amd64 image has the `full` and `casacore` extras. The arm64
image has `full` only, since python-casacore has no aarch64 release, so the options that need
casacore (see [What still requires python-casacore](#what-still-requires-python-casacore)) are unavailable on arm64, even in the container.
The full image URL (including tag) is the single source of truth and lives in `src/pfb_imaging/_container_image.py` as the `CONTAINER_IMAGE` variable, loaded via `importlib` (no CWD dependency, no `uv sync` needed).

```python
CONTAINER_IMAGE = "ghcr.io/ratt-ru/pfb-imaging:<tag>"
```

The `<tag>` is managed by three mechanisms:

- **Feature branches (opt-in):** the tag normally stays `latest`. Only when a branch needs its own container image before merge, set the tag to the branch name by hand and run `gh workflow run publish-container.yml --ref <branch>`.
- **Merge to main:** the `update-cabs.yml` GitHub Action rewrites the tag to `latest`, regenerates cab definitions, and commits the changes.
- **Releases:** `tbump` rewrites the tag to the semantic version (e.g. `0.0.9`) via `before_commit` hooks in `tbump.toml`.

Cab definitions are auto-generated with the correct image tag via pre-commit hooks and the `update-cabs.yml` GitHub Action -- the image URL is read from `_container_image.py` at generation time, so the `--image` flag is not needed.

## Development

This project uses:
- [uv](https://github.com/astral-sh/uv) for dependency management
- [ruff](https://github.com/astral-sh/ruff) for linting and formatting (core dependency — `generate-function` runs `ruff format` and `ruff check --fix` on generated code)
- [typer](https://typer.tiangolo.com/) for the CLI
- [git-cliff](https://git-cliff.org/) for `CHANGELOG` automation


### Setting Up Development Environment

```bash
# Clone the repository
git clone https://github.com/ratt-ru/pfb-imaging.git
cd pfb-imaging

# Install dependencies with development tools (on aarch64: --extra full)
uv sync --all-extras --group test

# Install pre-commit hooks (recommended)
uv run pre-commit install
```

This will automatically run the hooks before each commit.
If any checks fail, the commit will be blocked until you fix the issues.

#### Running Hooks Manually

You can run the hooks manually on all files:

```bash
# Run on all files
uv run pre-commit run --all-files

# Run on staged files only
uv run pre-commit run
```

#### Updating Hook Versions

To update hook versions to the latest:

```bash
uv run pre-commit autoupdate
```

### Manual Code Quality Checks

If you prefer to run checks manually without pre-commit:

```bash
# Format code
uv run ruff format .

# Check and auto-fix linting issues
uv run ruff check . --fix

# Run tests
uv run pytest -v

```

### Numba cache and the `PFB_FRESH_NUMBA_CACHE` env var

The test suite pins Numba's on-disk cache to `<repo>/.numba_cache/` (via `NUMBA_CACHE_DIR` in `tests/conftest.py`) so compiled kernels survive across runs. Numba keys its cache by per-function source hash, which is normally enough — **except** for functions decorated with `inline="always"`. Those get compiled into their callers, but Numba does not track the cross-function dependency. If you edit an inlined helper while its callers' source stays identical, the cached machine code for the callers goes stale and can segfault on load.

When iterating on any `inline="always"` function (see `src/pfb_imaging/{wavelets,utils,operators}/`), force a clean rebuild:

```bash
PFB_FRESH_NUMBA_CACHE=1 uv run pytest -v
```

A single run with the flag set is enough — subsequent runs can drop it and reuse the fresh cache.

### Commit Message Convention

This project uses [Conventional Commits](https://www.conventionalcommits.org/) to enable automated changelog generation via [git-cliff](https://git-cliff.org/).

Every commit message should follow this format:

```
<type>: <description>

[optional body]
```

**Types:**

| Type | When to use | Changelog section |
|------|------------|-------------------|
| `feat` | New feature or capability | Added |
| `fix` | Bug fix | Fixed |
| `refactor` | Code change that neither fixes a bug nor adds a feature | Changed |
| `perf` | Performance improvement | Changed |
| `docs` | Documentation only | Documentation |
| `test` | Adding or updating tests | Testing |
| `ci` | CI/CD changes | CI |
| `deps` | Dependency updates | Dependencies |
| `chore` | Maintenance tasks (cab regeneration, formatting) | Miscellaneous |

**Examples:**

```bash
git commit -m "feat: add support for MS dtype in type inference"
git commit -m "fix: handle empty docstrings in introspector"
git commit -m "refactor: simplify generate_cabs output formatting"
git commit -m "docs: add container fallback section to README"
git commit -m "test: add roundtrip test for List types"
```

**Scoped commits** (optional): Use parentheses to specify the affected component:

```bash
git commit -m "feat(init): add --license-type option for BSD-3-Clause"
git commit -m "fix(runner): resolve volume mount for symlinked paths"
```

### Contributing Workflow


1. **Create a feature branch**:
   ```bash
   git checkout -b your-feature-name
   ```

2. **Make your changes** and ensure tests pass:
   ```bash
   uv run pytest -v
   ```

3. **Commit using [conventional commit messages](#commit-message-convention)**:
   ```bash
   git add .
   git commit -m "feat: your feature description"
   # Pre-commit hooks run automatically
   ```

   The pre-commit hooks keep the CLI and corresponding cab definitions in sync, enforce code quality and conventional commits.

4. **Push and create a pull request**:
   ```bash
   git push origin your-feature-name
   ```

The GitHub actions workflow automates containerisation by pushing container images to the GitHub Container Registry. Once the PR is merged, they also sync the name of container image corresponding to the branch (i.e. tagged with `:latest`).

## Acknowledgement

If you find any of this useful please cite the [pfb-imaging paper](https://arxiv.org/abs/2412.10073/).
