# Testing & CI/CD Guidelines

Read this when editing `tests/**/*.py` or `.github/workflows/*.yml` files.

## 1. Test Infrastructure

* Tests are parametrized with `pytest.mark.parametrize`.
* Test data in `tests/data/` is downloaded automatically from Google Drive on first run,
  **unconditionally** — the MS is read through arcae, so the casacore-free legs need it too.
* Session-scoped fixtures in `conftest.py` for efficient data reuse.

### The shared MS is pristine per session, and mostly zeros

Only the tarball is cached (`tests/data/test_ascii_1h60.0s.MS.tar.gz`). `pytest_sessionstart`
extracts a fresh copy into a temp directory for every session and `ms_name` points at it, so
local runs see exactly what CI sees. The MS used to persist in `tests/data` and accumulate
writes, and a stray MODEL_DATA write from months earlier made a test pass locally that could
never pass in CI. If you still have an extracted `tests/data/test_ascii_1h60.0s.MS`, nothing
uses it any more; delete it.

**DATA, CORRECTED_DATA and MODEL_DATA are all zero in that copy.** Only `sky_truth` fills DATA
(plus FLAG/FLAG_ROW), and only once some test in the session requests it. So:

* A test that asserts on anything derived from DATA requests `sky_truth` itself -- never rely
  on an earlier test having filled it. Order is not a guarantee: `-k`, a single file, or
  `-m slow` all change who ran first.
* A test that reads CORRECTED_DATA or MODEL_DATA fills them itself, in a `writable_ms` copy.
* A test comparing two code paths asserts the reference is non-zero first. `assert_allclose`
  with an `atol` scaled by the reference's peak passes 0 == 0 at `atol=0`, so without the
  guard a broken read cannot fail.

`pytest_sessionfinish` fingerprints every MAIN-table column and fails the session (exit 1)
if any column other than `sky_truth`'s DATA/FLAG/FLAG_ROW changed: the forgotten-writer bug
below is caught by the run that introduces it.

### What skips without the `[casacore]` extra

`ms_name` is only a path, and the test MS is *downloaded*, not built — `imager` and `degrid`
read it through arcae. So **`ms_name` does not require the extra**, and MSv2-backed tests run
on a `[full]`-only install. It used to `importorskip("daskms")`, which cascaded a skip to all
77 of them; that made the aarch64 `--extra full` leg — the one we gate on — skip every test
that grids a visibility, so a green arm tick said nothing about whether imaging worked there
(#330).

What skips now is only what genuinely needs the extra, and each declares it for itself:

| | needs | why |
|---|---|---|
| the `pctable` fixture | python-casacore | casacore's *write* API — `addrows`, `putcell` on subtables, `removecols` — which arcae does not expose |
| `drop_column`, `make_multi_spw_ms` | python-casacore | same |
| the `needs_measures` fixture | pyrap | explicit CASA measures checks, HCI target resolution and named imager targets. Ordinary rephasing runs with katpoint. |
| the `l_band_wizard` fixture (`test_hci_common.py`) | gdown, unless the L cube is already staged | the cube downloads through gdown, which `[full]` brings in through `meerkat-beams[full]`; it skips only in an environment built by hand |

No test needs dask-ms any more: `ms_meta`, `sky_truth` and every test that writes the MS go
through arcae, and the dask-ms `hci` and its tests are gone (D61).

A test needing casacore's write API takes the `pctable` fixture rather than importing it —
one reason string, one place to change.

`tests/test_naming.py` used to carry the same cascade at module scope -- one
`importorskip("daskms.fsspec_store")` skipped all 13 of its tests although only the two
`DaskMSStore`-equivalence ones needed dask-ms. Those two were deleted and the skip
removed, so its 11 remaining tests (pure `fsspec`) run on every leg.

**Shared session fixtures (D44).** `band_pool` hands out one `BandWorkerPool` per
`(nband, nthreads)`; `gt_dt`/`gt_deconv_dt` image and deconvolve the ground-truth sky once;
`sky_truth` is session-scoped; `manage_ray` runs `ray.init(num_cpus=2)`. The rules that come
with that, each established by breaking it:

* Two `HessTreeRay` facades on one pool **must** share their `init_hess` args or be used
  strictly sequentially (`freq_prec` is driver-side and safe to differ).
* **`keep_ray_alive=True` is mandatory** in any test calling `imager_core`/`hci_core` — without
  it the driver calls `ray.shutdown()` and tears down the session cluster and every actor cached
  by `band_pool` (which rebuilds its cache if Ray is down, but without the session's
  `num_cpus`/`runtime_env`).
* **Do not convert `nband == 1` call sites** — that branch runs in-process and never imports Ray.
* **Do not make `conftest.manage_ray` opt-in** to save its ~4.5 s; the same reasoning rules out
  `pytest-xdist`.
* **Any test that writes to the session MS takes the `writable_ms` fixture** (a function-scoped
  copy) instead of `ms_name`, and uses it for *every* access in that test — including writes
  through casacore's write API (`pctable`), which a grep for `putcol` will not find. A forgotten writer
  passes in the fast loop and the slow loop separately and fails only under `-m ""`.

`tests/test_band_pool.py` pins the reuse equivalence. Why each of these holds: **D44**.

### Checking wavelet kernel bounds

To diagnose filter reads under parallel Numba, run the existing wavelet comparisons
with bounds checking and a fresh cache. This keeps the normal development cache intact.

```bash
NUMBA_CACHE_DIR="$(mktemp -d)" NUMBA_BOUNDSCHECK=1 NUMBA_FULL_TRACEBACKS=1 uv run pytest tests/test_wavelets.py
```

Keep JIT enabled for this check. Inlining unrolled filters into `prange` previously
let Numba move reads of longer filters outside their length checks. Even the
two-tap Haar filter could then read a third tap while producing correct coefficients.

### Dependency groups and scientific extras

The `docs` group contains Sphinx and its extensions. The `dev` group is tooling (ruff, pre-commit, tbump, mypy,
ipdb) and `test` is what the suite needs on top of an extra (pytest, pytest-timeout,
pytest-cov, memray). `dev` is a uv default group, so every `uv sync` installs it and the
test jobs get it too; the split keeps the test dependencies out of the Code Quality job.
The distinction that is load-bearing is the extras:

```bash
uv sync --group dev                  # lint/cab tooling only — the Code Quality job
uv sync --all-extras --group test    # + the full install, casacore and pytest — tests, local work
```

**Never put `pfb-imaging[full]` into the `dev` group.** `dev` is a uv default group, so
doing so drags ray/ducc0/jax/africanus into `uv sync --group dev` — i.e. into the
Code Quality job, whose entire body is `ruff format --check .` and `ruff check .`, and into
`update-cabs`, which only needs hip-cargo. Jobs that need the stack name their extras
explicitly.

### Building the API reference

Use a separate environment for the docs. CI and Read the Docs use Python 3.12
on x86_64. The project’s Python 3.11 also works locally. Recursive autosummary
needs the real scientific extras (including pyrap) and the installed wheel,
which excludes local experiments such as `convolutions_jax.py`.

In a dedicated shell at the repo root, build with

```bash
export UV_PYTHON=3.12 UV_PROJECT_ENVIRONMENT="$PWD/docs-env"
uv sync --frozen --no-default-groups --group docs --no-editable --extra full --extra casacore --reinstall-package pfb-imaging
uv run --no-sync sphinx-build -n -W --keep-going -b html docs docs/_build/html
```

For live reload at <http://127.0.0.1:8000>, use the same shell and run

```bash
uv run --no-sync --with sphinx-autobuild sphinx-autobuild docs docs/_build/html \
  --pre-build "uv sync --frozen --no-default-groups --group docs --no-editable --extra full --extra casacore --reinstall-package pfb-imaging" \
  --watch src --watch README.md --ignore docs/index.md --ignore docs/readme.md \
  --ignore docs/glossary.md --ignore docs/reference --re-ignore __pycache__
```

Repeat the sync before each standalone build after changing package sources.
The forced reinstall picks up changes to docstrings and CLI metadata. Keep the
same extras and group in `.readthedocs.yaml` and the Docs job of `ci.yml`.
The strict build retrieves external type inventories over HTTPS.

The Code Quality job runs Ruff's D100–D104 checks on the package. Document
public modules, classes, methods and functions at their definitions. Generated
CLI modules omit the module docstring for the hip-cargo round trip.

`docs/conf.py` lists the public API roots and generates the navigation, homepage,
command and glossary pages. Autosummary generates the module pages. Commit the
generators, template and CSS. Generated Markdown, reStructuredText and HTML stay
ignored. Test generator changes with `uv run pytest tests/test_docs_generators.py`
in the normal test environment.

### arcae / python-casacore coexistence

As of **arcae 0.5.2** (ratt-ru/arcae#211, ratt-ru/arcae#212) arcae and python-casacore coexist in one
process, so there is one pytest session — no special placement for new tests, and no
casacore-related import restrictions (the historical casacore-free discipline was retired —
wiki design-decisions D14).

### Fast by default — and the fast loop is the only loop you run

`pyproject.toml`'s `addopts` carries `-m "not slow"`, so the bare command is the loop:

```bash
uv run pytest tests/          # 1216 tests, historical warm run ~115 s -- run THIS
```

(Without `[casacore]`, tests requiring its write API or measures skip. Counts here are *collected*
counts, which `scripts/check_docs.py` measures and checks — pass/skip totals are not pinned
because they depend on which extras are installed.)

**Never run the slow set unless you changed a shared fixture.** `uv run pytest -m slow tests/`
runs the 86 deselected ones and costs ~465 s; `uv run pytest -m "" tests/` costs ~9.6 min. CI
already runs the fast set on every PR push across three legs — x86_64 3.11 and 3.14 with
`--extra full --extra casacore`, aarch64 3.14 with `--extra full` — plus a lightweight
3.10 install that runs `pfb --help`, and the slow set separately (see below).
Reproducing one leg locally costs more than a push and covers less. Run fast, push, read the
result.

**The one exception is a change to `conftest.py`'s session fixtures.** Slow tests consume them
most heavily and are the least likely to have been re-run: a fixture-basename change reached
final review in #336 with two broken assertions (`test_deconv.py`, `test_imager.py`) that only
a full run caught. Change a session fixture, run the slow set once. Otherwise, don't.

### The CI split: fast on every PR push, slow on demand (#338)

A command-line `-m` overrides the one in `addopts` (pytest keeps a single value, last wins).
Which workflow passes what is the whole design:

| workflow | selection | when |
|---|---|---|
| `ci.yml` | the fast set (`addopts`, no override) | every PR push, three legs + lightweight 3.10 |
| `acceptance.yml` | `-m slow` | opt-in only: `/test-acceptance` on a PR; `workflow_dispatch`, on `main` before every release (§6) |
| `publish.yml` | none | version tags: quality, build, and a check that the built wheel installs and runs |
| `warm-caches.yml` | none | push to `main` — aarch64 build + CASA measures caches only, no tests |

**Nothing re-runs tests after a merge.** A merge to `main` is a PR head that `ci.yml` already
passed, and the slow set runs on `main` by hand before a tag (§6), so `ci.yml` triggers on pull
requests only. It used to also run on every push to `main` and on tags, which re-ran the whole
matrix (~50 runner-minutes) for nothing. The cost of dropping it is cache scoping: GitHub lets
a PR restore caches from its own ref or from `main`, never from another PR, so `warm-caches.yml`
keeps the two caches that matter warm on `main`: the aarch64 source builds (ducc0 compiles from
sdist there) and the CASA measures (a flaky FTP fetch). The x86_64 uv cache is not worth it,
since setup-uv prunes pre-built wheels before saving. The numba cache is not warmed either,
because that means running the suite, so a PR's first run JIT-compiles cold and its later
pushes restore their own cache.

The slow set is 86 of the 1302 collected tests and historically ~80% of the suite's wall time, so running it
on every leg of every push was the bulk of the repo's CI bill. `ci.yml` still runs
`pytest -m slow --collect-only` as a guard, so a broken marker or `-m` override cannot silently
empty `acceptance.yml` (pytest exits 5 when a selection collects nothing) — that guard matters
more now that no `ci.yml` leg collects a slow test. `addopts` carries `--durations=10` so a
newly-slow test surfaces in the fast loop's own output.

**A green PR does not mean the pipeline still images a sky.** Comment `/test-acceptance` once,
just before merging, on any big PR that touches the imager, deconv, degrid or gridding paths --
not on every push to an open PR. Nothing runs it after merge, so until the pre-release run
on `main` (§6) it is the only signal for the slow set. The command is authorized to
OWNER/MEMBER/COLLABORATOR, reports a commit status named `acceptance`, and replies on the PR
with the result. `acceptance.yml`'s install steps are a subset of `ci.yml`'s and must stay in
step with them.

**Never write `/test-acceptance` in a comment unless you mean to start a run.** The trigger is
`contains(comment.body, '/test-acceptance')`, so the string anywhere in a comment starts the
slow set, ~25 minutes on two runners, and posts a result. That includes inside backticks or a
sentence about the command. Agents have started it twice by explaining a run (#417, #426). When
a comment has to refer to the command, call it "the acceptance command". A comment-triggered run
also uses **main's** `acceptance.yml`, so a PR that changes the install (extras, groups) cannot be
tested that way. Dispatch the branch's own workflow instead:
`gh workflow run acceptance.yml --ref <branch> -f pr=<n>`.

**Marking rule: a test is `slow` when its _cheapest_ parametrisation costs ≥ 2 s.** The
"cheapest" qualifier is load-bearing and the reasoning is **D45** — marking a warm-up carrier
evicts the test without removing the time. Do not chase warm-up spikes; it is whack-a-mole.

## 2. Commit Messages

* Use [Conventional Commits](https://www.conventionalcommits.org/) format: `<type>: <description>`
* Types: `feat`, `fix`, `refactor`, `perf`, `docs`, `test`, `ci`, `deps`, `chore`
* Keep the first line under 72 characters. Use imperative mood.
* Optional scope: `feat(init): add support for new data column`
* Changelog is auto-generated from these prefixes via git-cliff.

## 3. Mandatory Linting

Always run linting after adding or modifying any code:
`uv run ruff format . && uv run ruff check . --fix`

### 3.1 Cab Sync Before Committing CLI Changes

The pre-commit `generate-cabs` hook needs `hip-cargo` on PATH and may fail in
environments where it isn't. Regenerate manually and confirm a clean diff instead:
`uv run hip-cargo generate-cabs --module 'src/pfb_imaging/cli/*.py' --output-dir src/pfb_imaging/cabs`
(a stale cab fails CI via `tests/test_roundtrip.py`; see python-standards §2.1 for the
help-text formatting constraints that test imposes).

## 4. CI Workflow and `[skip checks]`

The CI pipeline uses a custom `[skip checks]` tag (not GitHub's `[skip ci]`).
* The `update-cabs` workflow commits with `[skip checks]` after regenerating cab definitions on merge to main.
  `warm-caches.yml` is the only test-adjacent workflow that runs on main, and it skips on that commit.
* `ci.yml` has no such gate. It runs on pull requests only, so the bot's commit on `main` is never
  tested there, and a gate would only let any PR skip its checks with one commit message (#404).
  `acceptance.yml` has no gate either: it only runs when asked.

## 5. GitHub Actions Workflows

* **`ci.yml`**: Code quality (ruff), the Python 3.12 Docs build and the fast test set on pull requests, across Python
  3.11 and 3.14 on x86_64 and 3.14 on aarch64, plus a lightweight-install job on 3.10, as a single `pytest tests/` invocation (arcae and python-casacore coexist as of
  arcae 0.5.2; see §1).
* **`warm-caches.yml`**: on push to `main`, refreshes the aarch64 source-build and CASA measures
  caches that new PRs restore; runs no tests (§1's CI-split table).
* **`acceptance.yml`**: the slow set (`-m slow`) on x86_64 and aarch64. Triggers and the
  reasoning: §1's CI-split table.
* **`publish.yml`**: PyPI publishing on version tags. Runs quality, builds, and checks that the built wheel installs and `pfb --help` runs, then publishes. It runs no tests: the tagged commit is a PR head `ci.yml` already passed, and the slow set runs before tagging (§6). A whole-suite (`-m ""`) run here ran out of memory on the arm64 runner and blocked `v0.1.0rc0`, although each half had passed on its own.
* **`publish-container.yml`**: Build and push container images to GHCR -- automatically as `:latest`
  on push to `main` and as semver on version tags; a feature-branch image only on demand, via
  `gh workflow run publish-container.yml --ref <branch>` (tagged with the branch name).
* **`update-cabs.yml`**: Regenerate cab definitions on push to `main`. Uses `landman-ci-bot` GitHub App for auth.

## 6. Releases

Run the slow set on `main` first, and tag only once it is green. A failure there costs a fix
PR; a failure after the tag costs a burnt version, since re-running a tag's workflow uses the
tag's own copy of it.

```bash
gh workflow run acceptance.yml --ref main   # or Actions -> pfb-imaging Acceptance Tests
# wait for both legs to pass, then
tbump <new_version>
```

The run reports as the `acceptance` commit status on the `main` commit it tested, and
`gh api repos/ratt-ru/pfb-imaging/commits/main/status` shows it while that commit is still
`main`'s head. Run `tbump` on that commit. If `main` has moved since, run the tests again,
whether a merge moved it or a commit from the `update-cabs` bot.

`tbump` generates a changelog (git-cliff), updates version strings and `_container_image.py` tag, regenerates cabs, creates a git tag, and triggers publish workflows.

## 7. Contributing Workflow

1. Create a feature branch: `git checkout -b your-feature-name`
2. Make changes and ensure tests pass.
3. Commit using conventional commit messages.
4. Push and create a pull request.

Leave `CONTAINER_IMAGE` in `src/pfb_imaging/_container_image.py` at `latest`. Setting it to the
branch name is opt-in, done by hand by the maintainer only when a branch needs its own container
image before merge (`.agents/rules/architecture.md` §4); the `update-cabs` workflow resets it to
`latest` on merge to `main`.
