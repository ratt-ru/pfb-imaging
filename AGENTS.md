# AGENTS.md - Project Context for AI Coding Agents

## Project Overview

**pfb-imaging** is a radio interferometric imaging suite based on the preconditioned forward-backward algorithm. It follows the [hip-cargo](https://github.com/landmanbester/hip-cargo) package format: lightweight CLI installation with auto-generated [stimela](https://github.com/caracal-pipeline/stimela) cab definitions and containerised execution. The project prioritizes **simplicity and minimalism** over feature completeness. When in doubt, consult [The Twelve Factor App](https://12factor.net/) for guidance.

*Note: Detailed domain logic, Python standards, and CI/CD rules have been modularized into the `.agents/rules/` directory for progressive disclosure.*

## LLM wiki (`docs/wiki/`)

Deep internal knowledge that is expensive to re-derive from source. Open Knowledge Format
v0.1; start at `docs/wiki/index.md`, which says when to read each page.

**Maintenance rule:** any change that invalidates a wiki page updates the page, its
`timestamp` and its `last_verified_commit`, in the same session/PR. A stamp asserts the page
was verified against that commit, so do not restamp a page you did not read.

**Specs and plans are ephemeral.** `docs/superpowers/` is gitignored and never committed.
Before finishing a branch, fold durable knowledge into `docs/wiki/` per the maintenance rule
and let the spec and plan die with the branch. Wiki pages and rules files cite code, tests,
PRs, commits and issues as sources — **never spec/plan paths.**

**Upstream MSv4 issues live in `docs/msv4_issues.md`** — every arcae / xarray-ms bug we hit,
filed or not, with a runnable reproducer in `scripts/msv4_issues/`. Add to it rather than
rediscovering.

## Where things are documented

Read the rules file for the files you are editing, and the wiki page for the thing you are
reasoning about. The rules say what you must do; the wiki says why.

| working on | read |
|---|---|
| `src/**/*.py` | `.agents/rules/python-standards.md`, `.agents/rules/architecture.md` |
| `tests/**`, `.github/workflows/**` | `.agents/rules/testing-and-ci.md` |
| `deconv/`, `opt/`, `prox/` | `docs/wiki/deconv-primer.md`, then `docs/wiki/design-decisions.md` |
| the imager or degrid pipeline | `docs/wiki/imager-pipeline.md` |
| memory or Ray behaviour | `docs/wiki/memory-and-ray.md` |
| image or beam orientation | `docs/wiki/image-and-beam-orientation.md` |
| something that looks wrong | `docs/wiki/design-decisions.md` — it may be a documented decision |
| an odd MSv4 write-path failure | `docs/msv4_issues.md` |

**The front-ends.** `pfb imager` (MSv4 -> `.dt`), `pfb deconv` (`.dt` -> model),
`pfb restore` (`.dt` -> restored FITS) and `pfb degrid` (`.mds` -> MSv4), plus `pfb hci`
(MSv4 -> high-cadence zarr cube). `.agents/rules/architecture.md` §6 enumerates the pipeline and §8 the
imager's invariants; `docs/wiki/imager-pipeline.md` has the tree layout.

**Two things that bite hardest, so they are stated here as well as there:** never
blanket-`.load()` an MSv4 node (it reads every correlated-data column), and `gc.collect()` at
every Ray-task boundary. Both are in `.agents/rules/architecture.md` §8 with the rest of the
memory discipline, and `docs/wiki/memory-and-ray.md` has the measured story.

## Core Dependencies

* Minimize external dependencies. The lightweight install provides CLI and cab definitions
  only (sole dependency: `hip-cargo`); the scientific stack is the optional `[full]` extra,
  and python-casacore (measures rephasing, HCI targets and named imager targets) the optional
  `[casacore]` extra.
* Dependency groups are `dev` (default tooling), `test` and `docs`. The scientific stack stays behind extras.
  Local work and tests want **`uv sync --all-extras --group test`** (what CI installs on
  x86_64); `--group dev` alone is lint/cab tooling only. **Never put `pfb-imaging[full]` into
  `dev`** —
  `.agents/rules/testing-and-ci.md` §1 says why.

## Public reference

Sphinx generates the site from `README.md`, CLI help and `@stimela_output` metadata,
Google-style docstrings and the terms in `docs/wiki/glossary.md`. Edit those sources.
Keep the remaining wiki and agent records out of the public site. The strict build
and preview commands live in [Testing and CI](.agents/rules/testing-and-ci.md#building-the-api-reference).

## Mandatory Development Workflow

**Always run linting after adding or modifying any code:**

```bash
uv run ruff format . && uv run ruff check . --fix
```

**Tests are fast by default, and the fast loop is the *only* loop you run locally:**

```bash
uv run pytest tests/
```

**Never run the slow set (`-m slow`) or the full suite (`-m ""`) locally** — the fast set runs
on every PR push across three legs (plus a lightweight 3.10 install check), which is broader coverage than one local run can give, and the
slow set runs in `acceptance.yml`, opt-in only: comment `/test-acceptance` once, just before
merging a big PR. The single exception is a change to `conftest.py`'s session fixtures. Counts,
timings, the marking rule and the CI split: `.agents/rules/testing-and-ci.md` §1.

## Working Effectively (notes for agents)

Lessons from real debugging sessions in this repo — follow them; they are cheaper than
rediscovery:

* **Profiling uses the built-in machinery, switched on by environment variables:**
  * Start with what every run logs. `imager`, `degrid` and `deconv` end with a
    `Time by phase:` line. The progress lines carry per-task post-gc RSS, wall and CPU
    telemetry; read it before theorising about memory.
  * For time inside the remote calls, set `PFB_RAY_TIMELINE=<file.json>` and
    `PFB_CPROFILE_DIR=<dir>`, then read both with `scripts/profiling/profile_report.py`.
  * For what allocated the memory, set `PFB_MEMRAY_DIR=<dir>` and read it with
    `scripts/profiling/memray_report.py` (`PFB_MEMRAY_NATIVE=0` drops native-stack
    tracking). Take timings and peaks from a run without memray, since it slows everything
    and inflates RSS.
  * How to read all of these: `docs/wiki/memory-and-ray.md` ("Where the time goes" and "The
    diagnostic that separates the layers"); kernel-level benchmarks:
    `scripts/profiling/README.md`.
* **Reproduce locally before proposing fixes:** cluster-scale Ray/xarray behaviour
  (serialisation, lazy loading, retention) reproduces on the test MS (extract
  `tests/data/test_ascii_1h60.0s.MS.tar.gz` to scratch) with a pickle-roundtrip harness — pickling a datatree node is exactly what Ray does to task
  args — plus `psutil` RSS sampling and a manual `gc.collect()` to separate cycle retention
  from below-Python retention.
* **Quantify before ranking hypotheses:** estimate per-task bytes from array shapes/dtypes.
  A hypothesis that does not add up to the measured GB is incomplete — the residual usually
  lives below Python (library caches, allocator arenas) where `gc` and object counting are
  blind.
* **Beware warm-cache timing:** back-to-back runs on the same MS read from page cache and
  hardly touch the disk; only compare wall times at matching cache state.
* **One mechanism per commit,** with the measured before/after in the commit message. It keeps
  cluster-run bisection possible when a change must be re-litigated.
* **Never write `/test-acceptance` in a GitHub comment unless you mean to start a run.** Any
  comment containing the string starts the slow set (~25 min), even inside backticks. Say "the
  acceptance command" instead. `.agents/rules/testing-and-ci.md` §1 has the details and how to
  test a branch that changes the install.
* **`gh issue view` and `gh pr edit` are permanently broken on this machine — use `gh api`.**
  The distro `gh` (2.46.0) asks GraphQL for the sunset Projects-classic `projectCards` field;
  upstream feature-detects from 2.71.0/2.73.0 but the machine stays on the distro package. Use
  `gh api repos/ratt-ru/pfb-imaging/issues/<n> --jq '{title,state,body}'` to read an issue and
  `gh api -X PATCH repos/ratt-ru/pfb-imaging/pulls/<n> --input body.json` to edit a PR (a file,
  so markdown survives shell quoting). `gh pr view`/`list`/`checks`/`create`/`merge` and every
  `gh api` call are unaffected, as is CI.

## Project Structure

```
src/pfb_imaging/
├── _container_image.py   # container image URL (single source of truth)
├── cabs/                 # generated cab definitions (YAML) -- never edit by hand
├── cli/                  # lightweight Typer wrappers; lazy-import core
├── core/                 # command implementations (imager, deconv, restore, degrid, hci)
├── deconv/               # composable deconvolution (PFBSolver + presets registry)
├── hci/                  # image kernel, primary beam, cube layouts, writer and transients
├── operators/            # gridding, PSF/Hessian, Psi, band workers
├── opt/                  # PCG and primal-dual
├── prox/                 # proximal operators
├── utils/                # coordinates, grid sizes, Gaussian PSFs, MSv4, Stokes, weights and FITS
└── wavelets/             # wavelet transforms
```

`scripts/` holds automation helpers, `scripts/profiling/` (start at its README), plus `scripts/msv4_issues/` reproducers
and `scripts/check_docs.py`, which gates this file and the wiki against each other.

## Agent skills

### Issue tracker

GitHub Issues on `ratt-ru/pfb-imaging`, read and edited through `gh api`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context. Decisions go into the `docs/wiki/design-decisions.md` D-ledger, not `docs/adr/`. See `docs/agents/domain.md`.
