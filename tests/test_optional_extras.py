"""Guards for the optional-extra split that keeps pfb-imaging installable on arm.

python-casacore has never published a linux-aarch64 wheel, so it sits behind
the ``[casacore]`` extra; ``tbb`` is x86_64-only and sits in ``[full]`` under a
``platform_machine`` marker. These tests pin the two invariants that split
depends on:

1. no command's import graph reaches an optional dependency at module scope --
   a stray top-level ``from daskms import ...`` in a shared helper is the easy
   way to silently re-break an arm install;
2. the threading layer numba is handed matches what is installed.

A third guard pins that no extra installs anything on Python 3.10, which gets
the lightweight install only.

None needs the optional packages installed, so all run everywhere.
"""

import ast
import platform
from pathlib import Path

import pytest
import tomllib
import yaml
from packaging.markers import default_environment
from packaging.requirements import Requirement

import pfb_imaging

SRC = Path(__file__).resolve().parent.parent / "src"
# `pyrap` as well as `casacore`: python-casacore installs both top-level
# packages, and `utils/astrometry.py` reaches it as `from pyrap.measures import
# measures`. Every astrometry import on a casacore-free path is deferred today,
# so this adds no violation -- but without `pyrap` here a module-scope
# `from pfb_imaging.utils.astrometry import ...` would pass the guard.
OPTIONAL_ROOTS = {"daskms", "casacore", "pyrap", "distributed"}

# Entry points that must work with only the [full] extra installed.
CASACORE_FREE_ENTRY_POINTS = [
    "pfb_imaging.core.deconv",
    "pfb_imaging.core.restore",
    # degrid reaches tables through arcae, never dask-ms. It is here because
    # the MSv4 front end arrived carrying a module-scope
    # `from daskms.fsspec_store import DaskMSStore` for a glob that plain
    # fsspec does -- exactly the silent re-break this guard exists to catch,
    # and it was invisible while the entry point was unlisted (#330).
    "pfb_imaging.core.degrid",
    # imager reads MSv2 tables through arcae/xarray-ms (which vendors casacore
    # and ships aarch64 wheels), never through dask-ms. Its last dask-ms touch
    # was a DaskMSStore used for globbing and for `.url`/`.exists()`/`.rm()`;
    # `utils/naming.uri_and_fs` and `glob_uris` do that with plain fsspec.
    "pfb_imaging.core.imager",
    # hci (the MSv4 one, D61) reads through xarray-ms and defers pyrap to the
    # rephasing and --target branches of its workers.
    "pfb_imaging.core.hci",
    "pfb_imaging.cli",
]


def _module_path(module):
    as_file = SRC / (module.replace(".", "/") + ".py")
    if as_file.exists():
        return as_file
    as_pkg = SRC / module.replace(".", "/") / "__init__.py"
    return as_pkg if as_pkg.exists() else None


def _module_scope_imports(path):
    """Imports executed when the module is imported, ignoring function bodies.

    Deferred imports inside a function are exactly the mechanism this split
    relies on, so they must not count as violations.

    `With` is in the recursed set alongside `If`/`Try` because a module-scope
    import wrapped in a `with` block (the retired dask hci's `optional_dependency`
    pattern) *does* execute on import, and without recursing into `With` the
    walker would report any module using that pattern as clean.
    """
    tree = ast.parse(path.read_text())
    found = []
    for node in tree.body:
        candidates = [node]
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            candidates = list(ast.walk(node))
        for sub in candidates:
            if isinstance(sub, ast.Import):
                found += [alias.name for alias in sub.names]
            elif isinstance(sub, ast.ImportFrom) and sub.level == 0 and sub.module:
                found.append(sub.module)
    return found


def _reachable_optional_imports(entry):
    seen, stack, violations = set(), [(entry, [entry])], []
    while stack:
        module, chain = stack.pop()
        if module in seen:
            continue
        seen.add(module)
        path = _module_path(module)
        if path is None:
            continue
        for imported in _module_scope_imports(path):
            root = imported.split(".")[0]
            if root in OPTIONAL_ROOTS:
                violations.append(" -> ".join(chain + [imported]))
            elif root == "pfb_imaging":
                stack.append((imported, chain + [imported]))
    return violations


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_no_extra_installs_anything_on_python_310(machine):
    """Every requirement of every extra is marked off Python 3.10 (#404).

    3.10 gets the lightweight install only, and packaging has no per-extra
    Python requirement, so each line carries ``python_version >= '3.11'``. A
    line without it gives a 3.10 ``[full]`` install a partial stack, on which
    some commands import and run natively and then fail part-way, instead of
    falling back to the container.
    """
    extras = tomllib.loads((SRC.parent / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    env = {
        **default_environment(),
        "python_version": "3.10",
        "python_full_version": "3.10.0",
        "platform_machine": machine,
        "sys_platform": "linux",
        "platform_system": "Linux",
    }
    leaks = [
        f"[{name}] {req}"
        for name, reqs in extras.items()
        for req in reqs
        if (marker := Requirement(req).marker) is None or marker.evaluate(env)
    ]
    assert not leaks, (
        "these extra requirements would install on Python 3.10; add python_version >= '3.11' "
        "to each (joined with `and` to any other marker):\n  " + "\n  ".join(leaks)
    )


# The options whose use needs the casacore extra, as each command's cab declares
# them: hip-cargo's pre-flight then checks the extra before any work, and under
# --backend auto falls back to the container. imager's --target is not here: a
# coordinate target is an offset, which needs no casacore, and a named one is
# refused by imager's own driver-side check before Ray starts.
CASACORE_OPTIONS = {
    "imager": {"phase-dir"},
    "hci": {"phase-dir", "target"},
}


@pytest.mark.parametrize("command", ["imager", "hci", "deconv", "restore", "degrid"])
def test_options_declare_the_casacore_extra(command):
    cab = yaml.safe_load((SRC / "pfb_imaging" / "cabs" / f"{command}.yml").read_text())["cabs"][command]
    declared = {
        name for name, spec in cab["inputs"].items() if (spec.get("metadata") or {}).get("requires_extra") == "casacore"
    }
    assert declared == CASACORE_OPTIONS.get(command, set())


@pytest.mark.parametrize("entry", CASACORE_FREE_ENTRY_POINTS)
def test_entry_point_does_not_import_optional_deps(entry):
    violations = _reachable_optional_imports(entry)
    assert not violations, (
        f"{entry} reaches an optional dependency at module scope, which breaks "
        f"`uv sync --extra full` on linux-aarch64. Move the import into the "
        f"function that needs it:\n  " + "\n  ".join(violations)
    )


@pytest.mark.parametrize(
    "machine, tbb_installed, expected",
    [
        # TBB only when it is both plausible (x86_64) and actually installed.
        ("x86_64", True, "tbb"),
        ("AMD64", True, "tbb"),
        # x86_64 without tbb installed: must NOT demand it, or numba raises
        # "No threading layer could be loaded" at first parallel dispatch.
        ("x86_64", False, "default"),
        # No aarch64 tbb distribution exists, so the answer never depends on
        # the installed flag there.
        ("aarch64", False, "default"),
        ("aarch64", True, "default"),
        ("arm64", False, "default"),
    ],
)
def test_threading_layer_reflects_what_is_installed(monkeypatch, machine, tbb_installed, expected):
    monkeypatch.delenv("PFB_NUMBA_THREADING_LAYER", raising=False)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(pfb_imaging, "_tbb_available", lambda: tbb_installed)
    assert pfb_imaging._default_threading_layer() == expected


def test_threading_layer_env_override(monkeypatch):
    monkeypatch.setenv("PFB_NUMBA_THREADING_LAYER", "workqueue")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert pfb_imaging._default_threading_layer() == "workqueue"


def test_load_tbb_is_a_noop_when_tbb_is_absent(monkeypatch):
    """Must return None rather than raising PackageNotFoundError."""
    monkeypatch.delenv("PFB_NUMBA_THREADING_LAYER", raising=False)
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert pfb_imaging._load_tbb() is None


def test_numba_actually_gets_a_threading_layer():
    """The end-to-end invariant: parallel dispatch must not raise.

    This is the regression that the tbb split introduced and that the unit
    tests above cannot catch -- numba only raises at first dispatch, in
    whichever process hits it.
    """
    import numba
    import numpy as np
    from numba import njit, prange

    @njit(parallel=True, cache=False)
    def _sum(a):
        total = 0.0
        for i in prange(a.size):
            total += a[i]
        return total

    assert _sum(np.ones(128)) == 128.0
    assert numba.threading_layer() in ("tbb", "omp", "workqueue")


@pytest.mark.xfail(
    condition=platform.machine() == "aarch64",
    reason=(
        "Ubuntu's casacore is built against NumPy 1.x and cannot run under NumPy 2, and "
        "there is no aarch64 python-casacore wheel to use instead (#330). strict=False: "
        "when the distro ships a NumPy-2 casacore this XPASSes, which is the signal to "
        "drop this marker and the README's conda-forge workaround."
    ),
    strict=False,
)
def test_casacore_is_usable_when_installed():
    """If python-casacore imports, it must actually work.

    This is the one place the suite reports a broken casacore, and it exists
    because importing the bindings proves nothing: they are a thin layer over
    casacore's own `libcasa_python3`, whose NumPy ABI was fixed when that
    library was compiled. Ubuntu 24.04 ships casacore 3.5.0 built against
    NumPy 1.x, so under our NumPy 2 the import succeeds and the first table
    open raises `PycArray: failed to load the numpy API`.

    Every other casacore-needing test routes through `conftest.require_casacore`
    and *skips* on that, so a broken casacore shows up here as a single legible
    failure rather than as dozens of identical tracebacks elsewhere.

    Skipped entirely when casacore is not installed -- that is the supported
    `[full]` configuration, not a breakage. Expected to fail on aarch64, where
    the only casacore available to CI is the broken distro one; on x86_64 it is
    a hard failure, because a broken casacore there is a real regression. Diagnosis and a container
    reproducer: `scripts/casacore_issues/numpy2_abi_distro_casacore.sh` (#330).
    """
    pytest.importorskip("casacore.tables", reason="casacore is not installed; nothing to check")

    from tests.conftest import casacore_unusable_reason

    reason = casacore_unusable_reason()
    assert reason is None, (
        f"python-casacore imports but does not work: {reason}\n"
        "On linux-aarch64 this is usually the distro casacore: it is built "
        "against NumPy 1.x and cannot run under NumPy 2. See the README's "
        "aarch64 section for a NumPy-2 casacore (conda-forge, or a source build)."
    )
