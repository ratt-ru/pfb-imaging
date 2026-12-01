"""No extra installs anything on Python 3.10.

Python 3.10 gets the lightweight install only. Packaging has no per-extra
requires-python (PEP 508 markers apply to single requirements), so every
requirement of every extra carries ``python_version >= '3.11'``, joined with
``and`` to any marker it already has. A line without it gives a 3.10
``[full]`` install part of the stack: some commands then import and run
natively and fail part-way, instead of falling back to the container.
"""

from pathlib import Path

import pytest
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

tomllib = pytest.importorskip("tomllib")

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]

# Extras that 3.10 may install because core/ does not need them, e.g. an fsspec
# backend such as "hip-cargo[s3]".
LIGHTWEIGHT_EXTRAS: set[str] = set()

# A marker may also name a platform, so check each one an install can land on.
PLATFORMS = [
    ("posix", "linux", "Linux", "x86_64"),
    ("posix", "linux", "Linux", "aarch64"),
    ("posix", "darwin", "Darwin", "arm64"),
    ("nt", "win32", "Windows", "AMD64"),
]


@pytest.mark.parametrize(("os_name", "sys_platform", "platform_system", "machine"), PLATFORMS)
def test_no_extra_installs_anything_on_python_310(
    os_name: str, sys_platform: str, platform_system: str, machine: str
) -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    extras = pyproject["project"].get("optional-dependencies", {})
    # A line such as "<pkg>[full]" installs only what the extras it names
    # install, and those lines are checked themselves.
    project = canonicalize_name(pyproject["project"]["name"])
    env = {
        **default_environment(),
        "python_version": "3.10",
        "python_full_version": "3.10.0",
        "os_name": os_name,
        "sys_platform": sys_platform,
        "platform_system": platform_system,
        "platform_machine": machine,
    }
    leaks = [
        f"[{name}] {req}"
        for name, reqs in extras.items()
        if name not in LIGHTWEIGHT_EXTRAS
        for req in reqs
        if canonicalize_name(Requirement(req).name) != project
        if (marker := Requirement(req).marker) is None or marker.evaluate(env)
    ]
    assert not leaks, (
        "These requirements would install on Python 3.10. Add python_version >= '3.11' "
        "to each (joined with `and` to any other marker):\n  " + "\n  ".join(leaks)
    )
