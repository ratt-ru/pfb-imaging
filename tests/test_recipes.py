"""The packaged stimela recipes only use cabs and parameters that exist.

A recipe ships in the wheel but no test runs it, so a renamed option breaks it
silently: `recipes/spotless.yml` kept passing `nthreads`/`nworkers` to the
imager for a release after #399 replaced them with `--ncpu`/`--mem-limit`, and
stimela's prevalidation refused it. This reads the YAML only, so it needs no
stimela; `stimela run --dry-run` remains the full check.
"""

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

PKG = Path(__file__).resolve().parents[1] / "src" / "pfb_imaging"
RECIPES = sorted((PKG / "recipes").glob("*.yml"))
RECIPE_REF = re.compile(r"recipe\.([A-Za-z0-9_-]+)")


def _cab_params() -> dict[str, set[str]]:
    """Parameter names of every cab, under the names `cabs.yml` gives them."""
    aliases = yaml.safe_load((PKG / "cabs" / "cabs.yml").read_text())["cabs"]
    params = {}
    for alias, spec in aliases.items():
        filename, key = spec["_include"].split("::")
        cab = yaml.safe_load((PKG / "cabs" / filename).read_text())
        for part in key.split("."):
            cab = cab[part]
        params[alias] = set(cab.get("inputs") or {}) | set(cab.get("outputs") or {})
    return params


def _recipes():
    for path in RECIPES:
        for name, recipe in yaml.safe_load(path.read_text()).items():
            if isinstance(recipe, dict) and "steps" in recipe:
                yield pytest.param(recipe, id=f"{path.name}::{name}")


def test_there_is_a_packaged_recipe():
    assert RECIPES


@pytest.mark.parametrize("recipe", list(_recipes()))
def test_recipe_steps_use_existing_cabs_and_parameters(recipe):
    cabs = _cab_params()
    inputs = set(recipe.get("inputs") or {}) | set(recipe.get("outputs") or {})
    problems = []
    for step_name, step in recipe["steps"].items():
        cab = step.get("cab")
        if cab not in cabs:
            problems.append(f"step {step_name}: no cab {cab!r}")
            continue
        for param, value in (step.get("params") or {}).items():
            if param not in cabs[cab]:
                problems.append(f"step {step_name}: {cab} has no parameter {param!r}")
            for ref in RECIPE_REF.findall(str(value)):
                if ref not in inputs:
                    problems.append(f"step {step_name}: {param} refers to undefined recipe.{ref}")
    assert not problems, "\n".join(problems)
