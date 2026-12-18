"""Check the public reference against the CLI, cabs and source Markdown without building Sphinx."""

import re
from pathlib import Path

import typer
import yaml

from docs import command_page, glossary_page, readme_page
from pfb_imaging.cli import app

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/ratt-ru/pfb-imaging"


def test_command_reference_covers_options_and_implicit_outputs() -> None:
    page = command_page.render(app, "pfb")
    for name, command in typer.main.get_command(app).commands.items():
        section = page.split(f"## `pfb {name}`\n", 1)[1].split("\n## ", 1)[0]
        options = [p.opts[0] for p in command.params if p.param_type_name == "option" and not p.hidden]
        rows = re.findall(r"^\| `(--[\w-]+)`", section, re.MULTILINE)
        assert sorted(rows) == sorted(options), name

        # The cab lists outputs in declaration order, independently of Typer's callback wrappers.
        cab = ROOT / "src" / "pfb_imaging" / "cabs" / f"{name}.yml"
        outputs = yaml.safe_load(cab.read_text(encoding="utf-8"))["cabs"][name]["outputs"]
        expected = []
        for key, spec in outputs.items():
            if implicit := spec.get("implicit"):
                assert spec.get("info", "").strip(), (name, key)
                template = f"`{implicit}`" if isinstance(implicit, str) else ""
                expected.append(f"| `{key}` | {spec['dtype']} | {template} | {spec['info']} |")
        table = section.partition("### Implicit outputs")[2]
        assert [line for line in table.splitlines() if line.startswith("| `")] == expected, name


def test_glossary_keeps_terms_and_links_without_wiki_metadata() -> None:
    source = ROOT / "docs" / "wiki" / "glossary.md"
    page = readme_page.repo_links(glossary_page.render(source), REPO, "main/docs/wiki")
    terms = re.findall(r"^\*\*([^*]+)\*\*:", source.read_text(encoding="utf-8"), re.MULTILINE)
    assert terms and re.findall(r"^\| \*\*([^*]+)\*\* \| \S", page, re.MULTILINE) == terms
    assert "last_verified_commit" not in page and "_Avoid_" not in page
    assert f"]({REPO}/blob/main/docs/wiki/imager-pipeline.md)" in page


def test_readme_rewrites_only_relative_links() -> None:
    page = readme_page.render(ROOT / "README.md", REPO)
    assert f"]({REPO}/blob/main/src/pfb_imaging/recipes/)" in page
    assert "](#execution-backends)" in page
    assert "](https://github.com/landmanbester/hip-cargo)" in page
