"""Build the public reference from README.md, CLI metadata, docstrings and docs/wiki/glossary.md."""

import os
import re
import sys
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Protocol

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.environment import BuildEnvironment

from pfb_imaging.cli import app as cli

PROJECT = "pfb-imaging"
AUTHOR = "Landman Bester"
REPO = "https://github.com/ratt-ru/pfb-imaging"
API = [
    "pfb_imaging.core",
    "pfb_imaging.deconv",
    "pfb_imaging.hci",
    "pfb_imaging.operators",
    "pfb_imaging.opt",
    "pfb_imaging.prox",
    "pfb_imaging.utils",
    "pfb_imaging.wavelets",
]

DOCS = Path(__file__).parent
ROOT = DOCS.parent
sys.path.insert(0, str(DOCS))
import command_page  # noqa: E402
import glossary_page  # noqa: E402  (lives next to this file)
import readme_page  # noqa: E402


def _write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` only when it changed, so a live-reload server does not rebuild forever."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def _api_page(modules: list[str]) -> str:
    entries = "".join(f"   {module}\n" for module in modules)
    directive = ".. autosummary::\n   :toctree: _generated\n   :recursive:\n\n"
    return f"# Python API\n\n```{{eval-rst}}\n{directive}{entries}```\n"


def _index_page(pages: list[str]) -> str:
    entries = "".join(f"{page}\n" for page in pages)
    return f"```{{include}} readme.md\n```\n\n```{{toctree}}\n:hidden:\n:caption: Reference\n\n{entries}```\n"


_write(DOCS / "readme.md", readme_page.render(ROOT / "README.md", REPO))
_write(DOCS / "reference" / "command.md", command_page.render(cli, "pfb"))
_write(DOCS / "reference" / "api.md", _api_page(API))
glossary = glossary_page.render(DOCS / "wiki/glossary.md")
_write(DOCS / "glossary.md", readme_page.repo_links(glossary, REPO, "main/docs/wiki"))
pages = ["reference/command", "reference/api", "glossary"]
_write(DOCS / "index.md", _index_page(pages))

project = PROJECT
author = AUTHOR
release = package_version(PROJECT)
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_llms_txt",
    "field_tables",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
nitpicky = True
# The docs are a quick read for people: only the pages written above build. Agent records under docs/
# (ADRs, design notes, plans, wikis, whatever the folder is called) stay out without being named.
# readme.md is not listed: index.md includes it.
include_patterns = ["index.md", "reference/**", *(f"{page}.*" for page in pages)]
exclude_patterns = ["_build"]
templates_path = ["_templates"]

myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

autosummary_generate = True
autodoc_default_options = {"members": True, "show-inheritance": True, "ignore-module-all": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# Show defaults as written (``xp=np``), not as their repr (which can leak a path on the build machine).
autodoc_preserve_defaults = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False
# A class's "Attributes:" section becomes one Variables table (field_tables.py) instead of an entry per
# attribute, which would duplicate the entries autodoc writes for NamedTuple fields.
napoleon_use_ivar = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pfb-model-spec": ("https://pfb-model-spec.readthedocs.io/en/latest", None),
    "xarray": ("https://docs.xarray.dev/en/stable", None),
    "astropy": ("https://docs.astropy.org/en/stable", None),
    "zarr": ("https://zarr.readthedocs.io/en/stable", None),
}
intersphinx_timeout = 15

html_theme = "furo"
html_title = f"{PROJECT} {release}"
html_show_sphinx = False
html_static_path = ["_static"]
html_css_files = ["tables.css"]
# Furo shows API names in red; dark green and purple are calmer.
html_theme_options = {
    "light_css_variables": {"color-api-pre-name": "#2e6b3a", "color-api-name": "#6a3d9a"},
    "dark_css_variables": {"color-api-pre-name": "#8fcf9b", "color-api-name": "#c9a7ef"},
}
# Read the Docs sets the canonical URL, so llms.txt links resolve to the published version.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")


def _skip_field_aliases(app: Sphinx, what: str, name: str, obj: object, skip: bool, options: object) -> bool | None:
    """Leave out NamedTuple fields' "Alias for field number N" entries: the Attributes table covers them."""
    return True if (getattr(obj, "__doc__", None) or "").startswith("Alias for field number") else None


_ISSUE = re.compile(r"(?<![\w/#])(?:([\w.-]+/[\w.-]+))?#([1-9]\d*)\b")


def _link_issues(app: Sphinx, doctree: nodes.document, docname: str) -> None:
    """Link issue numbers in prose, keeping existing links and code examples intact."""
    for paragraph in doctree.findall(nodes.paragraph):
        for node in list(paragraph.children):
            if not isinstance(node, nodes.Text) or "#" not in node:
                continue
            parts = []
            start = 0
            for match in _ISSUE.finditer(node):
                repo = f"https://github.com/{match[1]}" if match[1] else REPO
                parts.append(nodes.Text(node[start : match.start()]))
                parts.append(nodes.reference("", match[0], refuri=f"{repo}/issues/{match[2]}"))
                start = match.end()
            if parts:
                paragraph.replace(node, [*parts, nodes.Text(node[start:])])


# These types have no published inventory entry. Link to the defining modules.
_SOURCE_LINKS = {
    "meerkat_beams.utils.BeamWizard": (
        "https://github.com/landmanbester/meerkat-beams/blob/main/src/meerkat_beams/utils.py"
    ),
    "xarray_ms.errors.ColumnCreationError": "https://github.com/ratt-ru/xarray-ms/blob/main/xarray_ms/errors.py",
}


def _link_source(
    app: Sphinx, env: BuildEnvironment, node: addnodes.pending_xref, content: nodes.Element
) -> nodes.reference | None:
    url = _SOURCE_LINKS.get(node["reftarget"])
    return nodes.reference("", "", content, refuri=url) if url else None


def _protocol_signature(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: object,
    signature: str | None,
    return_annotation: str | None,
) -> tuple[str, None] | None:
    """Show protocols as interfaces without the inherited variadic constructor."""
    if what == "class" and Protocol in getattr(obj, "__bases__", ()):
        return "", None
    return None


def setup(app: Sphinx) -> None:
    app.connect("autodoc-process-signature", _protocol_signature)
    app.connect("missing-reference", _link_source, priority=900)
    # Run after field_tables turns docstring fields into table cells.
    app.connect("doctree-resolved", _link_issues)
    app.connect("autodoc-skip-member", _skip_field_aliases)
