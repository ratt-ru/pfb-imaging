"""Render ``wiki/glossary.md`` as the docs glossary: one table of terms and meanings per section.

``wiki/glossary.md`` is written for agents as well as people. The expected layout (the domain-modeling
format) is a title, an intro, a ``## Language`` section holding ``**Term**:`` entries, each a definition
and an ``_Avoid_:`` line of terms not to use, optionally grouped under ``### Section`` headings. The
page keeps the intro, sections, terms and definitions and leaves out the ``_Avoid_`` lines and any prose
between entries.

It also reads what glossaries drift into: entries straight under the title or under another ``##``
heading, and ``**Term**: text``, ``**Term:** text`` or ``**Term** — text`` on one line. A glossary
with no entries at all raises ``ValueError`` rather than building an empty page.
"""

import re
from pathlib import Path

# **Term**: / **Term:** / **Term** — (or –, -), then the definition on the same line or the next.
_ENTRY = re.compile(r"^\*\*(?P<term>[^*]+?)(?::\*\*|\*\*\s*(?::|—|–|-))\s*(?P<meaning>.*)$", re.DOTALL)
_HEADING = re.compile(r"^(#{2,3}) +(.+?)\s*$")


def _cell(text: str) -> str:
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("_Avoid_")]
    return " ".join(" ".join(lines).split()).replace("|", "\\|")


def _sections(body: str) -> list[tuple[int, str, list[str]]]:
    """``(level, heading, blocks)`` per ``##``/``###`` section; level 0 is the text before the first."""
    sections: list[tuple[int, str, list[str]]] = [(0, "", [])]
    lines: list[str] = []
    for line in [*body.splitlines(), None]:
        heading = _HEADING.match(line) if line is not None else None
        if line is None or heading:
            sections[-1][2].extend(block.strip() for block in "\n".join(lines).split("\n\n") if block.strip())
            lines = []
            if heading:
                sections.append((len(heading[1]), heading[2], []))
        else:
            lines.append(line)
    return sections


def render(glossary: Path) -> str:
    """The glossary page as Markdown."""
    source = glossary.read_text(encoding="utf-8")
    if source.startswith("---\n"):
        source = source.split("---\n", 2)[-1].lstrip()

    title, _, body = source.partition("\n")
    if not title.startswith("# "):  # no title line: all of it is body
        body = f"{title}\n{body}"
    sections = _sections(body)
    intro = [block for block in sections[0][2] if not _ENTRY.match(block)]
    lines = ["# Glossary", "", *[line for block in intro for line in (block, "")]]
    found = 0
    parent, parent_shown = "", True  # the "## X" above the current "### Y", and whether it is on the page
    for level, heading, blocks in sections:
        rows = [(m["term"], m["meaning"]) for block in blocks if (m := _ENTRY.match(block))]
        if level == 2:
            parent, parent_shown = heading, heading == "Language"  # "## Language" itself gets no heading
        if not rows:
            continue
        found += len(rows)
        if level == 3 and not parent_shown:
            lines += [f"## {parent}", ""]
        if heading and heading != "Language":
            depth = 3 if level == 3 and parent != "Language" else 2
            lines += ["#" * depth + f" {heading}", ""]
        parent_shown = True
        lines += ["| Term | Meaning |", "|---|---|"]
        lines += [f"| **{_cell(term)}** | {_cell(meaning)} |" for term, meaning in rows]
        lines.append("")
    if not found:
        raise ValueError(f"{glossary} has no glossary entries (**Term**: definition)")
    return "\n".join(lines).rstrip() + "\n"
