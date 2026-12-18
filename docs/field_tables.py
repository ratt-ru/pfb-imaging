"""Sphinx extension: show an API object's Parameters, Variables, Raises and Returns as tables.

Sphinx renders each of these docstring sections as a bulleted ``name (type) – description`` list. This
rewrites the list, after the docstrings are read, as a table with one column per part, so a reader can
scan names and types down a column.
"""

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx

_SEPARATORS = (" – ", " -- ")


def _split(paragraph: nodes.paragraph) -> tuple[list[nodes.Node], list[nodes.Node], list[nodes.Node]]:
    """Split ``name (type) – description`` into its three parts; missing parts come back empty."""
    children = list(paragraph.children)
    name: list[nodes.Node] = []
    if children and isinstance(children[0], addnodes.literal_strong):
        name = [children.pop(0)]
    kind: list[nodes.Node] = []
    if name and children and children[0].astext() == " (":
        children.pop(0)
        while children and children[0].astext() != ")":
            kind.append(children.pop(0))
        if children:
            children.pop(0)
    elif not name:
        # A Raises item has no name: the exception type comes first.
        while children and children[0].astext() not in _SEPARATORS:
            kind.append(children.pop(0))
    if children and children[0].astext() in _SEPARATORS:
        children.pop(0)
    return name, kind, _unwrap(children)


def _unwrap(content: list[nodes.Node]) -> list[nodes.Node]:
    """``content`` without the paragraphs and inlines Sphinx wraps around block content (paragraphs, lists)."""
    while len(content) == 1 and isinstance(content[0], (nodes.paragraph, nodes.inline)) and _holds_blocks(content[0]):
        content = list(content[0].children)
    return content


def _holds_blocks(node: nodes.Element) -> bool:
    """Whether ``node`` holds block nodes, directly or inside a lone paragraph or inline."""
    children = node.children
    if any(isinstance(child, nodes.Body) for child in children):
        return True
    return (
        len(children) == 1 and isinstance(children[0], (nodes.paragraph, nodes.inline)) and _holds_blocks(children[0])
    )


def _blocks(content: list[nodes.Node]) -> list[nodes.Node]:
    """``content`` as block nodes: block nodes as they are, each run of inline nodes as one paragraph."""
    blocks: list[nodes.Node] = []
    run: list[nodes.Node] = []
    for node in [*content, None]:
        if node is None or isinstance(node, nodes.Body):
            if "".join(n.astext() for n in run).strip():
                blocks.append(nodes.paragraph("", "", *run))
            run = []
            if node is not None:
                blocks.append(node)
        else:
            run.append(node)
    return blocks


def _cell(content: list[nodes.Node]) -> nodes.entry:
    entry = nodes.entry()
    entry.extend(_blocks(content))  # a paragraph never holds a block: that is invalid HTML
    return entry


def _table(header: tuple[str, ...], rows: list[list[list[nodes.Node]]]) -> nodes.table:
    table = nodes.table(classes=["field-table"])
    group = nodes.tgroup(cols=len(header))
    table += group
    group.extend(nodes.colspec(colwidth=1) for _ in header)
    head = nodes.thead()
    head += nodes.row("", *(nodes.entry("", nodes.paragraph(text=title)) for title in header))
    body = nodes.tbody()
    body.extend(nodes.row("", *(_cell(part) for part in row)) for row in rows)
    group += head
    group += body
    return table


def _items(body: nodes.field_body) -> list[tuple[nodes.paragraph, list[nodes.Node]]]:
    """Each item's first paragraph and any further blocks."""
    if len(body) == 1 and isinstance(body[0], nodes.bullet_list):
        items = [list(item.children) for item in body[0].children]
    else:
        items = [list(body.children)]
    return [(item[0], item[1:]) for item in items if item and isinstance(item[0], nodes.paragraph)]


def _tabulate(field: nodes.field, header: tuple[str, ...], columns: tuple[int, ...]) -> None:
    rows = []
    for paragraph, rest in _items(field[1]):
        name, kind, text = _split(paragraph)
        description = [*text, *rest]
        parts = (name, kind, description)
        rows.append([parts[i] for i in columns])
    if rows:
        _replace_body(field, _table(header, rows))


def _replace_body(field: nodes.field, table: nodes.table) -> None:
    body = field[1]
    body.clear()
    body += table  # sets the parent links later transforms rely on


def _repeats_variables(parameters: nodes.field, variables: nodes.field) -> bool:
    """Whether ``parameters`` only lists, without descriptions, names ``variables`` already describes.

    That is the type-only list ``autodoc_typehints = "description"`` adds for a NamedTuple's or a
    dataclass's constructor, whose fields the class's Attributes section documents.
    """
    documented = {"".join(n.astext() for n in _split(p)[0]) for p, _ in _items(variables[1])}
    listed = [_split(p) + (rest,) for p, rest in _items(parameters[1])]
    return all(
        "".join(n.astext() for n in name) in documented and not text and not rest for name, _, text, rest in listed
    )


def _rewrite(app: Sphinx, doctree: nodes.document) -> None:
    for field_list in list(doctree.findall(nodes.field_list)):
        fields = {field[0].astext(): field for field in field_list.children if isinstance(field, nodes.field)}
        if (
            "Parameters" in fields
            and "Variables" in fields
            and _repeats_variables(fields["Parameters"], fields["Variables"])
        ):
            field_list.remove(fields.pop("Parameters"))
        if "Parameters" in fields:
            _tabulate(fields["Parameters"], ("Name", "Type", "Description"), (0, 1, 2))
        if "Variables" in fields:  # a class's "Attributes:" section, with napoleon_use_ivar
            _tabulate(fields["Variables"], ("Name", "Type", "Description"), (0, 1, 2))
        if "Raises" in fields:
            _tabulate(fields["Raises"], ("Exception", "When"), (1, 2))
        if "Returns" in fields and "Return type" in fields:
            returned = _unwrap(fields["Returns"][1].deepcopy().children)
            kind = _unwrap(fields["Return type"][1].deepcopy().children)
            _replace_body(fields["Returns"], _table(("Type", "Description"), [[kind, returned]]))
            field_list.remove(fields["Return type"])


def setup(app: Sphinx) -> dict[str, bool]:
    app.connect("doctree-read", _rewrite)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
