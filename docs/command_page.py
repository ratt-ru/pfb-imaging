"""Render a Typer app's command reference as Markdown tables, from its help strings.

Works for a single-command app and for groups (subcommands, nested groups). Each command's docstring
gives its introduction; its ``NAME: text`` paragraphs (environment variables, matched by ``ENV_PREFIX``)
are collected into a table; each option's and argument's help string, type and default fill the tables,
one table per ``rich_help_panel`` when the command groups its options. Commands decorated with
hip-cargo's ``@stimela_output`` also list implicit outputs and any path templates.

Typer bundles its own copy of Click (``typer._click``), so sphinx-click rejects Typer commands and
``isinstance`` checks against the ``click`` package fail: this reads the commands directly and tells
parameters and groups apart by duck typing.
"""

import enum
import inspect
import re
import types
import typing
from typing import Any

import typer

HIDDEN = {"install_completion", "show_completion", "help"}
# Click's names for types Typer describes by annotation, so the page reads the same on any Typer.
TYPE_NAMES = {str: "TEXT", int: "INTEGER", float: "FLOAT", bool: "BOOLEAN"}
DEFAULT_PANEL = "Options"  # Typer's own heading for options without a rich_help_panel


def _is_group(command: Any) -> bool:
    return hasattr(command, "list_commands")


def _cell(text: str) -> str:
    """Make ``text`` safe for one Markdown table cell (MyST reads ``<…>`` as HTML)."""
    text = " ".join(text.split()).replace("|", "\\|")
    return text.replace("<", "&lt;").replace(">", "&gt;")


def _bare(annotation: Any) -> Any:
    """``annotation`` without ``Annotated[...]``, ``| None`` and ``list[...]``."""
    if typing.get_origin(annotation) is typing.Annotated:
        annotation = typing.get_args(annotation)[0]
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        members = [a for a in typing.get_args(annotation) if a is not type(None)]
        annotation = members[0] if len(members) == 1 else annotation
    if typing.get_origin(annotation) in (list, tuple, set):
        annotation = typing.get_args(annotation)[0]
    return annotation


def _annotation(command: Any, param: Any) -> Any:
    """The parameter's annotation: from Typer's descriptor (0.29+) or the command function's signature."""
    desc = getattr(param, "type_descriptor", None)
    if desc is not None:
        return _bare(desc.annotation)
    try:
        hints = typing.get_type_hints(inspect.unwrap(command.callback), include_extras=True)
    except (NameError, TypeError, AttributeError):  # unresolvable annotation or no callback: use Click's name
        return None
    return _bare(hints.get(param.name))


def _type_name(command: Any, param: Any) -> str:
    """The parameter's type in Click's spelling (``TEXT``, ``INTEGER``, ``PATH``, ...).

    An option with a custom ``parser=`` is named after its annotation (``Directory`` for a hip-cargo
    path), not the parser function, on any Typer version.
    """
    desc = getattr(param, "type_descriptor", None)  # Typer 0.29+ dropped Click's ``param.type``
    parser = desc.parameter_info.parser if desc is not None else getattr(param.type, "func", None)
    if desc is None and parser is None:  # Typer before 0.29; 0.28 renames Click's types (int, str)
        return TYPE_NAMES.get(_annotation(command, param)) or param.type.name.upper()
    if desc is not None and desc.is_path and parser is None:
        return "PATH"
    annotation = _annotation(command, param)
    if annotation is None:
        return param.type.name.upper()
    return TYPE_NAMES.get(annotation, getattr(annotation, "__name__", str(annotation)).upper())


def _metavar(command: Any, param: Any) -> str:
    if param.metavar:  # an explicit metavar= wins, as in --help
        return param.metavar
    desc = getattr(param, "type_descriptor", None)
    choices = desc.choices if desc is not None else getattr(param.type, "choices", None)
    if choices:
        return "{" + ",".join(str(getattr(c, "value", c)) for c in choices) + "}"
    return _type_name(command, param)


def _option(command: Any, param: Any) -> str:
    """The option's flag(s) and, for a valued option, its type."""
    if param.is_flag:
        return " / ".join(f"`{flag}`" for flag in param.opts + param.secondary_opts)
    return f"`{param.opts[0]}` `{_metavar(command, param)}`"  # two spans: tables.css keeps each whole


def _default(param: Any) -> str:
    default = param.default
    if getattr(param, "is_flag", False):
        return "on" if default else "off"
    if default is None or callable(default):
        return ""
    if isinstance(default, enum.Enum):
        default = default.value
    if isinstance(default, (list, tuple)):
        if not default:
            return ""
        default = ", ".join(str(d) for d in default)
    return f"`{default}`"


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    if not rows:
        return []
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
    ]


def _paragraphs(command: Any, env_var: re.Pattern[str]) -> tuple[list[str], list[tuple[str, str]]]:
    # Typer strips the docstring's "\b" markers into the help; split on blank lines.
    paragraphs = [p.strip() for p in (command.help or "").split("\n\n") if p.strip()]
    environment = [m.groups() for p in paragraphs if (m := env_var.match(p))]
    return [p for p in paragraphs if not env_var.match(p)], environment


def _usage_argument(param: Any) -> str:
    """``<name>`` for a required argument, ``[<name>]`` for an optional one, ``...`` when it repeats."""
    name = f"<{param.name}>" + ("..." if param.nargs == -1 or param.nargs > 1 else "")
    return name if param.required else f"[{name}]"


def _panels(options: list[Any]) -> dict[str, list[Any]]:
    """Options by ``rich_help_panel``, in order of first appearance, as ``--help`` groups them."""
    panels: dict[str, list[Any]] = {}
    for param in options:
        panels.setdefault(getattr(param, "rich_help_panel", None) or DEFAULT_PANEL, []).append(param)
    return panels


def _implicit_outputs(command: Any) -> list[tuple[str, ...]]:
    """Read hip-cargo metadata in source order without requiring hip-cargo."""
    rows = []
    # Stacked @stimela_output decorators append their definitions from the bottom up.
    for output in reversed(getattr(command.callback, "__stimela_outputs__", ())):
        implicit = output.get("implicit")
        if not implicit:
            continue
        template = f"`{_cell(implicit)}`" if isinstance(implicit, str) else ""
        rows.append((f"`{_cell(output['name'])}`", _cell(output["dtype"]), template, _cell(output.get("info") or "")))
    return rows


def _parameters(command: Any, path: str, level: int, environment: list[tuple[str, str]], tail: str = "") -> list[str]:
    """Usage, then tables of arguments, options, implicit outputs and environment variables.

    Options without help panels get a Required table and an Options table. Options grouped into
    help panels (``rich_help_panel``) get one table per panel instead, with *required* in the Default column.
    ``tail`` ends the usage line (a group's ``COMMAND [ARGS]...``).
    """
    params = [p for p in command.params if p.name not in HIDDEN and not getattr(p, "hidden", False)]
    arguments = [p for p in params if p.param_type_name == "argument"]
    options = [p for p in params if p.param_type_name == "option"]
    required = [p for p in options if p.required]
    optional = [p for p in options if not p.required]

    sub = "#" * (level + 1)
    usage = [path, *(f"{p.opts[0]} <{p.name}>" for p in required)]
    if optional:
        usage.append("[OPTIONS]")
    usage += [_usage_argument(p) for p in arguments]
    if tail:
        usage.append(tail)
    lines = [f"{sub} Usage", "", "```console", " ".join(usage), "```", ""]

    if arguments:
        rows = [
            (f"`{p.name}`", _metavar(command, p), _default(p), _cell(getattr(p, "help", None) or "")) for p in arguments
        ]
        lines += [f"{sub} Arguments", "", *_table(("Argument", "Type", "Default", "Description"), rows)]
    panels = _panels(options)
    if set(panels) - {DEFAULT_PANEL}:
        for panel, members in panels.items():
            rows = [
                (_option(command, p), "*required*" if p.required else _default(p), _cell(p.help or "")) for p in members
            ]
            lines += [f"{sub} {panel}", "", *_table(("Option", "Default", "Description"), rows)]
    else:
        if required:
            rows = [(_option(command, p), _cell(p.help or "")) for p in required]
            lines += [f"{sub} Required", "", *_table(("Option", "Description"), rows)]
        if optional:
            rows = [(_option(command, p), _default(p), _cell(p.help or "")) for p in optional]
            lines += [f"{sub} Options", "", *_table(("Option", "Default", "Description"), rows)]
    if outputs := _implicit_outputs(command):
        header = ("Output", "Type", "Path or template", "Description")
        lines += [f"{sub} Implicit outputs", "", *_table(header, outputs)]
    if environment:
        rows = [(f"`{name}`", _cell(text)) for name, text in environment]
        lines += [f"{sub} Environment", "", *_table(("Variable", "Description"), rows)]
    return lines


def _command(command: Any, path: str, level: int, env_var: re.Pattern[str]) -> list[str]:
    """One command's section: intro, then its usage and parameter tables."""
    intro, environment = _paragraphs(command, env_var)
    lines = [f"{'#' * level} `{path}`", "", *(line for p in intro for line in (p, ""))]
    return lines + _parameters(command, path, level, environment)


def _group(group: Any, path: str, level: int, env_var: re.Pattern[str]) -> list[str]:
    """A group's intro, its commands, its own usage and options, then one section per command.

    The group's options (from its callback) go before the subcommands: they come before the command name.
    """
    intro, environment = _paragraphs(group, env_var)
    ctx = group.context_class(group, info_name=path)
    names = [n for n in group.list_commands(ctx) if not group.get_command(ctx, n).hidden]
    lines = [f"{'#' * level} `{path}`", "", *(line for p in intro for line in (p, ""))]
    rows = [(f"`{path} {n}`", _cell(group.get_command(ctx, n).get_short_help_str(limit=200))) for n in names]
    lines += _table(("Command", "Description"), rows)
    lines += _parameters(group, path, level, environment, tail="COMMAND [ARGS]...")
    for name in names:
        child = group.get_command(ctx, name)
        render_child = _group if _is_group(child) else _command
        lines += render_child(child, f"{path} {name}", level + 1, env_var)
    return lines


def render(app: typer.Typer, prog: str, env_prefix: str = "") -> str:
    """The command page as Markdown, titled with ``prog`` (the installed command name).

    ``env_prefix`` (e.g. ``"KREMETART_"``) marks docstring paragraphs of the form ``PREFIX_NAME: text``
    as environment variables; leave it empty to keep every paragraph as prose.
    """
    env_var = re.compile(rf"^({re.escape(env_prefix)}[A-Z_]+): (.*)$", re.DOTALL) if env_prefix else re.compile("$^")
    command = typer.main.get_command(app)
    render_root = _group if _is_group(command) else _command
    lines = render_root(command, prog, 1, env_var)
    lines[0] = f"# The `{prog}` command" if not _is_group(command) else f"# `{prog}` commands"
    return "\n".join(lines).rstrip() + "\n"
