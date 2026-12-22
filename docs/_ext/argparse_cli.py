"""Document a spaGFM command-line tool straight from its argparse definition.

Usage in a MyST page::

    ```{argparse-cli} spaGFM.stRoamer.inference.CLI_inference
    :prog: spagfm-inference
    ```

Each spaGFM CLI module exposes ``parse_args(args)``, which builds the parser and
parses in one step. To read the parser without changing the package, this
directive imports the module (with the heavy dependencies mocked, as autodoc
does), intercepts ``ArgumentParser.parse_args`` and renders the captured parser
as a usage line plus one table per argument group. The reference therefore
always matches the code.
"""

from __future__ import annotations

import argparse
import importlib

from docutils import nodes
from docutils.parsers.rst import Directive, directives
from sphinx.application import Sphinx
from sphinx.ext.autodoc.mock import mock


class _ParserCaptured(Exception):
    def __init__(self, parser: argparse.ArgumentParser) -> None:
        self.parser = parser


def capture_parser(module_name: str, mock_imports: list[str]) -> argparse.ArgumentParser:
    """Return the ArgumentParser that ``module_name.parse_args`` builds."""

    def _raise(self, *args, **kwargs):
        raise _ParserCaptured(self)

    original = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = _raise
    try:
        with mock(mock_imports):
            module = importlib.import_module(module_name)
            module.parse_args([])
    except _ParserCaptured as captured:
        return captured.parser
    finally:
        argparse.ArgumentParser.parse_args = original
    raise RuntimeError(f"{module_name}.parse_args() did not call ArgumentParser.parse_args()")


def _metavar(action: argparse.Action) -> str:
    """Placeholder shown after an option, e.g. ``PATH [PATH ...]``."""
    if action.nargs == 0:
        return ""
    if isinstance(action.metavar, tuple):
        return " ".join(action.metavar)
    name = action.metavar or action.dest.upper()
    if action.choices:
        name = "{" + ",".join(str(c) for c in action.choices) + "}"
    if action.nargs in ("+", "*"):
        return f"{name} [{name} ...]"
    if action.nargs == "?":
        return f"[{name}]"
    if isinstance(action.nargs, int) and action.nargs > 1:
        return " ".join([name] * action.nargs)
    return name


def _default(action: argparse.Action) -> str:
    if action.required:
        return "required"
    if not action.option_strings:
        return "optional" if action.nargs in ("?", "*") else "required"
    if action.nargs == 0:  # store_true / store_false flags
        return "on" if action.default else "off"
    if action.default is None or action.default is argparse.SUPPRESS:
        return ""
    if isinstance(action.default, (list, tuple)):
        return " ".join(str(v) for v in action.default)
    return str(action.default)


def _cell(*children: nodes.Node) -> nodes.entry:
    entry = nodes.entry()
    entry += nodes.paragraph("", "", *children)
    return entry


def _table(actions: list[argparse.Action]) -> nodes.table:
    table = nodes.table(classes=["cli-options"])
    tgroup = nodes.tgroup(cols=3)
    table += tgroup
    for width in (32, 53, 15):
        tgroup += nodes.colspec(colwidth=width)

    head = nodes.row()
    for title in ("Argument", "Description", "Default"):
        head += _cell(nodes.Text(title))
    thead = nodes.thead()
    thead += head
    tgroup += thead

    tbody = nodes.tbody()
    for action in actions:
        names = ", ".join(action.option_strings) or action.dest
        metavar = _metavar(action) if action.option_strings else ""
        label = f"{names} {metavar}".strip()
        help_text = (action.help or "").replace("%(default)s", str(action.default))
        default = _default(action)
        row = nodes.row()
        row += _cell(nodes.literal(label, label))
        row += _cell(nodes.Text(help_text))
        row += _cell(nodes.literal(default, default) if default else nodes.Text(""))
        tbody += row
    tgroup += tbody
    return table


class ArgparseCli(Directive):
    required_arguments = 1
    option_spec = {"prog": directives.unchanged}

    def run(self) -> list[nodes.Node]:
        env = self.state.document.settings.env
        module_name = self.arguments[0]
        parser = capture_parser(module_name, env.config.autodoc_mock_imports)
        parser.prog = self.options.get("prog", parser.prog)

        # Wrap the usage line at a fixed width so builds are reproducible.
        formatter = argparse.HelpFormatter(parser.prog, width=88)
        formatter.add_usage(parser.usage, parser._actions, parser._mutually_exclusive_groups)
        usage = formatter.format_help().strip()

        result: list[nodes.Node] = [nodes.literal_block(usage, usage, language="text")]

        actions = [a for a in parser._actions if not isinstance(a, argparse._HelpAction)]
        groups = (
            ("Positional arguments", [a for a in actions if not a.option_strings]),
            ("Required options", [a for a in actions if a.option_strings and a.required]),
            ("Options", [a for a in actions if a.option_strings and not a.required]),
        )
        for title, members in groups:
            if members:
                result.append(nodes.rubric("", title))
                result.append(_table(members))
        return result


def setup(app: Sphinx) -> dict:
    app.setup_extension("sphinx.ext.autodoc")
    app.add_directive("argparse-cli", ArgparseCli)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
