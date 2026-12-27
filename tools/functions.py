"""Writes `docs/functions.md`: every function and class of the bot, from what the code says of it.

Run `python tools/functions.py` after a change of the code; `tests/unit/test_functions_doc.py`
fails while the file is not up to date. The code is read, not imported, so nothing of it runs. What
cannot be read from the code (which part does what, and why it is made so) is written by hand in
`docs/architecture.md` and `docs/decisions.md`.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "src" / "trading_system"
TARGET = ROOT / "docs" / "functions.md"
HEAD = """# Functions and classes, file by file

This file is made from the code by `python tools/functions.py`. Do not edit it by hand: change the
docstring of the function and run the script again. What each part is for and why it is made so:
[architecture.md](architecture.md) and [decisions.md](decisions.md).

The first paragraph of each docstring is shown; the rest, the types and the defaults are in the code.
"""
THE_FILE = "the file itself"  # how `undescribed` names a module without a docstring
Function = ast.FunctionDef | ast.AsyncFunctionDef
Described = ast.Module | ast.ClassDef | Function


def sources() -> list[Path]:
    """The modules of the bot: not the migrations, nor a file with no code in it."""
    return [
        path
        for path in sorted(CODE.rglob("*.py"), key=lambda p: (len(p.relative_to(CODE).parts), p))
        if path.relative_to(CODE).parts[0] != "alembic" and _tree(path).body
    ]


def _tree(path: Path) -> ast.Module:
    """The syntax tree of a file."""
    return ast.parse(path.read_text(encoding="utf-8"))


def said(node: Described) -> str:
    """The first paragraph of the docstring, on one line. Outside of code, what Markdown would read
    as a tag or as emphasis is escaped; an underscore inside a word is left alone."""
    text = " ".join((ast.get_docstring(node) or "").split("\n\n")[0].split())
    pieces = re.split(r"(`[^`]*`)", text.replace("``", "`"))
    marks = r"([<*]|(?<!\w)_|_(?!\w))"
    return "".join(p if p.startswith("`") else re.sub(marks, r"\\\1", p) for p in pieces)


def _decorators(node: Function) -> set[str]:
    """The decorators of a function, as they are written."""
    return {ast.unparse(decorator) for decorator in node.decorator_list}


def signature(node: Function) -> str:
    """`name(what, it, takes)`, without the types; a property is only its name."""
    if "property" in _decorators(node):
        return node.name
    given = node.args
    names = [arg.arg for arg in (*given.posonlyargs, *given.args)]
    if names[:1] in (["self"], ["cls"]):
        names = names[1:]
    if given.vararg:
        names.append(f"*{given.vararg.arg}")
    names += [arg.arg for arg in given.kwonlyargs]
    if given.kwarg:
        names.append(f"**{given.kwarg.arg}")
    before = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    return f"{before}{node.name}({', '.join(names)})"


def methods(node: ast.ClassDef) -> Iterator[Function]:
    """The methods to describe: not the setter of a property, nor what Python calls by itself
    (`__init__`) when nothing is said of it."""
    for item in node.body:
        if not isinstance(item, Function):
            continue
        if any(name.endswith(".setter") for name in _decorators(item)):
            continue
        if item.name.startswith("__") and not said(item):
            continue
        yield item


def undescribed(path: Path) -> list[str]:
    """The names of a module that have no docstring."""
    tree = _tree(path)
    found: list[tuple[str, Described]] = [(THE_FILE, tree)]
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, Function)):
            found.append((node.name, node))
        if isinstance(node, ast.ClassDef):
            found += [(f"{node.name}.{method.name}", method) for method in methods(node)]
    return [name for name, node in found if not said(node)]


def _line(shown: str, words: str) -> str:
    """One entry of the list."""
    return f"- {shown}" + (f": {words}" if words else "")


def module_text(path: Path) -> str:
    """The part of the file about one module."""
    name = path.relative_to(CODE).as_posix()
    tree = _tree(path)
    lines = [f"### [{name}](../{path.relative_to(ROOT).as_posix()})", "", said(tree), ""]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            lines.append(_line(f"**`{node.name}`**", said(node)))
            lines += ["  " + _line(f"`{signature(m)}`", said(m)) for m in methods(node)]
        elif isinstance(node, Function):
            lines.append(_line(f"`{signature(node)}`", said(node)))
    return "\n".join(lines).rstrip() + "\n"


def whole_text() -> str:
    """What `docs/functions.md` has to be now."""
    parts = [HEAD]
    folder = None
    for path in sources():
        if path.parent != folder:
            folder = path.parent
            parts.append(f"## {folder.relative_to(CODE.parent).as_posix()}\n")
        parts.append(module_text(path))
    return "\n".join(parts)


def main() -> int:
    """Writes the file; 1, with their names, if something has no docstring."""
    TARGET.write_text(whole_text(), encoding="utf-8", newline="\n")
    missing = [f"{path.relative_to(ROOT)}: {n}" for path in sources() for n in undescribed(path)]
    if missing:
        print("No docstring:\n  " + "\n  ".join(missing), file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
