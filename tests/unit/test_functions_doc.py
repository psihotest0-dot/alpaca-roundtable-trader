"""`docs/functions.md` is what the code says now, and something is said of every name.

The file is made by `tools/functions.py` from the docstrings. A list kept by hand loses names and
goes on saying what is no longer true, and nothing notices; this one fails here.
"""

import ast

import pytest

from tools import functions

MODULES = [path.relative_to(functions.CODE).as_posix() for path in functions.sources()]


def _first(source: str) -> functions.Function:
    node = ast.parse(source).body[0]
    assert isinstance(node, functions.Function)
    return node


def test_the_sources_are_the_modules_with_code():
    assert {"cli.py", "risk/engine.py", "commands/loops.py", "oracle/__init__.py"} <= set(MODULES)
    assert "risk/__init__.py" not in MODULES  # an empty file
    assert not [name for name in MODULES if name.startswith("alembic")]


def test_the_list_is_what_the_code_says():
    # Compared before the assert: the difference of two texts this long is no help in a message.
    current = functions.TARGET.read_text(encoding="utf-8") == functions.whole_text()

    assert current, "docs/functions.md is old: run `python tools/functions.py`"


@pytest.mark.parametrize("path", functions.sources(), ids=MODULES)
def test_something_is_said_of_every_name(path):
    missing = functions.undescribed(path)

    assert not missing, f"write a docstring for {', '.join(missing)} ({path.name})"


@pytest.mark.parametrize(
    ("source", "shown"),
    [
        ("def f(): pass", "f()"),
        ("async def f(self, a, b=1): pass", "async f(a, b)"),
        ("def f(cls, *names, last, **rest): pass", "f(*names, last, **rest)"),
        ("def f(a: int, /, *, b: str = '') -> int: pass", "f(a, b)"),
        ("@property\ndef f(self): pass", "f"),
    ],
)
def test_a_function_is_shown_with_what_it_takes(source, shown):
    assert functions.signature(_first(source)) == shown


def test_only_the_first_paragraph_is_shown_on_one_line():
    source = 'def f():\n    """See ``x`` and\n    `y`.\n\n    More.\n    """'

    assert functions.said(_first(source)) == "See `x` and `y`."


def test_what_markdown_would_misread_is_escaped_outside_of_code():
    source = 'def f():\n    """A <tag>, 2 * 3, _odd and order_id; `<tag> * _x`."""'

    assert functions.said(_first(source)) == r"A \<tag>, 2 \* 3, \_odd and order_id; `<tag> * _x`."


def test_a_name_nothing_is_said_of_is_found(tmp_path):
    module = tmp_path / "module.py"
    module.write_text(
        "class A:\n"
        '    """Said."""\n'
        "    def __init__(self): pass\n"
        "    def silent(self): pass\n"
        "    @property\n"
        '    def value(self):\n        """Said."""\n'
        "    @value.setter\n"
        "    def value(self, new): pass\n"
        "class B: pass\n"
        "def other():\n"
        '    """Said."""\n'
        "    def helper(): pass\n",
        encoding="utf-8",
    )

    assert functions.undescribed(module) == [functions.THE_FILE, "A.silent", "B"]
