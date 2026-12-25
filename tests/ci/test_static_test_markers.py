# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise static policy without importing the test sources."""

from pathlib import Path
from typing import Any, cast

import pytest

from tools.ci.check_test_markers import check_file

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def source(
    tmp_path: Path,
    text: str,
    name: str = "test_case.py",
    inventory: dict[str, Any] | None = None,
) -> list[str]:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return cast(list[str], check_file(path, inventory or {}, tmp_path))


def test_missing_level_and_device(tmp_path: Path) -> None:
    assert len(source(tmp_path, "def test_new(): pass")) == 2


@pytest.mark.parametrize("device", ["cpu_test", "mlu_test"])  # type: ignore[misc]
def test_inherited_markers_and_class(tmp_path: Path, device: str) -> None:
    assert not source(
        tmp_path,
        f"pytestmark = pytest.mark.{device}\n@pytest.mark.l2\nclass TestX:\n def test_new(self): pass",
    )


def test_directory_default_and_inventory(tmp_path: Path) -> None:
    assert not source(
        tmp_path,
        "def test_new(): pass",
        "tests/kernels/test_case.py",
        {"tests/kernels/test_case.py::test_new": "l2"},
    )


def test_conflicting_inventory(tmp_path: Path) -> None:
    assert source(
        tmp_path,
        "pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]\ndef test_new(): pass",
        inventory={"test_case.py::test_new": "l2"},
    )


def test_parameter_marks_do_not_hide_unmarked_case(tmp_path: Path) -> None:
    text = "pytestmark = pytest.mark.cpu_test\n@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.l1), 2])\ndef test_new(x): pass"
    assert len(source(tmp_path, text)) == 1


def test_no_import_execution(tmp_path: Path) -> None:
    assert not source(
        tmp_path,
        "raise RuntimeError('never execute')\npytestmark = [pytest.mark.cpu_test, pytest.mark.l1]\ndef test_new(): pass",
    )


@pytest.mark.parametrize("default", [None, "l1"])  # type: ignore[misc]
def test_inventory_rules_defer_case_consistency(tmp_path: Path, default: str | None) -> None:
    policy: dict[str, Any] = {"rules": [{"level": "l1"}, {"level": "l2"}]}
    if default is not None:
        policy["default"] = default
    text = "pytestmark = pytest.mark.cpu_test\n@pytest.mark.parametrize('n', [pytest.param(1, marks=pytest.mark.l1), pytest.param(2, marks=pytest.mark.l2)])\ndef test_new(n): pass"
    assert not source(tmp_path, text, inventory={"test_case.py::test_new": policy})
    policy["rules"] = [{"level": "l9"}]
    assert any(
        "invalid inventory" in e
        for e in source(tmp_path, text, inventory={"test_case.py::test_new": policy})
    )


def test_conditional_module_and_class_marks(tmp_path: Path) -> None:
    text = "try:\n import pytest\nexcept ImportError:\n pass\nelse:\n pytestmark = pytest.mark.npu_test\n@pytest.mark.l2\ndef test_new(): pass"
    assert not source(tmp_path, text)
    assert not source(
        tmp_path,
        "class TestX:\n if flag:\n  pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]\n def test_new(self): pass",
    )
    # A function-local variable cannot mark its enclosing module.
    assert (
        len(source(tmp_path, "def helper():\n pytestmark = pytest.mark.l1\ndef test_new(): pass"))
        == 2
    )


def test_keyword_argvalues_and_parameter_data(tmp_path: Path) -> None:
    prefix = "pytestmark = pytest.mark.cpu_test\n"
    assert not source(
        tmp_path,
        prefix
        + "@pytest.mark.parametrize(argnames='n', argvalues=[pytest.param(1, marks=pytest.mark.l1)])\ndef test_new(n): pass",
    )
    assert source(
        tmp_path,
        prefix
        + "@pytest.mark.parametrize('n', [pytest.param(pytest.mark.l1)])\ndef test_new(n): pass",
    )
    assert source(
        tmp_path, prefix + "@pytest.mark.parametrize('n', [pytest.mark.l1])\ndef test_new(n): pass"
    )


@pytest.mark.parametrize("named", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("class_scope", [False, True])  # type: ignore[misc]
def test_class_and_named_parameter_cases(tmp_path: Path, named: bool, class_scope: bool) -> None:
    cases = "[pytest.param(1, marks=pytest.mark.l1), pytest.param(2, marks=pytest.mark.l2)]"
    prefix = "pytestmark = pytest.mark.cpu_test\n" + (f"CASES = {cases}\n" if named else "")
    decorator = f"@pytest.mark.parametrize('n', {'CASES' if named else cases})\n"
    body = (
        "class TestGrid:\n def test_grid(self, n): pass"
        if class_scope
        else "def test_grid(n): pass"
    )
    text = prefix + decorator + body
    assert not source(tmp_path, text)
    assert source(tmp_path, text.replace("pytest.param(2, marks=pytest.mark.l2)", "2"))


def test_conditional_device_still_requires_level(tmp_path: Path) -> None:
    text = "try:\n import pytest\nexcept ImportError:\n pass\nelse:\n pytestmark = pytest.mark.cpu_test\ndef test_new(): pass"
    errors = source(tmp_path, text)
    assert len(errors) == 1 and "L1-L5" in errors[0]


def test_collection_scope(tmp_path: Path) -> None:
    text = "def testing_helper(): pass\nclass Helper:\n def test_value(self): pass\n@pytest.fixture\ndef test_data(): pass\n@pytest.mark.cpu_test\n@pytest.mark.l1\ndef test_real(): pass"
    assert not source(tmp_path, text)
    assert source(
        tmp_path, "class BSNDRegressions(unittest.TestCase):\n def test_value(self): pass"
    )


def test_dynamic_parameters_defer_to_collection(tmp_path: Path) -> None:
    assert not source(
        tmp_path, "@pytest.mark.parametrize('n', make_cases())\ndef test_new(n): pass"
    )


@pytest.mark.parametrize("in_class", [True, False])  # type: ignore[misc]
def test_pytestmark_cases(tmp_path: Path, in_class: bool) -> None:
    header = "class TestGrid:\n " if in_class else ""
    signature = " def test_new(self, n): pass" if in_class else "def test_new(n): pass"
    text = (
        header
        + "pytestmark = [pytest.mark.cpu_test, pytest.mark.parametrize('n', [pytest.param(1, marks=pytest.mark.l1), pytest.param(2, marks=pytest.mark.l2)])]\n"
        + signature
    )
    assert not source(tmp_path, text)
    errors = source(tmp_path, text.replace("pytest.param(2, marks=pytest.mark.l2)", "2"))
    assert len(errors) == 1 and "L1-L5" in errors[0]


def test_local_base_marks(tmp_path: Path) -> None:
    text = "@pytest.mark.cpu_test\n@pytest.mark.l1\nclass Base: pass\nclass TestNew(Base):\n def test_new(self): pass"
    assert not source(tmp_path, text)
    errors = source(tmp_path, text + "\nclass TestOther:\n def test_other(self): pass")
    assert len(errors) == 2 and all("TestOther" in e for e in errors)


def test_marker_constant(tmp_path: Path) -> None:
    text = (
        "LEVEL = pytest.mark.l1\npytestmark = [pytest.mark.cpu_test, LEVEL]\ndef test_new(): pass"
    )
    assert not source(tmp_path, text)
    assert source(tmp_path, text.replace(", LEVEL", ""))


def test_empty_parameters(tmp_path: Path) -> None:
    text = "@pytest.mark.parametrize('n', [])\ndef test_new(n): pass"
    assert len(source(tmp_path, text)) == 2
    assert not source(tmp_path, "@pytest.mark.cpu_test\n@pytest.mark.l1\n" + text)


def test_annotation_and_binding_order(tmp_path: Path) -> None:
    text = "LEVEL: pytest.MarkDecorator\nLEVEL = pytest.mark.l1\npytestmark = [pytest.mark.cpu_test, LEVEL]\ndef test_valid(): pass"
    assert not source(tmp_path, text)
    assert not source(
        tmp_path,
        "LEVEL: object = pytest.mark.l2\n"
        + text.replace("def test_valid", "@pytest.mark.l1\ndef test_valid"),
    )


def test_marker_captured_before_reassignment(tmp_path: Path) -> None:
    text = "LEVEL = pytest.mark.l1\npytestmark = [pytest.mark.cpu_test, LEVEL]\nLEVEL = pytest.mark.l2\n@pytest.mark.l2\ndef test_conflict(): pass"
    assert any("L1-L5" in e for e in source(tmp_path, text))


def test_inherited_test_cases(tmp_path: Path) -> None:
    text = "class Mixin:\n def test_value(self): pass\n@pytest.mark.cpu_test\nclass TestNew(Mixin):\n pass"
    errors = source(tmp_path, text)
    assert len(errors) == 1 and "TestNew::test_value" in errors[0]
    assert not source(tmp_path, text, inventory={"test_case.py::TestNew::test_value": "l1"})
    marked = text.replace(" def test_value", " @pytest.mark.l1\n def test_value").replace(
        "class TestNew", "@pytest.mark.l2\nclass TestNew"
    )
    assert source(tmp_path, marked)
    assert not source(tmp_path, marked + "\n def test_value(self): pass")
    diamond = text.replace(
        "@pytest.mark.cpu_test",
        "class Left(Mixin): pass\nclass Right(Mixin): pass\n@pytest.mark.cpu_test",
    ).replace("TestNew(Mixin)", "TestNew(Left, Right)")
    assert source(tmp_path, diamond) == errors


def test_local_case_list(tmp_path: Path) -> None:
    text = "class TestCases:\n CASES = [pytest.param(1, marks=pytest.mark.l1), 2]\n @pytest.mark.cpu_test\n @pytest.mark.parametrize('n', CASES)\n def test_check(self, n): pass"
    assert any("L1-L5" in e for e in source(tmp_path, text))
    assert not source(tmp_path, text.replace(", 2]", ", pytest.param(2, marks=pytest.mark.l2)]"))
    assert source(tmp_path, "CASES = [pytest.param(1, marks=pytest.mark.l1)]\n" + text)


@pytest.mark.parametrize("in_class", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("annotation", ["", ": object"])  # type: ignore[misc]
def test_last_pytestmark_binding(tmp_path: Path, in_class: bool, annotation: str) -> None:
    header = "class TestCases:\n    " if in_class else ""
    separator = "\n    " if in_class else "\n"
    test = "def test_new(self): pass" if in_class else "def test_new(): pass"
    text = header + separator.join(
        [
            "pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]",
            f"pytestmark{annotation} = pytest.mark.cpu_test",
            test,
        ]
    )
    errors = source(tmp_path, text)
    assert len(errors) == 1 and "L1-L5" in errors[0]
    assert not source(
        tmp_path, text.replace("= pytest.mark.cpu_test", "= [pytest.mark.cpu_test, pytest.mark.l2]")
    )


def test_excluded_base_and_explicit_opt_in(tmp_path: Path) -> None:
    text = """class Mixin:
    def test_value(self): pass

class TestBase(Mixin):
    __test__ = False

class TestHidden(TestBase): pass

@pytest.mark.cpu_test
@pytest.mark.l1
class TestReal(TestBase):
    __test__: bool = True
"""
    assert not source(tmp_path, text)
    errors = source(tmp_path, text.replace("@pytest.mark.l1\n", ""))
    assert len(errors) == 1 and "TestReal::test_value" in errors[0]


@pytest.mark.parametrize("entry", ["SMALL", "*CASES", "*(SMALL,)", "*[*CASES]"])  # type: ignore[misc]
def test_named_and_unpacked_cases(tmp_path: Path, entry: str) -> None:
    text = f"""SMALL = pytest.param(1, marks=pytest.mark.l1)
CASES = [SMALL]
@pytest.mark.cpu_test
@pytest.mark.parametrize('n', [{entry}, pytest.param(2, marks=pytest.mark.l2)])
def test_valid(n): pass
"""
    assert not source(tmp_path, text)
    errors = source(tmp_path, text.replace("pytest.param(2, marks=pytest.mark.l2)", "2"))
    assert len(errors) == 1 and "L1-L5" in errors[0]


def test_indirect_unittest_class(tmp_path: Path) -> None:
    text = """class Base(unittest.TestCase): pass
class Middle(Base): pass
class Regression(Middle):
    def test_value(self): pass
"""
    errors = source(tmp_path, text)
    assert len(errors) == 2 and all("Regression::test_value" in error for error in errors)
    assert not source(tmp_path, "pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]\n" + text)


@pytest.mark.parametrize(  # type: ignore[misc]
    "extension", ["[*pytestmark, pytest.mark.l1]", "pytestmark + [pytest.mark.l1]"]
)
def test_extend_pytestmark(tmp_path: Path, extension: str) -> None:
    text = f"""pytestmark = [pytest.mark.cpu_test]
pytestmark = {extension}
def test_value(): pass
"""
    assert not source(tmp_path, text)
    # A subsequent replacement must still discard both previous marks.
    assert (
        len(source(tmp_path, text.replace("def test_value", "pytestmark = []\ndef test_value")))
        == 2
    )


@pytest.mark.parametrize(  # type: ignore[misc]
    "expression", ["[*levels, pytest.mark.l2]", "levels + [pytest.mark.l2]"]
)
def test_reused_parameter_marks(tmp_path: Path, expression: str) -> None:
    text = f"""levels = [pytest.mark.l1]
@pytest.mark.cpu_test
@pytest.mark.parametrize("n", [pytest.param(1, marks={expression})])
def test_value(n): pass
"""
    errors = source(tmp_path, text)
    assert len(errors) == 1 and "L1-L5" in errors[0]
    assert not source(tmp_path, text.replace("pytest.mark.l1", "pytest.mark.l2"))


def test_explicit_class_opt_in(tmp_path: Path) -> None:
    text = "class Regression:\n    __test__ = True\n    def test_value(self): pass"
    errors = source(tmp_path, text)
    assert len(errors) == 2 and all("Regression::test_value" in e for e in errors)
    assert not source(tmp_path, text.replace("True", "False"))


def test_explicit_function_opt_out(tmp_path: Path) -> None:
    text = """def test_helper(): pass
test_helper.__test__ = False

@pytest.mark.l1
@pytest.mark.cpu_test
def test_real(): pass
"""
    assert not source(tmp_path, text)
    assert len(source(tmp_path, text + "test_helper.__test__ = True\n")) == 2
    assert len(source(tmp_path, text + "def test_helper(): pass\n")) == 2


@pytest.mark.parametrize("alias", ["fixture", "provide"])  # type: ignore[misc]
@pytest.mark.parametrize("args", ["", "(scope='module')"])  # type: ignore[misc]
def test_direct_fixture_import(tmp_path: Path, alias: str, args: str) -> None:
    declaration = "from pytest import fixture" + ("" if alias == "fixture" else f" as {alias}")
    text = f"""{declaration}
@{alias}{args}
def test_data(): return 1

@pytest.mark.l1
@pytest.mark.cpu_test
def test_real(test_data): pass
"""
    assert not source(tmp_path, text)
    assert len(source(tmp_path, text.replace("from pytest", "from another_module"))) == 2
    assert len(source(tmp_path, text.replace(declaration, f"{declaration}\n{alias} = other"))) == 2


@pytest.mark.parametrize(  # type: ignore[misc]
    "imports, mark, param",
    [
        ("from pytest import mark, param", "mark", "param"),
        ("from pytest import mark as m, param as case", "m", "case"),
        ("import pytest as pt", "pt.mark", "pt.param"),
    ],
)
def test_imported_mark_and_param(tmp_path: Path, imports: str, mark: str, param: str) -> None:
    text = f"""{imports}
@{mark}.cpu_test
@{mark}.parametrize("n", [{param}(1, marks={mark}.l1)])
def test_value(n): pass
"""
    assert not source(tmp_path, text)
    assert source(tmp_path, text.replace(f", marks={mark}.l1", ""))
    assert source(tmp_path, text.replace("pytest", "other"))


def test_augmented_pytestmark(tmp_path: Path) -> None:
    text = """pytestmark = [pytest.mark.cpu_test]
pytestmark += [pytest.mark.l1]
def test_value(): pass
"""
    assert not source(tmp_path, text)
    assert source(tmp_path, text + "pytestmark += [pytest.mark.l2]\n")
    assert not source(tmp_path, text + "pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]\n")


def test_concatenated_cases(tmp_path: Path) -> None:
    text = """CASES = [pytest.param(1, marks=pytest.mark.l1)]
@pytest.mark.cpu_test
@pytest.mark.parametrize("n", CASES + [2])
def test_value(n): pass
"""
    assert source(tmp_path, text)
    assert not source(tmp_path, text.replace("[2]", "[pytest.param(2, marks=pytest.mark.l2)]"))
    assert source(tmp_path, text.replace("CASES + [2]", "[1] + [2]"))
    assert source(tmp_path, text.replace("CASES + [2]", "unknown() + [2]"))


def test_module_and_constructor_exclusions(tmp_path: Path) -> None:
    assert not source(tmp_path, "__test__ = False\ndef test_helper(): pass")
    assert source(tmp_path, "__test__ = False\n__test__ = True\ndef test_helper(): pass")
    text = """class Helper:
    def __init__(self, *args): super().__init__(*args)

class TestChild(Helper):
    def test_value(self): pass
"""
    assert not source(tmp_path, text)
    assert not source(tmp_path, text.replace("__init__", "__new__"))
    assert source(tmp_path, text.replace("Helper:", "Helper(unittest.TestCase):"))


def test_testcase_alias(tmp_path: Path) -> None:
    text = "from unittest import TestCase as Case\nclass Regression(Case):\n def test_value(self): pass"
    assert len(source(tmp_path, text)) == 2
    assert not source(tmp_path, text.replace("unittest", "other"))


def test_fixture_origin(tmp_path: Path) -> None:
    text = "import pytest as pt\nprovide = pt.fixture\n@provide()\ndef test_data(): pass"
    assert not source(tmp_path, text)
    assert not source(tmp_path, text.replace("@provide()", "@pt.fixture"))
    assert len(source(tmp_path, text.replace("@provide()", "@other.fixture"))) == 2


def test_literal_guards_and_rebindings(tmp_path: Path) -> None:
    text = "if True:\n def test_value(): pass"
    assert len(source(tmp_path, text)) == 2
    assert not source(tmp_path, text.replace("True", "False"))
    assert not source(tmp_path, "def test_value(): pass\ntest_value = None")
    marked = (
        "@pytest.mark.cpu_test\ndef test_value(): pass\ntest_value = pytest.mark.l1(test_value)"
    )
    assert not source(tmp_path, marked)
    assert source(tmp_path, marked + "\ntest_value = pytest.mark.l2(test_value)")


def test_method_rebinding_and_alias_shadowing(tmp_path: Path) -> None:
    text = """from pytest import mark as m
class TestCases:
    @m.cpu_test
    def test_value(self): pass
    test_value = m.l1(test_value)
"""
    assert not source(tmp_path, text)
    assert source(tmp_path, text.replace("@m.cpu_test", "@m.l2"))
    shadowed = text.replace("class TestCases:", "class TestCases:\n    m = other")
    assert len(source(tmp_path, shadowed)) == 2


@pytest.mark.parametrize(  # type: ignore[misc]
    "template",
    [
        "pytestmark = [DEVICE]\ndef test_value(): pass",
        "@(DEVICE)\ndef test_value(): pass",
        "@pytest.mark.parametrize('n', [pytest.param(1, marks=DEVICE)])\ndef test_value(n): pass",
    ],
)
def test_conditional_mark_positions(tmp_path: Path, template: str) -> None:
    choice = "pytest.mark.npu_test if os.getenv('USE_NPU') else pytest.mark.gpu_test"
    text = template.replace("DEVICE", choice)
    errors = source(tmp_path, text)
    assert len(errors) == 1 and "L1-L5" in errors[0]
    classified = text.replace("def test_value", "@pytest.mark.l1\ndef test_value")
    assert not source(tmp_path, classified)
    partial = classified.replace("pytest.mark.gpu_test", "pytest.mark.slow")
    assert any("missing cpu_test" in error for error in source(tmp_path, partial))


def test_conditional_level_alternatives(tmp_path: Path) -> None:
    text = """LEVEL = pytest.mark.l1 if flag else pytest.mark.l2
pytestmark = [pytest.mark.cpu_test, LEVEL]
def test_value(): pass
"""
    assert not source(tmp_path, text)
    assert source(tmp_path, text.replace("def test_value", "@pytest.mark.l1\ndef test_value"))
    assert not source(
        tmp_path, text.replace("if flag else pytest.mark.l2", "if True else pytest.mark.slow")
    )


@pytest.mark.parametrize("factory", ["fixture", "pytest.fixture"])  # type: ignore[misc]
def test_configured_fixture_alias(tmp_path: Path, factory: str) -> None:
    text = f"""import pytest
from pytest import fixture
provide = {factory}(scope="module")
@provide
def test_data(): return 1
@pytest.mark.cpu_test
@pytest.mark.l1
def test_real(test_data): pass
"""
    assert not source(tmp_path, text)
    unrelated = text.replace("from pytest import fixture", "from other import fixture").replace(
        "provide = pytest.fixture", "provide = other.fixture"
    )
    errors = source(tmp_path, unrelated)
    assert len(errors) == 2 and all("::test_data:" in error for error in errors)


@pytest.mark.parametrize("target", ["CASES", "alias"])  # type: ignore[misc]
def test_mutating_captured_cases(tmp_path: Path, target: str) -> None:
    text = """CASES = [pytest.param(1, marks=pytest.mark.l1)]
alias = CASES
@pytest.mark.cpu_test
@pytest.mark.parametrize("x", CASES)
def test_values(x): pass
"""
    errors = source(tmp_path, text + f"{target} += [2]")
    assert len(errors) == 1 and "L1-L5" in errors[0]
    assert not source(tmp_path, text + f"{target} = {target} + [2]")
    assert not source(tmp_path, text + f"{target} += [pytest.param(2, marks=pytest.mark.l2)]")
    assert not source(tmp_path, text.replace("CASES)", "CASES + [])") + f"{target} += [2]")
    assert not source(tmp_path, text.replace("CASES)", "[*CASES])") + f"{target} += [2]")
    immutable = text.replace(
        "[pytest.param(1, marks=pytest.mark.l1)]", "(pytest.param(1, marks=pytest.mark.l1),)"
    )
    assert not source(tmp_path, immutable + f"{target} += (2,)")
