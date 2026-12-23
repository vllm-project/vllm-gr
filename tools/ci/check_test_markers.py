# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check changed test declarations without importing tests or device runtimes.

Runtime collection remains authoritative for dynamic markers and inventory rules.
"""

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEVELS = {"l1", "l2", "l3", "l4", "l5"}
DEVICES = {"cpu_test", "gpu_test", "mlu_test", "npu_test"}


def qualified_name(node, references):
    """Resolve a dotted name from imports and simple aliases, without executing it."""
    node = references.get(node, node)
    if isinstance(node, str):
        return node
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{qualified_name(node.value, references)}.{node.attr}"
    return ""


def decorator_name(node, references):
    node = references.get(node, node)
    return qualified_name(node.func if isinstance(node, ast.Call) else node, references)


def markers(nodes, references):
    return {
        name.removeprefix("pytest.mark.")
        for node in nodes
        if (name := decorator_name(node, references)).startswith("pytest.mark.")
    }


def static_statements(body):
    """Fold literal branches without evaluating conditions at import time."""
    for node in body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            yield from static_statements(node.body if node.test.value else node.orelse)
        else:
            yield node


def collect_bindings(body):
    """Resolve references and literal collection overrides in source order."""
    references = {}
    overrides = {}

    def capture(expression, bindings):
        # A direct reference shares its list. Concatenation and unpacking copy
        # the entries at evaluation time, before any subsequent list extension.
        for node in reversed(list(ast.walk(expression))):
            if isinstance(node, ast.Name) and node.id in bindings:
                references[node] = bindings[node.id]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                left = references.get(node.left, node.left)
                right = references.get(node.right, node.right)
                if isinstance(left, ast.List) and isinstance(right, ast.List):
                    references[node] = ast.List(elts=left.elts + right.elts, ctx=ast.Load())
            elif isinstance(node, ast.Starred):
                value = references.get(node.value, node.value)
                if isinstance(value, ast.List):
                    references[node.value] = ast.List(elts=value.elts.copy(), ctx=ast.Load())

    def extend_list(node, bindings):
        capture(node.value, bindings)
        previous = bindings.get(node.target.id)
        extra = references.get(node.value, node.value)
        if isinstance(previous, ast.List) and isinstance(extra, (ast.List, ast.Tuple)):
            previous.elts.extend(extra.elts)
            return ast.Pass()
        # Immutable sequences and unknown inputs keep the rebinding semantics.
        left = ast.Name(id=node.target.id, ctx=ast.Load())
        return ast.Assign(
            targets=[node.target], value=ast.BinOp(left=left, op=node.op, right=node.value)
        )

    def collect(statements, bindings):
        statements[:] = static_statements(statements)
        definitions = {}
        for index, node in enumerate(statements):
            if (
                isinstance(node, ast.AugAssign)
                and isinstance(node.op, ast.Add)
                and isinstance(node.target, ast.Name)
            ):
                node = statements[index] = extend_list(node, bindings)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[0]
                    definitions.pop(name, None)
                    if isinstance(node, ast.ImportFrom):
                        bindings[name] = "." * node.level + f"{node.module}.{alias.name}"
                    else:
                        bindings[name] = alias.name if alias.asname else name
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                capture(node.value, bindings)
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                # Treat f = decorator(f) just like @decorator, including in classes.
                value = node.value
                if (
                    len(targets) == 1
                    and isinstance(targets[0], ast.Name)
                    and targets[0].id in definitions
                    and isinstance(value, ast.Call)
                    and len(value.args) == 1
                    and isinstance(value.args[0], ast.Name)
                    and value.args[0].id == targets[0].id
                    and not value.keywords
                ):
                    definitions[targets[0].id].decorator_list.append(value.func)
                    statements[index] = ast.Pass()
                    continue
                for target in targets:
                    if isinstance(target, ast.Name):
                        if target.id in definitions and isinstance(value, ast.Constant):
                            overrides[definitions[target.id]] = ast.Constant(value=False)
                        definitions.pop(target.id, None)
                        bindings[target.id] = references.get(node.value, node.value)
                    elif (
                        isinstance(target, ast.Attribute)
                        and target.attr == "__test__"
                        and isinstance(target.value, ast.Name)
                        and target.value.id in definitions
                    ):
                        overrides[definitions[target.value.id]] = node.value
            elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                for decorator in node.decorator_list:
                    capture(decorator, bindings)
                if isinstance(node, ast.ClassDef):
                    for base in node.bases:
                        capture(base, bindings)
                    collect(node.body, bindings.copy())
                definitions[node.name] = node
                bindings[node.name] = None

    collect(body, {})
    return references, overrides


def applied_marks(nodes, constants):
    for node in nodes:
        node = constants.get(node, node)
        if isinstance(node, (ast.List, ast.Tuple)):
            yield from applied_marks(node.elts, constants)
        elif isinstance(node, ast.Starred):
            yield from applied_marks([node.value], constants)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            yield from applied_marks([node.left, node.right], constants)
        else:
            yield node


EMPTY_CASE = (frozenset(), frozenset())


def parameter_options(values, constants):
    """Expand only unpacked sequences. A plain tuple is one parameter case."""
    values = constants.get(values, values)
    if isinstance(values, ast.BinOp) and isinstance(values.op, ast.Add):
        yield from parameter_options(values.left, constants)
        yield from parameter_options(values.right, constants)
        return
    if not isinstance(values, (ast.List, ast.Tuple)):
        yield frozenset(), frozenset(LEVELS | DEVICES)
        return
    for entry in values.elts:
        if isinstance(entry, ast.Starred):
            yield from parameter_options(entry.value, constants)
        else:
            value = constants.get(entry, entry)
            if (
                isinstance(value, ast.Call)
                and qualified_name(value.func, constants) == "pytest.param"
            ):
                marks = [kw.value for kw in value.keywords if kw.arg == "marks"]
                yield from decorated_cases(marks, {EMPTY_CASE}, constants)
            else:
                yield EMPTY_CASE


def assigned_value(node, name):
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return node.value
    return None


def scope_marks(body, constants):
    values = []
    uncertain = set()

    def scan(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        value = assigned_value(node, "pytestmark")
        if value is not None:
            known = markers(applied_marks([value], constants), constants)
            uncertain.update(known & (LEVELS | DEVICES) or LEVELS | DEVICES)
        for child in ast.iter_child_nodes(node):
            scan(child)

    for node in body:
        value = assigned_value(node, "pytestmark")
        if value is not None:
            # An unconditional assignment replaces even earlier conditional marks.
            values = [value]
            uncertain.clear()
        else:
            scan(node)
    return values, uncertain


def decorated_cases(decorators, cases, constants):
    """Track each distinct combination of levels and devices once."""
    for decorator in applied_marks(decorators, constants):
        if isinstance(decorator, ast.IfExp):
            # Only one arm applies at runtime. Do not combine mutually exclusive
            # levels or let a classified arm mask an unclassified one.
            if isinstance(decorator.test, ast.Constant):
                branch = decorator.body if decorator.test.value else decorator.orelse
                cases = decorated_cases([branch], cases, constants)
            else:
                cases = decorated_cases([decorator.body], cases, constants) | decorated_cases(
                    [decorator.orelse], cases, constants
                )
        elif (
            isinstance(decorator, ast.Call)
            and decorator_name(decorator, constants) == "pytest.mark.parametrize"
        ):
            values = (
                decorator.args[1]
                if len(decorator.args) >= 2
                else next((kw.value for kw in decorator.keywords if kw.arg == "argvalues"), None)
            )
            # Pytest still collects a placeholder for an empty parameter set.
            options = list(parameter_options(values, constants)) or [EMPTY_CASE]
            cases = {
                (marks | extra, unknown | dynamic)
                for marks, unknown in cases
                for extra, dynamic in options
            }
        else:
            common = markers([decorator], constants) & (LEVELS | DEVICES)
            if common:
                cases = {(marks | common, unknown) for marks, unknown in cases}
    return cases


def check_file(path, inventory, root=ROOT):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    relative = path.relative_to(root).as_posix()
    errors = []
    default_gpu = relative.startswith(("tests/kernels/", "tests/e2e/"))

    constants, overrides = collect_bindings(tree.body)

    def literal_flag(value):
        if isinstance(value, ast.Constant) and isinstance(value.value, bool):
            return value.value
        return None

    def scope_flag(body):
        for item in reversed(body):
            flag = assigned_value(item, "__test__")
            if flag is not None:
                return flag
        return None

    if literal_flag(scope_flag(tree.body)) is False:
        return []

    def is_testcase(order):
        return any(
            qualified_name(base, constants) in {"unittest.TestCase", "unittest.case.TestCase"}
            for cls in order
            for base in cls.bases
        )

    def class_flag(order):
        for cls in order:
            flag = overrides.get(cls, scope_flag(cls.body))
            if flag is not None:
                return literal_flag(flag)
        return None

    def scope_cases(body, cases):
        local, dynamic = scope_marks(body, constants)
        return decorated_cases(
            local, {(marks, unknown | dynamic) for marks, unknown in cases}, constants
        )

    def local_mro(node, classes):
        # Merge known base orders using Python's C3 rule, without importing tests.
        bases = [classes[b.id] for b in node.bases if isinstance(b, ast.Name) and b.id in classes]
        order = [node]
        sequences = [list(base) for base in bases] + [[base[0] for base in bases]]
        while any(sequences):
            head = next(
                (
                    seq[0]
                    for seq in sequences
                    if seq and all(seq[0] not in other[1:] for other in sequences)
                ),
                None,
            )
            if head is None:
                break  # Inconsistent hierarchy. Leave the collection error to pytest.
            order.append(head)
            for seq in sequences:
                if seq and seq[0] is head:
                    seq.pop(0)
        return order

    def class_body(order, cases, is_unittest):
        methods = {}
        for cls in reversed(order):
            cases = decorated_cases(cls.decorator_list, scope_cases(cls.body, cases), constants)
            for item in cls.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[item.name] = item
                elif isinstance(item, (ast.Assign, ast.AnnAssign)) and item.value is not None:
                    targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                    for target in targets:
                        if isinstance(target, ast.Name):
                            methods.pop(target.id, None)
        # Pytest skips ordinary classes with a custom constructor, including inherited ones.
        if not is_unittest and ("__init__" in methods or "__new__" in methods):
            return [], cases
        nested = [item for item in order[0].body if isinstance(item, ast.ClassDef)]
        return [*nested, *methods.values()], cases

    def visit(body, cases, prefix, unittest=False):
        classes = {}
        for node in body:
            if isinstance(node, ast.ClassDef):
                order = local_mro(node, classes)
                # Excluded bases can still provide tests to subclasses that opt in.
                classes[node.name] = order
                is_unittest = is_testcase(order)
                flag = class_flag(order)
                if flag is True or (flag is None and (node.name.startswith("Test") or is_unittest)):
                    visit(
                        *class_body(order, cases, is_unittest),
                        prefix + [node.name],
                        is_unittest,
                    )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                flag = literal_flag(overrides.get(node))
                matches = node.name.startswith("test" if unittest else "test_")
                if flag is False or not (matches or (flag is True and not unittest)):
                    continue
                if any(
                    decorator_name(d, constants) == "pytest.fixture" for d in node.decorator_list
                ):
                    continue
                key = "::".join([relative, *prefix, node.name])
                parameter_sets = decorated_cases(node.decorator_list, cases, constants)
                policy = inventory.get(key)
                policy_levels = set()
                if isinstance(policy, str):
                    policy_levels.add(policy)
                elif isinstance(policy, dict):
                    if "default" in policy:
                        policy_levels.add(policy["default"])
                    policy_levels.update(rule.get("level") for rule in policy.get("rules", []))
                if policy is not None and (not policy_levels or not policy_levels <= LEVELS):
                    errors.append(f"{key}: invalid inventory levels")
                for declared, uncertain in parameter_sets:
                    levels = declared & LEVELS
                    if len(levels) > 1 or (
                        not levels and policy is None and not uncertain & LEVELS
                    ):
                        errors.append(
                            f"{key}: assign exactly one L1-L5 level or an inventory policy"
                        )
                    elif (
                        levels
                        and policy_levels
                        and policy_levels != levels
                        and not (isinstance(policy, dict) and policy.get("rules"))
                    ):
                        errors.append(f"{key}: explicit level conflicts with inventory")
                    if not declared & DEVICES and not default_gpu and not uncertain & DEVICES:
                        errors.append(f"{key}: missing {'/'.join(sorted(DEVICES))} marker")

    visit(tree.body, scope_cases(tree.body, {EMPTY_CASE}), [])
    return sorted(set(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", required=True, help="PR base commit; compare against its merge base"
    )
    args = parser.parse_args()
    if len(args.base) != 40 or any(c not in "0123456789abcdef" for c in args.base.lower()):
        parser.error("--base must be a full commit SHA")
    base = subprocess.check_output(
        ["git", "merge-base", args.base, "HEAD"], cwd=ROOT, text=True
    ).strip()
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "--diff-filter=ACMR", "-z", base, "HEAD", "--", "tests"],
        cwd=ROOT,
    )
    inventory = json.loads((ROOT / "tests/level_inventory.json").read_text(encoding="utf-8"))[
        "tests"
    ]
    errors = []
    for raw in changed.split(b"\0"):
        if not raw:
            continue
        path = ROOT / raw.decode("utf-8")
        if path.suffix == ".py" and (path.name.startswith("test_")):
            try:
                errors.extend(check_file(path, inventory))
            except (SyntaxError, ValueError) as error:
                errors.append(f"{path}: {error}")
    print(
        "\n".join(errors)
        if errors
        else "Changed test declarations satisfy the static marker policy."
    )
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
