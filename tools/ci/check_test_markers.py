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
DEVICES = {"cpu_test", "gpu_test", "npu_test"}


def markers(nodes):
    return {
        node.attr
        for expression in nodes
        for node in ast.walk(expression)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "mark"
    }


def scope_marks(body):
    values = []
    for node in body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            values.append(node.value)
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "pytestmark"
            and node.value
        ):
            values.append(node.value)
    return markers(values)


def check_file(path, inventory, root=ROOT):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    relative = path.relative_to(root).as_posix()
    errors = []
    default_gpu = relative.startswith(("tests/kernels/", "tests/e2e/"))

    def visit(body, inherited, prefix):
        inherited = inherited | scope_marks(body)
        for node in body:
            if isinstance(node, ast.ClassDef):
                visit(node.body, inherited | markers(node.decorator_list), prefix + [node.name])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                "test"
            ):
                key = "::".join([relative, *prefix, node.name])
                # Parameter marks are checked separately from enclosing marks.
                common = inherited | markers(
                    [
                        d
                        for d in node.decorator_list
                        if not (
                            isinstance(d, ast.Call)
                            and isinstance(d.func, ast.Attribute)
                            and d.func.attr == "parametrize"
                        )
                    ]
                )
                parameter_sets = [common]
                for decorator in node.decorator_list:
                    if not (
                        isinstance(decorator, ast.Call)
                        and isinstance(decorator.func, ast.Attribute)
                        and decorator.func.attr == "parametrize"
                    ):
                        continue
                    if len(decorator.args) < 2 or not isinstance(
                        decorator.args[1], (ast.List, ast.Tuple)
                    ):
                        continue
                    parameter_sets = [
                        existing | markers([value])
                        for existing in parameter_sets
                        for value in decorator.args[1].elts
                    ]
                policy = inventory.get(key)
                policy_levels = set()
                if isinstance(policy, str):
                    policy_levels.add(policy)
                elif isinstance(policy, dict):
                    policy_levels.add(policy.get("default"))
                    policy_levels.update(rule.get("level") for rule in policy.get("rules", []))
                if policy is not None and (not policy_levels or not policy_levels <= LEVELS):
                    errors.append(f"{key}: invalid inventory levels")
                for declared in parameter_sets:
                    levels = declared & LEVELS
                    if len(levels) > 1 or (not levels and policy is None):
                        errors.append(
                            f"{key}: assign exactly one L1-L5 level or an inventory policy"
                        )
                    elif levels and policy_levels and policy_levels != levels:
                        errors.append(f"{key}: explicit level conflicts with inventory")
                    if not declared & DEVICES and not default_gpu:
                        errors.append(f"{key}: missing cpu_test/gpu_test/npu_test marker")

    visit(tree.body, set(), [])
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
        if path.suffix == ".py" and (
            path.name.startswith("test_") or path.name.endswith("_test.py")
        ):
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
