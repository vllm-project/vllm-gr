# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check repository paths referenced by Buildkite pipelines."""

from __future__ import annotations

import argparse
import ast
import shlex
import sys
from pathlib import Path
from typing import Any

import regex as re
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SHELL_OPERATORS = {"&&", "||", ";", "|", "|&", "&"}
PYTEST_OPTIONS_WITH_VALUE = {
    "-c",
    "-k",
    "-m",
    "-n",
    "-p",
    "--basetemp",
    "--capture",
    "--color",
    "--deselect",
    "--durations",
    "--ignore",
    "--junitxml",
    "--log-file",
    "--maxfail",
    "--override-ini",
    "--tb",
    "--test-level-manifest",
    "--timeout",
}
PYTHON_EXECUTABLE = re.compile(r"python(?:3(?:\.\d+)?)?\Z")


def _steps(value: object) -> list[dict[str, Any]]:
    """Return all Buildkite steps, including arbitrarily nested groups."""
    if not isinstance(value, list):
        return []
    result: list[dict[str, Any]] = []
    for step in value:
        if not isinstance(step, dict):
            continue
        result.append(step)
        result.extend(_steps(step.get("steps")))
    return result


def _commands(step: dict[str, Any]) -> list[str]:
    commands: list[str] = []
    for key in ("command", "commands"):
        value = step.get(key)
        if isinstance(value, str):
            commands.append(value)
        elif isinstance(value, list):
            commands.extend(item for item in value if isinstance(item, str))
    return commands


def _command_tokens(command: str) -> list[str]:
    """Split shell commands while keeping unquoted operators as separate tokens."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split = True
    return list(lexer)


def _relative_path(token: str, *, kind: str) -> str | None:
    """Normalize a recognized repository path token, excluding shell expressions."""
    token = token.split("::", 1)[0]
    if token.startswith("./"):
        token = token[2:]
    if not token or any(marker in token for marker in ("$", "`", "*", "?", "[")):
        return None
    if kind == "test" and (token == "tests" or token.startswith("tests/")):
        return token
    if kind == "script" and token.endswith((".py", ".sh", ".bash")):
        return token
    if kind == "upload" and token.endswith((".yml", ".yaml")):
        return token
    return None


def _check_path(
    root: Path, token: str, source: Path, errors: list[str], *, kind: str
) -> Path | None:
    relative = _relative_path(token, kind=kind)
    if relative is None:
        return None
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        errors.append(f"{source}: repository path escapes the checkout: {token!r}")
        return None
    if not target.exists():
        errors.append(f"{source}: referenced path does not exist: {relative}")
        return None
    return target


def _pytest_targets(tokens: list[str]) -> list[str]:
    targets: list[str] = []
    index = 0
    while index < len(tokens):
        if tokens[index] != "pytest":
            index += 1
            continue
        index += 1
        while index < len(tokens) and tokens[index] not in SHELL_OPERATORS:
            token = tokens[index]
            if token == "--":
                index += 1
                continue
            if token in PYTEST_OPTIONS_WITH_VALUE:
                index += 2
                continue
            if any(token.startswith(option + "=") for option in PYTEST_OPTIONS_WITH_VALUE):
                index += 1
                continue
            if token == "tests" or token.startswith(("tests/", "./tests/")):
                targets.append(token)
            index += 1
    return targets


def _script_targets(tokens: list[str]) -> list[str]:
    targets: list[str] = []
    for index, token in enumerate(tokens[:-1]):
        next_token = tokens[index + 1]
        if token in {"bash", "sh"}:
            if not next_token.startswith("-"):
                targets.append(next_token)
        elif PYTHON_EXECUTABLE.fullmatch(token):
            if next_token == "-m" or next_token == "-c" or next_token.startswith("-"):
                continue
            if next_token.endswith(".py"):
                targets.append(next_token)
    return targets


def _upload_targets(tokens: list[str]) -> list[str]:
    targets: list[str] = []
    for index, token in enumerate(tokens):
        if token == "--upload" and index + 1 < len(tokens):
            targets.append(tokens[index + 1])
        elif token.startswith("--upload="):
            targets.append(token.partition("=")[2])
    return targets


def _string_constants(tree: ast.Module) -> dict[str, str]:
    constants: dict[str, str] = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
            value = statement.value
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
            value = statement.value
        else:
            continue
        if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                constants[target.id] = value.value
    return constants


def _imported_string_constants(tree: ast.Module, root: Path) -> dict[str, dict[str, str]]:
    imported_modules: dict[str, str] = {}
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom) and statement.level == 0 and statement.module:
            for alias in statement.names:
                local_name = alias.asname or alias.name
                imported_modules[local_name] = f"{statement.module}.{alias.name}"
        elif isinstance(statement, ast.Import):
            for alias in statement.names:
                local_name = alias.asname or alias.name.split(".", 1)[0]
                imported_modules[local_name] = alias.name

    results: dict[str, dict[str, str]] = {}
    for local_name, module_name in imported_modules.items():
        if not all(part.isidentifier() for part in module_name.split(".")):
            continue
        module_path = root.joinpath(*module_name.split(".")).with_suffix(".py")
        if not module_path.is_file():
            continue
        try:
            module_tree = ast.parse(
                module_path.read_text(encoding="utf-8"), filename=str(module_path)
            )
        except (OSError, SyntaxError, UnicodeError):
            continue
        results[local_name] = _string_constants(module_tree)
    return results


def _resolve_baseline_filename(
    expression: ast.expr,
    constants: dict[str, str],
    imported_constants: dict[str, dict[str, str]],
) -> str | None:
    if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
        return expression.value
    if isinstance(expression, ast.Name):
        return constants.get(expression.id)
    if isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name):
        return imported_constants.get(expression.value.id, {}).get(expression.attr)
    return None


def _baseline_references(test_files: set[Path], root: Path, errors: list[str]) -> None:
    baseline_dir = root / "tests" / "baseline"
    for test_file in sorted(test_files):
        try:
            tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
        except (OSError, SyntaxError, UnicodeError) as error:
            errors.append(
                f"{test_file.relative_to(root)}: cannot inspect baseline references: {error}"
            )
            continue
        constants = _string_constants(tree)
        imported_constants = _imported_string_constants(tree, root)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            function_name = (
                function.id if isinstance(function, ast.Name) else getattr(function, "attr", None)
            )
            if function_name != "get_baseline_path":
                continue
            filename_node = node.args[0] if node.args else None
            if filename_node is None:
                filename_node = next(
                    (keyword.value for keyword in node.keywords if keyword.arg == "filename"),
                    None,
                )
            filename = (
                _resolve_baseline_filename(filename_node, constants, imported_constants)
                if filename_node is not None
                else None
            )
            if filename is None:
                errors.append(
                    f"{test_file.relative_to(root)}:{node.lineno}: "
                    "get_baseline_path must use a literal filename or module-level string "
                    "constant for static validation"
                )
                continue
            baseline = (baseline_dir / filename).resolve()
            if not baseline.is_relative_to(baseline_dir.resolve()) or not baseline.is_file():
                errors.append(
                    f"{test_file.relative_to(root)}:{node.lineno}: "
                    f"baseline file does not exist under tests/baseline: {filename!r}"
                )


def check_repository(root: Path = REPO_ROOT) -> list[str]:
    """Return missing or uncheckable paths referenced by Buildkite config."""
    root = root.resolve()
    buildkite_dir = root / ".buildkite"
    pipeline_files = sorted(
        path
        for path in buildkite_dir.rglob("*")
        if path.is_file() and path.suffix in {".yml", ".yaml"}
    )
    errors: list[str] = []
    test_files: set[Path] = set()
    for pipeline_file in pipeline_files:
        try:
            pipeline = yaml.safe_load(pipeline_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as error:
            errors.append(
                f"{pipeline_file.relative_to(root)}: cannot parse Buildkite YAML: {error}"
            )
            continue
        if not isinstance(pipeline, dict):
            continue
        for step in _steps(pipeline.get("steps")):
            for command in _commands(step):
                try:
                    tokens = _command_tokens(command)
                except ValueError as error:
                    errors.append(
                        f"{pipeline_file.relative_to(root)}: cannot parse command: {error}"
                    )
                    continue
                for token in _script_targets(tokens):
                    _check_path(root, token, pipeline_file.relative_to(root), errors, kind="script")
                for token in _upload_targets(tokens):
                    _check_path(root, token, pipeline_file.relative_to(root), errors, kind="upload")
                for token in _pytest_targets(tokens):
                    target = _check_path(
                        root,
                        token,
                        pipeline_file.relative_to(root),
                        errors,
                        kind="test",
                    )
                    if target is None:
                        continue
                    if target.is_file() and target.suffix == ".py":
                        test_files.add(target)
                    elif target.is_dir():
                        test_files.update(target.rglob("*.py"))
    _baseline_references(test_files, root, errors)
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    errors = check_repository(args.repo_root)
    if errors:
        print("Buildkite reference check failed:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)
        return 1
    print("Buildkite pipeline references are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
