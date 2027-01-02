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
PYTHON_FLAGS_WITHOUT_ARGUMENT = {
    "-b",
    "-B",
    "-d",
    "-E",
    "-h",
    "-i",
    "-I",
    "-O",
    "-OO",
    "-P",
    "-q",
    "-s",
    "-S",
    "-u",
    "-v",
    "-V",
}
PYTHON_FLAGS_WITH_ARGUMENT = {"-W", "-X", "--check-hash-based-pycs"}
SHELL_FLAGS_WITHOUT_ARGUMENT = {
    "-C",
    "-E",
    "-T",
    "-e",
    "-f",
    "-h",
    "-l",
    "-n",
    "-p",
    "-t",
    "-u",
    "-v",
    "-x",
    "--login",
    "--noediting",
    "--noprofile",
    "--norc",
    "--posix",
    "--restricted",
    "--verbose",
}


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
    token = token.split("::", 1)[0].rstrip("),;")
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


def _script_target(tokens: list[str], index: int, *, shell: bool) -> str | None:
    index += 1
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            index += 1
            break
        if not token.startswith("-"):
            break
        if shell:
            if token == "-c" or token.startswith("-c"):
                return None
            if token in {"-o", "+o"}:
                index += 2
                continue
            if token in SHELL_FLAGS_WITHOUT_ARGUMENT:
                index += 1
                continue
            return None
        if token in {"-c", "-m"} or token.startswith(("-c", "-m")):
            return None
        if token in PYTHON_FLAGS_WITHOUT_ARGUMENT:
            index += 1
            continue
        if token in PYTHON_FLAGS_WITH_ARGUMENT:
            index += 2
            continue
        if token.startswith(("-W", "-X")):
            index += 1
            continue
        return None
    if index >= len(tokens) or tokens[index] in SHELL_OPERATORS:
        return None
    return tokens[index]


def _script_targets(tokens: list[str]) -> list[str]:
    targets: list[str] = []
    for index, token in enumerate(tokens):
        if token in {"bash", "sh"}:
            target = _script_target(tokens, index, shell=True)
        elif PYTHON_EXECUTABLE.fullmatch(token):
            target = _script_target(tokens, index, shell=False)
        else:
            continue
        if target is not None and target.endswith((".py", ".sh", ".bash")):
            targets.append(target)
    return targets


def _shell_test_targets(tokens: list[str]) -> list[str]:
    targets: list[str] = []
    for token in tokens:
        if token.startswith("--ignore="):
            candidate = token.partition("=")[2]
        elif token.startswith(("tests/", "./tests/")):
            candidate = token
        else:
            marker = token.find("tests/")
            if marker < 0 or not token[:marker].endswith("=("):
                continue
            candidate = token[marker:]
        candidate = candidate.rstrip("),;")
        if candidate.startswith(("tests/", "./tests/")):
            targets.append(candidate)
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


def _module_source_path(root: Path, module_name: str) -> Path | None:
    if not all(part.isidentifier() for part in module_name.split(".")):
        return None
    module_base = root.joinpath(*module_name.split("."))
    module_file = module_base.with_suffix(".py")
    if module_file.is_file():
        return module_file
    package_init = module_base / "__init__.py"
    if package_init.is_file():
        return package_init
    return None


def _module_string_constants(root: Path, module_name: str) -> dict[str, str]:
    module_path = _module_source_path(root, module_name)
    if module_path is None:
        return {}
    try:
        module_tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    except (OSError, SyntaxError, UnicodeError):
        return {}
    return _string_constants(module_tree)


def _imported_string_constants(
    tree: ast.Module, root: Path
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    imported_modules: dict[str, dict[str, str]] = {}
    imported_values: dict[str, str] = {}
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom) and statement.level == 0 and statement.module:
            for alias in statement.names:
                local_name = alias.asname or alias.name
                parent_constants = _module_string_constants(root, statement.module)
                if alias.name in parent_constants:
                    imported_values[local_name] = parent_constants[alias.name]
                    continue
                child_module_name = f"{statement.module}.{alias.name}"
                if _module_source_path(root, child_module_name) is not None:
                    imported_modules[local_name] = _module_string_constants(root, child_module_name)
        elif isinstance(statement, ast.Import):
            for alias in statement.names:
                local_name = alias.asname or alias.name.split(".", 1)[0]
                module_constants = _module_string_constants(root, alias.name)
                if module_constants:
                    imported_modules[local_name] = module_constants
    return imported_modules, imported_values


def _resolve_baseline_filename(
    expression: ast.expr,
    constants: dict[str, str],
    imported_constants: dict[str, dict[str, str]],
    imported_values: dict[str, str],
) -> str | None:
    if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
        return expression.value
    if isinstance(expression, ast.Name):
        return constants.get(expression.id, imported_values.get(expression.id))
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
        imported_constants, imported_values = _imported_string_constants(tree, root)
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
                _resolve_baseline_filename(
                    filename_node, constants, imported_constants, imported_values
                )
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
    shell_scripts: set[Path] = set()

    def check_test_target(token: str, source: Path) -> None:
        target = _check_path(root, token, source, errors, kind="test")
        if target is None:
            return
        if target.is_file() and target.suffix == ".py":
            test_files.add(target)
        elif target.is_dir():
            test_files.update(target.rglob("*.py"))

    def check_script_target(token: str, source: Path) -> None:
        target = _check_path(root, token, source, errors, kind="script")
        if target is not None and target.suffix in {".sh", ".bash"}:
            shell_scripts.add(target)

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
                    check_script_target(token, pipeline_file.relative_to(root))
                for token in _upload_targets(tokens):
                    _check_path(root, token, pipeline_file.relative_to(root), errors, kind="upload")
                for token in _pytest_targets(tokens):
                    check_test_target(token, pipeline_file.relative_to(root))

    visited_shell_scripts: set[Path] = set()
    while shell_scripts:
        script_path = shell_scripts.pop()
        if script_path in visited_shell_scripts:
            continue
        visited_shell_scripts.add(script_path)
        try:
            tokens = _command_tokens(script_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as error:
            errors.append(f"{script_path.relative_to(root)}: cannot inspect shell script: {error}")
            continue
        source = script_path.relative_to(root)
        for token in _script_targets(tokens):
            check_script_target(token, source)
        for token in _pytest_targets(tokens) + _shell_test_targets(tokens):
            check_test_target(token, source)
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
