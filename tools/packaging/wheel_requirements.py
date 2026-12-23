# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Compare unconditional wheel dependencies with the target requirements."""

from collections.abc import Iterable, Mapping

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name


def unconditional_specifiers(requirements: Iterable[str]) -> dict[str, set[str]]:
    """Keep all specifiers for each normalized name, not just the last one."""
    grouped: dict[str, set[str]] = {}
    for line in requirements:
        requirement = Requirement(line)
        if requirement.marker is None:
            name = canonicalize_name(requirement.name)
            grouped.setdefault(name, set()).add(str(requirement.specifier))
    return grouped


def check_exact_pins(target_requirements: Iterable[str], wheel: Mapping[str, set[str]]) -> None:
    """Require a single strict pin for each exactly pinned target package."""
    for name, constraints in unconditional_specifiers(target_requirements).items():
        pins = {
            str(specifier)
            for constraint in constraints
            for specifier in SpecifierSet(constraint)
            if specifier.operator in ("==", "===") and not specifier.version.endswith(".*")
        }
        if not pins:
            continue
        if len(pins) != 1 or constraints != pins:
            raise ValueError(f"Conflicting target constraints for {name}: {sorted(constraints)}")
        actual = wheel.get(name, set())
        if actual != pins:
            raise ValueError(
                f"Wrong wheel constraints for {name}: expected {sorted(pins)}, got {sorted(actual)}"
            )
