# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Regression tests for the MkDocs legacy redirect hook."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

HOOK_PATH = REPO_ROOT / "tools/docs/legacy_redirects.py"
REDIRECTS_PATH = REPO_ROOT / "tools/docs/legacy_redirects.yml"


class FakeConfigurationError(Exception):
    """Stand-in for ``mkdocs.exceptions.ConfigurationError``."""


class FakeFile:
    """Minimal MkDocs ``File`` used to exercise the hook without MkDocs."""

    def __init__(
        self,
        src_uri: str,
        docs_dir: str,
        site_dir: str,
        use_directory_urls: bool,
    ) -> None:
        self.src_uri = src_uri
        self.dest_uri = f"{Path(src_uri).with_suffix('').as_posix()}/index.html"
        self.abs_dest_path = Path(site_dir) / self.dest_uri

    def url_relative_to(self, _other: "FakeFile") -> str:
        return f"/{Path(self.src_uri).with_suffix('').as_posix()}/"


def _load_hook() -> Any:
    """Load the hook with a stub ``mkdocs`` package.

    The hook is a MkDocs plugin, so importing it normally requires MkDocs and
    its template stack. The redirect validation and HTML generation under test
    only need ``ConfigurationError`` and ``File``, which this stub supplies.
    """

    exceptions: Any = types.ModuleType("mkdocs.exceptions")
    exceptions.ConfigurationError = FakeConfigurationError
    files: Any = types.ModuleType("mkdocs.structure.files")
    files.File = FakeFile
    structure: Any = types.ModuleType("mkdocs.structure")
    structure.files = files
    mkdocs: Any = types.ModuleType("mkdocs")
    mkdocs.exceptions = exceptions
    mkdocs.structure = structure

    names = ("mkdocs", "mkdocs.exceptions", "mkdocs.structure", "mkdocs.structure.files")
    saved = {name: sys.modules.get(name) for name in names}
    sys.modules.update(
        {
            "mkdocs": mkdocs,
            "mkdocs.exceptions": exceptions,
            "mkdocs.structure": structure,
            "mkdocs.structure.files": files,
        }
    )
    try:
        spec = importlib.util.spec_from_file_location("legacy_redirects_under_test", HOOK_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
    return module


def _config(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        docs_dir=str(tmp_path / "docs"),
        site_dir=str(tmp_path / "site"),
        use_directory_urls=True,
    )


def _write_page(config: SimpleNamespace, src_uri: str, ids: set[str]) -> FakeFile:
    page = FakeFile(src_uri, config.docs_dir, config.site_dir, config.use_directory_urls)
    page.abs_dest_path.parent.mkdir(parents=True, exist_ok=True)
    anchors = "".join(f'<span id="{anchor}"></span>' for anchor in sorted(ids))
    page.abs_dest_path.write_text(
        f"<html><head></head><body>{anchors}</body></html>",
        encoding="utf-8",
    )
    return page


def _read_page(config: SimpleNamespace, src_uri: str) -> str:
    path = Path(config.site_dir) / f"{Path(src_uri).with_suffix('').as_posix()}/index.html"
    return path.read_text(encoding="utf-8")


def test_live_page_gets_retired_section_aliases(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", {"kept"})
    target = _write_page(config, "target.md", {"current-anchor"})
    hook.pages = {"live.md": live, "target.md": target}
    hook.redirects = {"live.md": {"sections": {"target.md#current-anchor": ["retired-alias"]}}}

    hook.on_post_build(config)

    html = _read_page(config, "live.md")
    assert '<script id="legacy-section-redirects">' in html
    assert '"retired-alias": "/target/#current-anchor"' in html
    assert '<span id="kept"></span>' in html


def test_moved_page_gets_section_aliases(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    target = _write_page(config, "target.md", {"current-anchor"})
    hook.pages = {"target.md": target}
    hook.redirects = {
        "legacy.md": {
            "page": "target.md",
            "sections": {"target.md#current-anchor": ["retired-alias"]},
        }
    }

    hook.on_post_build(config)

    html = _read_page(config, "legacy.md")
    assert 'href="/target/"' in html
    assert '"retired-alias": "/target/#current-anchor"' in html
    assert "This page has moved" in html


def test_missing_redirect_page_is_rejected(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", set())
    hook.pages = {"live.md": live}
    hook.redirects = {"live.md": {"sections": {"missing.md#anchor": ["old"]}}}

    with pytest.raises(FakeConfigurationError, match="missing page"):
        hook.on_post_build(config)


def test_missing_redirect_section_is_rejected(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", set())
    target = _write_page(config, "target.md", {"present"})
    hook.pages = {"live.md": live, "target.md": target}
    hook.redirects = {"live.md": {"sections": {"target.md#absent": ["old"]}}}

    with pytest.raises(FakeConfigurationError, match="missing section"):
        hook.on_post_build(config)


def test_repeated_alias_is_rejected(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", set())
    first = _write_page(config, "first.md", {"one"})
    second = _write_page(config, "second.md", {"two"})
    hook.pages = {"live.md": live, "first.md": first, "second.md": second}
    hook.redirects = {
        "live.md": {
            "sections": {
                "first.md#one": ["repeated"],
                "second.md#two": ["repeated"],
            }
        }
    }

    with pytest.raises(FakeConfigurationError, match="repeats section"):
        hook.on_post_build(config)


def test_alias_shadowing_a_current_section_is_rejected(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", {"still-live"})
    target = _write_page(config, "target.md", {"current"})
    hook.pages = {"live.md": live, "target.md": target}
    hook.redirects = {"live.md": {"sections": {"target.md#current": ["still-live"]}}}

    with pytest.raises(FakeConfigurationError, match="shadows a current section"):
        hook.on_post_build(config)


def test_redirect_table_targets_existing_pages() -> None:
    table = yaml.safe_load(REDIRECTS_PATH.read_text(encoding="utf-8"))
    docs_dir = REPO_ROOT / "docs"

    for source, spec in table.items():
        default = spec.get("page", source)
        assert (docs_dir / default).is_file(), f"{source!r} points to missing page {default!r}"
        for target in spec.get("sections", {}):
            page, _, _ = target.partition("#")
            assert (docs_dir / page).is_file(), f"{source!r} points to missing page {page!r}"
