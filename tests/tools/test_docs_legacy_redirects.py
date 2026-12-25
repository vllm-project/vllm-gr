# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Regression tests for the MkDocs legacy redirect hook."""

import importlib.util
import posixpath
import sys
import types
from collections.abc import Iterator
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
        stem, _ = posixpath.splitext(src_uri)
        if use_directory_urls and posixpath.basename(src_uri) in {"index.md", "README.md"}:
            self.dest_uri = posixpath.join(posixpath.dirname(src_uri), "index.html")
        elif use_directory_urls:
            self.dest_uri = f"{stem}/index.html"
        else:
            self.dest_uri = f"{stem}.html"
        self.abs_dest_path = str(Path(site_dir) / self.dest_uri)
        self._use_directory_urls = use_directory_urls

    @property
    def url(self) -> str:
        dirname, filename = posixpath.split(self.dest_uri)
        if self._use_directory_urls and filename == "index.html":
            return f"{dirname or '.'}/"
        return self.dest_uri

    def url_relative_to(self, other: "FakeFile") -> str:
        other_url = other.url
        dirname, _, basename = other_url.rpartition("/")
        if "." in basename:
            other_url = dirname
        relative = posixpath.relpath(self.url, other_url or ".")
        if self.url.endswith("/") and not relative.endswith("/"):
            relative += "/"
        return relative


class FakeFiles:
    """Minimal MkDocs ``Files`` collection used to exercise ``on_files()``."""

    def __init__(self, files: list[FakeFile]) -> None:
        self._files = list(files)

    def __iter__(self) -> Iterator[FakeFile]:
        return iter(self._files)

    def documentation_pages(self) -> list[FakeFile]:
        return [file for file in self._files if file.src_uri.endswith(".md")]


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


def _set_redirect_table(hook: Any, tmp_path: Path, table: dict[str, Any]) -> None:
    hook.__file__ = str(tmp_path / "legacy_redirects.py")
    Path(hook.__file__).with_suffix(".yml").write_text(yaml.safe_dump(table), encoding="utf-8")


def _files(config: SimpleNamespace, *src_uris: str) -> FakeFiles:
    return FakeFiles(
        [
            FakeFile(uri, config.docs_dir, config.site_dir, config.use_directory_urls)
            for uri in src_uris
        ]
    )


def _write_page(config: SimpleNamespace, src_uri: str, ids: set[str]) -> FakeFile:
    page = FakeFile(src_uri, config.docs_dir, config.site_dir, config.use_directory_urls)
    path = Path(page.abs_dest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    anchors = "".join(f'<span id="{anchor}"></span>' for anchor in sorted(ids))
    path.write_text(
        f"<html><head></head><body>{anchors}</body></html>",
        encoding="utf-8",
    )
    return page


def _read_page(config: SimpleNamespace, src_uri: str) -> str:
    page = FakeFile(src_uri, config.docs_dir, config.site_dir, config.use_directory_urls)
    return Path(page.abs_dest_path).read_text(encoding="utf-8")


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
    assert '"retired-alias": "../target/#current-anchor"' in html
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
    assert 'href="../target/"' in html
    assert '"retired-alias": "../target/#current-anchor"' in html
    assert "This page has moved" in html


def test_on_files_indexes_pages_and_loads_redirects(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", {"kept"})
    target = _write_page(config, "target.md", {"current"})
    table = {"live.md": {"sections": {"target.md#current": ["retired"]}}}
    _set_redirect_table(hook, tmp_path, table)

    hook.on_files(FakeFiles([live, target]), config)

    assert set(hook.pages) == {"live.md", "target.md"}
    assert hook.redirects == table
    hook.on_post_build(config)
    assert '"retired": "../target/#current"' in _read_page(config, "live.md")


def test_on_files_rejects_missing_live_section_source(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    _set_redirect_table(
        hook, tmp_path, {"missing.md": {"sections": {"target.md#current": ["old"]}}}
    )

    with pytest.raises(FakeConfigurationError, match="Legacy section source"):
        hook.on_files(_files(config, "target.md"), config)


def test_on_files_rejects_redirect_colliding_with_site_file(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    _set_redirect_table(hook, tmp_path, {"legacy.md": {"page": "target.md"}})

    with pytest.raises(FakeConfigurationError, match="collides with a site file"):
        hook.on_files(_files(config, "legacy/index.md", "target.md"), config)


def test_on_files_rejects_redirect_colliding_with_readme_index(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    _set_redirect_table(hook, tmp_path, {"legacy.md": {"page": "target.md"}})

    with pytest.raises(FakeConfigurationError, match="collides with a site file"):
        hook.on_files(_files(config, "legacy/README.md", "target.md"), config)


def test_on_files_rejects_case_insensitive_site_file_collision(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    _set_redirect_table(hook, tmp_path, {"legacy.md": {"page": "target.md"}})

    with pytest.raises(FakeConfigurationError, match="collides with a site file"):
        hook.on_files(_files(config, "Legacy/index.md", "target.md"), config)


def test_on_files_rejects_colliding_redirects(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    table = {
        "legacy.md": {"page": "target.md"},
        "Legacy.md": {"page": "target.md"},
    }
    _set_redirect_table(hook, tmp_path, table)

    with pytest.raises(FakeConfigurationError, match="collides with a site file"):
        hook.on_files(_files(config, "target.md"), config)


def test_missing_redirect_page_is_rejected(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", set())
    hook.pages = {"live.md": live}
    hook.redirects = {"live.md": {"sections": {"missing.md#anchor": ["old"]}}}

    with pytest.raises(FakeConfigurationError, match="missing page"):
        hook.on_post_build(config)


def test_missing_moved_page_target_is_rejected(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", set())
    hook.pages = {"live.md": live}
    hook.redirects = {"legacy.md": {"page": "missing.md"}}

    with pytest.raises(FakeConfigurationError, match="points to missing page"):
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


def test_section_target_without_anchor_uses_page_url(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", set())
    other = _write_page(config, "other.md", {"kept"})
    hook.pages = {"live.md": live, "other.md": other}
    hook.redirects = {"live.md": {"sections": {"other.md": ["old-anchor"]}}}

    hook.on_post_build(config)

    assert '"old-anchor": "../other/"' in _read_page(config, "live.md")


def test_moved_page_forwards_target_anchors_and_fallback_elements(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    target = _write_page(config, "target.md", {"first", "second"})
    hook.pages = {"target.md": target}
    hook.redirects = {
        "legacy.md": {
            "page": "target.md",
            "sections": {"target.md#second": ["retired"]},
        }
    }

    hook.on_post_build(config)

    html = _read_page(config, "legacy.md")
    assert '"first": "../target/#first"' in html
    assert '"second": "../target/#second"' in html
    assert '"retired": "../target/#second"' in html
    assert 'else location.replace("../target/");' in html
    assert '<link rel="canonical" href="../target/">' in html
    assert "<noscript>" in html


def test_live_page_registers_hashchange_without_moved_fallback(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", {"kept"})
    target = _write_page(config, "target.md", {"current"})
    hook.pages = {"live.md": live, "target.md": target}
    hook.redirects = {"live.md": {"sections": {"target.md#current": ["retired"]}}}

    hook.on_post_build(config)

    html = _read_page(config, "live.md")
    assert 'window.addEventListener("hashchange", followLegacySection);' in html
    assert "else location.replace(" not in html


def test_dirty_build_replaces_live_script_without_duplicating(tmp_path: Path) -> None:
    config = _config(tmp_path)
    hook = _load_hook()
    live = _write_page(config, "live.md", {"kept"})
    target = _write_page(config, "target.md", {"current", "next"})
    hook.pages = {"live.md": live, "target.md": target}
    hook.redirects = {"live.md": {"sections": {"target.md#current": ["retired"]}}}

    hook.on_post_build(config)
    html = _read_page(config, "live.md")
    assert html.count('<script id="legacy-section-redirects">') == 1
    assert html.count('"retired": "../target/#current"') == 1

    # A later build reuses the rendered page; the stale alias in the existing
    # script must be replaced rather than left behind or duplicated.
    hook.redirects = {"live.md": {"sections": {"target.md#next": ["relocated"]}}}
    hook.on_post_build(config)

    html = _read_page(config, "live.md")
    assert html.count('<script id="legacy-section-redirects">') == 1
    assert html.count('"retired"') == 0
    assert html.count('"relocated": "../target/#next"') == 1
    assert '<span id="kept"></span>' in html


def test_redirect_table_targets_existing_pages() -> None:
    table = yaml.safe_load(REDIRECTS_PATH.read_text(encoding="utf-8"))
    docs_dir = REPO_ROOT / "docs"

    for source, spec in table.items():
        default = spec.get("page", source)
        assert (docs_dir / default).is_file(), f"{source!r} points to missing page {default!r}"
        if "page" in spec:
            assert not (docs_dir / source).exists(), (
                f"{source!r} still exists under docs/ and would collide with the redirect"
            )
        aliases = [alias for anchors in spec.get("sections", {}).values() for alias in anchors]
        assert len(aliases) == len(set(aliases)), f"{source!r} repeats a section alias"
        for target in spec.get("sections", {}):
            page, _, _ = target.partition("#")
            assert (docs_dir / page).is_file(), f"{source!r} points to missing page {page!r}"
