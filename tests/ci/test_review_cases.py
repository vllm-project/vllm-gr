# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Check the frozen inputs without requiring historical Git objects in CI."""

import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from tools.ci import prepare_review_case as cases

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

PILOT = {918, 1017, 1044, 1046, 1061, 1052, 1059, 1060}


def test_pilot_records_contain_only_review_evidence() -> None:
    assert {int(p.stem) for p in cases.CASES.glob("*.json")} == PILOT
    for pr in PILOT:
        case = cases.load_case(pr)
        assert case["changed_files"] > 0 and case["base"] != case["head"]
        check = case["static_check"]
        if pr == 1061:
            assert case["head"] == "af2fd4c39d8a82ef43a5a6e756f828c8063987c9"
            assert check["conclusion"] == "action_required"
            assert check["tested_merge"] is None
        else:
            assert check["conclusion"] == "success"
            assert "/job/" in check["url"] and len(check["tested_merge"]) == 40
        assert case["author_evidence"][0]["source"] == "description"
        for report in case["author_evidence"]:
            assert all(report.values())


def test_scaling_evidence_preserves_the_author_table_and_claim() -> None:
    observation = cases.load_case(1017)["author_evidence"][-1]["observation"]
    rows = [line.split("|")[1:-1] for line in observation.splitlines() if line.startswith("| B")]
    assert [row[0].strip() for row in rows] == [
        f"B{batch}-W{width}"
        for width in (128, 256)
        for batch in (1, 4, 8, 16, 32, 64)
        if (batch, width) != (64, 256)
    ]
    assert all(len(row) == 9 and all(cell.strip() for cell in row) for row in rows)
    assert "B64-W256" in observation and "1.91x-2.12x speedup" in observation


def test_reject_private_labels_late_evidence_and_moving_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = cases.load_case(918)
    monkeypatch.setattr(cases, "CASES", tmp_path)
    record = tmp_path / "918.json"
    case["author_evidence"][0]["severity"] = "private"
    record.write_text(json.dumps(case))
    with pytest.raises(ValueError, match="severity"):
        cases.load_case(918)
    del case["author_evidence"][0]["severity"]
    case["author_evidence"][0]["updated_utc"] = "2026-11-26T13:42:15Z"
    record.write_text(json.dumps(case))
    with pytest.raises(ValueError, match="after cutoff"):
        cases.load_case(918)
    case["head"] = "main"
    record.write_text(json.dumps(case))
    with pytest.raises(ValueError, match="full commit"):
        cases.load_case(918)


def test_prepare_rejects_nested_labels_before_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = cases.load_case(1046)
    report = case["author_evidence"][0]
    report["observation"] = {"text": report["observation"], "severity": "private"}
    monkeypatch.setattr(cases, "CASES", tmp_path)
    (tmp_path / "1046.json").write_text(json.dumps(case), encoding="utf-8")

    output = tmp_path / "packet"
    with pytest.raises(ValueError, match="observation"):
        cases.prepare(1046, output, tmp_path)
    assert not output.exists()


def _init_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., str]:
    # Keep the temporary commits independent of the invoking hook's index and config.
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
            cwd=tmp_path,
            text=True,
        ).strip()

    run("init", "-q", "--template=")
    return run


def test_read_pinned_binary_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    git = _init_git(tmp_path, monkeypatch)
    git("commit", "--no-gpg-sign", "--allow-empty", "-qm", "base")
    base = git("rev-parse", "HEAD")
    asset = tmp_path / "asset"
    asset.write_bytes(b"image\0bytes")
    git("add", "asset")
    git("commit", "--no-gpg-sign", "-qm", "head")
    head = git("rev-parse", "HEAD")
    asset.write_text("uncommitted change")
    assert b"GIT binary patch" in cases.read_patch(tmp_path, base, head, 1)
    assert asset.read_text() == "uncommitted change"
    with pytest.raises(ValueError, match="file count"):
        cases.read_patch(tmp_path, base, head, 2)
    with pytest.raises(ValueError, match="merge base"):
        cases.read_patch(tmp_path, head, base, 1)


def test_text_patch_is_stable_and_reconstructs_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = _init_git(tmp_path, monkeypatch)
    source = tmp_path / "example.txt"
    lines = [f"line {i}\n" for i in range(20)]
    source.write_text("".join(lines))
    git("add", source.name)
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    # Two interior insertions can silently land at EOF with a zero-context patch.
    lines.insert(15, "second\n")
    lines.insert(4, "first\n")
    source.write_text("".join(lines))
    git("commit", "-qam", "head")
    head = git("rev-parse", "HEAD")

    git("config", "diff.context", "3")
    expected = cases.read_patch(tmp_path, base, head, 1)
    git("config", "diff.context", "0")
    assert cases.read_patch(tmp_path, base, head, 1) == expected
    git("config", "diff.interHunkContext", "20")
    git("config", "diff.algorithm", "histogram")
    monkeypatch.setenv("GIT_DIFF_OPTS", "--unified=0")
    patch = cases.read_patch(tmp_path, base, head, 1)
    assert patch == expected

    (tmp_path / "change.diff").write_bytes(patch)
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "replay.index"))
    git("read-tree", base)
    git("apply", "--cached", "change.diff")
    assert git("write-tree") == git("rev-parse", f"{head}^{{tree}}")


def test_patch_ignores_blank_line_order_and_attribute_preferences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = _init_git(tmp_path, monkeypatch)
    for revision in ("base", "head"):
        for name in ("a.txt", "b.txt"):
            (tmp_path / name).write_bytes(f"first\n\n{revision}\n".encode())
        git("add", "a.txt", "b.txt")
        git("commit", "-qm", revision)
    base, head = git("rev-parse", "HEAD^"), git("rev-parse", "HEAD")
    expected = cases.read_patch(tmp_path, base, head, 2)
    assert b"\n \n-base\n+head\n" in expected
    assert expected.startswith(b"diff --git a/a.txt b/a.txt")

    git("config", "diff.suppressBlankEmpty", "true")
    assert cases.read_patch(tmp_path, base, head, 2) == expected
    order = tmp_path / "order"
    order.write_text("b.txt\n")
    git("config", "diff.orderFile", str(order))
    assert cases.read_patch(tmp_path, base, head, 2) == expected
    attributes = tmp_path / "attributes"
    attributes.write_text("*.txt -diff\n")
    git("config", "core.attributesFile", str(attributes))
    assert cases.read_patch(tmp_path, base, head, 2) == expected


def test_patch_ignores_repository_local_attributes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = _init_git(tmp_path, monkeypatch)
    for revision in ("base", "head"):
        (tmp_path / "example.py").write_bytes(f"value = '{revision}'\n".encode())
        git("add", "example.py")
        git("commit", "-qm", revision)
    base, head = git("rev-parse", "HEAD^"), git("rev-parse", "HEAD")
    expected = cases.read_patch(tmp_path, base, head, 1)
    assert b"+value = 'head'" in expected

    attributes = tmp_path / ".git" / "info" / "attributes"
    attributes.parent.mkdir(exist_ok=True)
    attributes.write_bytes(b"*.py -diff\n")
    assert cases.read_patch(tmp_path, base, head, 1) == expected
    assert attributes.read_bytes() == b"*.py -diff\n"


def test_prepare_keeps_private_labels_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch = b"GIT binary patch\n"

    def read_patch(repo: Path, base: str, head: str, changed_files: int) -> bytes:
        assert base.startswith("75d494f4") and head.startswith("895c5312")
        assert changed_files == 1
        return patch

    monkeypatch.setattr(cases, "read_patch", read_patch)
    output = tmp_path / "packet"
    cases.prepare(1060, output, tmp_path)
    inputs = output / "input"
    assert {p.name for p in inputs.iterdir()} == {"change.diff", "evidence.json"}
    assert (inputs / "change.diff").read_bytes() == patch
    evidence = (inputs / "evidence.json").read_bytes()
    assert b"https://" not in evidence
    form = output / "annotation.md"
    annotation = form.read_text()
    assert "| Review mode | diff-only |" in annotation
    assert "| Source bundle SHA-256 (with-source only) | none |" in annotation
    for data in (patch, evidence):
        assert hashlib.sha256(data).hexdigest() in annotation
    form.write_text("private label")
    with pytest.raises(FileExistsError):
        cases.prepare(1060, output, tmp_path)
    assert form.read_text() == "private label"
