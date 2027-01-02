# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.minionerec import upstream
from benchmarks.minionerec.upstream import check_checkout, read_info, read_test_rows

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

STEM = "Office_Products_5_2016-10-2018-11"
GOOD_LINE = "<a_1><b_2><c_3>\tTitle\t7"


def git(repo: Path, *args: str) -> str:
    cmd = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    cmd += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def make_repo(root: Path) -> tuple[Path, str]:
    """A committed repo holding one info file; return it and its HEAD."""
    repo = root / "MiniOneRec"
    info = upstream.info_path(repo, "Office_Products")
    info.parent.mkdir(parents=True)
    info.write_text(GOOD_LINE + "\n", encoding="utf-8")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")
    return repo, git(repo, "rev-parse", "HEAD")


def write_lines(tmp_path: Path, lines: list[str], newline: str = "\n") -> Path:
    path = tmp_path / "info.txt"
    path.write_bytes((newline.join(lines) + newline).encode("utf-8"))
    return path


def test_paths_follow_the_checkout_layout() -> None:
    assert upstream.info_path(Path("M"), "Office_Products") == Path(
        f"M/data/Amazon/info/{STEM}.txt"
    )
    assert upstream.eval_csv_path(Path("M"), "Office_Products").name == f"{STEM}.csv"
    assert upstream.checkpoint_dir(Path("H"), "Industrial_and_Scientific") == Path(
        "H/Industrial_ckpt"
    )


def test_checkpoint_patterns_fetch_only_what_loading_needs() -> None:
    patterns = upstream.checkpoint_patterns("Industrial_and_Scientific")
    assert "Industrial_ckpt/model.safetensors" in patterns
    assert "Industrial_ckpt/config.json" in patterns
    assert all(p.startswith("Industrial_ckpt/") and "*" not in p for p in patterns)
    assert not any(p.endswith((".pth", ".pt", ".bin", ".py")) for p in patterns)
    assert set(upstream.WEIGHTS_SHA256) == set(upstream.CATEGORIES)


def test_file_sha256_streams_the_file(tmp_path: Path) -> None:
    path = tmp_path / "w.bin"
    path.write_bytes(b"x" * 3_000_000)
    assert upstream.file_sha256(path) == hashlib.sha256(b"x" * 3_000_000).hexdigest()


def test_read_info_parses_rows_with_crlf(tmp_path: Path) -> None:
    rows = read_info(write_lines(tmp_path, [GOOD_LINE, "<a_4><b_5><c_6>\tOther\t8"], "\r\n"))
    assert rows[0] == ("<a_1><b_2><c_3>", ("<a_1>", "<b_2>", "<c_3>"), "Title", "7")
    assert rows[1].item_id == "8"


@pytest.mark.parametrize(  # type: ignore[misc]
    "line",
    [
        "<a_1><b_2>\tTitle\t7",
        "<b_1><a_2><c_3>\tTitle\t7",
        "<a_1><b_2><c_3>\tTitle",
        "",
    ],
)
def test_read_info_rejects_a_bad_line_with_its_position(tmp_path: Path, line: str) -> None:
    with pytest.raises(ValueError, match=r"info\.txt:2:"):
        read_info(write_lines(tmp_path, [GOOD_LINE, line]))


def test_read_info_rejects_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "info.txt"
    path.write_text("")
    with pytest.raises(ValueError, match="empty"):
        read_info(path)


def test_read_test_rows_matches_the_pandas_parse(tmp_path: Path) -> None:
    # Expected rows are what pandas.read_csv plus literal_eval returns for this file.
    path = tmp_path / "test.csv"
    path.write_text(
        "item_sid,user_id,history_item_sid,title\n"
        '<a_9><b_9><c_9>,u1,"[\'<a_1><b_2><c_3>\', \'<a_4><b_5><c_6>\']","He said ""hi"", twice"\n'
        "<a_4><b_5><c_6>,u2,\"['<a_1><b_2><c_3>']\",x\n",
        encoding="utf-8",
    )
    assert read_test_rows(path) == [
        upstream.EvalRow(["<a_1><b_2><c_3>", "<a_4><b_5><c_6>"], "<a_9><b_9><c_9>", "u1"),
        upstream.EvalRow(["<a_1><b_2><c_3>"], "<a_4><b_5><c_6>", "u2"),
    ]


@pytest.mark.parametrize(
    "change, error", [("untracked", ""), ("commit", "expected"), ("edit", "changed")]
)  # type: ignore[misc]
def test_check_checkout_pins_commit_and_tracked_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, error: str
) -> None:
    repo, head = make_repo(tmp_path)
    monkeypatch.setattr(upstream, "MINIONEREC_COMMIT", head)
    target = (
        repo / "untracked.txt"
        if change == "untracked"
        else upstream.info_path(repo, "Office_Products")
    )
    target.write_text(GOOD_LINE)
    if change == "commit":
        git(repo, "commit", "-q", "-am", "second")
    if error:
        with pytest.raises(SystemExit, match=error):
            check_checkout(repo)
    else:
        check_checkout(repo)


@pytest.mark.parametrize("folder", ["llama", "MyLLaMaRun", "run-GpT2"])  # type: ignore[misc]
def test_run_recipe_refuses_paths_that_change_decoding(tmp_path: Path, folder: str) -> None:
    script = Path(__file__).parents[3] / "benchmarks" / "minionerec" / "run_recipe.sh"
    env = {**os.environ, "REF_PYTHON": "true"}  # Bash builtin passes the import check
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env['PATH']}"
    bad = subprocess.run(
        ["bash", str(script), "Office_Products", str(tmp_path / folder)],
        env=env, capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert (bad.returncode, bad.stderr.strip()) == (2, "WORKDIR must not contain llama or gpt2")
