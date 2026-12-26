# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Gate MiniOneRec HR@10 and NDCG@10 on the full public Amazon test splits."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.minionerec import upstream
from tests.e2e.minionerec_accuracy_gate import gate_failures, summarize
from tests.helpers.baseline import get_baseline_path, read_baseline
from tests.helpers.paths import REPO_ROOT
from tests.helpers.result import read_json, write_json

pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.model_test,
    pytest.mark.l4,
    pytest.mark.slow,
    pytest.mark.timeout(0),
]

OUTPUT_ENV = "MINIONEREC_ACCURACY_OUTPUT_DIR"
BASELINE = get_baseline_path("minionerec_accuracy.json")


def _python(module: str, *args: str) -> None:
    """Run one benchmark step in a fresh process, as the recipe does."""
    subprocess.run([sys.executable, "-m", module, *args], cwd=REPO_ROOT, check=True)


@pytest.fixture(scope="module")  # type: ignore[misc]
def output_dir() -> Path:
    if not (output := os.environ.get(OUTPUT_ENV, "")):
        pytest.skip(f"Set {OUTPUT_ENV} to opt in to the MiniOneRec accuracy gate")
    return Path(output).resolve()


@pytest.fixture(scope="module")  # type: ignore[misc]
def minionerec_dir(output_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """MiniOneRec at its pin: ``MINIONEREC_DIR`` when set, else a shallow fetch."""
    if existing := os.environ.get("MINIONEREC_DIR"):
        return Path(existing).resolve()
    checkout: Path = tmp_path_factory.mktemp("MiniOneRec")
    for args in (
        ["init", "--quiet"],
        ["fetch", "--quiet", "--depth", "1", upstream.MINIONEREC_URL, upstream.MINIONEREC_COMMIT],
        ["-c", "advice.detachedHead=false", "checkout", "--quiet", "FETCH_HEAD"],
    ):
        subprocess.run(["git", "-C", str(checkout), *args], check=True)
    return checkout


@pytest.mark.parametrize("category", sorted(upstream.CATEGORIES))  # type: ignore[misc]
def test_minionerec_accuracy(
    category: str, output_dir: Path, minionerec_dir: Path, tmp_path: Path
) -> None:
    expected = read_baseline(BASELINE)["categories"][category]
    out = output_dir / category
    from huggingface_hub import snapshot_download

    # Into the Hugging Face cache, as for the other model tests.
    hf_dir = snapshot_download(
        upstream.HF_REPO,
        revision=upstream.HF_REVISION,
        allow_patterns=upstream.checkpoint_patterns(category),
    )
    work = tmp_path / "work"
    _python(
        "benchmarks.minionerec.prepare",
        *("--minionerec-dir", str(minionerec_dir), "--hf-dir", hf_dir),
        *("--category", category, "--work", str(work)),
    )
    _python("benchmarks.minionerec.run", "--work", str(work), "--out-dir", str(out))

    summary = summarize(
        json.loads((out / "predictions.json").read_text(encoding="utf-8")),
        read_json(work / "prepare.json"),
        read_json(out / "run_meta.json"),
    )
    failures = gate_failures(summary, expected)
    write_json(out / "gate.json", {**summary, "baseline": expected, "failures": failures})
    print(f"{category}: {summary['metrics']}")
    if failures:
        pytest.fail(f"{category}: " + "; ".join(failures))
