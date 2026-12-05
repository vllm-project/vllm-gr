# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Entrypoint coverage for the split offline Beam Search scripts."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from examples.offline_inference.beam_search import _beam_runner
from examples.offline_inference.beam_search import benchmark as benchmark_module
from examples.offline_inference.beam_search import cot as cot_module
from examples.offline_inference.beam_search import offline_beam_search as example
from examples.offline_inference.beam_search import thinking as thinking_module
from tests.helpers.paths import REPO_ROOT

_SUBPROCESS_PROBE = """
import os
import sys

from examples.offline_inference.beam_search import offline_beam_search as example


def report(args):
    print(os.environ.get("VLLM_USE_V2_MODEL_RUNNER", "unset"))


example.run_entry = report
example.run_thinking = report
sys.argv = ["example", "--model", *sys.argv[1:]]
example.main()
"""

_ENGINE_FIELDS = (
    "model",
    "prompt",
    "catalog",
    "constraint_backend",
    "model_runner",
    "execution",
    "no_prefill_graph",
    "batch_size",
    "input_len",
    "generated_steps",
    "beam_width",
    "dynamic_beam_widths",
    "result_width",
    "candidate_width",
    "length_penalty",
    "max_model_len",
    "gpu_memory_utilization",
    "print_beams",
    "repeat",
    "warmup_runs",
    "output_json",
    "profile_dir",
    "profile_warmup_runs",
    "profile_runs",
)


def _prompt(tmp_path: Path) -> Path:
    path = tmp_path / "prompt.txt"
    path.write_text("Recommend the next video.", encoding="utf-8")
    return path


def _catalog(tmp_path: Path) -> Path:
    path = tmp_path / "catalog.json"
    path.write_text("[]", encoding="utf-8")
    return path


def test_thinking_entrypoint_selects_thinking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        ["thinking", "--model", str(tmp_path), "--prompt", str(_prompt(tmp_path))],
    )
    received: list[Any] = []
    monkeypatch.setattr(thinking_module, "run_thinking", received.append)

    thinking_module.main()

    assert len(received) == 1
    assert received[0].enable_thinking is True
    assert received[0].cot is False


def test_thinking_entrypoint_rejects_cot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thinking",
            "--model",
            str(tmp_path),
            "--prompt",
            str(_prompt(tmp_path)),
            "--catalog",
            str(_catalog(tmp_path)),
            "--cot",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        thinking_module.main()
    assert exc.value.code == 2


def test_cot_entrypoint_selects_cot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cot",
            "--model",
            str(tmp_path),
            "--prompt",
            str(_prompt(tmp_path)),
            "--catalog",
            str(_catalog(tmp_path)),
        ],
    )
    received: list[Any] = []
    monkeypatch.setattr(_beam_runner, "run_entry", received.append)

    cot_module.main()

    assert len(received) == 1
    assert received[0].cot is True
    assert received[0].enable_thinking is False
    assert received[0].input_len is None


def test_cot_entrypoint_rejects_thinking(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cot",
            "--model",
            str(tmp_path),
            "--prompt",
            str(_prompt(tmp_path)),
            "--catalog",
            str(_catalog(tmp_path)),
            "--enable-thinking",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cot_module.main()
    assert exc.value.code == 2


def test_invalid_run_args_do_not_select_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["example", "--model", str(tmp_path), "--print-beams", "0"],
    )
    with pytest.raises(ValueError, match="--print-beams must be positive"):
        example.main()
    assert "VLLM_USE_V2_MODEL_RUNNER" not in os.environ


def test_benchmark_entrypoint_requires_repeat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark", "--model", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        benchmark_module.main()
    assert exc.value.code == 2
    assert "--repeat" in capsys.readouterr().err


def test_benchmark_entrypoint_runs_repeated_batches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--model", str(tmp_path), "--repeat", "2"],
    )
    received: list[Any] = []
    monkeypatch.setattr(_beam_runner, "run_entry", received.append)

    benchmark_module.main()

    assert len(received) == 1
    assert received[0].repeat == 2


def test_benchmark_entrypoint_rejects_thinking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--model",
            str(tmp_path),
            "--prompt",
            str(_prompt(tmp_path)),
            "--enable-thinking",
            "--repeat",
            "1",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        benchmark_module.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --enable-thinking" in capsys.readouterr().err


def test_thinking_entrypoint_rejects_beam_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "thinking",
            "--model",
            str(tmp_path),
            "--prompt",
            str(_prompt(tmp_path)),
            "--catalog",
            str(_catalog(tmp_path)),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        thinking_module.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --catalog" in capsys.readouterr().err


def test_cot_entrypoint_rejects_thinking_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cot",
            "--model",
            str(tmp_path),
            "--prompt",
            str(_prompt(tmp_path)),
            "--catalog",
            str(_catalog(tmp_path)),
            "--enable-thinking",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cot_module.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --enable-thinking" in capsys.readouterr().err


def test_benchmark_entrypoint_rejects_profile_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--model", str(tmp_path), "--repeat", "1", "--profile-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as exc:
        benchmark_module.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --profile-dir" in capsys.readouterr().err


def test_cot_entrypoint_rejects_input_len(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cot",
            "--model",
            str(tmp_path),
            "--prompt",
            str(_prompt(tmp_path)),
            "--catalog",
            str(_catalog(tmp_path)),
            "--input-len",
            "1024",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cot_module.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --input-len" in capsys.readouterr().err


def test_benchmark_entrypoint_rejects_cot_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--model", str(tmp_path), "--repeat", "1", "--cot"],
    )
    with pytest.raises(SystemExit) as exc:
        benchmark_module.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --cot" in capsys.readouterr().err


def test_quickstart_mode_rejects_thinking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quickstart",
            "--model",
            str(tmp_path),
            "--prompt",
            str(_prompt(tmp_path)),
            "--enable-thinking",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        example.main(quickstart=True, mode="beam")
    assert exc.value.code == 2
    assert "unrecognized arguments: --enable-thinking" in capsys.readouterr().err


def _engine_config(args: Any) -> dict[str, Any]:
    return {field: getattr(args, field) for field in _ENGINE_FIELDS}


def test_quickstart_and_full_entrypoints_share_engine_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    argv = [
        "--model",
        str(model),
        "--prompt",
        str(_prompt(tmp_path)),
        "--constraint-backend",
        "cuda",
        "--model-runner",
        "v1",
        "--execution",
        "graph",
        "--no-prefill-graph",
        "--batch-size",
        "4",
        "--input-len",
        "512",
        "--generated-steps",
        "2",
        "--beam-width",
        "32",
        "--candidate-width",
        "16",
        "--length-penalty",
        "0.8",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.36",
        "--print-beams",
        "3",
        "--repeat",
        "2",
        "--warmup-runs",
        "1",
        "--output-json",
        str(tmp_path / "benchmark.json"),
    ]
    captured: list[Any] = []
    monkeypatch.setattr(example, "run_entry", captured.append)

    monkeypatch.setattr(sys, "argv", ["full", *argv])
    example.main(mode="full")
    monkeypatch.setattr(sys, "argv", ["quickstart", *argv])
    example.main(quickstart=True, mode="beam")

    assert _engine_config(captured[0]) == _engine_config(captured[1])


@pytest.mark.parametrize(  # type: ignore[misc]
    "argv,overrides,expected",
    [
        ([], {}, "unset"),
        (["--model-runner", "v1"], {}, "0"),
        (["--model-runner", "v2"], {}, "1"),
        (["--constraint-backend", "npu"], {}, "0"),
        (["--constraint-backend", "npu", "--model-runner", "v1"], {}, "0"),
        (["--model-runner", "v2"], {"VLLM_USE_V2_MODEL_RUNNER": "0"}, "1"),
        (["--enable-thinking"], {}, "unset"),
        (["--enable-thinking", "--model-runner", "v2"], {}, "1"),
    ],
)
def test_runner_selection_in_child_process(
    tmp_path: Path, argv: list[str], overrides: dict[str, str], expected: str
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    command = list(argv)
    if "--enable-thinking" in command:
        command.extend(["--prompt", str(_prompt(tmp_path))])
    env = os.environ.copy()
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    env.update(overrides)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(REPO_ROOT)
    )

    completed = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_PROBE, str(model), *command],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == expected


pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
