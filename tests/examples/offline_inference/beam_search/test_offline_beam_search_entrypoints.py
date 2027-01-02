# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Entrypoint coverage for the split offline Beam Search scripts."""

import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from examples.offline_inference.beam_search import _beam_common as common
from examples.offline_inference.beam_search import _beam_runner
from examples.offline_inference.beam_search import benchmark as benchmark_module
from examples.offline_inference.beam_search import cot as cot_module
from examples.offline_inference.beam_search import offline_beam_search as example
from examples.offline_inference.beam_search import thinking as thinking_module
from tests.helpers.paths import REPO_ROOT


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


def test_thinking_entrypoint_rejects_cot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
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
            "--cot",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        thinking_module.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --cot" in capsys.readouterr().err


def test_cot_entrypoint_selects_cot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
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
    monkeypatch.setattr(cot_module, "run_cot", received.append)

    cot_module.main()

    assert len(received) == 1
    assert received[0].cot is True
    assert received[0].enable_thinking is False
    assert received[0].input_len is None


def test_invalid_run_args_abort_before_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["example", "--model", str(tmp_path), "--print-beams", "0"],
    )
    with pytest.raises(ValueError, match="--print-beams must be positive"):
        example.main()


@pytest.mark.parametrize(  # type: ignore[misc]
    "script",
    [
        "quickstart.py",
        "offline_beam_search.py",
        "benchmark.py",
        "thinking.py",
        "cot.py",
    ],
)
def test_scripts_support_direct_help(script: str) -> None:
    path = REPO_ROOT / "examples" / "offline_inference" / "beam_search" / script
    result = subprocess.run(
        [sys.executable, str(path), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


@pytest.mark.parametrize("flag", ["--enable-thinking", "--cot"])  # type: ignore[misc]
def test_advanced_entrypoint_rejects_standalone_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    monkeypatch.setattr(sys, "argv", ["example", "--model", str(tmp_path), flag])
    with pytest.raises(SystemExit) as exc:
        example.parse_args()
    assert exc.value.code == 2
    assert f"unrecognized arguments: {flag}" in capsys.readouterr().err


def test_advanced_entrypoint_rejects_repeat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["example", "--model", str(tmp_path), "--repeat", "1"])
    with pytest.raises(SystemExit) as exc:
        example.parse_args()
    assert exc.value.code == 2
    assert "unrecognized arguments: --repeat" in capsys.readouterr().err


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
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--model",
            str(tmp_path),
            "--repeat",
            "2",
            "--execution",
            "eager",
        ],
    )
    received: list[Any] = []

    def fake_run_engine(args: Any, *unused: Any) -> Any:
        received.append(args)
        return SimpleNamespace(convert_ids_to_tokens=lambda ids: ids), ([], {"mode": "benchmark"})

    monkeypatch.setattr(_beam_runner, "prepare_prompt_token_ids", lambda args: [1])
    monkeypatch.setattr(_beam_runner, "beam_prefill_capacity", lambda args, prompt: 1)
    monkeypatch.setattr(_beam_runner, "run_engine", fake_run_engine)

    benchmark_module.main()

    assert len(received) == 1
    assert received[0].repeat == 2
    assert received[0].execution == "eager"
    assert received[0].enforce_eager is True


def test_benchmark_entrypoint_rejects_enforce_eager(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--model", str(tmp_path), "--repeat", "1", "--enforce-eager"],
    )
    with pytest.raises(SystemExit) as exc:
        benchmark_module.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --enforce-eager" in capsys.readouterr().err


def test_benchmark_entrypoint_builds_catalog_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    catalog = _catalog(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--model", str(tmp_path), "--catalog", str(catalog), "--repeat", "1"],
    )
    artifact_paths: list[Path | None] = []

    def fake_run_engine(
        args: Any,
        artifact_path: Path | None,
        *unused: Any,
    ) -> Any:
        artifact_paths.append(artifact_path)
        return SimpleNamespace(convert_ids_to_tokens=lambda ids: ids), ([], {"mode": "benchmark"})

    monkeypatch.setattr(_beam_runner, "prepare_prompt_token_ids", lambda args: [1])
    monkeypatch.setattr(_beam_runner, "beam_prefill_capacity", lambda args, prompt: 1)
    monkeypatch.setattr(_beam_runner, "run_engine", fake_run_engine)

    benchmark_module.main()

    assert len(artifact_paths) == 1
    assert artifact_paths[0] is not None
    assert artifact_paths[0].name == "constraint_table.safetensors"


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


@pytest.mark.parametrize(  # type: ignore[misc]
    "flags",
    [
        ["--enable-thinking"],
        ["--cot"],
        ["--repeat", "1"],
        ["--input-len", "3"],
        ["--output-json", "result.json"],
    ],
)
def test_quickstart_rejects_advanced_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
) -> None:
    import examples.offline_inference.beam_search.quickstart as quickstart

    monkeypatch.setattr(sys, "argv", ["quickstart", "--model", str(tmp_path), *flags])
    with pytest.raises(SystemExit) as exc:
        quickstart.main()
    assert exc.value.code == 2
    assert f"unrecognized arguments: {flags[0]}" in capsys.readouterr().err


@pytest.mark.parametrize("backend", ["cuda", "npu"])  # type: ignore[misc]
def test_quickstart_catalog_wires_artifact_and_beam_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    backend: str,
) -> None:
    import examples.offline_inference.beam_search.quickstart as quickstart

    model = tmp_path / "model"
    model.mkdir()
    catalog = tmp_path / "catalog.json"
    catalog.write_text("[]", encoding="utf-8")
    prompt = tmp_path / "prompt.txt"
    prompt.write_bytes(b"hello\r\n")
    encoded_texts: list[str] = []

    def encode(text: str, **kwargs: Any) -> list[int]:
        encoded_texts.append(text)
        return [11, 12]

    tokenizer = SimpleNamespace(
        encode=encode,
        convert_ids_to_tokens=lambda ids: [f"tok{token}" for token in ids],
    )
    sequence = SimpleNamespace(
        tokens=[1, 2, 3, 4, 5], cum_logprob=-1.0, finish_reason="length", stop_reason=None
    )
    output = SimpleNamespace(sequences=[sequence])
    llm = SimpleNamespace(
        beam_search=lambda prompts, params, *, output_mode: [output],
        get_tokenizer=lambda: tokenizer,
    )
    captured: list[dict[str, Any]] = []
    artifact_calls: list[tuple[Path, Path, Path]] = []

    def make_llm(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return nullcontext(llm)

    def build_artifact(
        model_path: Path, catalog_path: Path, artifact_path: Path
    ) -> tuple[str, str]:
        artifact_calls.append((model_path, catalog_path, artifact_path))
        return "artifact", "tokenizer"

    modules: dict[str, dict[str, Any]] = {
        "transformers": {
            "AutoTokenizer": SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer)
        },
        "vllm.inputs": {"tokens_input": lambda ids, **kw: dict(prompt_token_ids=ids, **kw)},
        "vllm_gr.entrypoints.gr": {"GRLLM": make_llm},
        "vllm_gr.sampling_params": {"BeamSearchParams": lambda **kw: SimpleNamespace(**kw)},
        "vllm_gr.constraints.artifact_builder": {"build_single_trie_artifact": build_artifact},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        for attribute, value in attributes.items():
            setattr(module, attribute, value)
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quickstart",
            "--model",
            str(model),
            "--catalog",
            str(catalog),
            "--prompt",
            str(prompt),
            "--constraint-backend",
            backend,
        ],
    )
    quickstart.main()

    config = captured[0]["gr"]
    assert config["beam_batch_sizes"] == [1]
    assert config["constraint_mode"] == "table"
    table = config["constraint_table"]
    assert table["format"] == "constraint_table_v1"
    assert table["backend"] == ("platform" if backend == "npu" else "cuda")
    assert table["max_top_k"] == 128
    assert table["digests"] == {"artifact": "artifact", "tokenizer": "tokenizer"}
    assert artifact_calls == [
        (model, catalog, Path(table["path"])),
    ]
    assert Path(table["path"]).name == "constraint_table.safetensors"
    assert encoded_texts == ["hello\r\n"]
    printed = capsys.readouterr().out
    assert '"beam_token_ids": [1, 2, 3, 4, 5]' in printed
    assert "sid_" not in printed


@pytest.mark.parametrize("backend", ["cuda", "npu"])  # type: ignore[misc]
@pytest.mark.parametrize("prefill_flags", [[], ["--no-prefill-graph"]])  # type: ignore[misc]
@pytest.mark.parametrize("eager_flags", [[], ["--enforce-eager"]])  # type: ignore[misc]
def test_quickstart_and_full_entrypoints_share_engine_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    prefill_flags: list[str],
    eager_flags: list[str],
    backend: str,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    argv = [
        "--model",
        str(model),
        "--prompt",
        str(_prompt(tmp_path)),
        "--constraint-backend",
        backend,
        *prefill_flags,
        *eager_flags,
        "--batch-size",
        "4",
        "--generated-steps",
        "2",
        "--beam-width",
        "32",
        "--candidate-width",
        "16",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.36",
        "--print-beams",
        "3",
    ]
    tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: [1] if text == "\n" else [11, 12],
        convert_ids_to_tokens=lambda ids: ids,
    )

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            return tokenizer

    captured: list[dict[str, Any]] = []
    llm = SimpleNamespace(
        beam_search=lambda prompts, params, *, output_mode: [],
        get_tokenizer=lambda: tokenizer,
        collective_rpc=lambda name: [{"captured_shapes": [], "full_dispatches": 0}],
    )

    def make_llm(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return nullcontext(llm)

    modules: dict[str, dict[str, Any]] = {
        "transformers": {"AutoTokenizer": FakeAutoTokenizer},
        "vllm.inputs": {"tokens_input": lambda ids, **kw: dict(prompt_token_ids=ids, **kw)},
        "vllm_gr.entrypoints.gr": {"GRLLM": make_llm},
        "vllm_gr.sampling_params": {"BeamSearchParams": lambda **kw: SimpleNamespace(**kw)},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        for attribute, value in attributes.items():
            setattr(module, attribute, value)
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(sys, "argv", ["full", *argv, "--input-len", "3"])
    example.main()
    monkeypatch.setattr(sys, "argv", ["quickstart", *argv])
    import examples.offline_inference.beam_search.quickstart as quickstart

    quickstart.main()

    for field in (
        "gr",
        "max_logprobs",
        "max_num_batched_tokens",
        "max_num_seqs",
        "max_model_len",
        "gpu_memory_utilization",
        "enforce_eager",
    ):
        assert captured[0][field] == captured[1][field]
    assert captured[0]["gr"]["beam_batch_sizes"] == [1, 4]
    assert captured[1]["gr"]["beam_batch_sizes"] == [1, 4]
    force_eager = bool(eager_flags)
    assert captured[0]["enforce_eager"] is force_eager
    assert captured[0]["gr"]["beam_graph_enabled"] is (not force_eager)
    assert captured[0]["gr"].get("prefill_graph_enabled", True) is not (
        force_eager or bool(prefill_flags)
    )


def test_benchmark_npu_eager_disables_prefill_graph(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--model",
            str(tmp_path),
            "--repeat",
            "1",
            "--constraint-backend",
            "npu",
            "--execution",
            "eager",
        ],
    )
    args = common.prepare_args(mode="benchmark")
    config, _ = _beam_runner.build_beam_config(args, None)
    assert config["beam_graph_enabled"] is False
    assert config["prefill_graph_enabled"] is False


pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
