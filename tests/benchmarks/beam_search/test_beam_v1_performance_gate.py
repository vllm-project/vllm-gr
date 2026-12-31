# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import argparse
import gc
import json
import os
import subprocess
import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from benchmarks.beam_search import measure_latency as gate
from tests.helpers.paths import TESTS_DIR

SID_IDS = [10, 11, 12, 13, 14]
SID_PIECES = ["<|sid_begin|>", "<s_a_1>", "<s_b_2>", "<s_c_3>", "<|sid_end|>"]
SID_TEXT = "".join(SID_PIECES)


def test_offline_releases_consumed_outputs_before_next_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import torch

    from vllm_gr.entrypoints import gr
    from vllm_gr.entrypoints.common import detokenization

    events: list[str] = []
    previous: list[weakref.ReferenceType[Any]] = []
    clock_calls = 0

    class Tokens(list[int]):
        pass

    @dataclass
    class CompactSequence:
        token_ids: Tokens
        cumulative_logprob: float = -1.0

        @property
        def text(self) -> str:
            raise AssertionError("compact must not materialize full text")

    @dataclass
    class Output:
        sequences: list[Any]
        prompt_token_ids: tuple[int, ...]

    class Tokenizer:
        clean_up_tokenization_spaces = True

        def encode(self, text: str, **kwargs: Any) -> list[int]:
            return [1] if text == "\n" else [2]

        def decode(self, tokens: list[int], **kwargs: Any) -> str:
            events.append("decode")
            assert tokens == SID_IDS
            assert kwargs == {
                "skip_special_tokens": False,
                "clean_up_tokenization_spaces": False,
            }
            return SID_TEXT

        def convert_ids_to_tokens(self, tokens: list[int]) -> list[str]:
            events.append("validate")
            assert tokens == SID_IDS
            return SID_PIECES

    class LLM:
        def beam_search_v1(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("use the public beam_search method")

        def __init__(self, **kwargs: Any) -> None:
            self.width = kwargs["max_logprobs"]
            compilation = SimpleNamespace(ir_enable_torch_wrap=False)
            self.llm_engine = SimpleNamespace(
                vllm_config=SimpleNamespace(compilation_config=compilation)
            )

        def __enter__(self) -> "LLM":
            return self

        def __exit__(self, *args: object) -> None:
            assert all(ref() is None for ref in previous)

        def get_tokenizer(self) -> Tokenizer:
            return Tokenizer()

        def beam_search(
            self, prompts: list[dict[str, list[int]]], params: Any, **kwargs: Any
        ) -> list[Output]:
            events.append("infer")
            assert kwargs == {"use_tqdm": False, "output_mode": "compact"}
            # Include token buffers: deleting only the top-level outputs list
            # leaves loop variables retaining part of the previous batch.
            assert all(ref() is None for ref in previous)
            outputs = [
                Output(
                    [CompactSequence(Tokens(SID_IDS)) for _ in range(self.width)],
                    tuple(prompt["prompt_token_ids"]),
                )
                for prompt in prompts
            ]
            previous[:] = [
                weakref.ref(value)
                for output in outputs
                for value in (
                    output,
                    *output.sequences,
                    *(sequence.token_ids for sequence in output.sequences),
                )
            ]
            return outputs

    def clock() -> int:
        nonlocal clock_calls
        events.append("start" if clock_calls % 2 == 0 else "stop")
        clock_calls += 1
        return clock_calls * 1_000_000

    monkeypatch.setattr(gr, "GRLLM", LLM)
    monkeypatch.setattr(detokenization, "get_native_decode", lambda _: events.append("resolve"))
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(gate.time, "perf_counter_ns", clock)
    (tmp_path / "setup.json").write_text('{"gr": {}}', encoding="utf-8")
    args = argparse.Namespace(
        output_dir=tmp_path,
        model="unused",
        max_model_len=32,
        beam_width=2,
        gpu_memory_utilization=0.7,
        revision=None,
        generated_steps=3,
        input_len=8,
        batch_sizes=[1, 2],
        warmup_runs=2,
        measured_runs=3,
    )
    result: dict[str, Any] = {"cases": []}
    gc_policy = gc.isenabled(), gc.get_threshold()
    gate.run_offline(args, "prompt", result)

    assert result["ir_enable_torch_wrap"] is False
    assert (gc.isenabled(), gc.get_threshold()) == gc_policy
    assert [case["group_samples_ms"] for case in result["cases"]] == [[1.0] * 3] * 2
    assert events == [
        event
        for count in args.batch_sizes
        for _ in range(args.warmup_runs + args.measured_runs)
        for event in (
            ["start", "infer"]
            + (["resolve"] + ["decode"] * args.beam_width) * count
            + ["sync", "stop"]
            + ["validate"] * (count * args.beam_width)
        )
    ]


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("tokens", "score", "text", "error"),
    [
        pytest.param(SID_IDS[:-1], -1.0, SID_TEXT, "expected five SID tokens", id="truncated"),
        pytest.param(
            [*SID_IDS[:-1], SID_IDS[0]],
            -1.0,
            SID_TEXT,
            "incomplete or malformed SID output",
            id="wrong-boundary",
        ),
        pytest.param(SID_IDS, float("nan"), SID_TEXT, "invalid score/text", id="nan-score"),
        pytest.param(SID_IDS, -1.0, "", "incomplete or malformed SID", id="empty-text"),
        pytest.param(
            SID_IDS,
            -1.0,
            "".join(SID_PIECES[1:-1]),
            "incomplete or malformed SID",
            id="missing-markers",
        ),
    ],
)
def test_offline_rejects_invalid_candidates(
    monkeypatch: pytest.MonkeyPatch, tokens: list[int], score: float, text: str, error: str
) -> None:
    import torch

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    ticks = iter([0, 1])
    monkeypatch.setattr(gate.time, "perf_counter_ns", lambda: next(ticks))
    pieces = dict(zip(SID_IDS, SID_PIECES, strict=True))

    def convert_ids_to_tokens(token_ids: list[int]) -> list[str]:
        return [pieces[token_id] for token_id in token_ids]

    tokenizer = SimpleNamespace(
        convert_ids_to_tokens=convert_ids_to_tokens,
        decode=lambda token_ids, **_kwargs: text,
    )
    prompt_ids = [99]
    output = SimpleNamespace(
        prompt_token_ids=tuple(prompt_ids),
        sequences=[SimpleNamespace(token_ids=tokens, cumulative_logprob=score)],
    )
    llm = SimpleNamespace(beam_search=lambda *_args, **_kwargs: [output])

    with pytest.raises(RuntimeError, match=f"offline B=1 request=0 beam=0: {error}"):
        gate._measure_offline_batch(
            llm, [{"prompt_token_ids": prompt_ids}], None, tokenizer, [prompt_ids], 1, 1
        )
    assert list(ticks) == []  # Validation must run after the timer stops.


def test_offline_rejects_import_from_another_checkout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("V1_PERF_REPO_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError, match="imported the wrong runtime"):
        gate.run_offline(argparse.Namespace(), "prompt", {"cases": []})


def test_shared_driver_imports_each_selected_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = TESTS_DIR / "system/run_beam_v1_performance.sh"
    # A git hook exports repository-local variables to pytest. They must not
    # redirect these synthetic commits to the caller's repository or index.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "caller.git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "caller.index"))
    repo_env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    roots = [tmp_path / "base", tmp_path / "candidate"]
    benchmark_dir = Path(gate.__file__).parent
    validators = {}
    triples = tmp_path / "triples.json"
    triples.write_text("{}", encoding="utf-8")
    for root in roots:
        validator = root / "benchmarks/beam_search/sid_validation.py"
        validator.parent.mkdir(parents=True)
        # A regular base package prevents namespace merging with the candidate.
        (root / "benchmarks/__init__.py").write_text("", encoding="utf-8")
        validator.write_bytes((benchmark_dir / "sid_validation.py").read_bytes())
        validators[root] = validator.resolve()
        (root / "vllm_gr").mkdir(parents=True)
        (root / "vllm_gr/__init__.py").write_text(f"SOURCE = {root.name!r}\n", encoding="utf-8")
        tools = root / "tools"
        tools.mkdir()
        (tools / "__init__.py").touch()
        builder_dir = tools / "constraints"
        builder_dir.mkdir()
        (builder_dir / "__init__.py").touch()
        (builder_dir / "build_constraint_table.py").write_text(
            "def build_constraint_table(**kwargs):\n    return __file__, 'tokenizer', 1\n",
            encoding="utf-8",
        )
        prompt = root / "tests/resources/single_one_rec_prompt.txt"
        prompt.parent.mkdir(parents=True)
        prompt.write_text("prompt", encoding="utf-8")
        subprocess.run(["git", "init", "-q", str(root)], env=repo_env, check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "--allow-empty",
                "-qm",
                "test",
            ],
            env=repo_env,
            check=True,
        )
    candidate_metrics = roots[1] / "benchmarks/metrics.py"
    candidate_metrics.write_bytes((benchmark_dir.parent / "metrics.py").read_bytes())
    candidate_cli_utils = roots[1] / "benchmarks/beam_search/cli_utils.py"
    candidate_cli_utils.write_bytes((benchmark_dir / "cli_utils.py").read_bytes())
    candidate_driver = roots[1] / "benchmarks/beam_search/measure_latency.py"
    candidate_driver.write_bytes(Path(gate.__file__).read_bytes())
    assert not (roots[0] / "benchmarks/metrics.py").exists()
    driver = candidate_driver.with_name("driver.py")
    driver.write_text(
        "import hashlib, json, runpy, sys\n"
        "from pathlib import Path\n"
        "import vllm_gr\n"
        "driver = Path(__file__).with_name('measure_latency.py')\n"
        "functions = runpy.run_path(str(driver))\n"
        "if sys.argv[1] == 'prepare':\n"
        "    functions['prepare'](functions['parse_args']())\n"
        "    sys.exit(0)\n"
        "percentile = functions['linear_percentile_sorted']\n"
        "validator = functions['validate_sid_text']\n"
        "output = Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "data = {'source': vllm_gr.SOURCE, "
        "'validator': str(Path(validator.__code__.co_filename).resolve()), "
        "'metrics': str(Path(percentile.__code__.co_filename).resolve()), "
        "'p95': functions['distribution']([10.0, 100.0])['p95_ms'], "
        "'driver': hashlib.sha256(driver.read_bytes()).hexdigest()}\n"
        "(output / 'offline.json').write_text(json.dumps(data))\n",
        encoding="utf-8",
    )
    driver_digests = set()
    for root in roots:
        output = root / "results"
        env = {
            **repo_env,
            "V1_PERF_REPO_ROOT": str(root),
            "V1_PERF_DRIVER": str(driver),
            "V1_PERF_OUTPUT_DIR": str(output),
            "V1_PERF_MEASURE_ONLY": "1",
            "V1_PERF_OFFLINE_ONLY": "1",
            "TRIPLES_PATH": str(triples),
            # Simulate an inherited path pointing at the wrong side.
            "PYTHONPATH": str(roots[1 - roots.index(root)]),
        }
        result = subprocess.run(
            ["bash", str(script.resolve())],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        setup = json.loads((output / "setup.json").read_text())
        expected_tools = root / "tools/constraints"
        assert Path(setup["artifact_digest"]) == expected_tools / "build_constraint_table.py"
        data = json.loads((output / "offline.json").read_text())
        assert data["source"] == root.name
        assert Path(data["validator"]) == validators[root]
        assert Path(data["metrics"]) == candidate_metrics.resolve()
        assert data["p95"] == 95.5
        assert setup["timing_protocol"] == "beam-compact-decode-sync-v1"
        assert setup["benchmark_driver_sha256"] == data["driver"]
        driver_digests.add(data["driver"])
    assert len(driver_digests) == 1


pytestmark = pytest.mark.cpu_test


@pytest.mark.l1  # type: ignore[misc]
def test_prepare_propagates_missing_builder_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_dependency(name: str) -> None:
        assert name == "tools.constraints.build_constraint_table"
        raise ModuleNotFoundError(name="safetensors")

    monkeypatch.setattr(gate, "import_module", missing_dependency)
    with pytest.raises(ModuleNotFoundError) as caught:
        gate.prepare(argparse.Namespace())
    assert caught.value.name == "safetensors"


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("version", "cuda", "disable_wrap"),
    [
        ("0.36.0rc0+cu130", True, True),
        ("0.36.0", True, True),
        ("0.37.0", True, True),
        ("0.36.0rc0", False, False),
    ],
)
def test_ab_driver_prepares_equivalent_startup_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    cuda: bool,
    disable_wrap: bool,
) -> None:
    import vllm
    from vllm.platforms import current_platform

    from vllm_gr.config.parser import load_gr_config
    from vllm_gr.entrypoints import gr

    class EngineReached(Exception):
        pass

    engine_args: dict[str, Any] = {}

    def record_engine_args(**kwargs: Any) -> None:
        engine_args.update(kwargs)
        raise EngineReached

    monkeypatch.setattr(vllm, "__version__", version)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: cuda)
    monkeypatch.setattr(gr, "GRLLM", record_engine_args)
    monkeypatch.delenv("V1_PERF_REPO_ROOT", raising=False)

    monkeypatch.setitem(
        sys.modules,
        "tools.constraints.build_constraint_table",
        SimpleNamespace(
            build_constraint_table=lambda **kwargs: (
                "sha256:" + "a" * 64,
                "sha256:" + "b" * 64,
                None,
            )
        ),
    )
    args = argparse.Namespace(
        output_dir=tmp_path,
        triples=tmp_path / "triples",
        model="model",
        revision=None,
        prompt=tmp_path / "prompt",
        input_len=128,
        beam_width=128,
        generated_steps=3,
        batch_sizes=[1, 2, 4],
        warmup_runs=1,
        measured_runs=2,
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        request_timeout=60,
        ab_prefill_grid=True,
    )
    gate.prepare(args)
    setup = json.loads((tmp_path / "setup.json").read_text())
    assert setup["beam_width"] == 128
    settings = setup["gr"]
    worker = load_gr_config(overrides=settings)
    assert worker.beam_max_width == 128
    assert worker.beam_max_decode_steps == 3
    assert worker.deployment.beam_batch_sizes == (1, 2, 4)
    assert worker.deployment.prefill_token_buckets == (1024, 2048, 4096)
    assert worker.constraint.table.artifact_digest == "sha256:" + "a" * 64
    assert worker.constraint.table.tokenizer_digest == "sha256:" + "b" * 64
    assert worker.constraint.table.path == settings["constraint_table"]["path"]
    with pytest.raises(EngineReached):
        gate.run_offline(args, "prompt", {"cases": []})
    if disable_wrap:
        assert engine_args["compilation_config"] == {"ir_enable_torch_wrap": False}
    else:
        assert "compilation_config" not in engine_args
    assert "vllm_gr_config" not in engine_args
    assert engine_args["gr"] == settings
    assert engine_args["attention_config"] == {"backend": "CUSTOM"}


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("legacy", [False, True])  # type: ignore[misc]
def test_offline_cleanup_with_current_and_legacy_helpers(
    monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    import torch

    from vllm_gr.entrypoints.common import detokenization

    class Tokenizer:
        clean_up_tokenization_spaces = False

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return SID_PIECES

        def decode(
            self, ids: list[int], *, skip_special_tokens: bool, clean_up_tokenization_spaces: bool
        ) -> str:
            assert not skip_special_tokens and not clean_up_tokenization_spaces
            return SID_TEXT

        def batch_decode(self, rows: list[list[int]]) -> list[str]:
            raise AssertionError("the original latency caller used per-row decode")

    def old_helper(tokenizer: Tokenizer, rows: list[list[int]]) -> list[str]:
        raise AssertionError("legacy helpers may bypass the public decoder")

    if legacy:
        monkeypatch.setattr(detokenization, "fast_batch_decode", old_helper)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    output = SimpleNamespace(
        prompt_token_ids=(99,),
        sequences=[SimpleNamespace(token_ids=SID_IDS, cumulative_logprob=-1.0)],
    )
    llm = SimpleNamespace(beam_search=lambda *a, **kw: [output])
    gate._measure_offline_batch(llm, [{"prompt_token_ids": [99]}], None, Tokenizer(), [[99]], 1, 1)
