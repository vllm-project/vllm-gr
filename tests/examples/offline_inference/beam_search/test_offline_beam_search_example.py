# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Device-free regression coverage for the offline NPU graph example."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from examples.offline_inference.beam_search import _beam_common as common
from examples.offline_inference.beam_search import benchmark as benchmark_module
from examples.offline_inference.beam_search import cot as cot_module
from examples.offline_inference.beam_search import offline_beam_search as example
from examples.offline_inference.beam_search import quickstart
from examples.offline_inference.beam_search import thinking as thinking_module


def _cli_args(tmp_path: Path) -> list[str]:
    return [
        "example",
        "--model",
        str(tmp_path),
        "--catalog",
        str(tmp_path / "catalog.json"),
        "--prompt",
        str(tmp_path / "prompt.txt"),
        "--constraint-backend",
        "npu",
        "--beam-width",
        "8",
    ]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("script", "target"),
    [("quickstart", None), ("full", "run_entry")],
)
def test_npu_missing_catalog_explains_preparation_before_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script: str, target: str | None
) -> None:
    (tmp_path / "prompt.txt").write_text("Recommend the next video.", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", _cli_args(tmp_path))
    module = {"quickstart": quickstart, "full": example}[script]

    def unexpected_run(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A missing catalog must not start inference or fall back to unconstrained Beam")

    if target is not None:
        monkeypatch.setattr(module, target, unexpected_run)
    with pytest.raises(FileNotFoundError) as exc:
        module.main()

    message = str(exc.value)
    assert str(tmp_path / "catalog.json") in message
    assert "not bundled with the repository" in message
    assert "examples/offline_inference/beam_search/README.md" in message
    assert "tools/constraints/build_constraint_triples.py" in message
    assert "--catalog" in message


def test_cot_cli_rejects_native_ascend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", _cli_args(tmp_path))
    with pytest.raises(SystemExit) as exc:
        cot_module.main()
    assert exc.value.code == 2
    assert "Beam Search only" in capsys.readouterr().err


@pytest.mark.parametrize("argument", ["--model", "--prompt"])  # type: ignore[misc]
@pytest.mark.parametrize("script", ["full", "thinking"])  # type: ignore[misc]
def test_missing_input_matching_catalog_reports_the_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argument: str, script: str
) -> None:
    (tmp_path / "prompt.txt").write_text("Recommend the next video.", encoding="utf-8")
    missing = tmp_path / "missing"
    if script == "full":
        module = example
        argv = _cli_args(tmp_path)
    else:
        module = thinking_module
        argv = ["example", "--model", str(tmp_path), "--prompt", str(tmp_path / "prompt.txt")]
    argv[argv.index(argument) + 1] = str(missing)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(FileNotFoundError) as exc:
        module.main()
    assert exc.value.args == (missing,)


@pytest.mark.parametrize(  # type: ignore[misc]
    "options,message",
    [
        (["--dynamic-beam-widths", "8,4"], "one width per generated step"),
        (["--dynamic-beam-widths", "8,4,0"], "each in [1, beam-width]"),
        (["--dynamic-beam-widths", "8,4,9"], "each in [1, beam-width]"),
        (["--dynamic-beam-widths", "8,no,2"], "comma-separated integers"),
        (["--dynamic-beam-widths", "8,4,2", "--result-width", "3"], "last-stage-width"),
        (["--result-width", "0"], "last-stage-width"),
        (["--constraint-backend", "cuda", "--dynamic-beam-widths", "8,4,2"], "NPU backend"),
        (["--constraint-backend", "cuda", "--result-width", "2"], "NPU backend"),
    ],
)
def test_dynamic_beam_cli_rejects_invalid_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    options: list[str],
    message: str,
) -> None:
    monkeypatch.setattr(sys, "argv", _cli_args(tmp_path) + options)
    with pytest.raises(SystemExit) as exc:
        example.parse_args()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("script", ["full", "quickstart"])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "flags",
    [
        ["--beam-width", "512"],
        ["--beam-width", "128", "--candidate-width", "512"],
    ],
)
def test_constrained_example_rejects_widths_above_table_limit(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    script: str,
    flags: list[str],
) -> None:
    (tmp_path / "prompt.txt").write_text("Recommend the next video.", encoding="utf-8")
    (tmp_path / "catalog.json").write_text("[]", encoding="utf-8")
    if script == "full":
        monkeypatch.setattr(sys, "argv", _cli_args(tmp_path) + flags)
        with pytest.raises(SystemExit) as exc:
            example.parse_args()
    else:
        import examples.offline_inference.beam_search.quickstart as quickstart

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "quickstart",
                "--model",
                str(tmp_path),
                "--prompt",
                str(tmp_path / "prompt.txt"),
                "--catalog",
                str(tmp_path / "catalog.json"),
                *flags,
            ],
        )
        with pytest.raises(SystemExit) as exc:
            quickstart._parse_args()
    assert exc.value.code == 2
    assert "constraint_table max_top_k limit" in capsys.readouterr().err


@pytest.mark.parametrize("script", ["full", "quickstart"])  # type: ignore[misc]
def test_unconstrained_example_allows_widths_above_table_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script: str
) -> None:
    (tmp_path / "prompt.txt").write_text("Recommend the next video.", encoding="utf-8")
    args = [
        "--model",
        str(tmp_path),
        "--prompt",
        str(tmp_path / "prompt.txt"),
        "--beam-width",
        "512",
        "--candidate-width",
        "512",
    ]
    if script == "full":
        monkeypatch.setattr(sys, "argv", ["full", *args])
        parsed = example.parse_args()
    else:
        import examples.offline_inference.beam_search.quickstart as quickstart

        monkeypatch.setattr(sys, "argv", ["quickstart", *args])
        parsed = quickstart._parse_args()
    assert parsed.beam_width == 512
    assert parsed.candidate_width == 512


@pytest.mark.parametrize("backend", ["cuda", "npu"])  # type: ignore[misc]
@pytest.mark.parametrize("steps", [1, 2])  # type: ignore[misc]
def test_constrained_example_rejects_incomplete_sid_at_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    backend: str,
    steps: int,
) -> None:
    options = ["--constraint-backend", backend, "--generated-steps", str(steps)]
    monkeypatch.setattr(sys, "argv", _cli_args(tmp_path) + options)
    with pytest.raises(SystemExit) as exc:
        example.parse_args()
    assert exc.value.code == 2
    assert "requires --generated-steps 3" in capsys.readouterr().err


@pytest.mark.parametrize("with_catalog", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize("fallback_after_warmup", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "widths,graph_widths,candidate_width,expected_config_candidates,expected_candidate_widths",
    [
        ([8, 4, 2], [4, 8], None, [8, 8, 8], [8, 4, 2]),
        ([2, 4, 8], [2, 4], None, [8, 8, 8], [2, 4, 8]),
        ([8, 4, 2], [4, 8], 4, [8, 4, 4], [8, 4, 2]),
        ([2, 4, 8], [2, 4], 8, [8, 8, 8], [2, 4, 8]),
    ],
)
def test_dynamic_beam_benchmark_wires_graphs_and_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    widths: list[int],
    graph_widths: list[int],
    candidate_width: int | None,
    expected_config_candidates: list[int],
    expected_candidate_widths: list[int],
    with_catalog: bool,
    fallback_after_warmup: bool,
) -> None:
    output_path = tmp_path / "benchmark.json"
    cli_args = _cli_args(tmp_path)
    if with_catalog:
        (tmp_path / "prompt.txt").write_text("A custom prompt.", encoding="utf-8")
        (tmp_path / "catalog.json").write_text("[]", encoding="utf-8")
    else:
        index = cli_args.index("--catalog")
        del cli_args[index : index + 2]
        index = cli_args.index("--prompt")
        del cli_args[index : index + 2]
    options = [
        "--dynamic-beam-widths",
        ",".join(str(width) for width in widths),
        "--result-width",
        "2",
        "--batch-size",
        "2",
        "--repeat",
        "1",
        "--warmup-runs",
        "1",
        "--output-json",
        str(output_path),
    ]
    if candidate_width is not None:
        options.extend(["--candidate-width", str(candidate_width)])
    monkeypatch.setattr(sys, "argv", ["benchmark", *cli_args[1:], *options])
    engine_kwargs: dict[str, Any] = {}
    params_kwargs: dict[str, Any] = {}
    sequence = SimpleNamespace(
        tokens=[1, 2, 3, 4, 5], cum_logprob=-1.0, finish_reason="length", stop_reason=None
    )
    outputs = [SimpleNamespace(sequences=[sequence, sequence]) for _ in range(2)]
    graph_shapes = [[2, width] for width in graph_widths]
    full_dispatches = 0
    calls = 0

    def beam_search(prompts: list[Any], params: Any, *, output_mode: str) -> list[Any]:
        nonlocal calls, full_dispatches
        calls += 1
        if calls == 1 or not fallback_after_warmup:
            full_dispatches += 2
        assert output_mode == "full"
        assert len(prompts) == 2
        assert params.dynamic_beam_widths == widths and params.result_width == 2
        return outputs

    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        if text == "\n":
            return [1]
        assert text == ("A custom prompt." if with_catalog else "Recommend the next video.")
        return [11, 12]

    llm = SimpleNamespace(
        get_tokenizer=lambda: SimpleNamespace(encode=encode, convert_ids_to_tokens=lambda ids: ids),
        beam_search=beam_search,
        collective_rpc=lambda name: [
            {
                "captured_shapes": graph_shapes,
                "full_dispatches": full_dispatches,
                "replays": {"TND": calls},
                "fallbacks": 2 * calls - full_dispatches,
            }
        ],
    )

    def make_llm(**kwargs: Any) -> Any:
        engine_kwargs.update(kwargs)
        return nullcontext(llm)

    def make_params(**kwargs: Any) -> Any:
        params_kwargs.update(kwargs)
        return SimpleNamespace(**kwargs)

    modules: dict[str, dict[str, Any]] = {
        "vllm.inputs": {"tokens_input": lambda ids, **kw: dict(prompt_token_ids=ids, **kw)},
        "vllm_gr.entrypoints.gr": {"GRLLM": make_llm},
        "vllm_gr.sampling_params": {"BeamSearchParams": make_params},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    artifact_builds = []

    def build_single_trie_artifact(*paths: Path) -> tuple[str, str]:
        artifact_builds.append(paths)
        return "artifact", "tokenizer"

    monkeypatch.setitem(
        sys.modules,
        "vllm_gr.constraints.artifact_builder",
        SimpleNamespace(build_single_trie_artifact=build_single_trie_artifact),
    )

    monkeypatch.setattr(
        "examples.offline_inference.beam_search._beam_runner.prepare_prompt_token_ids",
        lambda args: [11, 12],
    )
    if fallback_after_warmup:
        with pytest.raises(RuntimeError, match="expected 2 FULL dispatches, observed 0"):
            benchmark_module.main()
        assert calls == 2
        return
    benchmark_module.main()

    assert params_kwargs["beam_width"] == 8
    assert params_kwargs["dynamic_beam_widths"] == widths
    assert params_kwargs["result_width"] == 2
    assert "compilation_config" not in engine_kwargs
    config = engine_kwargs["gr"]
    assert config["beam_width"] == [8, 8, 8]
    assert config["candidate_width"] == expected_config_candidates
    assert config["beam_graph_enabled"] is True
    assert config["decode_graph_widths"] == graph_widths
    assert config["decode_graph_batch_size"] == 2
    assert config["beam_batch_sizes"] == [1, 2]
    report = json.loads(output_path.read_text())
    assert config["constraint_mode"] == ("table" if with_catalog else "none")
    if with_catalog:
        assert config["constraint_table"]["backend"] == "platform"
        assert len(artifact_builds) == 1
        model_path, catalog_path, artifact_path = artifact_builds[0]
        assert (model_path, catalog_path) == (tmp_path, tmp_path / "catalog.json")
        assert artifact_path.name == "constraint_table.safetensors"
        assert report["catalog"] == str(tmp_path / "catalog.json")
        assert report["prompt"] == str(tmp_path / "prompt.txt")
    else:
        assert not artifact_builds
        assert config["constraint_table"] is None
        assert report["catalog"] is None
        assert report["prompt"] is None
    assert report["dynamic_beam_widths"] == widths and report["result_width"] == 2
    assert report["candidate_width"] == candidate_width
    assert report["candidate_widths"] == expected_candidate_widths
    assert report["prefill_graph_enabled"] is True
    assert report["runs"][0]["returned_beams"] == 4
    graph = report["npu_beam_graph"]
    assert graph["measured"]["full_dispatches"] == 2
    assert graph["measured"]["expected_full_dispatches"] == 2
    assert graph["measured"]["TND"] == 1
    assert graph["measured"]["fallbacks"] == 0
    assert graph["full_dispatches"] == 4
    assert graph["captured_shapes"] == graph_shapes


@pytest.mark.parametrize(  # type: ignore[misc]
    "steps,captured,dispatches",
    [
        (1, True, 0),
        (1, False, 0),
        (2, True, 1),
        (3, True, 2),
        (2, True, 0),
        (2, False, 1),
    ],
)
def test_npu_graph_example_reports_stats_without_failing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    steps: int,
    captured: bool,
    dispatches: int,
) -> None:
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "example",
            "--model",
            str(tmp_path),
            "--catalog",
            str(tmp_path / "catalog.json"),
            "--prompt",
            str(tmp_path / "prompt.txt"),
            "--constraint-backend",
            "npu",
            "--batch-size",
            "2",
        ],
    )
    args = example.parse_args()
    # Test replay accounting with synthetic outputs independently of SID CLI admission.
    args.generated_steps = steps
    sequence = SimpleNamespace(
        tokens=[1, 2, 3, 4, 5], cum_logprob=-1.0, finish_reason="length", stop_reason=None
    )
    outputs = [SimpleNamespace(sequences=[sequence]) for _ in range(args.batch_size)]
    stats = {"captured_shapes": [[2, 128]] if captured else [], "full_dispatches": dispatches}
    llm = SimpleNamespace(
        get_tokenizer=lambda: SimpleNamespace(convert_ids_to_tokens=lambda ids: ids),
        beam_search=lambda prompts, params, *, output_mode: outputs,
        collective_rpc=lambda name: [stats],
    )
    engine_kwargs: dict[str, Any] = {}

    def make_llm(**kwargs: Any) -> Any:
        engine_kwargs.update(kwargs)
        return nullcontext(llm)

    modules: dict[str, dict[str, Any]] = {
        "vllm.inputs": {"tokens_input": lambda ids, **kw: dict(prompt_token_ids=ids, **kw)},
        "vllm_gr.entrypoints.gr": {"GRLLM": make_llm},
        "vllm_gr.sampling_params": {"BeamSearchParams": lambda **kw: SimpleNamespace(**kw)},
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(
        sys.modules,
        "vllm_gr.constraints.artifact_builder",
        SimpleNamespace(build_single_trie_artifact=lambda *args: ("artifact", "tokenizer")),
    )
    monkeypatch.setattr(
        "examples.offline_inference.beam_search._beam_runner.prepare_prompt_token_ids",
        lambda args: [11, 12],
    )
    example.run(args, tmp_path / "unused.safetensors")
    output = capsys.readouterr().out
    assert engine_kwargs["gr"]["beam_batch_sizes"] == [1, 2]
    assert engine_kwargs["gr"]["decode_graph_batch_size"] == 2
    assert '"npu_beam_graph"' in output
    assert "request=0 returned_beams=1" in output and "request=1 returned_beams=1" in output


@pytest.mark.parametrize(  # type: ignore[misc]
    "steps,captured,dispatches,fallback_counters,fails",
    [
        (1, True, 0, (1, None), False),
        (1, False, 0, (None, 1), False),
        (1, False, 0, (1, 1), False),
        (2, True, 1, (1, 1), False),
        (3, True, 2, (1, 1), False),
        (3, True, 2, (1, 2), True),
        (3, True, 2, (1, None), True),
        (3, True, 2, (None, 1), True),
        (3, True, 1, (1, 1), True),
        (3, True, 3, (1, 1), True),
        (2, True, 0, (1, 1), True),
        (2, False, 1, (1, 1), True),
    ],
)
def test_npu_benchmark_requires_measured_replay_for_decode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    steps: int,
    captured: bool,
    dispatches: int,
    fallback_counters: tuple[int | None, int | None],
    fails: bool,
) -> None:
    (tmp_path / "prompt.txt").write_text("Recommend the next video.", encoding="utf-8")
    (tmp_path / "catalog.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--model",
            str(tmp_path),
            "--catalog",
            str(tmp_path / "catalog.json"),
            "--prompt",
            str(tmp_path / "prompt.txt"),
            "--constraint-backend",
            "npu",
            "--batch-size",
            "2",
            "--beam-width",
            "8",
            "--repeat",
            "1",
            "--warmup-runs",
            "0",
        ],
    )
    args = common.prepare_args(mode="benchmark")
    args.generated_steps = steps
    stats: dict[str, Any] = {
        "captured_shapes": [[2, 8]] if captured else [],
        "full_dispatches": dispatches,
    }
    baseline = {**stats, "full_dispatches": 0}
    before, after = fallback_counters
    if before is not None:
        baseline["fallbacks"] = before
    if after is not None:
        stats["fallbacks"] = after
    snapshots = iter([baseline, stats])
    sequence = SimpleNamespace(
        tokens=[1, 2, 3, 4, 5], cum_logprob=-1.0, finish_reason="length", stop_reason=None
    )
    outputs = [SimpleNamespace(sequences=[sequence]) for _ in range(args.batch_size)]
    llm = SimpleNamespace(
        beam_search=lambda prompts, params, *, output_mode: outputs,
        collective_rpc=lambda name: [next(snapshots)],
    )
    prompts = [
        {"prompt_token_ids": [11, 12], "cache_salt": f"row-{index}"}
        for index in range(args.batch_size)
    ]
    if fails:
        with pytest.raises(RuntimeError) as exc:
            benchmark_module.benchmark_batches(llm, args, prompts, None)
        if None in fallback_counters:
            assert "fallback counter missing" in str(exc.value)
        elif before != after:
            assert "fallback count changed by +1 over 1 measured run(s)" in str(exc.value)
        elif captured:
            expected = steps - 1
            assert str(exc.value) == (
                "NPU Beam Decode replay mismatch over 1 measured run(s): "
                f"expected {expected} FULL dispatches, observed {dispatches} "
                f"(delta {dispatches - expected:+d})"
            )
        else:
            assert str(exc.value) == "NPU Beam Decode graph missing captured shapes: [(2, 8)]"
    else:
        measured_outputs, report = benchmark_module.benchmark_batches(llm, args, prompts, None)
        assert measured_outputs == outputs
        graph = report["npu_beam_graph"]
        assert graph["measured"]["fallbacks"] == (None if None in fallback_counters else 0)
        assert '"npu_beam_graph"' in capsys.readouterr().out


@pytest.mark.parametrize("length", [2, 1100])  # type: ignore[misc]
def test_quickstart_submits_prompt_at_natural_length(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    length: int,
) -> None:
    prompt = tmp_path / "prompt.txt"
    text = "A custom prompt."
    prompt.write_text(text, encoding="utf-8")
    tokens = list(range(length))
    submitted: list[list[int]] = []

    def encode(value: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        assert value in (text, "\n")
        return tokens if value == text else [42]

    def beam_search(prompts: list[dict[str, Any]], *args: Any, **kwargs: Any) -> list[Any]:
        submitted.extend(prompt["prompt_token_ids"] for prompt in prompts)
        return [SimpleNamespace(sequences=[])]

    tokenizer = SimpleNamespace(encode=encode)
    stats = {"captured_widths": [128], "full_dispatches": 1}
    llm = SimpleNamespace(
        get_tokenizer=lambda: tokenizer,
        beam_search=beam_search,
        collective_rpc=lambda name: [stats],
    )
    engine_calls: list[dict[str, Any]] = []

    def make_llm(**kwargs: Any) -> Any:
        engine_calls.append(kwargs)
        return nullcontext(llm)

    modules: dict[str, dict[str, Any]] = {
        "transformers": {
            "AutoTokenizer": SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
        },
        "vllm.inputs": {"tokens_input": lambda ids, **kw: dict(prompt_token_ids=ids, **kw)},
        "vllm_gr.entrypoints.gr": {"GRLLM": make_llm},
        "vllm_gr.sampling_params": {"BeamSearchParams": SimpleNamespace},
        "vllm_gr.constraints.artifact_builder": {
            "build_single_trie_artifact": lambda *args: ("artifact", "tokenizer")
        },
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    import examples.offline_inference.beam_search.quickstart as quickstart

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quickstart",
            "--model",
            str(tmp_path),
            "--prompt",
            str(prompt),
            "--enforce-eager",
            "--stats",
        ],
    )
    quickstart.main()
    monkeypatch.setattr(sys, "argv", ["example", "--model", str(tmp_path), "--prompt", str(prompt)])
    example.main()

    assert submitted[0] == tokens
    assert submitted[1] == ([42] * max(0, 1023 - length) + tokens[-1023:])
    assert engine_calls[0]["enforce_eager"] is True
    assert engine_calls[0]["gr"]["beam_graph_enabled"] is False
    assert engine_calls[1]["enforce_eager"] is False
    assert engine_calls[1]["gr"]["beam_graph_enabled"] is True
    assert '"beam_graph"' in capsys.readouterr().out


def test_offline_profile_lifecycle_wraps_only_profile_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[Any] = []
    prompts = [{"prompt_token_ids": [11, 12], "cache_salt": "row-0"}]
    outputs = [SimpleNamespace(sequences=[])]

    def beam_search(llm: Any, submitted: list[Any], params: Any) -> list[Any]:
        events.append(("beam", submitted[0]["cache_salt"]))
        return outputs

    def stats_rpc(name: str) -> list[dict[str, Any]]:
        events.append(("stats", name))
        return [{"captured_shapes": [], "full_dispatches": 0}]

    llm = SimpleNamespace(
        start_profile=lambda name: events.append(("start", name)),
        stop_profile=lambda: events.append("stop"),
        collective_rpc=stats_rpc,
    )
    args = SimpleNamespace(
        profile_dir=tmp_path / "profile",
        profile_warmup_runs=2,
        profile_runs=3,
        enforce_eager=False,
        batch_size=2,
        beam_width=8,
        constraint_backend="npu",
    )
    monkeypatch.setattr(
        "examples.offline_inference.beam_search._beam_runner.beam_search", beam_search
    )

    assert example._execute_beam(llm, args, prompts, None) == outputs
    assert events == [
        ("beam", "row-0-profile-warmup-0"),
        ("beam", "row-0-profile-warmup-1"),
        ("start", "offline_beam_v1_graph_b2_w8"),
        ("beam", "row-0-profile-0"),
        ("beam", "row-0-profile-1"),
        ("beam", "row-0-profile-2"),
        "stop",
        ("stats", "get_gr_beam_graph_runtime_stats"),
    ]


def test_offline_profile_stops_when_profile_run_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[Any] = []
    prompts = [{"prompt_token_ids": [11, 12], "cache_salt": "row-0"}]
    calls = 0

    def beam_search(llm: Any, submitted: list[Any], params: Any) -> list[Any]:
        nonlocal calls
        calls += 1
        events.append(("beam", calls))
        if calls == 3:
            raise RuntimeError("profile run failed")
        return []

    llm = SimpleNamespace(
        start_profile=lambda name: events.append("start"),
        stop_profile=lambda: events.append("stop"),
        collective_rpc=lambda name: pytest.fail("stats must not be read after failure"),
    )
    args = SimpleNamespace(
        profile_dir=tmp_path / "profile",
        profile_warmup_runs=1,
        profile_runs=2,
        enforce_eager=False,
        batch_size=1,
        beam_width=8,
        constraint_backend="npu",
    )
    monkeypatch.setattr(
        "examples.offline_inference.beam_search._beam_runner.beam_search", beam_search
    )

    with pytest.raises(RuntimeError, match="profile run failed"):
        example._execute_beam(llm, args, prompts, None)
    assert events[-1] == "stop"


pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
