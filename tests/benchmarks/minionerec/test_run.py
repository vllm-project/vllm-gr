# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from benchmarks.minionerec import common, run, upstream
from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
from vllm_gr.sampling_params import BeamSearchParams

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

VOCAB = {10: "<a_1>", 11: "<b_2>", 12: "<c_3>", 13: "<a_9>", 14: "<b_9>", 15: "<c_9>"}
TARGET = "<a_1><b_2><c_3>"
OTHER = "<a_9><b_9><c_9>"
DIGESTS = {"artifact": "sha256:a", "tokenizer": "sha256:b", "prompts": "sha256:c"}
WEIGHTS = b"weights"
WEIGHTS_SHA256 = hashlib.sha256(WEIGHTS).hexdigest()


@pytest.fixture(autouse=True)  # type: ignore[misc]
def pin_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(upstream.WEIGHTS_SHA256, "Office_Products", WEIGHTS_SHA256)


class FakeTokenizer:
    def get_vocab(self) -> dict[str, int]:
        return {token: i for i, token in VOCAB.items()}

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [VOCAB[i] for i in ids]


class FakeEngine:
    """Stands in for ``GRLLM``: every prompt gets 50 beams, the target first."""

    instances: list["FakeEngine"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[list[str]] = []
        self.dispatches = 0
        FakeEngine.instances.append(self)

    def collective_rpc(self, method: str) -> list[dict[str, Any]]:
        assert method == "get_gr_beam_graph_runtime_stats"
        return [{"runner": "Fake", "full_dispatches": self.dispatches}]

    def __enter__(self) -> "FakeEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def beam_search(self, reqs: list[Any], params: Any, output_mode: str) -> list[SimpleNamespace]:
        assert output_mode == "full" and params.max_tokens == 3
        self.calls.append([r["cache_salt"] for r in reqs])
        self.dispatches += 2
        tails = [[10, 11, 12]] + [[13, 14, 15]] * 49
        return [
            SimpleNamespace(
                sequences=[
                    SimpleNamespace(tokens=list(r["prompt_token_ids"]) + t, cum_logprob=-float(i))
                    for i, t in enumerate(tails)
                ]
            )
            for r in reqs
        ]


def make_work(tmp_path: Path, n_rows: int) -> Path:
    work = tmp_path / "work"
    (work / "catalog").mkdir(parents=True)
    (work / "model").mkdir(parents=True)
    (work / "model" / "config.json").write_text('{"use_cache": true}\n', encoding="utf-8")
    (work / "model" / "model.safetensors").write_bytes(WEIGHTS)
    rows = [{"row": i, "prompt_ids": [1] * (i + 2), "target": TARGET} for i in range(n_rows)]
    prompts = work / "prompts.json"
    prompts.write_text(json.dumps({"category": "Office_Products", "rows": rows}), encoding="utf-8")
    digests = {
        **DIGESTS,
        "config": "sha256:" + upstream.file_sha256(work / "model" / "config.json"),
        "tokenizer": compute_tokenizer_digest(FakeTokenizer()),
        "prompts": "sha256:" + hashlib.sha256(prompts.read_bytes()).hexdigest(),
        "weights": "sha256:" + WEIGHTS_SHA256,
    }
    (work / "prepare.json").write_text(
        json.dumps({"category": "Office_Products", "digests": digests}), encoding="utf-8"
    )
    (work / "catalog" / "catalog.json").write_text(
        json.dumps([["<a_1>", "<b_2>", "<c_3>"]]), encoding="utf-8"
    )
    return work


def install_fakes(monkeypatch: pytest.MonkeyPatch) -> type[FakeEngine]:
    FakeEngine.instances = []
    monkeypatch.setattr("vllm_gr.GRLLM", FakeEngine)
    monkeypatch.setattr("torch.cuda.get_device_name", lambda device: "NVIDIA L4")
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *_, **__: FakeTokenizer()
    )
    return FakeEngine


def test_batch_sizes_are_full_batches_and_the_remainder() -> None:
    assert run.batch_sizes_for(4866, 8) == [2, 8]
    assert run.batch_sizes_for(4533, 8) == [5, 8]
    assert run.batch_sizes_for(200, 8) == [8]


def test_gr_config_follows_graph_mode_and_carries_the_table(tmp_path: Path) -> None:
    table = tmp_path / "t.safetensors"
    assert run.gr_config(table, DIGESTS, [8], enforce_eager=False)["beam_graph_enabled"] is True
    assert run.gr_config(table, DIGESTS, [2, 8], enforce_eager=True) == {
        "beam_graph_enabled": False, "beam_batch_sizes": [2, 8], "worker_decision": True,
        "beam_width": [50] * 3, "candidate_width": [50] * 3, "max_decode_steps": 3,
        "constraint_mode": "table", "constraint_table": {"path": str(table.resolve()),
        "format": "constraint_table_v1", "backend": "cuda", "max_top_k": 50,
        "digests": {"artifact": "sha256:a", "tokenizer": "sha256:b"}}}  # fmt: skip


def test_gr_config_without_the_table_changes_only_the_constraint(tmp_path: Path) -> None:
    table = tmp_path / "t.safetensors"
    with_table = run.gr_config(table, DIGESTS, [2, 8], enforce_eager=False)
    none = run.gr_config(table, DIGESTS, [2, 8], enforce_eager=False, constraint_mode="none")
    assert none.pop("constraint_mode") == "none" and "constraint_table" not in none
    del with_table["constraint_mode"], with_table["constraint_table"]
    assert none == with_table


def test_beam_params_run_exactly_three_unsentineled_steps() -> None:
    assert run.beam_params() == BeamSearchParams(beam_width=50, max_tokens=3, temperature=0.0,
        ignore_eos=True, include_stop_str_in_output=True, begin_token=None, end_token=None,
        length_penalty=0.0)  # fmt: skip


def test_engine_kwargs_size_the_batch_budget_from_the_longest_prompt() -> None:
    kw = run.engine_kwargs(
        Path("/w/model"), {"g": 1}, batch_size=8, longest_prompt=300,
        max_model_len=1024, gpu_memory_utilization=0.8, enforce_eager=False,
    )  # fmt: skip
    assert kw == {"model": "/w/model", "gr": {"g": 1}, "attention_config": {"backend": "CUSTOM"},
        "async_scheduling": True, "enable_prefix_caching": True, "enable_chunked_prefill": False,
        "max_model_len": 1024, "max_num_batched_tokens": 8 * 301, "max_num_seqs": 50,
        "max_logprobs": 50, "gpu_memory_utilization": 0.8, "enforce_eager": False,
        "seed": 0}  # fmt: skip


def test_row_record_reads_three_new_tokens() -> None:
    out = SimpleNamespace(
        sequences=[
            SimpleNamespace(tokens=[1, 2, *tail], cum_logprob=-float(i))
            for i, tail in enumerate([[10, 11, 12]] + [[13, 14, 15]] * 49)
        ]
    )
    rec = run.row_record(7, TARGET, [1, 2], out, FakeTokenizer(), {TARGET})
    assert list(rec) == [
        "row",
        "output",
        "predict",
        "ids",
        "scores",
        "invalid",
        "unique",
        "reordered",
    ]
    assert rec["output"] == TARGET + "\n" and rec["predict"][:2] == [TARGET, OTHER]
    assert rec["ids"][1] == [13, 14, 15] and rec["scores"][:2] == [-0.0, -1.0]
    assert (rec["invalid"], rec["unique"], rec["reordered"]) == (49, 2, False)
    with pytest.raises(RuntimeError, match="does not extend"):
        run.row_record(7, TARGET, [9, 9], out, FakeTokenizer(), set())


def test_main_warms_up_then_runs_row_ordered_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = install_fakes(monkeypatch)
    work, out = make_work(tmp_path, 5), tmp_path / "out"
    assert run.main(["--work", str(work), "--out-dir", str(out), "--batch-size", "2"]) == 0
    (llm,) = engine.instances
    assert llm.calls == [
        ["warmup0", "warmup1"], ["row0", "row1"], ["row2", "row3"], ["row4"],
    ]  # fmt: skip
    assert llm.kwargs["gr"]["beam_batch_sizes"] == [1, 2]
    assert llm.kwargs["model"] == str(work / "model")
    records = json.loads((out / "predictions.json").read_text())
    assert [r["row"] for r in records] == [0, 1, 2, 3, 4]
    assert records[0]["invalid"] == 49 and records[0]["unique"] == 2
    meta = json.loads((out / "run_meta.json").read_text())
    assert (meta["category"], meta["rows"], meta["batch_size"]) == ("Office_Products", 5, 2)
    assert meta["graph_mode"] == "graphs, replay observed" and len(meta["batch_ms"]) == 3
    assert meta["graph_replay"]["dispatch_deltas"] == {"full_dispatches": 6}
    assert meta["rows_reordered"] == 0
    assert meta["gr"] == llm.kwargs["gr"]


def test_main_limit_eager_and_prompt_length_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = install_fakes(monkeypatch)
    work, out = make_work(tmp_path, 5), tmp_path / "out"
    with pytest.raises(SystemExit, match="max-model-len"):
        run.main(["--work", str(work), "--out-dir", str(out), "--max-model-len", "4"])
    assert not engine.instances
    flags = ["--limit", "3", "--enforce-eager", "--batch-size", "2"]
    flags += ["--max-model-len", "8", "--gpu-memory-utilization", "0.5"]
    run.main(["--work", str(work), "--out-dir", str(out), *flags])
    (llm,) = engine.instances
    assert len(json.loads((out / "predictions.json").read_text())) == 3
    assert llm.kwargs["max_model_len"] == 8 and llm.kwargs["gpu_memory_utilization"] == 0.5
    assert llm.kwargs["max_num_batched_tokens"] == 2 * (4 + 1)  # longest of 3 rows is 4
    assert llm.kwargs["gr"]["beam_batch_sizes"] == [1, 2]
    assert llm.kwargs["gr"]["beam_graph_enabled"] is False and llm.kwargs["enforce_eager"] is True
    assert json.loads((out / "run_meta.json").read_text())["graph_mode"] == "eager"


def test_gpu_info_names_the_gpu_of_this_process(monkeypatch: pytest.MonkeyPatch) -> None:
    host = "NVIDIA A100-SXM4-40GB, 580.82.07\nNVIDIA L4, 580.82.07"  # nvidia-smi's order
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr("torch.cuda.get_device_name", lambda device: ["NVIDIA L4"][device])
    monkeypatch.setattr(common, "run_command", lambda c: host if "name" in str(c) else "580.82.07")
    assert common.gpu_info() == {
        "name": "NVIDIA L4", "driver": "580.82.07", "cuda_visible_devices": "1",
    }  # fmt: skip


def test_main_constraint_mode_none_runs_without_the_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = install_fakes(monkeypatch)
    work, out = make_work(tmp_path, 3), tmp_path / "out"
    with pytest.raises(SystemExit):
        run.main(["--work", str(work), "--out-dir", str(out), "--constraint-mode", "trie"])
    run.main(["--work", str(work), "--out-dir", str(out), "--constraint-mode", "none"])
    (llm,) = engine.instances
    assert llm.kwargs["gr"]["constraint_mode"] == "none"
    assert "constraint_table" not in llm.kwargs["gr"]
    assert llm.calls == [["warmup0", "warmup1", "warmup2"], ["row0", "row1", "row2"]]
    assert json.loads((out / "run_meta.json").read_text())["gr"] == llm.kwargs["gr"]
    assert json.loads((out / "predictions.json").read_text())[0]["invalid"] == 49


def test_row_record_ranks_beams_by_score_keeping_engine_order_on_ties() -> None:
    tails = [[13, 14, 15], [10, 11, 12], [13, 14, 15], [10, 11, 12]]
    scores = [-3.0, -1.0, -1.0, float("nan")]
    out = SimpleNamespace(
        sequences=[SimpleNamespace(tokens=[1, *t], cum_logprob=s) for t, s in zip(tails, scores)]
    )
    rec = run.row_record(0, TARGET, [1], out, FakeTokenizer(), {TARGET})
    assert rec["scores"][:3] == [-1.0, -1.0, -3.0] and rec["scores"][3] != rec["scores"][3]
    assert rec["predict"] == [TARGET, OTHER, OTHER, TARGET]
    assert rec["ids"][1] == [13, 14, 15]
    assert rec["reordered"] is True


def test_replay_evidence_labels_only_observed_dispatches() -> None:
    before = [{"runner": "R", "full_dispatches": 4, "gr_prefill_dispatches": {"replay:8": 1}}]
    after = [{"runner": "R", "full_dispatches": 10, "gr_prefill_dispatches": {"replay:8": 3}}]
    seen = run.replay_evidence(before, after, enforce_eager=False)
    assert seen["label"] == "graphs, replay observed"
    assert seen["dispatch_deltas"] == {"full_dispatches": 6, "gr_prefill_dispatches.replay:8": 2}
    assert run.replay_evidence(before, before, enforce_eager=False)["label"] == (
        "graphs enabled, replay not observed"
    )
    failed = run.replay_evidence("RuntimeError: no stats", after, enforce_eager=False)
    assert failed["label"] == "graphs enabled, replay not observed"
    assert failed["error"] == "RuntimeError: no stats" and failed["dispatch_deltas"] == {}
    assert run.replay_evidence(before, after, enforce_eager=True)["label"] == "eager"


def test_graph_counters_never_fail_a_run() -> None:
    class NoStats:
        def collective_rpc(self, method: str) -> list[dict[str, Any]]:
            raise RuntimeError("not supported")

    assert run.graph_counters(NoStats()) == "RuntimeError: not supported"


def test_reject_reordered_prompts_before_engine_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = install_fakes(monkeypatch)
    work = make_work(tmp_path, 2)
    prompts = work / "prompts.json"
    manifest = work / "prepare.json"
    meta = json.loads(manifest.read_bytes())
    meta["digests"]["prompts"] = "sha256:" + upstream.file_sha256(prompts)
    manifest.write_text(json.dumps(meta))

    document = json.loads(prompts.read_bytes())
    first, second = document["rows"]
    assert first["target"] == second["target"]
    assert first["prompt_ids"] != second["prompt_ids"]
    document["rows"].reverse()
    prompts.write_text(json.dumps(document))

    with pytest.raises((SystemExit, ValueError), match="(?i)prompt|row"):
        run.main(["--work", str(work), "--out-dir", str(tmp_path / "out")])
    assert not engine.instances


@pytest.mark.parametrize("bad_row", [1, False, "0", None, 0.0])  # type: ignore[misc]
def test_reject_inconsistent_row_ids_even_when_digest_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_row: Any
) -> None:
    engine = install_fakes(monkeypatch)
    work = make_work(tmp_path, 2)
    prompts = work / "prompts.json"
    manifest = work / "prepare.json"
    document = json.loads(prompts.read_bytes())
    if bad_row is None:
        del document["rows"][0]["row"]
    else:
        document["rows"][0]["row"] = bad_row
    prompts.write_text(json.dumps(document), encoding="utf-8")
    meta = json.loads(manifest.read_bytes())
    meta["digests"]["prompts"] = "sha256:" + upstream.file_sha256(prompts)
    manifest.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(SystemExit, match="entry 0 has row"):
        run.main(["--work", str(work), "--out-dir", str(tmp_path / "out"), "--limit", "1"])
    assert not engine.instances


def test_reject_unpinned_weights_even_when_manifest_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = install_fakes(monkeypatch)
    work = make_work(tmp_path, 2)
    other = b"unpinned"
    (work / "model" / "model.safetensors").write_bytes(other)
    manifest = work / "prepare.json"
    meta = json.loads(manifest.read_bytes())
    meta["digests"]["weights"] = "sha256:" + hashlib.sha256(other).hexdigest()
    manifest.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(SystemExit, match="not the pinned"):
        run.main(["--work", str(work), "--out-dir", str(tmp_path / "out")])
    assert not engine.instances


def test_reject_changed_tokenizer_before_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest

    engine = install_fakes(monkeypatch)
    work = make_work(tmp_path, 1)

    def get_vocab(self: FakeTokenizer) -> dict[str, int]:
        return {token: i for i, token in VOCAB.items()}

    monkeypatch.setattr(FakeTokenizer, "get_vocab", get_vocab, raising=False)
    manifest = work / "prepare.json"
    meta = json.loads(manifest.read_bytes())
    digest = compute_tokenizer_digest(FakeTokenizer())
    meta["digests"]["tokenizer"] = digest
    manifest.write_text(json.dumps(meta))

    a, b = VOCAB[10], VOCAB[13]
    monkeypatch.setitem(VOCAB, 10, b)
    monkeypatch.setitem(VOCAB, 13, a)
    assert compute_tokenizer_digest(FakeTokenizer()) != digest

    with pytest.raises((SystemExit, ValueError), match="(?i)tokenizer"):
        run.main(["--work", str(work), "--out-dir", str(tmp_path / "out")])
    assert not engine.instances
