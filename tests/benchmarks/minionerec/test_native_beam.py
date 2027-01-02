# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from vllm.sampling_params import BeamSearchParams

from benchmarks.minionerec import native_beam, run, upstream
from tests.benchmarks.minionerec.test_run import TARGET, WEIGHTS_SHA256, make_work

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

REPO_ROOT = Path(__file__).resolve().parents[3]
VOCAB = {10: "<a_1>", 11: "<b_2>", 12: "<c_3>", 13: "Amazon", 14: "Basics", 15: "\n"}


class FakeTokenizer:
    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [VOCAB[i] for i in ids]


class FakeLLM:
    """Stands in for ``vllm.LLM``: every prompt gets 50 beams, the target first."""

    instances: list["FakeLLM"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.vllm_plugins = os.environ.get("VLLM_PLUGINS")
        self.calls: list[list[str]] = []
        self.params: list[Any] = []
        FakeLLM.instances.append(self)

    def beam_search(self, prompts: list[dict[str, Any]], params: Any) -> list[SimpleNamespace]:
        self.calls.append([p["cache_salt"] for p in prompts])
        self.params.append(params)
        tails = [[10, 11, 12]] + [[13, 14, 15]] * 49
        return [
            SimpleNamespace(
                sequences=[
                    SimpleNamespace(tokens=list(p["prompt_token_ids"]) + t, cum_logprob=-float(i))
                    for i, t in enumerate(tails)
                ]
            )
            for p in prompts
        ]


def fake_gpu_name(device: int) -> str:
    assert FakeLLM.instances, "CUDA initialised before the engine started"
    return "NVIDIA L4"


def install_fakes(monkeypatch: pytest.MonkeyPatch) -> type[FakeLLM]:
    FakeLLM.instances = []
    monkeypatch.setitem(upstream.WEIGHTS_SHA256, "Office_Products", WEIGHTS_SHA256)
    monkeypatch.setenv("VLLM_PLUGINS", "unchanged")  # restored after the test
    monkeypatch.setattr(native_beam, "vllm_gr_modules", lambda: [])  # pytest has loaded vllm_gr
    monkeypatch.setattr("vllm.LLM", FakeLLM)
    monkeypatch.setattr("torch.cuda.get_device_name", fake_gpu_name)
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda *_, **__: FakeTokenizer()
    )
    return FakeLLM


def test_beam_settings_match_run_py() -> None:
    params = BeamSearchParams(**native_beam.BEAM_SEARCH_PARAMS)
    ours = run.beam_params()
    for field in ("beam_width", "max_tokens", "ignore_eos", "temperature", "length_penalty"):
        assert getattr(params, field) == getattr(ours, field), field
    assert params.include_stop_str_in_output is ours.include_stop_str_in_output is True


def test_engine_kwargs_have_room_for_beam_search_logprobs() -> None:
    kw = native_beam.engine_kwargs(Path("/w/model"), max_model_len=1024, gpu_memory_utilization=0.8)
    assert kw == {"model": "/w/model", "max_model_len": 1024, "enable_prefix_caching": True,
        "max_logprobs": 100, "gpu_memory_utilization": 0.8, "seed": 0}  # fmt: skip


def test_main_runs_salted_chunks_and_writes_run_py_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_vllm = install_fakes(monkeypatch)
    work, out = make_work(tmp_path, 5), tmp_path / "out"
    argv = ["--work", str(work), "--out-dir", str(out), "--concurrency", "2"]
    assert native_beam.main(argv) == 0
    (llm,) = fake_vllm.instances
    assert llm.vllm_plugins == ""  # set before vLLM starts, so it loads no plugin
    assert llm.calls == [["warmup0"], ["row0", "row1"], ["row2", "row3"], ["row4"]]
    assert all(isinstance(p, BeamSearchParams) for p in llm.params)
    assert llm.kwargs["model"] == str(work / "model") and llm.kwargs["max_logprobs"] == 100
    records = json.loads((out / "predictions.json").read_text())
    assert [r["row"] for r in records] == [0, 1, 2, 3, 4]
    assert list(records[0]) == ["row", "output", "predict", "ids", "scores", "invalid", "unique",
        "reordered"]  # fmt: skip
    assert records[0]["predict"][:2] == [TARGET, "AmazonBasics\n"]
    assert (records[0]["invalid"], records[0]["unique"]) == (49, 2)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["runner"] == "benchmarks.minionerec.native_beam"
    assert (meta["category"], meta["rows"], meta["concurrency"]) == ("Office_Products", 5, 2)
    assert meta["beam_search_params"] == native_beam.BEAM_SEARCH_PARAMS
    assert meta["engine_kwargs"] == llm.kwargs and len(meta["chunk_s"]) == 3
    assert meta["gpu"]["name"] == "NVIDIA L4"  # read once the engine had started


def test_main_limit_and_argument_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vllm = install_fakes(monkeypatch)
    work, out = make_work(tmp_path, 5), tmp_path / "out"
    for bad in (["--limit", "0"], ["--concurrency", "0"]):
        with pytest.raises(SystemExit):
            native_beam.main(["--work", str(work), "--out-dir", str(out), *bad])
    with pytest.raises(SystemExit, match="max-model-len"):
        native_beam.main(["--work", str(work), "--out-dir", str(out), "--max-model-len", "4"])
    assert not fake_vllm.instances
    native_beam.main(["--work", str(work), "--out-dir", str(out), "--limit", "3"])
    (llm,) = fake_vllm.instances
    assert llm.calls == [["warmup0"], ["row0", "row1", "row2"]]
    assert len(json.loads((out / "predictions.json").read_text())) == 3


def test_main_refuses_changed_inputs_before_the_engine_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_vllm = install_fakes(monkeypatch)
    work = make_work(tmp_path, 2)
    # The change is in the second row and --limit reads the first: the whole file counts.
    argv = ["--work", str(work), "--out-dir", str(tmp_path / "out"), "--limit", "1"]
    prompts, manifest = work / "prompts.json", work / "prepare.json"
    original, prepared = prompts.read_text(), json.loads(manifest.read_text())

    document = json.loads(original)
    document["rows"][1]["prompt_ids"][0] = 9
    prompts.write_text(json.dumps(document))
    with pytest.raises(SystemExit, match="prompts.json digest .* does not match prepare.json"):
        native_beam.main(argv)

    document = json.loads(original)
    document["rows"][1]["row"] = 999
    prompts.write_text(json.dumps(document))
    prepared["digests"]["prompts"] = "sha256:" + upstream.file_sha256(prompts)
    manifest.write_text(json.dumps(prepared))
    with pytest.raises(SystemExit, match="entry 1 has row 999, expected 1"):
        native_beam.main(argv)

    (work / "model" / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="model.safetensors digest .* does not match"):
        native_beam.main(argv)
    assert not fake_vllm.instances


def test_main_stops_when_vllm_gr_was_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_vllm = install_fakes(monkeypatch)
    monkeypatch.setattr(native_beam, "vllm_gr_modules", lambda: ["vllm_gr.plugin"])
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="vLLM-GR was loaded"):
        native_beam.main(["--work", str(make_work(tmp_path, 1)), "--out-dir", str(out)])
    (llm,) = fake_vllm.instances
    assert not llm.calls and not (out / "predictions.json").exists()


def test_importing_native_beam_loads_neither_vllm_nor_vllm_gr() -> None:
    # main() sets VLLM_PLUGINS before vLLM loads, and nothing of vLLM-GR runs here.
    code = (
        "import sys, benchmarks.minionerec.native_beam\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('vllm', 'vllm_gr'))\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)
