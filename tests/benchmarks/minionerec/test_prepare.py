# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import hashlib
import json
import shutil
import types
from pathlib import Path

import pytest

from benchmarks.minionerec import prepare, upstream
from benchmarks.minionerec.prompts import INSTRUCTION, user_prompt

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

CATEGORY = "Office_Products"
VOCAB = {"<a_1>": 10, "<b_2>": 11, "<c_3>": 12, "<a_4>": 20, "<b_5>": 21, "<c_6>": 22}
INFO = "<a_1><b_2><c_3>\tFirst\t7\n<a_4><b_5><c_6>\tSecond\t8\n"
CSV = (
    "user_id,history_item_sid,item_sid\n"
    "u1,\"['<a_1><b_2><c_3>']\",<a_4><b_5><c_6>\n"
    "u2,\"['<a_4><b_5><c_6>', '<a_1><b_2><c_3>']\",<a_1><b_2><c_3>\n"
)


class FakeTokenizer:
    bos_token_id, eos_token_id, unk_token_id = 1, 2, 0

    def convert_tokens_to_ids(self, token: str) -> int:
        return VOCAB.get(token, 0)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if text in VOCAB:
            return [VOCAB[text]]
        return [1, len(text), 2] if add_special_tokens else [len(text)]


@pytest.fixture  # type: ignore[misc]
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    mr, hf = tmp_path / "MiniOneRec", tmp_path / "hf"
    upstream.info_path(mr, CATEGORY).parent.mkdir(parents=True)
    upstream.info_path(mr, CATEGORY).write_text(INFO, encoding="utf-8")
    upstream.eval_csv_path(mr, CATEGORY).parent.mkdir(parents=True)
    upstream.eval_csv_path(mr, CATEGORY).write_text(CSV, encoding="utf-8")
    ckpt = upstream.checkpoint_dir(hf, CATEGORY)
    ckpt.mkdir(parents=True)
    (ckpt / "config.json").write_text('{"use_cache": null, "x": 1}', encoding="utf-8")
    (ckpt / "model.safetensors").write_bytes(b"weights")

    def fake_build(
        *, triples_path: Path, model: str, revision: None, output_path: Path
    ) -> tuple[str, str, int]:
        Path(output_path).write_bytes(b"table")
        return "sha256:art", "sha256:tok", 100

    monkeypatch.setattr(upstream, "check_checkout", lambda _: None)
    monkeypatch.setitem(upstream.WEIGHTS_SHA256, CATEGORY, hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setattr(
        prepare, "AutoTokenizer", types.SimpleNamespace(from_pretrained=lambda _: FakeTokenizer())
    )
    monkeypatch.setattr(prepare, "build_constraint_table", fake_build)
    return {"mr": mr, "hf": hf, "ckpt": ckpt, "work": tmp_path / "work"}


def run(s: dict[str, Path]) -> int:
    return int(
        prepare.main(
            ["--minionerec-dir", str(s["mr"]), "--hf-dir", str(s["hf"]), "--category", CATEGORY]
            + ["--work", str(s["work"])]
        )
    )


def test_prepare_writes_the_work_folder(setup: dict[str, Path]) -> None:
    assert run(setup) == 0
    work = setup["work"]
    assert (work / "model" / "model.safetensors").readlink() == setup["ckpt"] / "model.safetensors"
    assert not (work / "model" / "config.json").is_symlink()
    assert json.loads((work / "model" / "config.json").read_text()) == {"use_cache": True, "x": 1}
    assert (setup["ckpt"] / "config.json").read_text() == '{"use_cache": null, "x": 1}'
    assert (work / "constraint_table.safetensors").read_bytes() == b"table"
    assert json.loads((work / "catalog" / "catalog.json").read_text()) == [
        ["<a_1>", "<b_2>", "<c_3>"],
        ["<a_4>", "<b_5>", "<c_6>"],
    ]

    first = [1, len(INSTRUCTION), len(user_prompt(["<a_1><b_2><c_3>"]))]
    prompts = json.loads((work / "prompts.json").read_text())
    assert prompts["category"] == CATEGORY
    assert [r["row"] for r in prompts["rows"]] == [0, 1]
    assert prompts["rows"][0] == {"row": 0, "prompt_ids": first, "target": "<a_4><b_5><c_6>"}
    assert prompts["rows"][1]["target"] == "<a_1><b_2><c_3>"

    record = json.loads((work / "prepare.json").read_text())
    assert record["rows"] == 2
    assert record["window"] == [10, 22]
    assert record["use_cache_patched"] is True
    assert record["minionerec_commit"] == upstream.MINIONEREC_COMMIT
    assert record["hf_revision"] == upstream.HF_REVISION
    assert record["catalog"]["items"] == 2
    prompts_digest = "sha256:" + hashlib.sha256((work / "prompts.json").read_bytes()).hexdigest()
    assert record["digests"] == {
        "artifact": "sha256:art",
        "config": "sha256:" + upstream.file_sha256(work / "model" / "config.json"),
        "tokenizer": "sha256:tok",
        "prompts": prompts_digest,
        "weights": "sha256:" + hashlib.sha256(b"weights").hexdigest(),
    }


@pytest.mark.parametrize("change", ["hidden_act", "missing_digest"])  # type: ignore[misc]
def test_reject_changed_model_config(setup: dict[str, Path], change: str) -> None:
    from benchmarks.minionerec.run import check_model

    (setup["ckpt"] / "config.json").write_text('{"use_cache": null, "hidden_act": "silu"}')
    assert run(setup) == 0
    work = setup["work"]
    prepared = json.loads((work / "prepare.json").read_bytes())
    model = work / "model"
    check_model(model, prepared)

    if change == "hidden_act":
        config = model / "config.json"
        data = json.loads(config.read_bytes())
        data["hidden_act"] = "gelu"
        config.write_text(json.dumps(data))
    else:
        del prepared["digests"]["config"]
    with pytest.raises(SystemExit, match="config.json"):
        check_model(model, prepared)


def test_prepare_can_rerun_into_the_same_work_folder(setup: dict[str, Path]) -> None:
    assert run(setup) == 0
    assert run(setup) == 0


@pytest.mark.parametrize(  # type: ignore[misc]
    "model_is", ["Office_ckpt", "Industrial_ckpt", "empty", "other files", "other links"]
)
def test_prepare_refuses_a_model_folder_it_did_not_write(
    setup: dict[str, Path], model_is: str
) -> None:
    """``work/model`` links to a folder, or holds another checkpoint's files or links to them."""
    other, model = setup["hf"] / "Industrial_ckpt", setup["work"] / "model"
    shutil.copytree(setup["ckpt"], other)
    (other / "model.safetensors").write_bytes(b"other weights")
    (setup["hf"] / "empty").mkdir()
    if model_is == "other files":
        shutil.copytree(other, model)
    elif model_is == "other links":
        prepare.link_checkpoint(other, model)
    else:
        setup["work"].mkdir()
        model.symlink_to(setup["hf"] / model_is)

    def contents() -> list[dict[str, bytes]]:
        return [
            {p.name: p.read_bytes() for p in d.iterdir()} for d in (setup["ckpt"], other, model)
        ]

    before = contents()
    with pytest.raises(SystemExit, match="did not write"):
        run(setup)
    assert contents() == before


def test_config_that_already_sets_use_cache_is_copied_unchanged(setup: dict[str, Path]) -> None:
    (setup["ckpt"] / "config.json").write_text('{"use_cache":false}', encoding="utf-8")
    run(setup)
    assert (setup["work"] / "model" / "config.json").read_text() == '{"use_cache":false}'
    assert json.loads((setup["work"] / "prepare.json").read_text())["use_cache_patched"] is False


def test_prepare_refuses_weights_other_than_the_pin(setup: dict[str, Path]) -> None:
    (setup["ckpt"] / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="not the pinned"):
        run(setup)


def test_check_sid_tokens_returns_the_id_window() -> None:
    assert prepare.check_sid_tokens(FakeTokenizer(), [["<a_1>", "<b_2>", "<c_3>"]]) == (10, 12)


def test_check_sid_tokens_rejects_unknown_token() -> None:
    with pytest.raises(ValueError, match="<a_9>"):
        prepare.check_sid_tokens(FakeTokenizer(), [["<a_9>", "<b_2>", "<c_3>"]])


def test_check_sid_tokens_rejects_split_token() -> None:
    class Splitting(FakeTokenizer):
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [5, 6]

    with pytest.raises(ValueError, match="not a single token"):
        prepare.check_sid_tokens(Splitting(), [["<a_1>", "<b_2>", "<c_3>"]])


def test_work_model_exposes_only_the_checked_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "Office_ckpt"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"use_cache": null}')
    (checkpoint / "model.safetensors").write_bytes(b"pinned")
    pinned = hashlib.sha256(b"pinned").hexdigest()
    monkeypatch.setitem(upstream.WEIGHTS_SHA256, "Office_Products", pinned)

    shard = "model-00001-of-00001.safetensors"
    (checkpoint / shard).write_bytes(b"old")
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"embed.weight": shard}})
    )
    model = tmp_path / "work" / "model"
    assert prepare.check_weights(checkpoint, "Office_Products") == pinned
    prepare.link_checkpoint(checkpoint, model)

    assert not (model / "model.safetensors.index.json").exists()
    assert not (model / shard).exists()
    assert upstream.file_sha256(model / "model.safetensors") == pinned


@pytest.mark.parametrize("case", ["changed_weights", "old_index"])  # type: ignore[misc]
def test_rerun_checks_model_before_startup(
    setup: dict[str, Path], monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    from benchmarks.minionerec import run as runner
    from tests.benchmarks.minionerec.test_run import install_fakes

    assert run(setup) == 0
    src, work = setup["ckpt"], setup["work"]
    if case == "changed_weights":
        (src / "model.safetensors").write_bytes(b"other weights")
    else:
        shard = "model-00001-of-00001.safetensors"
        index = "model.safetensors.index.json"
        (src / shard).write_bytes(b"old weights")
        (src / index).write_text(json.dumps({"weight_map": {"embed.weight": shard}}))
        for name in (index, shard):
            (work / "model" / name).symlink_to(src / name)

    engine = install_fakes(monkeypatch)
    with pytest.raises((SystemExit, ValueError)):
        runner.main(["--work", str(work), "--out-dir", str(work / "out")])
    assert not engine.instances
