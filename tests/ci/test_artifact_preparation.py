# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-def,no-any-return"
"""Host regressions for required inputs; no model runtime or network needed."""

from __future__ import annotations

import errno
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from tests.helpers import artifacts
from tests.helpers.artifacts import (
    ArtifactError,
    SnapshotSpec,
    ensure_dataset,
    ensure_derived,
    ensure_model,
    snapshot_spec,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.fixture(autouse=True)
def isolated_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VLLM_GR_TEST_CACHE", str(tmp_path / "default-cache"))
    for name in (
        "VLLM_GR_TEST_MODEL",
        "VLLM_GR_TEST_DATASET",
        "HF_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def model_spec() -> SnapshotSpec:
    return SnapshotSpec(
        "tiny",
        "tests/tiny",
        "a" * 40,
        "model",
        ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"),
    )


def _model(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (output / name).write_text("{}", "utf-8")
    import numpy as np
    from safetensors.numpy import save_file

    save_file({"weight": np.zeros(1)}, str(output / "model.safetensors"))


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[SnapshotSpec]:
    calls = []

    def download(spec: SnapshotSpec, output: Path) -> None:
        calls.append(spec)
        _model(output)

    monkeypatch.setattr(artifacts, "_download", download)
    return calls


def test_cold_warm_and_different_machine_caches(model_spec, downloads, tmp_path) -> None:
    first = ensure_model(model_spec, cache_dir=tmp_path / "machine-a")
    assert ensure_model(model_spec, cache_dir=tmp_path / "machine-a") == first
    second = ensure_model(model_spec, cache_dir=tmp_path / "machine-b")
    assert len(downloads) == 2
    assert first != second
    assert artifacts._files(first) == artifacts._files(second)
    manifest = json.loads((first / ".gr-artifact.json").read_text("utf-8"))
    assert manifest["input"]["revision"] == model_spec.revision


@pytest.mark.parametrize(
    "damage", ["missing", "empty", "changed", "bad-json", "manifest", "bad-files"]
)
def test_damaged_cache_is_rebuilt(model_spec, downloads, tmp_path, damage) -> None:
    path = ensure_model(model_spec, cache_dir=tmp_path)
    if damage == "missing":
        (path / "model.safetensors").unlink()
    elif damage == "empty":
        (path / "model.safetensors").write_bytes(b"")
    elif damage == "changed":
        (path / "model.safetensors").write_bytes(b"other weight bytes")
    elif damage == "bad-json":
        (path / "config.json").write_text("{", "utf-8")
    elif damage == "bad-files":
        manifest = path / ".gr-artifact.json"
        document = json.loads(manifest.read_text("utf-8"))
        document["files"] = {}
        manifest.write_text(json.dumps(document), "utf-8")
    else:
        (path / ".gr-artifact.json").unlink()
    assert ensure_model(model_spec, cache_dir=tmp_path) == path
    assert len(downloads) == 2


@pytest.mark.parametrize("error", [errno.EIO, errno.EACCES])
def test_manifest_read_error_preserves_verified_snapshot(
    model_spec, hub_cache, monkeypatch, error
) -> None:
    snapshot = hub_cache / "models--tests--tiny/snapshots" / model_spec.revision
    _model(snapshot)
    managed = ensure_model(model_spec)
    manifest = managed / ".gr-artifact.json"
    weight = managed / "model.safetensors"
    original, record = weight.read_bytes(), manifest.read_bytes()
    (snapshot / weight.name).write_bytes(original[:-1] + b"\x40")
    assert ensure_model(model_spec) == managed
    read_text = Path.read_text

    def fail_manifest_read(path, *args, **kwargs):
        if path == manifest:
            raise OSError(error, "manifest unavailable")
        return read_text(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", fail_manifest_read)
        with pytest.raises(OSError) as caught:
            ensure_model(model_spec)
        assert caught.value.errno == error
    assert manifest.read_bytes() == record
    assert (ensure_model(model_spec) / weight.name).read_bytes() == original


def test_revision_changes_cache_key(model_spec, downloads, tmp_path) -> None:
    first = ensure_model(model_spec, cache_dir=tmp_path)
    second = ensure_model(replace(model_spec, revision="b" * 40), cache_dir=tmp_path)
    assert first != second
    assert len(downloads) == 2


def test_explicit_local_override_is_validated_not_modified(model_spec, downloads, tmp_path) -> None:
    local = tmp_path / "manual-model"
    _model(local)
    before = artifacts._files(local)
    assert ensure_model(model_spec, local_override=local) == local.resolve()
    assert not downloads
    assert artifacts._files(local) == before
    assert not (local / ".gr-artifact.json").exists()
    (local / "tokenizer.json").unlink()
    with pytest.raises(ArtifactError, match="Missing or empty"):
        ensure_model(model_spec, local_override=local)
    assert not downloads
    with pytest.raises(ArtifactError, match="does not exist"):
        ensure_model(model_spec, local_override=tmp_path / "absent")


def test_local_checkpoint_can_use_an_alternative_weight_layout(
    model_spec, downloads, tmp_path
) -> None:
    local = tmp_path / "converted-model"
    _model(local)
    (local / "model.safetensors").rename(local / "pytorch_model.bin")
    assert ensure_model(model_spec, local_override=local) == local.resolve()
    assert not downloads


@pytest.mark.parametrize(
    "filename",
    [
        "training_args.bin",
        "optimizer.bin",
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
        "model-00001-of-00002.safetensors",
        "pytorch_model-00002-of-00002.bin",
    ],
)
def test_training_only_or_incomplete_weights_fail(model_spec, tmp_path, filename) -> None:
    _model(tmp_path)
    (tmp_path / "model.safetensors").rename(tmp_path / filename)
    with pytest.raises(ArtifactError, match="no weights|Incomplete"):
        ensure_model(model_spec, local_override=tmp_path)


@pytest.mark.parametrize("start", [0, 1])
def test_complete_unindexed_weight_shards(model_spec, tmp_path, start) -> None:
    _model(tmp_path)
    weight = tmp_path / "model.safetensors"
    for index in range(start, start + 2):
        (tmp_path / f"model-{index:05d}-of-00002.safetensors").write_bytes(weight.read_bytes())
    weight.unlink()
    assert ensure_model(model_spec, local_override=tmp_path) == tmp_path


def test_bin_index_does_not_hide_invalid_safetensors(model_spec, tmp_path) -> None:
    _model(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"corrupt")
    (tmp_path / "pytorch_model.bin").write_bytes(b"weights")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"weight": "pytorch_model.bin"}}), "utf-8"
    )
    with pytest.raises(ArtifactError, match="Invalid safetensors"):
        ensure_model(model_spec, local_override=tmp_path)


@pytest.mark.parametrize("suffix", ["bin", "safetensors"])
def test_only_safetensors_index_discovers_nested_weights(model_spec, tmp_path, suffix) -> None:
    _model(tmp_path)
    (tmp_path / "nested").mkdir()
    shard = f"nested/model.{suffix}"
    (tmp_path / "model.safetensors").rename(tmp_path / shard)
    prefix = "pytorch_model" if suffix == "bin" else "model"
    (tmp_path / f"{prefix}.{suffix}.index.json").write_text(
        json.dumps({"weight_map": {"weight": shard}}), "utf-8"
    )
    if suffix == "safetensors":
        assert ensure_model(model_spec, local_override=tmp_path) == tmp_path
    else:
        with pytest.raises(ArtifactError, match="no weights"):
            ensure_model(model_spec, local_override=tmp_path)
        (tmp_path / "unrelated.bin").write_bytes(b"weights")
        with pytest.raises(ArtifactError, match="top-level"):
            ensure_model(model_spec, local_override=tmp_path)


@pytest.mark.parametrize("nested", [False, True])
def test_binary_fallback_only_when_all_indexed_safetensors_are_absent(
    model_spec, tmp_path, nested
) -> None:
    _model(tmp_path)
    binary = (tmp_path / "model.safetensors").rename(tmp_path / "pytorch_model.bin")
    directory = tmp_path / "nested" if nested else tmp_path
    directory.mkdir(exist_ok=True)
    shards = [directory / f"part-{i}.safetensors" for i in (1, 2)]
    weights = {
        "weight": shards[0].relative_to(tmp_path).as_posix(),
        "bias": shards[1].relative_to(tmp_path).as_posix(),
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weights}), "utf-8"
    )
    assert ensure_model(model_spec, local_override=tmp_path) == tmp_path
    shards[0].write_bytes(binary.read_bytes())
    with pytest.raises(ArtifactError, match="part-2.safetensors"):
        ensure_model(model_spec, local_override=tmp_path)


def test_binary_fallback_matches_loader_glob_order(model_spec, tmp_path) -> None:
    _model(tmp_path)
    (tmp_path / "model.safetensors").rename(tmp_path / "model.pt")
    (tmp_path / ".hidden.bin").touch()
    assert ensure_model(model_spec, local_override=tmp_path) == tmp_path
    # A matching binary glob wins before training files are filtered out.
    (tmp_path / "training_args.bin").write_bytes(b"training")
    with pytest.raises(ArtifactError, match="no weights"):
        ensure_model(model_spec, local_override=tmp_path)


def test_binary_index_cannot_hide_other_discovered_files(model_spec, tmp_path) -> None:
    _model(tmp_path)
    (tmp_path / "model.safetensors").rename(tmp_path / "model.bin")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"weight": "model.bin"}}), "utf-8"
    )
    (tmp_path / "training_args.bin").touch()
    assert ensure_model(model_spec, local_override=tmp_path) == tmp_path
    (tmp_path / "other.bin").touch()
    with pytest.raises(ArtifactError, match="other.bin"):
        ensure_model(model_spec, local_override=tmp_path)


def test_local_custom_code_must_be_present(model_spec, tmp_path) -> None:
    local = tmp_path / "model"
    _model(local)
    (local / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModel": "modeling_custom.CustomModel"}}), "utf-8"
    )
    with pytest.raises(ArtifactError, match="modeling_custom.py"):
        ensure_model(model_spec, local_override=local)
    (local / "modeling_custom.py").write_text("# custom model\n", "utf-8")
    assert ensure_model(model_spec, local_override=local) == local.resolve()


@pytest.mark.parametrize(
    "index,shard",
    [
        ("model.safetensors.index.json", "config.json"),
        ("model.safetensors.index.json", "pytorch_model.bin"),
        ("pytorch_model.bin.index.json", "model.safetensors"),
    ],
)
def test_index_requires_matching_shard_type(model_spec, tmp_path, index, shard) -> None:
    local = tmp_path / "model"
    _model(local)
    if shard == "config.json":
        (local / "model.safetensors").unlink()
    if shard.endswith(".bin"):
        (local / shard).write_bytes(b"weights")
    if index.endswith(".bin.index.json"):
        # Select the binary loader so its index is relevant. A top-level
        # safetensors file would take priority over the binary checkpoint.
        (local / "pytorch_model.bin").write_bytes(b"weights")
        (local / "nested").mkdir()
        (local / shard).rename(local / "nested" / shard)
        shard = f"nested/{shard}"
    (local / index).write_text(json.dumps({"weight_map": {"weight": shard}}), "utf-8")
    with pytest.raises(ArtifactError, match="shard type"):
        ensure_model(model_spec, local_override=local)


def test_indexed_tensors_must_exist_in_the_assigned_shard(model_spec, tmp_path) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    local = tmp_path / "model"
    _model(local)
    save_file({"bias": np.zeros(1)}, str(local / "other.safetensors"))
    index = local / "model.safetensors.index.json"
    weights = {"weight": "model.safetensors", "bias": "other.safetensors"}
    index.write_text(json.dumps({"weight_map": weights}), "utf-8")
    assert ensure_model(model_spec, local_override=local) == local.resolve()
    # The key exists elsewhere in the model but not in the assigned shard.
    weights["bias"] = "model.safetensors"
    index.write_text(json.dumps({"weight_map": weights}), "utf-8")
    with pytest.raises(ArtifactError, match="bias"):
        ensure_model(model_spec, local_override=local)


@pytest.mark.parametrize("reverse", [False, True])
def test_indexed_tensor_cannot_appear_in_another_selected_shard(
    model_spec, tmp_path, reverse
) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    _model(tmp_path)
    first, second = tmp_path / "model.safetensors", tmp_path / "other.safetensors"
    weights = {"weight": first.name, "bias": second.name}
    if reverse:
        weights = dict(reversed(list(weights.items())))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weights}), "utf-8"
    )
    save_file({"weight": np.ones(1), "bias": np.zeros(1)}, str(second))
    with pytest.raises(ArtifactError, match="weight"):
        ensure_model(model_spec, local_override=tmp_path)
    save_file({"bias": np.zeros(1)}, str(second))
    assert ensure_model(model_spec, local_override=tmp_path) == tmp_path


def test_missing_indexed_weight_shard_is_rejected(model_spec, tmp_path) -> None:
    local = tmp_path / "model"
    _model(local)
    (local / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer": "missing.safetensors"}}), "utf-8"
    )
    with pytest.raises(ArtifactError, match="missing.safetensors"):
        ensure_model(model_spec, local_override=local)
    (local / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer": "../outside.safetensors"}}), "utf-8"
    )
    with pytest.raises(ValueError, match="Unsafe"):
        ensure_model(model_spec, local_override=local)


@pytest.mark.parametrize(
    "name", ["../escape", "/absolute", "C:/outside", "a\\b", ".", "", ".gr-artifact.json"]
)
def test_unsafe_spec_paths_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        SnapshotSpec("test", "tests/model", "a" * 40, "model", (name,))


@pytest.mark.parametrize("revision", ["main", "latest", "v1.0", "a" * 39])
def test_floating_or_invalid_revisions_rejected(model_spec, revision) -> None:
    with pytest.raises(ValueError, match="full commit SHA"):
        replace(model_spec, revision=revision)


@pytest.mark.parametrize("failure", [RuntimeError("offline"), KeyboardInterrupt()])
def test_interrupted_download_is_not_published(model_spec, monkeypatch, tmp_path, failure) -> None:
    def fail(spec, output):
        _model(output)
        raise failure

    monkeypatch.setattr(artifacts, "_download", fail)
    with pytest.raises(type(failure)):
        ensure_model(model_spec, cache_dir=tmp_path)
    assert not list((tmp_path / "objects").glob("*/.gr-artifact.json"))
    assert not [p for p in (tmp_path / "objects").iterdir() if p.is_dir()]


def test_thread_contention_downloads_once(model_spec, monkeypatch, tmp_path) -> None:
    calls = []

    def download(spec, output):
        calls.append(spec)
        time.sleep(0.1)
        _model(output)

    monkeypatch.setattr(artifacts, "_download", download)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: ensure_model(model_spec, cache_dir=tmp_path), range(2)))
    assert results[0] == results[1]
    assert len(calls) == 1


def test_dataset_validation_and_api_kind(tmp_path, monkeypatch, model_spec) -> None:
    spec = SnapshotSpec("data", "tests/data", "a" * 40, "dataset", ("rows.parquet", "map.json"))

    def download(spec, output):
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.table({"row": [1]}), output / "rows.parquet")
        (output / "map.json").write_text('{"0": "item"}', "utf-8")

    monkeypatch.setattr(artifacts, "_download", download)
    path = ensure_dataset(spec, cache_dir=tmp_path)
    assert (path / "rows.parquet").is_file()
    (path / "rows.parquet").write_bytes(b"PAR1payloadPAR1")
    with pytest.raises(ArtifactError, match="Parquet"):
        ensure_dataset(spec, local_override=path)
    with pytest.raises(ValueError, match="model spec"):
        ensure_model(spec)
    with pytest.raises(ValueError, match="dataset spec"):
        ensure_dataset(model_spec)


@pytest.fixture
def hub_cache(monkeypatch, tmp_path) -> Path:
    from huggingface_hub import constants

    cache = tmp_path / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    return cache


def test_sdk_receives_pin_subset_and_uses_default_authentication(
    model_spec, monkeypatch, tmp_path, hub_cache
) -> None:
    import huggingface_hub as hub

    calls = []
    monkeypatch.setenv("HF_TOKEN", "unit-test-secret")
    monkeypatch.setattr(hub, "snapshot_download", lambda **kw: calls.append(kw))
    artifacts._download(model_spec, tmp_path)
    assert calls == [
        {
            "repo_id": model_spec.repo_id,
            "repo_type": "model",
            "revision": model_spec.revision,
            "local_dir": str(tmp_path),
            "allow_patterns": list(model_spec.required_files),
            "force_download": False,
            "etag_timeout": 60,
        }
    ]


@pytest.mark.parametrize("kind", ["model", "dataset"])
def test_cold_managed_cache_reuses_pinned_hub_files_offline(
    model_spec, monkeypatch, hub_cache, kind
) -> None:
    import huggingface_hub as hub

    spec = model_spec
    if kind == "dataset":
        spec = SnapshotSpec("data", "tests/data", "b" * 40, "dataset", ("nested/map.json",))
    monkeypatch.setattr(hub, "snapshot_download", lambda **kw: pytest.fail("unexpected download"))
    snapshot = (
        hub_cache / f"{kind}s--{spec.repo_id.replace('/', '--')}" / "snapshots" / spec.revision
    )
    if kind == "model":
        _model(snapshot)
        managed = ensure_model(spec)
    else:
        (snapshot / "nested").mkdir(parents=True)
        (snapshot / "nested/map.json").write_text('{"key": 1}', "utf-8")
        managed = ensure_dataset(spec)
    assert managed != snapshot
    for name in spec.required_files:
        assert (managed / name).read_bytes() == (snapshot / name).read_bytes()
        assert not (managed / name).samefile(snapshot / name)


def test_onerec_sampling_keeps_managed_dataset_reusable_offline(hub_cache, monkeypatch) -> None:
    import huggingface_hub as hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    from benchmarks.open_one_rec.open_one_rec_loader import DataLoaderWrapper

    spec = snapshot_spec("onerec_benchmark")
    snapshot = (
        hub_cache / f"datasets--{spec.repo_id.replace('/', '--')}" / "snapshots" / spec.revision
    )
    rows = pa.table(
        {
            "messages": [
                json.dumps([{"role": "user", "content": f"question {i}"}]) for i in range(101)
            ],
            "metadata": [json.dumps({"answer": "answer"})] * 101,
        }
    )
    for name in spec.required_files:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".parquet":
            pq.write_table(rows, path)
        else:
            path.write_text("{}", "utf-8")
    monkeypatch.setattr(hub, "snapshot_download", lambda **kw: pytest.fail("unexpected download"))
    managed = ensure_dataset(spec)
    before = artifacts._files(managed)
    snapshot.rename(hub_cache / "unavailable")
    loader = DataLoaderWrapper(
        tokenizer=Mock(apply_chat_template=Mock(return_value="prompt")),
        data_dir=str(managed / "benchmark_data"),
    )
    samples = loader.load_data("video", sample_size=100)
    assert len(samples) == 100
    assert ensure_dataset(spec) == managed
    assert artifacts._files(managed) == before
    assert list(loader.load_data("video", sample_size=100)) == list(samples)


def test_partial_hub_snapshot_requires_missing_file_at_same_pin(
    model_spec, monkeypatch, hub_cache
) -> None:
    import huggingface_hub as hub

    snapshots = hub_cache / "models--tests--tiny/snapshots"
    _model(snapshots / model_spec.revision)
    _model(snapshots / ("b" * 40))
    (snapshots / model_spec.revision / "model.safetensors").unlink()
    calls = []

    def offline(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("offline")

    monkeypatch.setattr(hub, "snapshot_download", offline)
    with pytest.raises(ArtifactError, match="Download failed"):
        ensure_model(model_spec)
    assert len(calls) == 1
    assert calls[0]["allow_patterns"] == ["model.safetensors"]
    assert calls[0]["revision"] == model_spec.revision
    assert not list(artifacts.cache_root().glob("objects/*/.gr-artifact.json"))


@pytest.fixture
def damaged_snapshot(model_spec, hub_cache):
    snapshot = hub_cache / "models--tests--tiny/snapshots" / model_spec.revision
    _model(snapshot)
    managed = ensure_model(model_spec)
    manifest = (managed / ".gr-artifact.json").read_bytes()
    weight = "model.safetensors"
    original = (managed / weight).read_bytes()
    # Change a tensor's value without disturbing the header, keys or size.
    damaged = original[:-1] + b"\x40"
    assert damaged != original
    (snapshot / weight).write_bytes(damaged)
    (managed / weight).unlink()
    return managed, manifest, weight, original, damaged


@pytest.mark.parametrize("response", ["offline", "corrupt", "valid"])
def test_repair_checks_hub_bytes_against_previous_manifest(
    model_spec, monkeypatch, damaged_snapshot, response
) -> None:
    import huggingface_hub as hub

    managed, manifest, weight, original, damaged = damaged_snapshot
    requests = []

    def refresh(**kwargs):
        requests.append(kwargs)
        if response == "offline":
            raise RuntimeError("offline")
        (Path(kwargs["local_dir"]) / weight).write_bytes(
            original if response == "valid" else damaged
        )

    monkeypatch.setattr(hub, "snapshot_download", refresh)
    if response == "valid":
        assert ensure_model(model_spec) == managed
        assert (managed / weight).read_bytes() == original
        assert ensure_model(model_spec) == managed
    else:
        with pytest.raises(ArtifactError, match="Download failed|digest"):
            ensure_model(model_spec)
        assert not (managed / weight).exists()
    assert (managed / ".gr-artifact.json").read_bytes() == manifest
    assert len(requests) == 1
    assert requests[0]["force_download"] is True
    assert requests[0]["allow_patterns"] == [weight]
    assert requests[0]["revision"] == model_spec.revision


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_failed_publication_preserves_digests_for_offline_retry(
    model_spec, monkeypatch, damaged_snapshot, rollback_fails
) -> None:
    import huggingface_hub as hub

    managed, manifest, weight, original, _ = damaged_snapshot
    replace_path = Path.replace

    def fail_publication(path, target):
        if target == managed and (path.name == "payload" or rollback_fails):
            raise OSError("publication interrupted")
        return replace_path(path, target)

    def refresh(**kwargs):
        assert kwargs["force_download"]
        (Path(kwargs["local_dir"]) / weight).write_bytes(original)

    with monkeypatch.context() as patch:
        patch.setattr(hub, "snapshot_download", refresh)
        patch.setattr(Path, "replace", fail_publication)
        with pytest.raises(OSError, match="publication interrupted"):
            ensure_model(model_spec)

    def offline(**kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(hub, "snapshot_download", offline)
    with pytest.raises(ArtifactError, match="Download failed"):
        ensure_model(model_spec)
    assert (managed / ".gr-artifact.json").read_bytes() == manifest
    assert not (managed / weight).exists()
    monkeypatch.setattr(hub, "snapshot_download", refresh)
    assert (ensure_model(model_spec) / weight).read_bytes() == original
    assert ensure_model(model_spec) == managed
    assert not list(managed.parent.glob(".*.previous"))


@pytest.mark.parametrize("status", [403, 404, 503])
def test_download_failure_preserves_identity_without_credentials(
    model_spec, monkeypatch, tmp_path, status, hub_cache
) -> None:
    import huggingface_hub as hub

    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        error = RuntimeError("unit-test-secret")
        monkeypatch.setattr(error, "response", SimpleNamespace(status_code=status), raising=False)
        raise error

    monkeypatch.setattr(hub, "snapshot_download", fail)
    with pytest.raises(ArtifactError) as error:
        artifacts._download(model_spec, tmp_path)
    assert len(calls) == 1
    assert "unit-test-secret" not in str(error.value)


def _derived(source: Path, cache: Path, calls: list[Path], **changes: Any) -> Path:
    def build(output: Path) -> None:
        calls.append(output)
        (output / "result.json").write_text(source.read_text("utf-8"), "utf-8")

    options: dict[str, Any] = dict(
        name="test-derived",
        inputs={"source": source},
        parameters={"mode": "a"},
        builder_version="v1",
        required_files=("result.json",),
        builder=build,
        cache_dir=cache,
    )
    options.update(changes)
    return ensure_derived(**options)


def test_derived_cache_tracks_input_parameters_builder_and_outputs(tmp_path) -> None:
    source = tmp_path / "input.json"
    source.write_text("[1]", "utf-8")
    calls: list[Path] = []
    path = _derived(source, tmp_path / "cache", calls)
    assert _derived(source, tmp_path / "cache", calls) == path
    assert len(calls) == 1
    (path / "result.json").write_text("corrupt", "utf-8")
    assert _derived(source, tmp_path / "cache", calls) == path
    assert len(calls) == 2
    assert _derived(source, tmp_path / "cache", calls, parameters={"mode": "b"}) != path
    assert _derived(source, tmp_path / "cache", calls, builder_version="v2") != path
    source.write_text("[2]", "utf-8")
    assert _derived(source, tmp_path / "cache", calls) != path


def test_reviewed_registry_has_immutable_models_and_dataset() -> None:
    for name in ("onerec1b7", "onerec_benchmark"):
        spec = snapshot_spec(name)
        assert len(spec.revision) == 40
        assert len(spec.required_files) >= 8
    from tools.AB_Tests.download_onerec_dataset import DEFAULT_REVISION

    assert snapshot_spec("onerec_benchmark").revision == DEFAULT_REVISION


def test_warm_derived_checks_inputs_after_waiting(tmp_path, monkeypatch) -> None:
    from filelock import FileLock

    source = tmp_path / "input.json"
    source.write_text("[1]")
    _derived(source, tmp_path, [])
    acquire = FileLock.acquire

    def change_on_acquire(lock, *args, **kwargs):
        source.write_text("[2]")
        return acquire(lock, *args, **kwargs)

    monkeypatch.setattr(FileLock, "acquire", change_on_acquire)
    with pytest.raises(ArtifactError, match="input changed"):
        _derived(source, tmp_path, [])


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Creating symlinks requires Windows developer mode or permission")
        raise


def test_symlinked_staging_directory_is_not_published(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_text("[1]")

    def build(output: Path) -> None:
        actual = output.parent / "actual"
        actual.mkdir()
        (actual / "result.json").write_text("[2]")
        output.rmdir()
        _symlink(output, actual)

    with pytest.raises(ArtifactError, match="staging directory"):
        _derived(source, tmp_path, [], builder=build)
    assert not [p for p in (tmp_path / "objects").iterdir() if p.is_dir() or p.is_symlink()]


def test_absolute_link_into_staging_is_not_published(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_text("[1]")

    def build(output: Path) -> None:
        real = output / "real"
        real.write_text("[2]")
        _symlink(output / "result.json", real.resolve())

    with pytest.raises(ArtifactError, match="symbolic link"):
        _derived(source, tmp_path, [], builder=build)
    assert not list((tmp_path / "objects").glob("*/.gr-artifact.json"))


def test_hard_link_to_source_is_not_published(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_text("[1]")

    def build(output: Path) -> None:
        (output / "result.json").hardlink_to(source)

    with pytest.raises(ArtifactError, match="hard link"):
        _derived(source, tmp_path, [], builder=build)
    source.write_text("[2]")
    assert not list((tmp_path / "objects").glob("*/result.json"))
    assert not list((tmp_path / "objects").glob("*/.gr-artifact.json"))


@pytest.mark.parametrize("phase", ["lock", "warm", "build"])
@pytest.mark.parametrize("mutation", ["parameters", "path", "same-bytes", "key"])
def test_mutation_cannot_publish_or_reuse_derived_cache(
    tmp_path, monkeypatch, phase, mutation
) -> None:
    from filelock import FileLock

    source, other = tmp_path / "first", tmp_path / "second"
    source.write_text("[1]")
    other.write_text("[1]" if mutation == "same-bytes" else "[2]")
    inputs = {"source": source}
    parameters: dict[str, Any] = {"options": {"mode": "a"}, "shape": (1, 2)}
    calls = []

    def change() -> None:
        if mutation == "parameters":
            parameters["options"]["mode"] = "b"
        elif mutation == "key":
            inputs["extra"] = other
        else:
            inputs["source"] = other

    def build(output: Path) -> None:
        calls.append(output)
        if phase == "build":
            change()
        result = {"source": inputs["source"].read_text(), "mode": parameters["options"]["mode"]}
        (output / "result.json").write_text(json.dumps(result))

    def prepare() -> Path:
        return _derived(source, tmp_path, [], builder=build, inputs=inputs, parameters=parameters)

    if phase == "warm":
        prepare()
        calls.clear()
    acquire = FileLock.acquire

    def change_on_acquire(lock, *args, **kwargs):
        if phase != "build":
            change()
        return acquire(lock, *args, **kwargs)

    monkeypatch.setattr(FileLock, "acquire", change_on_acquire)
    message = "parameters changed" if mutation == "parameters" else "input changed"
    with pytest.raises(ArtifactError, match=message):
        prepare()
    assert len(calls) == (1 if phase == "build" else 0)
    published = list((tmp_path / "objects").glob("*/result.json"))
    expected = [{"source": "[1]", "mode": "a"}] if phase == "warm" else []
    assert [json.loads(path.read_text()) for path in published] == expected


@pytest.mark.parametrize("warm", [False, True])
def test_retargeted_input_while_waiting_for_lock(tmp_path, monkeypatch, warm) -> None:
    from filelock import FileLock

    first, second = tmp_path / "first", tmp_path / "second"
    first.write_text("[1]")
    second.write_text("[2]")
    current = tmp_path / "current"
    _symlink(current, first)
    if warm:
        _derived(current, tmp_path, [])
    acquire = FileLock.acquire

    def switch_on_acquire(lock, *args, **kwargs):
        current.unlink()
        _symlink(current, second)
        return acquire(lock, *args, **kwargs)

    calls: list[Path] = []
    monkeypatch.setattr(FileLock, "acquire", switch_on_acquire)
    with pytest.raises(ArtifactError, match="input changed"):
        _derived(current, tmp_path, calls)
    assert not calls


def test_local_model_override_allows_snapshot_links(model_spec, tmp_path) -> None:
    local = tmp_path / "local"
    _model(local)
    config = local / "config.json"
    blob = config.rename(tmp_path / "config-blob")
    _symlink(config, blob)
    assert ensure_model(model_spec, local_override=local) == local
