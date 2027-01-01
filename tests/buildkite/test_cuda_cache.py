# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Exercise the cache plan and BuildKit progress without a Docker daemon."""

import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]
SCRIPTS = REPO_ROOT / ".buildkite/common/scripts"
IMAGE = "registry.invalid/tests:vllm-gr-abc-layered"
REPO = "registry.invalid/cache"
BASE = "sha256:" + "a" * 64
LAYER_HEX = "b" * 64
LAYER = "sha256:" + LAYER_HEX
STORAGE_PATH = f"docker/registry/v2/blobs/sha256/{LAYER_HEX[:2]}/{LAYER_HEX}/data"
MANIFEST = b'{"schemaVersion":2,"layers":[]}'
DIGEST = "sha256:" + hashlib.sha256(MANIFEST).hexdigest()


@pytest.fixture  # type: ignore[misc]
def cache(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.chdir(REPO_ROOT)
    for name, value in {
        "VLLM_GR_CUDA_CI_LAYERED": "1",
        "VLLM_GR_CUDA_CACHE_REPOSITORY": REPO,
        "BUILDKITE_ORGANIZATION_SLUG": "vllm",
        "BUILDKITE_PIPELINE_SLUG": "vllm-gr",
        "BUILDKITE_BRANCH": "main",
        "BUILDKITE_PULL_REQUEST": "false",
        "BUILDKITE_SOURCE": "webhook",
        "BUILDKITE_GITHUB_EVENT": "push",
        "BUILDKITE_STEP_KEY": "cuda-image-build",
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("BUILDKITE_REBUILT_FROM_BUILD_ID", "BUILDKITE_TAG"):
        monkeypatch.delenv(name, raising=False)
    return runpy.run_path(str(SCRIPTS / "cuda_cache.py"))


def test_upload_locks_only_matching_cuda_publisher(
    cache: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = SCRIPTS / "upload_pipeline.py"
    pipeline = REPO_ROOT / ".buildkite/ci-steps.yml"
    monkeypatch.setattr(sys, "argv", [str(script), "--upload", str(pipeline)])
    upload = runpy.run_path(str(script))["main"]
    monkeypatch.setitem(upload.__globals__, "select_ci_steps", lambda: set())
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, MANIFEST)) as run:
        assert upload() == 0
        cuda, npu, *_ = yaml.safe_load(run.call_args.kwargs["input"])["steps"]
        key = cache["dependency_key"](DIGEST)
        assert cuda["concurrency"] == 1
        assert cuda["concurrency_group"] == f"vllm-gr/cuda-cache/{key}"
        assert cuda["command"].endswith(f" cuda {DIGEST} {key}")
        assert "concurrency_group" not in npu
        args, summary, _ = cache["cache_args"](IMAGE, [DIGEST, key])
        assert summary["publish"]
        assert args[args.index("--build-arg") + 1].endswith(f"@{DIGEST}")
        assert f"ref={REPO}:cuda-{key}," in args[args.index("--cache-to") + 1]
        for lock in ([], [DIGEST, "wrong"], [BASE, key]):
            assert "--cache-to" not in cache["cache_args"](IMAGE, lock)[0]


@pytest.mark.parametrize(  # type: ignore[misc]
    ("name", "value"),
    [
        ("BUILDKITE_PULL_REQUEST", "123"),
        ("BUILDKITE_PULL_REQUEST", ""),
        ("BUILDKITE_BRANCH", "feature"),
        ("BUILDKITE_PIPELINE_SLUG", "vllm-gr-cuda-comment"),
        ("BUILDKITE_GITHUB_EVENT", "pull_request"),
        ("BUILDKITE_SOURCE", "schedule"),
        ("BUILDKITE_REBUILT_FROM_BUILD_ID", "1"),
        ("BUILDKITE_TAG", "release"),
    ],
)
def test_readers_pin_manifest_and_cannot_publish(
    cache: dict[str, Any], monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    step = {"key": "cuda-image-build", "command": "build"}
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, MANIFEST)) as run:
        cache["configure_publisher"]([step])
        run.assert_not_called()
        key = cache["dependency_key"](DIGEST)
        args, summary, _ = cache["cache_args"](IMAGE, [DIGEST, key])
        assert run.call_args.args[0][-1] == f"{REPO}:cuda-{key}"
        assert summary["import_digest"] == DIGEST
        assert args[args.index("--cache-from") + 1] == f"type=registry,ref={REPO}@{DIGEST}"
        assert "--cache-to" not in args


def test_key_tracks_dependency_inputs_only(
    cache: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    recipe = cache["RECIPE"]
    recipe.parent.mkdir()
    Path("requirements").mkdir()
    files = [
        recipe,
        Path(f"{recipe}.dockerignore"),
        Path("requirements/common.txt"),
        Path("pyproject.toml"),
    ]
    for path in files:
        path.write_bytes((REPO_ROOT / path).read_bytes())
    key = cache["dependency_key"]
    original = key(BASE)
    Path("setup.py").write_text("source")
    Path("vllm_gr").mkdir()
    Path("vllm_gr/app.py").write_text("edit")
    assert key(BASE) == original
    assert key(DIGEST) != original
    for path in files:
        before = path.read_bytes()
        path.write_bytes(before + b"# change")
        assert key(BASE) != original
        path.write_bytes(before)


@pytest.mark.parametrize("repo", ["registry.invalid/tests", "host/cache:x", "host/cache,mode=max"])  # type: ignore[misc]
def test_cache_needs_its_own_repository(
    cache: dict[str, Any], monkeypatch: pytest.MonkeyPatch, repo: str
) -> None:
    monkeypatch.setenv("VLLM_GR_CUDA_CACHE_REPOSITORY", repo)
    with pytest.raises(ValueError, match="separate"):
        cache["cache_args"](IMAGE, [])


def test_cold_build_preserves_commit_and_build_failure(cache: dict[str, Any]) -> None:
    with (
        patch(
            "subprocess.run",
            side_effect=[
                subprocess.CompletedProcess([], 0, MANIFEST),
                subprocess.TimeoutExpired("inspect", 30),
            ],
        ),
        patch("subprocess.Popen") as docker,
    ):
        docker.return_value.__enter__.return_value.returncode = 7
        assert cache["build"]("builder", IMAGE) == 7
    args = docker.call_args.args[0]
    assert args[args.index("--tag") + 1] == IMAGE
    assert "--push" in args and "--cache-from" not in args and "--cache-to" not in args
    assert args[-1] == "."


def test_no_base_digest_means_no_writer(cache: dict[str, Any]) -> None:
    step = {"key": "cuda-image-build", "command": "build"}
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, b"bad JSON")):
        cache["configure_publisher"]([step])
        assert "concurrency_group" not in step
        assert cache["cache_args"](IMAGE, [])[0] == []


@pytest.mark.parametrize(  # type: ignore[misc]
    ("error", "retry"),
    [
        ("httpReadSeeker: GET https://registry.invalid/v2/cache/blobs/sha256:abc: 404", True),
        (
            "failed to push image: httpReadSeeker: failed open: unexpected status from GET "
            f"request to https://registry.invalid/v2/cache/blobs/{LAYER}: 403 Forbidden",
            True,
        ),
        (
            "failed to push image: unexpected status from GET request to "
            f"https://other.invalid/v2/cache/blobs/{LAYER}: 403 Forbidden",
            False,
        ),
        (f"httpReadSeeker: GET https://other.invalid/v2/cache/blobs/{LAYER}: 404", False),
        (f"httpReadSeeker: GET https://registry.invalid/v2/cache-old/blobs/{LAYER}: 404", False),
        ("failed to load cache key: httpReadSeeker: missing blob", True),
        ("pip check failed", False),
        ("httpReadSeeker: GET https://registry.invalid/v2/base/blobs/sha256:abc: 404", False),
        (
            "failed to push image: unexpected status from HEAD request to "
            "https://registry.invalid/v2/tests/blobs/sha256:abc: 403 Forbidden",
            False,
        ),
    ],
)
def test_only_cache_read_errors_get_one_cold_retry(
    cache: dict[str, Any], error: str, retry: bool
) -> None:
    check_retry(cache, error, retry, MANIFEST)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("operation", "repository", "retry"),
    [
        ("failed to compute cache key", "registry.invalid/v2/cache", True),
        ("failed to push image", "registry.invalid/v2/cache", True),
        ("failed to push image", "registry.invalid/v2/tests", False),
        ("failed to load cache key", "registry.invalid/v2/base", False),
        ("failed to load cache key", "other.invalid/v2/cache", False),
    ],
)
def test_quoted_transport_error_checks_the_cache_origin(
    cache: dict[str, Any], operation: str, repository: str, retry: bool
) -> None:
    error = (
        f"{operation}: httpReadSeeker: failed open: failed to do request: "
        f'Get "https://{repository}/blobs/{LAYER}": dial tcp: connection refused'
    )
    check_retry(cache, error, retry, MANIFEST, retry_exit=0)


@pytest.mark.parametrize("expected", [LAYER, BASE])  # type: ignore[misc]
def test_corrupt_layer_checks_expected_digest_only(cache: dict[str, Any], expected: str) -> None:
    manifest = json.dumps({"schemaVersion": 2, "layers": [{"digest": LAYER}]}).encode()
    actual = BASE if expected == LAYER else LAYER
    error = (
        f'failed to compute cache key: failed commit on ref "layer-{expected}": '
        f"commit failed: unexpected commit digest {actual}, expected {expected}: failed precondition"
    )
    check_retry(cache, error, expected == LAYER, manifest, retry_exit=0)


@pytest.mark.parametrize("field", ["layers", "manifests"])  # type: ignore[misc]
@pytest.mark.parametrize("missing", [LAYER, BASE])  # type: ignore[misc]
def test_missing_copy_parent_must_belong_to_pinned_cache(
    cache: dict[str, Any], field: str, missing: str
) -> None:
    layer = {"digest": LAYER, "mediaType": "application/vnd.oci.image.layer.v1.tar+gzip"}
    manifest = json.dumps({"schemaVersion": 2, field: [layer]}).encode()
    error = (
        "failed to compute cache key: httpReadSeeker: failed open: "
        f"could not fetch content descriptor {missing} ({layer['mediaType']}) from remote: not found"
    )
    check_retry(cache, error, missing == LAYER, manifest)


def test_cache_index_config_is_not_a_layer(cache: dict[str, Any]) -> None:
    config = {"digest": BASE, "mediaType": "application/vnd.buildkit.cacheconfig.v0"}
    manifest = json.dumps({"schemaVersion": 2, "manifests": [config]}).encode()
    error = (
        "failed to load cache key: httpReadSeeker: failed open: "
        f"could not fetch content descriptor {BASE} ({config['mediaType']}) from remote: not found"
    )
    check_retry(cache, error, False, manifest)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("layer", "counts", "retry"),
    [(LAYER, [61], True), (BASE, [61], False), (LAYER, [61, 138], False), (LAYER, [60], False)],
)
def test_short_read_matches_last_pinned_transfer(
    cache: dict[str, Any], layer: str, counts: list[int], retry: bool
) -> None:
    error = "failed to compute cache key: short read: expected 138 bytes but got 61: unexpected EOF"
    check_transfer(cache, error, retry, layer, counts)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("ref", "counts", "retry"),
    [(LAYER, [141], True), (BASE, [141], False), (LAYER, [141, 138], False), (LAYER, [142], False)],
)
def test_size_validation_matches_layer_and_counts(
    cache: dict[str, Any], ref: str, counts: list[int], retry: bool
) -> None:
    error = f'failed to compute cache key: "layer-{ref}" failed size validation: 141 != 138'
    check_transfer(cache, error, retry, LAYER, counts)


@pytest.mark.parametrize(  # type: ignore[misc]
    ("path", "vertex", "counts", "retry"),
    [
        (f"objects/{LAYER}", "dep", [0], True),
        (f"objects/{LAYER_HEX}?token=test", "dep", [0], True),
        (f"objects/{LAYER.replace(':', '%3A')}", "dep", [0], True),
        (STORAGE_PATH, "dep", [0], True),
        (f"{STORAGE_PATH}?X-Amz-Signature=test", "dep", [0], True),
        (f"objects/{LAYER}", "app", [0], False),
        (f"objects/{LAYER}", "dep", [0, 138], False),
        (f"objects/{BASE}?source=/{LAYER}", "dep", [0], False),
        (f"v2/base/blobs/{LAYER}", "dep", [0], False),
        (f"v2/team/base/blobs/{LAYER}?token=test", "dep", [0], False),
    ],
)
def test_redirect_requires_failed_read_by_cached_parent(
    cache: dict[str, Any], path: str, vertex: str, counts: list[int], retry: bool
) -> None:
    error = (
        "failed to compute cache key: failed to copy: httpReadSeeker: failed open: "
        f"unexpected status from GET request to https://objects.invalid/{path}: 403 Forbidden"
    )
    check_transfer(cache, error, retry, LAYER, counts, vertex)


def test_failed_transfer_does_not_hide_destination_denial(cache: dict[str, Any]) -> None:
    error = (
        "failed to push image: unexpected status from HEAD request to "
        f"https://registry.invalid/v2/tests/blobs/{LAYER}: 403 Forbidden"
    )
    check_transfer(cache, error, False, LAYER, [0])


def check_transfer(
    cache: dict[str, Any],
    error: str,
    retry: bool,
    layer: str,
    counts: list[int],
    vertex: str = "dep",
) -> None:
    manifest = json.dumps({"schemaVersion": 2, "layers": [{"digest": LAYER, "size": 138}]}).encode()
    parent = {
        "digest": "dep",
        "name": "[cuda-deps 1/1] COPY setup /opt/setup",
        "cached": True,
        "completed": "1",
    }
    status = {"id": layer, "vertex": vertex, "total": 138}
    events = [json.dumps({"vertexes": [parent]})]
    events.extend(json.dumps({"statuses": [{**status, "current": count}]}) for count in counts)
    check_retry(cache, error, retry, manifest, retry_exit=0, events=events)


def check_retry(
    cache: dict[str, Any],
    error: str,
    retry: bool,
    manifest: bytes,
    *,
    retry_exit: int = 7,
    events: list[str] | None = None,
) -> None:
    process = MagicMock()
    failure = [*(events or []), f"ERROR: {error}\n"]
    process.__enter__.side_effect = [
        SimpleNamespace(stdout=failure, returncode=7),
        SimpleNamespace(stdout=failure if retry_exit else [], returncode=retry_exit),
    ]
    with (
        patch(
            "subprocess.run",
            side_effect=[
                subprocess.CompletedProcess([], 0, MANIFEST),
                subprocess.CompletedProcess([], 0, manifest),
            ],
        ),
        patch("subprocess.Popen", return_value=process) as docker,
    ):
        assert cache["build"]("builder", IMAGE) == (retry_exit if retry else 7)
    first = docker.call_args_list[0].args[0]
    pinned = "sha256:" + hashlib.sha256(manifest).hexdigest()
    assert first[first.index("--cache-from") + 1] == f"type=registry,ref={REPO}@{pinned}"
    assert docker.call_count == (2 if retry else 1)
    if retry:
        last = docker.call_args.args[0]
        assert "--no-cache" in last and "--cache-from" not in last
        assert last[last.index("--tag") + 1] == IMAGE
        assert last[last.index("--build-arg") + 1] == first[first.index("--build-arg") + 1]


@pytest.mark.parametrize("failed", [True, False])  # type: ignore[misc]
def test_remote_import_is_independent_of_local_hits(
    cache: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
    failed: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_GR_BUILD_METADATA", "results/ci-images/cuda.json")
    remote = {"name": f"importing cache manifest from {REPO}@{DIGEST}", "completed": "1"}
    if failed:
        remote["error"] = "httpReadSeeker: cache config blob: 404 Not Found"
    vertices = [
        remote,
        *(
            {"digest": stage, "name": f"[{stage} 1/2] RUN pip", "cached": True, "completed": "2"}
            for stage in ("cuda-deps", "cuda-ci")
        ),
    ]
    with (
        patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, MANIFEST)),
        patch("subprocess.Popen") as docker,
    ):
        docker.return_value.__enter__.return_value = SimpleNamespace(
            stdout=[json.dumps({"vertexes": vertices})], returncode=0
        )
        assert cache["build"]("builder", IMAGE) == 0
        docker.assert_called_once()
        args = docker.call_args.args[0]
        assert args[args.index("--metadata-file") + 1] == "results/ci-images/cuda.json"
    summary = json.loads(capsys.readouterr().out.split("CUDA cache ")[-1])
    assert summary["import_digest"] == DIGEST
    assert summary["import_status"] == ("failed" if failed else "success")
    assert summary["stages"] == {"cuda-deps": "hit", "cuda-ci": "hit"}


def test_export_digest_comes_only_from_build_metadata(
    cache: dict[str, Any], tmp_path: Path
) -> None:
    metadata = tmp_path / "metadata.json"
    descriptor = {"digest": DIGEST}
    for value in (descriptor, json.dumps(descriptor)):
        metadata.write_text(json.dumps({"cache.manifest": value}))
        assert cache["export_digest"](metadata) == DIGEST
    metadata.write_text(json.dumps({"containerimage.digest": BASE}))
    assert cache["export_digest"](metadata) is None


def test_layer_download_and_extraction_preserve_cached_vertex(cache: dict[str, Any]) -> None:
    parent = {"digest": "dep", "name": "[cuda-deps 1/1] COPY setup /opt/setup"}
    start = "2026-12-22T01:02:03Z"
    downloaded = "2026-12-22T01:02:04.240Z"
    end = "2026-12-22T01:02:04.2678Z"
    events = [
        {**parent, "started": start, "completed": "2026-12-22T01:02:03.0282Z", "cached": True},
        {**parent, "started": "2026-12-22T01:02:03.0283Z", "completed": downloaded},
        {**parent, "started": downloaded, "completed": end},
        {"digest": "app", "name": "[cuda-ci 1/1] COPY app /opt/app", "completed": "4"},
    ]
    lines = [json.dumps({"vertexes": [vertex]}) for vertex in events]
    result = cache["progress"](lines)
    assert result["stages"] == {"cuda-deps": "hit", "cuda-ci": "miss"}
    assert result["phases"][parent["name"]] == {"started": start, "completed": end}
    # A different uncached vertex still makes the dependency stage a miss.
    other = {"digest": "install", "name": "[cuda-deps 2/2] RUN pip", "completed": "5"}
    lines.append(json.dumps({"vertexes": [other]}))
    assert cache["progress"](lines)["stages"]["cuda-deps"] == "miss"


def test_buildkit_stage_and_overlapping_push_progress(cache: dict[str, Any]) -> None:
    events = [
        {
            "vertexes": [
                {
                    "digest": "a",
                    "name": "[cuda-deps 5/6] RUN pip",
                    "cached": True,
                    "completed": "1",
                },
                {"digest": "b", "name": "[cuda-ci 2/3] COPY src", "completed": "2"},
                {"name": "exporting cache to registry", "started": "3", "completed": "8"},
            ]
        },
        {"statuses": [{"id": "pushing layers", "current": 4, "total": 10}]},
        {
            "statuses": [
                {
                    "id": "pushing layers",
                    "current": 10,
                    "total": 10,
                    "started": "2",
                    "completed": "6",
                }
            ]
        },
    ]
    result = cache["progress"](map(json.dumps, events))
    assert result["stages"] == {"cuda-deps": "hit", "cuda-ci": "miss"}
    assert result["push_bytes"] == 10
    assert result["phases"]["pushing layers"]["completed"] == "6"
    assert result["phases"]["exporting cache to registry"]["started"] == "3"
    assert cache["progress"]([])["push_bytes"] is None
