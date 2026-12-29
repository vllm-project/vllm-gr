# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""On-demand, verified inputs for model tests; importing this module does no I/O."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import regex as re

from tests.helpers.paths import REPO_ROOT

_MANIFEST = ".gr-artifact.json"
_SCHEMA = 1
_TRAINING_FILES = (
    "training_args.bin",
    "optimizer.bin",
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
)


class ArtifactError(RuntimeError):
    """A required test input could not be prepared; never a skip condition."""


@dataclass(frozen=True)
class SnapshotSpec:
    name: str
    repo_id: str
    revision: str
    repo_type: Literal["model", "dataset"]
    required_files: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            not self.name
            or not self.repo_id
            or self.repo_type not in ("model", "dataset")
            or len(self.revision) != 40
            or any(char not in "0123456789abcdef" for char in self.revision)
            or not self.required_files
        ):
            raise ValueError("Snapshot specs require a name, repository, full commit SHA and files")
        for name in self.required_files:
            _relative(name)


def _relative(name: str) -> Path:
    path = PurePosixPath(name)
    if (
        not name
        or not path.parts
        or name == _MANIFEST
        or path.parts[0] == ".cache"
        or "\\" in name
        or ":" in name
        or path.is_absolute()
        or any(part in ("..", ".") for part in name.split("/"))
    ):
        raise ValueError(f"Unsafe artifact-relative path: {name!r}")
    return Path(*path.parts)


def snapshot_spec(name: str) -> SnapshotSpec:
    """Read the reviewed registry only when a selected fixture needs it."""
    registry = json.loads((REPO_ROOT / "tests/resources/artifacts.json").read_text("utf-8"))
    entry = registry[name]
    return SnapshotSpec(name=name, **{**entry, "required_files": tuple(entry["required_files"])})


def cache_root() -> Path:
    value = os.environ.get("VLLM_GR_TEST_CACHE")
    return (
        Path(value).expanduser().resolve()
        if value
        else (Path.home() / ".cache/vllm-gr/test-artifacts")
    )


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest()}


def _file(root: Path, name: str, *, allow_external: bool = False) -> Path:
    path = root / _relative(name)
    if not allow_external and not path.resolve().is_relative_to(root.resolve()):
        raise ArtifactError(f"Artifact file escapes its directory: {name}")
    if not path.is_file() or path.stat().st_size == 0:
        raise ArtifactError(f"Missing or empty artifact file: {name}")
    return path


def _files(root: Path) -> dict[str, Any]:
    result = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        # An absolute link into staging breaks on publication. Managed entries
        # must be self-contained. Local Hub overrides bypass this cache.
        if path.is_symlink():
            raise ArtifactError(f"Managed artifact contains a symbolic link: {relative}")
        if path.is_file() and path.stat().st_nlink > 1:
            raise ArtifactError(f"Managed artifact contains a hard link: {relative}")
        if relative.parts[0] == ".cache" or relative.as_posix() == _MANIFEST:
            continue
        if path.is_file():
            result[relative.as_posix()] = file_identity(path)
    if not result:
        raise ArtifactError("Artifact directory has no files")
    return result


def _validate_snapshot(root: Path, spec: SnapshotSpec, *, allow_external: bool = False) -> None:
    # A user checkpoint may use another valid shard layout (e.g. .bin instead
    # of safetensors). Do not require the public snapshot's exact filenames.
    required = (
        ("config.json", "tokenizer_config.json")
        if allow_external and spec.repo_type == "model"
        else spec.required_files
    )
    for name in required:
        path = _file(root, name, allow_external=allow_external)
        if path.suffix == ".json":
            try:
                json.loads(path.read_text("utf-8"))
            except (ValueError, UnicodeError) as exc:
                raise ArtifactError(f"Invalid JSON artifact: {name}") from exc
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            try:
                pq.read_metadata(path)
            except (OSError, ValueError) as exc:
                raise ArtifactError(f"Invalid Parquet metadata: {name}") from exc
    if spec.repo_type != "model":
        return
    for name in ("config.json", "tokenizer_config.json"):
        if not isinstance(
            json.loads(_file(root, name, allow_external=allow_external).read_text("utf-8")), dict
        ):
            raise ArtifactError(f"Model {name} must be an object")
    tokenizer_files = next(
        (
            names
            for names in (("tokenizer.json",), ("tokenizer.model",), ("vocab.json", "merges.txt"))
            if all((root / name).is_file() for name in names)
        ),
        None,
    )
    if tokenizer_files is None:
        raise ArtifactError("Missing or empty tokenizer files")
    for name in tokenizer_files:
        tokenizer_file = _file(root, name, allow_external=allow_external)
        if tokenizer_file.suffix == ".json":
            try:
                json.loads(tokenizer_file.read_text("utf-8"))
            except (ValueError, UnicodeError) as exc:
                raise ArtifactError(f"Invalid tokenizer JSON: {name}") from exc
    if allow_external:
        for config_name in ("config.json", "tokenizer_config.json"):
            config = json.loads((root / config_name).read_text("utf-8"))
            auto_map = config.get("auto_map", {})
            if auto_map is None:
                auto_map = {}
            if not isinstance(auto_map, dict):
                raise ArtifactError(f"Invalid auto_map in {config_name}")
            for references in auto_map.values():
                references = references if isinstance(references, list) else [references]
                for reference in references:
                    if reference is None:
                        continue
                    if not isinstance(reference, str) or "." not in reference or "--" in reference:
                        raise ArtifactError(
                            "Local custom-code references must resolve within the model"
                        )
                    module = reference.rsplit(".", 1)[0].replace(".", "/") + ".py"
                    _file(root, module, allow_external=True)
    _validate_weights(root, allow_external=allow_external)


def _check_shard_numbers(paths: list[Path]) -> None:
    groups: dict[tuple[str, int], list[int]] = {}
    for path in paths:
        match = re.fullmatch(r"(.+)-(\d+)-of-(\d+)", path.stem)
        if match:
            prefix, number, total = match.groups()
            groups.setdefault((prefix, int(total)), []).append(int(number))
    for (prefix, total), numbers in groups.items():
        # OneRec exports zero-based shards. HF also uses one-based numbering.
        start = min(numbers)
        if (
            len(numbers) != total
            or start not in (0, 1)
            or sorted(numbers) != list(range(start, start + total))
        ):
            raise ArtifactError(f"Incomplete weight shard set for {prefix}")


def _index_shards(index: Path) -> dict[str, set[str]]:
    """Validate the weight map separately from discovering files on disk."""
    if not index.is_file():
        return {}
    try:
        document = json.loads(index.read_text("utf-8"))
    except ValueError as exc:
        raise ArtifactError(f"Invalid weight index: {index.name}") from exc
    weights = document.get("weight_map") if isinstance(document, dict) else None
    if not isinstance(weights, dict) or not weights:
        raise ArtifactError(f"Invalid weight index: {index.name}")
    suffix = Path(index.name.removesuffix(".index.json")).suffix
    shards: dict[str, set[str]] = {}
    for tensor, shard in weights.items():
        if not tensor or not isinstance(shard, str):
            raise ArtifactError(f"Invalid weight mapping in {index.name}")
        path = _relative(shard)
        if path.suffix != suffix or path.name.endswith(_TRAINING_FILES):
            raise ArtifactError(f"Wrong shard type for {index.name}: {shard}")
        shards.setdefault(path.as_posix(), set()).add(tensor)
    return shards


def _validate_weights(root: Path, *, allow_external: bool) -> None:
    def discover(pattern: str) -> list[Path]:
        # Match glob.glob in the loader, including its exclusion of hidden files.
        return [path for path in root.glob(pattern) if not path.name.startswith(".")]

    consolidated = any(root.glob("consolidated*.safetensors"))
    prefix = "consolidated" if consolidated else "model"
    shards = _index_shards(root / f"{prefix}.safetensors.index.json")
    paths = discover("consolidated*.safetensors" if consolidated else "*.safetensors")
    # vLLM checks the index for nested files if the top-level glob is empty.
    # Once any shard is present, require the complete safetensors set.
    if not paths and not any((root / name).is_file() for name in shards):
        # Binary weights are discovered by glob only, before excluding training files.
        paths = discover("*.bin")
        binary_shards = _index_shards(root / "pytorch_model.bin.index.json") if paths else {}
        if not paths:
            paths = discover("*.pt")
        paths = [path for path in paths if not path.name.endswith(_TRAINING_FILES)]
        if not paths:
            raise ArtifactError("Model has no weights")
        _check_shard_numbers(paths)
        for weight in paths:
            _file(root, weight.name, allow_external=allow_external)
        for name in binary_shards:
            if root / name not in paths:
                raise ArtifactError(f"Binary shard is not a discovered top-level weight: {name}")
        return

    if not shards:
        _check_shard_numbers(paths)
        shards = {path.name: set() for path in paths}
    indexed_tensors = {tensor for names in shards.values() for tensor in names}
    from safetensors import SafetensorError, safe_open

    for name, expected in shards.items():
        path = _file(root, name, allow_external=allow_external)
        try:
            with safe_open(str(path), framework="np") as weights_file:
                keys = set(weights_file.keys())
                if not keys:
                    raise ArtifactError(f"Empty weight shard: {path.name}")
                missing = expected - keys
                if missing:
                    raise ArtifactError(f"Missing indexed tensor {min(missing)!r} in {path.name}")
                misplaced = (keys - expected) & indexed_tensors
                if misplaced:
                    raise ArtifactError(
                        f"Indexed tensor {min(misplaced)!r} belongs to another shard: {path.name}"
                    )
        except SafetensorError as exc:
            raise ArtifactError(f"Invalid safetensors shard: {path.name}") from exc


def _download(spec: SnapshotSpec, output: Path) -> None:
    from huggingface_hub import try_to_load_from_cache

    # A fresh local_dir has its own metadata and may not see the shared Hub
    # cache offline. Copy the pinned files, following Hub links to their blobs.
    missing = []
    for name in spec.required_files:
        cached = try_to_load_from_cache(
            repo_id=spec.repo_id, repo_type=spec.repo_type, revision=spec.revision, filename=name
        )
        if not isinstance(cached, str):
            missing.append(name)
            continue
        destination = output / _relative(name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, destination)
    if missing:
        _fetch(spec, output, missing)


def _fetch(spec: SnapshotSpec, output: Path, names: list[str], *, force: bool = False) -> None:
    from huggingface_hub import snapshot_download

    # The Hub SDK owns HTTP retries, timeouts and authentication.
    try:
        snapshot_download(
            repo_id=spec.repo_id,
            repo_type=spec.repo_type,
            revision=spec.revision,
            local_dir=str(output),
            allow_patterns=names,
            force_download=force,
            etag_timeout=60,
        )
    except Exception:
        raise ArtifactError(f"Download failed for {spec.repo_id}@{spec.revision}") from None


def _manifest_files(target: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
    """Keep a matching manifest as the reference even when a payload file is missing."""
    try:
        manifest = json.loads((target / _MANIFEST).read_text("utf-8"))
    except (FileNotFoundError, ValueError):
        # A missing or malformed manifest can be rebuilt. Other read errors
        # must propagate so a valid digest is never silently discarded.
        return None
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != _SCHEMA
        or manifest.get("input") != identity
    ):
        return None
    files = manifest.get("files")
    if not isinstance(files, dict):
        return None
    for name in identity["required_files"]:
        entry = files.get(name)
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("size"), int)
            or entry["size"] <= 0
            or not isinstance(entry.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            return None
    return files


def _recover_publication(target: Path, backup: Path) -> None:
    """Finish a directory swap under the per-key lock, including after process exit."""
    if backup.is_symlink() or (backup.exists() and not backup.is_dir()):
        raise ArtifactError("Invalid managed artifact backup")
    if not backup.exists():
        return
    if target.exists():
        # The verified payload reached its final name before cleanup was interrupted.
        shutil.rmtree(backup)
    else:
        backup.replace(target)


def _cached(
    identity: dict[str, Any],
    producer: Callable[[Path], None],
    validator: Callable[[Path], None],
    root: Path | None,
    check_inputs: Callable[[], None] | None = None,
    *,
    refresh: Callable[[Path, list[str]], None] | None = None,
) -> Path:
    from filelock import FileLock

    storage = ((root if root is not None else cache_root()) / "objects").resolve()
    storage.mkdir(parents=True, exist_ok=True)
    key = _digest(identity)
    target = storage / key
    backup = storage / f".{key}.previous"
    with FileLock(str(storage / f"{key}.lock"), timeout=600):
        if check_inputs is not None:
            check_inputs()
        if target.is_symlink() or target.resolve().parent != storage:
            raise ArtifactError("Managed artifact cache must not be a symbolic link")
        if target.exists() and not target.is_dir():
            raise ArtifactError("Managed artifact target is not a directory")
        _recover_publication(target, backup)
        previous = _manifest_files(target, identity) if target.is_dir() else None
        if previous is not None:
            try:
                validator(target)
                if previous == _files(target):
                    return target
            except (OSError, ValueError, ArtifactError):
                pass
        # Build elsewhere on the same filesystem. A failed/cancelled producer
        # never leaves a directory that can be mistaken for a complete input.
        with tempfile.TemporaryDirectory(prefix=f".{key}-", dir=storage) as temporary:
            payload = Path(temporary) / "payload"
            payload.mkdir()
            producer(payload)
            if (
                payload.is_symlink()
                or not payload.is_dir()
                or payload.resolve().parent != Path(temporary).resolve()
            ):
                raise ArtifactError("Invalid managed artifact staging directory")
            files = None
            if refresh is not None and previous is not None:
                # Only request reviewed names. Never use paths from the manifest
                # as download patterns. Verify a forced download before publication.
                files = _files(payload)
                names = identity["required_files"]
                mismatches = [name for name in names if files.get(name) != previous.get(name)]
                if mismatches:
                    refresh(payload, mismatches)
                    files = _files(payload)
                    if any(files.get(name) != previous.get(name) for name in names):
                        raise ArtifactError("Snapshot digest differs from the previous manifest")
            validator(payload)
            if files is None:
                files = _files(payload)
            for name in files:
                _file(payload, name)
            (payload / _MANIFEST).write_text(
                json.dumps(
                    {"schema": _SCHEMA, "input": identity, "files": files}, sort_keys=True, indent=2
                )
                + "\n",
                "utf-8",
            )
            # Keep the old manifest outside the temporary directory until the
            # final rename succeeds. A killed writer leaves a recoverable backup.
            if target.exists():
                target.replace(backup)
            try:
                payload.replace(target)
            finally:
                _recover_publication(target, backup)
    return target


def _ensure_snapshot(spec: SnapshotSpec, root: Path | None, local_override: Path | None) -> Path:
    if local_override is not None:
        local = local_override.expanduser().resolve()
        if not local.is_dir():
            raise ArtifactError(f"Explicit local {spec.name} directory does not exist: {local}")
        _validate_snapshot(local, spec, allow_external=True)
        return local
    return _cached(
        {"kind": "hub-snapshot", **json.loads(json.dumps(asdict(spec)))},
        lambda output: _download(spec, output),
        lambda output: _validate_snapshot(output, spec),
        root,
        refresh=lambda output, names: _fetch(spec, output, names, force=True),
    )


def ensure_model(
    spec: SnapshotSpec, *, cache_dir: Path | None = None, local_override: Path | None = None
) -> Path:
    if spec.repo_type != "model":
        raise ValueError("ensure_model requires a model spec")
    return _ensure_snapshot(spec, cache_dir, local_override)


def ensure_dataset(
    spec: SnapshotSpec, *, cache_dir: Path | None = None, local_override: Path | None = None
) -> Path:
    if spec.repo_type != "dataset":
        raise ValueError("ensure_dataset requires a dataset spec")
    return _ensure_snapshot(spec, cache_dir, local_override)


def ensure_derived(
    *,
    name: str,
    inputs: Mapping[str, Path],
    parameters: Mapping[str, Any],
    builder_version: str,
    required_files: tuple[str, ...],
    builder: Callable[[Path], None],
    cache_dir: Path | None = None,
) -> Path:
    """Cache derived outputs by input bytes, parameters and builder version.

    Include builder source files in inputs when calling existing CLI tools.
    A builder receives a private output directory and may not mutate inputs.
    """
    if not name or not inputs or not builder_version or not required_files:
        raise ValueError("Derived artifacts require name, inputs, builder version and output files")
    for filename in required_files:
        _relative(filename)

    # Keep the caller's paths. A symlink may point elsewhere by the time
    # this process gets the cache lock or the builder finishes.
    def current_sources() -> dict[str, Path]:
        return {key: path.absolute() for key, path in inputs.items()}

    sources = current_sources()

    def fingerprint_inputs() -> dict[str, dict[str, Any]]:
        return {key: file_identity(path.resolve(strict=True)) for key, path in sources.items()}

    fingerprints = fingerprint_inputs()
    identity = json.loads(
        json.dumps(
            {
                "kind": "derived",
                "name": name,
                "inputs": fingerprints,
                "parameters": dict(parameters),
                "builder_version": builder_version,
                "required_files": required_files,
            }
        )
    )

    parameter_digest = _digest(identity["parameters"])

    def check_inputs() -> None:
        if _digest(json.loads(json.dumps(dict(parameters)))) != parameter_digest:
            raise ArtifactError(
                "Derived parameters changed while the builder was running or waiting"
            )
        if current_sources() != sources or fingerprints != fingerprint_inputs():
            raise ArtifactError("Derived input changed while the builder was running or waiting")

    def validate(output: Path) -> None:
        check_inputs()
        for filename in required_files:
            path = _file(output, filename)
            if path.suffix == ".json":
                try:
                    json.loads(path.read_text("utf-8"))
                except (ValueError, UnicodeError) as exc:
                    raise ArtifactError(f"Invalid derived JSON: {filename}") from exc

    return _cached(identity, builder, validate, cache_dir, check_inputs)
