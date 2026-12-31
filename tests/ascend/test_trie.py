# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare the fixed-depth Ascend selector to a full-prefix host reference."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.ascend.sid_reference import SIDReference
from vllm_ascend_native.beam.state import BeamState, advance_beams
from vllm_gr.config import GRConfig
from vllm_gr.config.models import (
    TRIE_TABLE_FORMAT,
    ConstraintBackendKind,
    ConstraintTableSpec,
    DeploymentOptions,
)
from vllm_gr.config.parser import gr_config_from_mapping
from vllm_gr.constraints.artifact import build_trie_artifact, load_trie_artifact
from vllm_gr.constraints.backend import ConstraintMetadata, HostRoots, SelectionRequest
from vllm_gr.constraints.scoring import INVALID_LOGIT
from vllm_gr.platforms.npu.gr.beam.constraints import AscendConstraintBackend

_DIGEST = "sha256:" + "b" * 64
_CATALOGS = [
    [(1, 3, 4, 0), (1, 3, 4, 7), (1, 3, 4, 8), (1, 3, 6, 9), (2, 3, 4, 10)],
    [(1, 3, 4, 11), (1, 3, 4, 12), (1, 3, 6, 8), (2, 3, 4, 7)],
]


def _catalogs(depth: int) -> list[list[tuple[int, ...]]]:
    if depth == 3:
        return [
            [
                (a, (a + b) % 8, (root * 4 + b + c) % 16)
                for a in range(4)
                for b in range(4)
                for c in range(4)
            ]
            for root in range(2)
        ]
    # A shared penultimate token must not erase the earlier branch.
    return [
        [(*p, *([3] * (depth - 5)), p[3]) if depth > 4 else p for p in row] for row in _CATALOGS
    ]


def _spec(tmp_path: Path, depth: int = 4) -> ConstraintTableSpec:
    data = build_trie_artifact(_catalogs(depth), vocab_size=16, tokenizer_digest=_DIGEST)
    path = tmp_path / "trie.safetensors"
    path.write_bytes(data)
    return ConstraintTableSpec(
        path=str(path),
        enabled=True,
        format=TRIE_TABLE_FORMAT,
        max_top_k=4,
        backend=ConstraintBackendKind.PLATFORM,
        tokenizer_digest=_DIGEST,
        artifact_digest="sha256:" + hashlib.sha256(data).hexdigest(),
    )


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_config_and_artifact_guards(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    doc = {
        "gr": {
            "constraint_mode": "table",
            "constraint_table": {
                "format": spec.format,
                "path": spec.path,
                "backend": "platform",
                "max_top_k": 4,
                "digests": {"artifact": spec.artifact_digest, "tokenizer": _DIGEST},
            },
            "beam_width": [4] * 4,
            "candidate_width": [4] * 4,
            "max_decode_steps": 4,
        }
    }
    gr = gr_config_from_mapping(doc)
    config = SimpleNamespace(additional_config={})
    gr.write_to_vllm_config(config)
    assert GRConfig.from_vllm_config(config).constraint_config.table == spec
    assert gr.constraint_depth == 4
    assert replace(gr, beam_max_decode_steps=6).constraint_depth == 4
    with pytest.raises(ValueError, match="depth"):
        build_trie_artifact(
            [[(1, 2, 3, 4), (1, 2, 3, 4, 5)]], vocab_size=16, tokenizer_digest=_DIGEST
        )
    with pytest.raises(ValueError, match="fixed Beam"):
        gr_config_from_mapping(
            {"gr": {**doc["gr"], "beam_width": [4] * 2, "candidate_width": [4] * 2}}
        )
    with pytest.raises(ValueError, match="native Ascend"):
        replace(spec, backend=ConstraintBackendKind.CUDA)
    with pytest.raises(ValueError, match="digest"):
        load_trie_artifact(replace(spec, artifact_digest=_DIGEST), 16)
    with pytest.raises(ValueError, match="tokenizer"):
        load_trie_artifact(replace(spec, tokenizer_digest="sha256:" + "c" * 64), 16)
    with pytest.raises(ValueError, match="vocabulary"):
        load_trie_artifact(spec, 15)
    for path in [(1, 2), (1, 2, 3, 4, 5, 6, 7), (1, 2, 3, 16), (1, 2, 3, -1)]:
        with pytest.raises(ValueError, match="depth"):
            build_trie_artifact([[path]], vocab_size=16, tokenizer_digest=_DIGEST)


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_bytes_are_reproducible(tmp_path: Path) -> None:
    from safetensors.numpy import load

    spec = _spec(tmp_path)
    assert spec.path is not None
    original = Path(spec.path).read_bytes()
    paths = load(original)["paths"]
    assert paths.tolist() == [[r, *sid] for r, catalog in enumerate(_CATALOGS) for sid in catalog]
    reordered = [list(reversed(catalog)) + catalog[:1] for catalog in _CATALOGS]
    for _ in range(8):
        assert build_trie_artifact(reordered, vocab_size=16, tokenizer_digest=_DIGEST) == original

    wrong = original.replace(b"constraint_trie_v1", b"constraint_trie_v2")
    Path(spec.path).write_bytes(wrong)
    with pytest.raises(ValueError, match="format"):
        load_trie_artifact(
            replace(spec, artifact_digest="sha256:" + hashlib.sha256(wrong).hexdigest()), 16
        )


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("reverse", [False, True])  # type: ignore[misc]
def test_trie_profile_covers_widest_root_at_each_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    from vllm_gr.platforms.npu.gr.beam import constraints as candidates
    from vllm_gr.platforms.npu.gr.beam.warmup import _profile_constraint_selection

    catalogs = [
        [(a, 2, c, 4) for a in range(3) for c in range(5)],
        [(1, b, 3, d) for b in range(4) for d in range(7)],
    ]
    if reverse:
        catalogs.reverse()
    spec = _spec(tmp_path)
    assert spec.path is not None
    data = build_trie_artifact(catalogs, vocab_size=16, tokenizer_digest=_DIGEST)
    Path(spec.path).write_bytes(data)
    layout = load_trie_artifact(
        replace(spec, artifact_digest="sha256:" + hashlib.sha256(data).hexdigest()), 16
    )
    assert layout.meta.max_degrees == (3, 4, 5, 7)
    device = torch.device("cpu")
    backend = AscendConstraintBackend(layout, device=device, max_rows=16, max_top_k=4)
    shapes = []
    original = candidates._select_legal_columns

    def observe(
        logits: torch.Tensor, columns: torch.Tensor, legal: torch.Tensor, top_k: int
    ) -> object:
        shapes.append(tuple(logits.shape))
        return original(logits, columns, legal, top_k)

    monkeypatch.setattr(candidates, "_select_legal_columns", observe)
    runner = SimpleNamespace(
        device=device,
        profile_full_logits=lambda rows: torch.zeros(rows, 16),
        beam_execution=SimpleNamespace(
            selection_inputs=lambda *_: {},
            gr_config=GRConfig(
                deployment=DeploymentOptions(
                    beam_width=(4,) * 4, candidate_width=(4,) * 4, beam_batch_sizes=(4,)
                ),
                beam_max_decode_steps=4,
            ),
        ),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
            model_config=SimpleNamespace(dtype=torch.float32),
        ),
    )
    _profile_constraint_selection(runner, backend)
    assert {(4, 3), (16, 4), (16, 5), (16, 7)} <= set(shapes)
    # Three requests with four input beams each. The first request's
    # results can still be live when a full eight-row chunk runs last.
    monkeypatch.setattr(backend, "_chunk", 8)
    early, current = int(reverse), int(not reverse)
    routes = backend.trie_profile_routes(2, 12, (3,))
    assert len(routes) == len(set(routes)) == 4
    assert (current,) * 4 + (early,) * 8 in routes
    assert (early,) * 4 + (current,) * 8 in routes
    assert len(backend.trie_profile_routes(2, 16, (4,))) == 2
    # Same total rows, but only B=3 permits a split at row four.
    assert (early,) * 4 + (current,) * 8 in backend.trie_profile_routes(2, 12, (3, 4))
    # Each request spans more than one chunk. Splitting after the first
    # request leaves 24 rows (three full chunks), not a final short chunk.
    assert (early,) * 12 + (current,) * 24 in backend.trie_profile_routes(2, 36, (3,))
    monkeypatch.setattr(backend, "_chunk", 3)
    assert (early,) * 4 + (current,) * 12 in backend.trie_profile_routes(2, 16, (4,))

    # A shared reservation may group B2 W8 with B3 W5. Only the smaller
    # shape can retain five earlier rows while running a full ten-row chunk.
    from vllm_gr.platforms.npu.gr.beam import warmup

    monkeypatch.setattr(backend, "_chunk", 10)
    monkeypatch.setattr(warmup, "_stage_shapes", lambda *_: [(16, 2), (15, 3)])
    observed = []
    select = backend.select_for_rows

    def record(logits: torch.Tensor, meta: ConstraintMetadata, roots: tuple[int, ...]) -> object:
        if meta.current_step == 2:
            observed.append(roots)
        return select(logits, meta, roots)

    monkeypatch.setattr(backend, "select_for_rows", record)
    _profile_constraint_selection(runner, backend)
    assert (early,) * 5 + (current,) * 10 in observed
    assert (0,) * 8 + (1,) * 8 in observed
    backend.close()


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_rejects_noncanonical_rows(tmp_path: Path) -> None:
    import numpy as np
    from safetensors.numpy import save

    spec = _spec(tmp_path)
    assert spec.path is not None
    rows = [
        ([[0, 1, 2, 3, 4], [2, 1, 2, 3, 5]], "contiguous"),
        ([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]], "duplicate"),
        ([[0, 1, 2, 3, 4], [0, 1, 2, 3, 2]], "sorted"),
        ([[0, 1, 2, 3, 16]], "vocabulary"),
    ]
    for paths, error in rows:
        data = save(
            {"paths": np.array(paths, dtype=np.int32)},
            metadata={
                "format": TRIE_TABLE_FORMAT,
                "depth": "4",
                "vocab_size": "16",
                "tokenizer_digest": _DIGEST,
            },
        )
        Path(spec.path).write_bytes(data)
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        with pytest.raises(ValueError, match=error):
            load_trie_artifact(replace(spec, artifact_digest=digest), 16)


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_rejects_noninteger_tensor_header(tmp_path: Path) -> None:
    import json

    spec = _spec(tmp_path)
    assert spec.path is not None
    path = Path(spec.path)
    data = path.read_bytes()
    offset = 8 + int.from_bytes(data[:8], "little")
    for field, index, value in (("shape", 1, 5.0), ("data_offsets", 0, False)):
        header = json.loads(data[8:offset])
        header["paths"][field][index] = value
        encoded = json.dumps(header).encode()
        malformed = len(encoded).to_bytes(8, "little") + encoded + data[offset:]
        path.write_bytes(malformed)
        digest = "sha256:" + hashlib.sha256(malformed).hexdigest()
        with pytest.raises(ValueError, match="paths tensor"):
            load_trie_artifact(replace(spec, artifact_digest=digest), 16)


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_dead_prefix_zero_token_and_tied_cutoff(tmp_path: Path) -> None:
    table = load_trie_artifact(_spec(tmp_path), 16)
    backend = AscendConstraintBackend(
        table, device=torch.device("cpu"), dtype=torch.float32, max_rows=4, max_top_k=4
    )
    prefixes = torch.tensor(
        [[1, 3, 4, 0], [1, 3, 4, 0], [7, 3, 4, 0], [1, 3, 5, 0]], dtype=torch.int32
    )
    temps = torch.tensor([0.0, 2.0, 1.0, 0.5])
    logits = torch.zeros(4, 16)
    logits[:, 15] = 100.0
    logits[1, 12] = 2.0
    roots = (0, 1, 0, 1)
    result = backend.select_request(
        logits, SelectionRequest(prefixes, temps, 3, 2, HostRoots(roots))
    )
    assert backend.info.capabilities.host_routing
    assert not backend.info.capabilities.fixed_output
    assert result.token_ids.tolist() == [[0, 7], [12, 11], [0, 0], [0, 0]]
    assert result.valid_mask.tolist() == [[True, True]] * 2 + [[False, False]] * 2
    torch.testing.assert_close(result.logprobs[0], logits[0].log_softmax(0)[[0, 7]])
    torch.testing.assert_close(result.logprobs[1], (logits[1] / temps[1]).log_softmax(0)[[12, 11]])
    assert (result.logprobs[2:] == INVALID_LOGIT).all()
    meta = ConstraintMetadata(prefixes, temps, 3, 2, torch.tensor(roots, dtype=torch.int32))
    torch.testing.assert_close(backend.select(logits, meta).logprobs, result.logprobs)
    with pytest.raises(ValueError, match="trie_id"):
        backend.select_for_rows(logits, meta, (0, 1, 2, 0))
    with pytest.raises(ValueError, match="current_step"):
        backend.select(logits, replace(meta, current_step=4))
    backend.close()
    with pytest.raises(RuntimeError, match="closed"):
        backend.select(logits, meta)


@pytest.mark.parametrize(  # type: ignore[misc]
    "target",
    [
        pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
        pytest.param("npu:0", marks=[pytest.mark.l2, pytest.mark.npu_test]),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_trie_legal_negative_infinity_is_not_padding(
    tmp_path: Path, target: str, dtype: torch.dtype
) -> None:
    if target != "cpu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("No usable Ascend NPU")
    device = torch.device(target)
    backend = AscendConstraintBackend(
        load_trie_artifact(_spec(tmp_path), 16), device=device, dtype=dtype, max_rows=2, max_top_k=3
    )
    # Root 0 allows {4, 6} after (1, 3) and only {4} after (2, 3).
    prefixes = torch.tensor([[1, 3, 0, 0], [2, 3, 0, 0]], dtype=torch.int32, device=device)
    logits = torch.zeros((2, 16), dtype=dtype, device=device)
    logits[:, 4] = -torch.inf
    request = SelectionRequest(prefixes, torch.ones(2, device=device), 2, 3, HostRoots((0, 0)))
    result = backend.select_request(logits, request)
    assert result.token_ids.tolist() == [[6, 4, 0], [4, 0, 0]]
    assert result.valid_mask.tolist() == [[True, True, False], [True, False, False]]
    scores = result.logprobs.cpu()
    assert torch.isneginf(scores[0, 1]) and torch.isneginf(scores[1, 0])
    assert (scores[~result.valid_mask.cpu()] == INVALID_LOGIT).all()
    backend.close()


@pytest.mark.parametrize("batch", [1, 4])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "target",
    [
        pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
        pytest.param("npu:0", marks=[pytest.mark.l2, pytest.mark.npu_test]),
    ],
)
@pytest.mark.parametrize(  # type: ignore[misc]
    ("widths", "candidates"),
    [
        pytest.param((2, 4, 2), (2, 4, 2), id="3-vary-beams"),
        pytest.param((4, 4, 4), (4, 2, 1), id="3-vary-candidates"),
        *(pytest.param((4,) * d, (4,) * d, id=str(d)) for d in (4, 5, 6)),
    ],
)
def test_trie_candidates_and_survivors(
    tmp_path: Path, batch: int, target: str, widths: tuple[int, ...], candidates: tuple[int, ...]
) -> None:
    if target != "cpu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("No usable Ascend NPU")
    device = torch.device(target)
    depth = len(widths)
    DeploymentOptions(beam_width=widths, candidate_width=candidates)
    table = load_trie_artifact(_spec(tmp_path, depth), 16)
    backend = AscendConstraintBackend(
        table, device=device, dtype=torch.float16, max_rows=batch * 4, max_top_k=4
    )
    workspace = None
    if device.type == "npu":
        from vllm_ascend_native.ops.triton.beam_kernel import BeamAdvanceWorkspace

        workspace = BeamAdvanceWorkspace(batch, 4, 4, depth, device)
    reference = SIDReference(_catalogs(depth), depth=depth, vocab_size=16)
    state: BeamState | None = None
    oracle: BeamState | None = None
    generator = torch.Generator().manual_seed(619)
    for step, k in enumerate(candidates):
        width = 1 if step == 0 else widths[step - 1]
        rows = batch * width
        roots = tuple(b % 2 for b in range(batch) for _ in range(width))
        prefixes = torch.zeros((rows, depth), dtype=torch.int32, device=device)
        if state is not None:
            prefixes[:, :step].copy_(state.sequences.reshape(rows, step))
        logits = torch.randn((rows, 16), generator=generator).half()
        temps = torch.tensor([0.0, 0.5, 1.0, 2.0] * rows)[:rows]
        meta = ConstraintMetadata(prefixes, temps.to(device), step, k)
        actual = backend.select_for_rows(logits.to(device), meta, roots)
        host_prefixes: list[tuple[int, ...]] = (
            [()] * rows
            if oracle is None
            else [tuple(row) for row in oracle.sequences.reshape(rows, step).tolist()]
        )
        expected = reference.select(logits, temps, roots, host_prefixes, k)
        torch.testing.assert_close(actual.valid_mask.cpu(), expected.valid_mask)
        torch.testing.assert_close(actual.token_ids.cpu(), expected.token_ids)
        torch.testing.assert_close(
            actual.logprobs.cpu(),
            expected.logprobs.masked_fill(~expected.valid_mask, INVALID_LOGIT),
            atol=1e-5,
            rtol=1e-5,
        )
        state, parents = advance_beams(
            state,
            actual.token_ids,
            actual.logprobs,
            actual.valid_mask,
            batch_size=batch,
            output_width=widths[step],
            workspace=workspace,
        )
        oracle, expected_parents = advance_beams(
            oracle,
            expected.token_ids,
            expected.logprobs,
            expected.valid_mask,
            batch_size=batch,
            output_width=widths[step],
        )
        torch.testing.assert_close(parents.cpu(), expected_parents)
        torch.testing.assert_close(state.sequences.cpu(), oracle.sequences)
        torch.testing.assert_close(state.scores.cpu(), oracle.scores, atol=1e-5, rtol=1e-5)
    backend.close()


@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.l1  # type: ignore[misc]
def test_trie_readiness_checks_every_root_and_closes_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import weakref
    from functools import partial

    from vllm_gr.constraints import loader

    spec = _spec(tmp_path, 6)
    layouts: list[weakref.ReferenceType[object]] = []

    def validate(**options: object) -> None:
        assert not layouts
        assert options == {
            "device": torch.device("cpu"),
            "dtype": torch.float32,
            "max_rows": 4,
            "max_top_k": 4,
        }

    def watch_layout(config: ConstraintTableSpec, vocab_size: int) -> object:
        table = load_trie_artifact(config, vocab_size)
        layouts.append(weakref.ref(table))
        return table

    platform = SimpleNamespace(
        backend_id="ascend",
        validate_constraint_backend=validate,
        create_constraint_backend=partial(AscendConstraintBackend, defer_readiness=True),
    )
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", lambda: platform)
    monkeypatch.setattr(loader, "load_trie_artifact", watch_layout)
    original = AscendConstraintBackend.select_for_readiness
    visits: list[tuple[int, int]] = []
    failed: list[AscendConstraintBackend] = []

    def check(
        self: AscendConstraintBackend, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> object:
        assert layouts[-1]() is None
        assert metadata.trie_ids is not None
        key = (int(metadata.trie_ids[0]), metadata.current_step)
        visits.append(key)
        out = original(self, logits, metadata)
        if key == (1, 5):
            failed.append(self)
            out.logprobs[~out.valid_mask] = -torch.inf
        return out

    monkeypatch.setattr(AscendConstraintBackend, "select_for_readiness", check)
    with pytest.raises(RuntimeError, match="padding"):
        loader.load_constraint_backend(
            spec, device=torch.device("cpu"), vocab_size=16, dtype=torch.float32, max_rows=4
        )
    assert visits == [(root, step) for root in range(2) for step in range(6)]
    assert failed[0].state.name == "CLOSED"


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.l2  # type: ignore[misc]
def test_trie_readiness_without_device_index(tmp_path: Path) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm_gr.constraints.backend import BackendState
    from vllm_gr.constraints.loader import load_constraint_backend

    backend = load_constraint_backend(
        _spec(tmp_path), device=torch.device("npu"), vocab_size=16, dtype=torch.float16, max_rows=4
    )
    assert backend is not None
    try:
        assert backend.state is BackendState.READY
        with pytest.raises(ValueError, match="same device"):
            backend.select_request(
                torch.zeros(1, 16, dtype=torch.float16),
                SelectionRequest(
                    torch.zeros(1, 4, dtype=torch.int32), torch.ones(1), 0, 2, HostRoots((0,))
                ),
            )
    finally:
        backend.close()
