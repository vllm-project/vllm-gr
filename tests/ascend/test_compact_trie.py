# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare compact and full logits on identical fixed-depth catalog states."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_ascend_native.beam.state import PackedSuffixKV
from vllm_gr.constraints.backend import (
    BackendState,
    ConstraintMetadata,
    ConstraintOutput,
    HostRoots,
    SelectionRequest,
)
from vllm_gr.constraints.layout.trie import TrieLayout
from vllm_gr.platforms.npu.gr.beam.constraints import AscendConstraintBackend
from vllm_gr.platforms.npu.gr.beam.projection import StageProjection

_DEVICES = [
    pytest.param("cpu", marks=[pytest.mark.l1, pytest.mark.cpu_test]),
    pytest.param("npu:0", marks=[pytest.mark.l2, pytest.mark.npu_test]),
]


def _device(target: str) -> torch.device:
    if target != "cpu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("No usable Ascend NPU")
    return torch.device(target)


def _layout(paths: list[tuple[int, ...]], vocab: int) -> TrieLayout:
    return TrieLayout.from_paths(
        np.array(sorted(paths), dtype=np.int32),
        vocab_size=vocab,
        tokenizer_digest="sha256:" + "a" * 64,
        artifact_digest="sha256:" + "b" * 64,
    )


@pytest.mark.parametrize("target", _DEVICES)  # type: ignore[misc]
@pytest.mark.parametrize("fail_compact", [False, True])  # type: ignore[misc]
@pytest.mark.parametrize("change", ["degree", "vocabulary", "multi_root"])  # type: ignore[misc]
def test_compact_trie_reload_profiles_both_widths(
    monkeypatch: pytest.MonkeyPatch, fail_compact: bool, change: str, target: str
) -> None:
    pytest.importorskip("vllm")
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.platforms.npu.gr.beam.runner import (
        SuffixMemoryBudget,
        constraint_preparer,
    )
    from vllm_gr.platforms.npu.gr.beam.warmup import validate_constraint_activation
    from vllm_gr.v1.worker import hot_update

    device = _device(target)
    model = SimpleNamespace(
        lm_head=torch.nn.Linear(2, 512, bias=False, device=device),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    runner = SimpleNamespace(
        device=device,
        get_model=lambda: model,
        beam_execution=None,
        profile_constraint_prefill=lambda _: None,
        profile_constraint_decode=lambda _: None,
        synchronize=lambda: torch.npu.synchronize() if device.type == "npu" else None,
        vllm_config=SimpleNamespace(
            additional_config={},
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
            model_config=SimpleNamespace(
                get_vocab_size=lambda: 512, dtype=torch.float32, head_dtype=None
            ),
        ),
    )

    def backend(size: int, offset: int = 0) -> AscendConstraintBackend:
        paths: list[tuple[int, ...]] = [
            (0, p, 2, 3, p * offset + i) for p in range(2) for i in range(size)
        ]
        if change == "multi_root":
            # (129, 129) -> (129, 128) changes neither the union nor the padded stride.
            paths = [(r, 1, 2, 3, i) for r in range(2) for i in range(129 - r * offset)]
        layout = _layout(paths, 512)
        return AscendConstraintBackend(layout, device=device, max_top_k=4, max_rows=16)

    # Disjoint children can widen the aligned projection without changing any degree.
    active = backend(2 if change == "degree" else 65)
    tables = hot_update.versioned_constraint_table(
        runner,
        active,
        validate_activation=validate_constraint_activation,
        prepare_backend=constraint_preparer(
            {"stage_lm_head": True, "enable_sid_fastpaths": True}, expected_depth=4
        ),
    )
    runner.constraint_backend = tables
    runner.beam_execution = SimpleNamespace(
        gr_config=GRConfig(beam_max_width=4, deployment=DeploymentOptions(beam_batch_sizes=(4,))),
        suffix_memory_budget=lambda: SuffixMemoryBudget(None, None, {}, 3),
    )
    offset = 1 if change == "multi_root" else 65
    replacement = backend(3) if change == "degree" else backend(65, offset=offset)
    width = 128 if change == "degree" else 256
    monkeypatch.setattr(hot_update, "_load_trie", lambda *_: replacement)
    select = replacement.select_for_rows
    shapes = set()
    last_roots: list[int] = []

    def probe(
        logits: torch.Tensor, metadata: ConstraintMetadata, roots: tuple[int, ...]
    ) -> ConstraintOutput:
        assert replacement.enable_narrow_trie
        shapes.add((metadata.current_step, *logits.shape))
        result = select(logits, metadata, roots)
        if metadata.current_step == 3 and len(set(roots)) == 1:
            assert logits.shape == (16, width)
            last_roots.append(roots[0])
            if fail_compact and (change != "multi_root" or roots[0] == 1):
                raise RuntimeError("compact probe failed")
        return result

    monkeypatch.setattr(replacement, "select_for_rows", probe)
    try:
        if fail_compact:
            with pytest.raises(RuntimeError, match="compact probe failed"):
                tables.reload("wider", "v2")
            assert replacement.state is BackendState.CLOSED
            assert tables.current is active and active.stage_projection is not None
            old_width = 256 if change == "multi_root" else 128
            hidden = torch.ones(1, 2, device=device)
            assert active.stage_projection.compute_logits(hidden, 0).shape == (1, old_width)
        else:
            assert tables.reload("wider", "v2") is replacement
            assert tables.current is replacement
        assert last_roots == ([0, 1] if change == "multi_root" else [0])
        assert shapes == {(step, 4 if step == 0 else 16, width) for step in range(4)}
    finally:
        tables.close()


@pytest.mark.parametrize("target", _DEVICES)  # type: ignore[misc]
@pytest.mark.parametrize("depth", [3, 4, 5, 6])  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_compact_trie_projection(target: str, depth: int, dtype: torch.dtype) -> None:
    device = _device(target)
    width, vocab = 4, 1024
    common = (0,) + tuple(range(7, 7 + depth - 2))
    paths = [
        (root, *common, token)
        for root, tokens in enumerate(((0, 501, 1023), (0, 501, 1001)))
        for token in tokens
    ]
    paths += [(root, 1023, *common[1:], 73) for root in (0, 1)]
    backend = AscendConstraintBackend(
        _layout(paths, vocab), device=device, max_top_k=width, max_rows=4, dtype=dtype
    )
    try:
        backend.prepare_stage_vocab(True)
        stage_vocab = backend.stage_vocab
        assert stage_vocab is not None and stage_vocab.vocab_size == 128
        weight = (torch.arange(vocab * 16).reshape(vocab, 16) % 43).to(device, dtype)
        projection = StageProjection(weight, stage_vocab)
        hidden = torch.eye(16, dtype=dtype, device=device)[:4]
        full = hidden @ weight.T
        prefixes = torch.tensor(
            [(*common, 0), (*common, 0), (1023, *common[1:], 0), (999, *common[1:], 0)],
            dtype=torch.int32,
            device=device,
        )
        temps = torch.tensor([0.0, 0.5, 1.0, 2.0], device=device)
        for step in range(depth):
            request = SelectionRequest(prefixes, temps, step, width, HostRoots((0, 1, 0, 1)))
            reference = backend.select_request(full, request)
            compact = projection.compute_logits(hidden, step)
            result = backend.select_request(compact, request)
            # Full and compact domains have different probability mass.
            ids = stage_vocab.stage_token_ids[step].cpu().long()
            expected = torch.full_like(full.cpu(), -torch.inf)
            expected[:, ids] = full.cpu()[:, ids]
            scales = temps.cpu().double()
            scales[scales == 0] = 1
            scores = (expected.double() / scales[:, None]).log_softmax(1)
            mask = result.valid_mask.cpu()
            torch.testing.assert_close(
                result.logprobs.cpu()[mask],
                scores.gather(1, result.token_ids.cpu().long())[mask].float(),
                rtol=2e-5,
                atol=2e-5,
            )
            for field in ("token_ids", "valid_mask"):
                torch.testing.assert_close(
                    getattr(result, field).cpu(), getattr(reference, field).cpu(), rtol=0, atol=0
                )
        assert not result.valid_mask[-1].any()
        projection.close()
    finally:
        backend.close()
    assert backend.state is BackendState.CLOSED


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
def test_compact_trie_disabled_when_no_savings() -> None:
    layout = _layout([(0, x, 0, 0, 0) for x in range(128)], 128)
    backend = AscendConstraintBackend(layout, device=torch.device("cpu"), max_top_k=4, max_rows=4)
    try:
        backend.prepare_stage_vocab(True)
        assert backend.stage_vocab is None
        assert not backend.info.capabilities.sliced_logits
    finally:
        backend.close()


@pytest.mark.parametrize("target", _DEVICES)  # type: ignore[misc]
def test_separate_kv_reorder_reuses_one_plane(target: str) -> None:
    device = _device(target)
    bank = PackedSuffixKV(("first", "second"), 2, 4, 2, 3, 4, device=device, dtype=torch.float32)
    data = torch.arange(bank.storage.numel(), dtype=torch.float32).reshape(bank.storage.shape)
    bank.storage.copy_(data)
    scratch = bank.new_scratch(separate_kv=True)
    assert 2 * scratch.numel() == bank.storage.numel()
    addr = bank.storage.data_ptr()
    parents = torch.tensor([[3, 1, 3, 0], [0, 2, 1, 1]])
    expected = torch.stack(
        [data[:, :, i].index_select(2, row) for i, row in enumerate(parents)], dim=2
    )
    bank.reorder_to(bank, parents.to(device), scratch)
    assert bank.storage.data_ptr() == addr
    torch.testing.assert_close(bank.storage.cpu(), expected)
