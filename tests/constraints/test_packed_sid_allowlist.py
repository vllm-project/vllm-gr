# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Packed request validation and replay against canonical multi-Trie compilation."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import numpy as np
import pytest
import torch

from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.sid_allowlist import PackedSIDs
from vllm_gr.constraints.table import CONSTRAINT_TABLE_TENSOR_NAMES
from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest

pytestmark = pytest.mark.cpu_test


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("offsets", [[], [0], [1, 2], [0, 1], [0, 0, 2], [0, 2, 1, 2]])  # type: ignore[misc]
def test_invalid_partition(offsets: list[int]) -> None:
    with pytest.raises(ValueError, match="offsets"):
        PackedSIDs(np.zeros((2, 3), np.int32), np.array(offsets, np.int32))


@pytest.mark.l1  # type: ignore[misc]
def test_no_lossy_casts_or_empty_groups() -> None:
    packed = PackedSIDs.from_lists([[(1, 2, 3)] * 2, [(7, 8, 9)]])
    assert packed.offsets.tolist() == [0, 2, 3]
    assert packed.values.tolist() == [[1, 2, 3], [1, 2, 3], [7, 8, 9]]
    for values in [
        np.zeros((3, 3), np.float32),
        np.zeros((3, 2), np.int32),
        np.zeros((3, 6), np.int32)[:, ::2],
    ]:
        with pytest.raises(ValueError):
            PackedSIDs(values, packed.offsets)
    bad: list[Any] = [[None], [[], [(1, 1, 1)]], [[(1, True, 3)]], [[(1, 1, 8192)]], [[(1, 2)]]]
    for groups in bad:
        with pytest.raises(ValueError):
            PackedSIDs.from_lists(groups)


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.gpu_test  # type: ignore[misc]
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")  # type: ignore[misc]
@pytest.mark.parametrize("capture", [True, False])  # type: ignore[misc]
def test_packed_replay_and_reuse(capture: bool) -> None:
    from vllm_gr.constraints.loader import _upload_cuda_backend
    from vllm_gr.constraints.packed_cuda_allowlist import PackedBuilder

    class ToyTokenizer:
        vocab = {f"<s_{s}_{i}>": j * 8192 + i for j, s in enumerate("abc") for i in range(8192)}

        def get_vocab(self) -> dict[str, int]:
            return self.vocab

        def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
            return [self.vocab.get(token, -1) for token in tokens]

    tokenizer = ToyTokenizer()
    compiler = ConstraintTableArtifactCompiler(
        tokenizer, len(tokenizer.vocab), tokenizer_digest=compute_tokenizer_digest(tokenizer)
    )
    device = torch.device("cuda", torch.accelerator.current_device_index())
    doc = compile_relations_json([("<s_a_0>", "<s_b_0>", "<s_c_8191>")])
    initial = compiler.compile_tries([doc] * 8)
    base, cases = _upload_cuda_backend(initial, device=device, max_top_k=4, max_rows=32)
    with closing(base):
        base.verify(cases=cases, device=device, dtype=torch.float16, max_rows=32)
        base.mark_ready()
        builder = PackedBuilder(tokenizer.vocab, base, capture=capture)
        with pytest.raises(ValueError, match="complete OneRec"):
            PackedBuilder({}, base)
        rng = np.random.default_rng(1701)
        addresses: dict[tuple[int, int], list[int]] = {}
        # Change boundaries, contents, live tail and root count. Cover both
        # sides of a tile and evict the oldest of two resident graphs.
        for sizes in (
            [256, 1],
            [3, 509],
            [311, 24],
            [254, 1],
            [1, 255],
            [1, 256],
            [3, 510],
            [1],
            [1000, 1, 1, 1, 1, 1, 1, 1],
            [256, 1],
        ):
            groups = [rng.integers(0, 4, size=(n, 3)).tolist() for n in sizes]
            if sizes == [311, 24]:
                groups = [[[1, 1, 1]] * 311, [[1, 1, 2]] * 24]
            packed = PackedSIDs.from_lists(groups)
            docs = [
                compile_relations_json(
                    sorted({(f"<s_a_{a}>", f"<s_b_{b}>", f"<s_c_{c}>") for a, b, c in group})
                )
                for group in groups
            ]
            expected = compiler.compile_tries(docs)
            payload = packed.snapshot()
            key = (len(sizes), max(256, 1 << (sum(sizes) - 1).bit_length()))
            reused = key in builder.buckets
            with builder.borrow(payload, base) as candidate:
                # Only the valid prefix is defined. The single-root bucket has an extra empty root.
                for name, values in zip(
                    CONSTRAINT_TABLE_TENSOR_NAMES, candidate.tables(), strict=True
                ):
                    valid = getattr(expected, name)
                    actual = values.cpu().numpy()
                    np.testing.assert_array_equal(actual[: len(valid)], valid)
                    if name == "prefix1_pair_keys":
                        assert (actual[len(valid) :] == np.iinfo(np.int64).max).all()
                assert candidate._first_token_offsets is not None
                np.testing.assert_array_equal(
                    candidate._first_token_offsets.cpu().numpy()[: len(sizes) + 1],
                    expected.root_offsets,
                )
                current = [t.data_ptr() for t in builder.buckets[key].arrays]
                if reused:
                    assert addresses[key] == current
                addresses[key] = current
                assert len(builder.buckets) <= 2
                with pytest.raises(RuntimeError, match="already in use"):
                    with builder.borrow(payload, base):
                        pytest.fail("nested lease")
        assert builder.captures == (6 if capture else 0)
        assert builder.replays == (10 if capture else 0)
        with pytest.raises(RuntimeError, match="downstream"):
            with builder.borrow(payload, base):
                raise RuntimeError("downstream failed")
        good = PackedSIDs.from_lists([[(3, 2, 1)]])
        with builder.borrow(good.snapshot(), base) as candidate:
            assert candidate.tables()[-1].tolist() == [tokenizer.vocab["<s_c_1>"]]


@pytest.mark.l1  # type: ignore[misc]
def test_snapshot_and_compact_wire() -> None:
    import msgspec
    from vllm.v1.serial_utils import MsgpackEncoder

    from tests.helpers.beam_requests import make_batch_request
    from vllm_gr.v1.beam.batch_contracts import PackedSIDPayload
    from vllm_gr.v1.engine.beam_admission import validate_gr_request
    from vllm_gr.v1.engine.codec import (
        build_engine_core_decoders,
        decode_engine_core_payload,
    )
    from vllm_gr.v1.engine.wire import GRRequestType

    a = np.array([[0, 1, 8191]], dtype=np.int32)
    b = np.array([0, 1], dtype=np.int32)
    source = PackedSIDs(a, b)
    payload = source.snapshot()
    a.fill(-1)
    assert payload.values.tolist() == [[0, 1, 8191]]
    with pytest.raises(ValueError):
        source.snapshot()
    a.fill(0)
    b[1] = 0
    with pytest.raises(ValueError):
        source.snapshot()
    for n in [1, 257, 100000]:
        x = PackedSIDPayload(np.zeros((n, 3), np.uint16), (0, n))
        request = msgspec.structs.replace(make_batch_request(), packed_sids=x)
        frames = list(MsgpackEncoder().encode(request))
        got = decode_engine_core_payload(
            build_engine_core_decoders(None), GRRequestType.SUBMIT_GR_SESSION, frames
        )
        validate_gr_request(got, trie_count=2)
        np.testing.assert_array_equal(got.packed_sids.values, x.values)
    for raw in [
        np.ones((1, 3), np.float32),
        np.zeros((1, 2), np.uint16),
        np.full((1, 3), 8192, np.uint16),
    ]:
        with pytest.raises(ValueError):
            PackedSIDPayload(raw, (0, 1)).validate(1)
    with pytest.raises(ValueError, match="three effective"):
        validate_gr_request(
            msgspec.structs.replace(make_batch_request(max_tokens=2), packed_sids=payload)
        )
