# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Unit tests for BeamPrefillGraphRunner."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.helpers.gr_config import engine_config
from vllm_gr.v1.worker import prefill_graph_common
from vllm_gr.v1.worker.prefill_graph_runner import BeamPrefillGraphRunner


@pytest.fixture(autouse=True)  # type: ignore
def _select_npu_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.helpers.ascend_platform import AscendGRPlatform

    monkeypatch.setattr(
        "vllm_gr.v1.worker.prefill_graph_runner.get_current_gr_platform", AscendGRPlatform
    )


class MockModelRunner:
    def __init__(self, **options: Any) -> None:
        self.device = torch.device("cpu")
        self.vllm_config: Any = engine_config(**options)


def test_match_bucket_standard() -> None:
    runner = MockModelRunner()
    graph_runner = BeamPrefillGraphRunner(runner, buckets=[512, 1024, 2048, 4096])

    # Requests use the smallest captured bucket that can hold them.
    assert graph_runner.match_bucket(400) == 512
    assert graph_runner.match_bucket(750) == 1024
    assert graph_runner.match_bucket(2000) == 2048
    assert graph_runner.match_bucket(4097) is None


def test_match_bucket_dense_default_range() -> None:
    graph_runner = BeamPrefillGraphRunner(MockModelRunner())

    # Without the bound override the grid is the plain step range: every total
    # maps to the same bucket it did before the small buckets existed, so a
    # 128-token or 17-token cache hit still replays in the graph it used to.
    assert graph_runner.match_bucket(1) == 128
    assert graph_runner.match_bucket(16) == 128
    assert graph_runner.match_bucket(17) == 128
    assert graph_runner.match_bucket(128) == 128
    assert graph_runner.match_bucket(129) == 256
    assert graph_runner.match_bucket(8192) == 8192
    assert graph_runner.match_bucket(8193) is None


def test_match_bucket_small_buckets_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    graph_runner = BeamPrefillGraphRunner(MockModelRunner(prefill_kv_bound=1024))

    # With the override set, an exact small bucket serves the cache-hit tails:
    # tail 1 (a separate gemv shape) gets bucket 1, tails 2..16 get bucket 16,
    # and everything above keeps the step range.
    assert graph_runner.match_bucket(1) == 1
    assert graph_runner.match_bucket(16) == 16
    assert graph_runner.match_bucket(17) == 128
    assert graph_runner.match_bucket(128) == 128
    assert graph_runner.match_bucket(129) == 256


def test_get_prefill_logit_indices() -> None:
    runner = MockModelRunner()
    graph_runner = BeamPrefillGraphRunner(runner)
    indices = graph_runner.get_prefill_logit_indices([200, 300])
    # 200 tokens -> end at index 199; + 300 tokens -> end at index 499
    assert indices == [199, 499]


def test_is_prefill_phase_batch() -> None:
    from types import SimpleNamespace

    import numpy as np

    from vllm_gr.v1.worker.prefill_graph_runner import is_prefill_phase_batch

    def make_batch(
        computed: list[int], prompt: list[int], **extra: Any
    ) -> tuple[SimpleNamespace, SimpleNamespace]:
        req_ids = [f"r{i}" for i in range(len(computed))]
        input_batch = SimpleNamespace(
            num_computed_tokens_cpu=np.array(computed),
            num_prompt_tokens=np.array(prompt),
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        )
        runner = SimpleNamespace(input_batch=input_batch)
        fields = {
            "beam_data": {},
            "scheduled_spec_decode_tokens": {},
            "scheduled_encoder_inputs": {},
            "num_scheduled_tokens": {req_id: 1 for req_id in req_ids},
        }
        fields.update(extra)
        return runner, SimpleNamespace(**fields)

    # First chunks (num_computed == 0 < num_prompt) -> True.
    runner, output = make_batch([0, 0], [128, 64])
    assert is_prefill_phase_batch(runner, output) is True

    # Cached / chunked prefill continuations -> True (cached prefill supported).
    runner, output = make_batch([30, 32], [128, 64])
    assert is_prefill_phase_batch(runner, output) is True

    # Ordinary decode mixed in (num_computed == num_prompt) -> False.
    runner, output = make_batch([128, 32], [128, 64])
    assert is_prefill_phase_batch(runner, output) is False

    # Beam decode -> False.
    runner, output = make_batch([0, 0], [128, 64], beam_data={"r1": {"is_beam_decode": True}})
    assert is_prefill_phase_batch(runner, output) is False

    # Spec decode / encoder batches -> False.
    runner, output = make_batch([0, 0], [128, 64], scheduled_spec_decode_tokens={"r1": [7]})
    assert is_prefill_phase_batch(runner, output) is False
    runner, output = make_batch([0, 0], [128, 64], scheduled_encoder_inputs={"r1": [0]})
    assert is_prefill_phase_batch(runner, output) is False

    # Empty batch -> False.
    runner, output = make_batch([], [])
    assert is_prefill_phase_batch(runner, output) is False

    # Non-dense row mapping: scheduled requests live on scattered rows, and a
    # stale decode row sits in position 0. Positional indexing would reject
    # this batch; the row mapping admits it (all scheduled rows are prefill).
    scrambled_input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([10, 100, 5]),
        num_prompt_tokens=np.array([20, 100, 10]),
        req_id_to_index={"rA": 2, "rB": 0},
    )
    scrambled_runner = SimpleNamespace(input_batch=scrambled_input_batch)
    scrambled_output = SimpleNamespace(
        beam_data={},
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"rA": 1, "rB": 1},
    )
    assert is_prefill_phase_batch(scrambled_runner, scrambled_output) is True

    # The same layout with a decode request scheduled on a non-positional row
    # is correctly rejected (positional indexing would have missed it).
    decode_scrambled_input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([5, 0, 100]),
        num_prompt_tokens=np.array([10, 20, 100]),
        req_id_to_index={"rA": 2, "rB": 1},
    )
    decode_scrambled_runner = SimpleNamespace(input_batch=decode_scrambled_input_batch)
    assert is_prefill_phase_batch(decode_scrambled_runner, scrambled_output) is False

    # A scheduled request missing from the row mapping fails the check.
    missing_row_input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([0]),
        num_prompt_tokens=np.array([10]),
        req_id_to_index={},
    )
    missing_row_runner = SimpleNamespace(input_batch=missing_row_input_batch)
    assert is_prefill_phase_batch(missing_row_runner, scrambled_output) is False

    # Missing input-batch state -> False.
    output = SimpleNamespace(
        beam_data={},
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r1": 1},
    )
    assert is_prefill_phase_batch(SimpleNamespace(input_batch=None), output) is False


def test_is_prefill_graph_enabled() -> None:
    from vllm_gr.v1.worker.prefill_graph_runner import is_prefill_graph_enabled

    assert is_prefill_graph_enabled(MockModelRunner())
    assert not is_prefill_graph_enabled(MockModelRunner(prefill_graph_enabled=False))


def test_npu_gates_allow_prefill_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(prefill_graph_common, "is_npu_platform", lambda: True)
    from vllm_gr.v1.worker.prefill_graph_runner import (
        is_prefill_graph_enabled,
        is_prefill_phase_batch,
    )

    assert is_prefill_graph_enabled(MockModelRunner())
    assert not is_prefill_graph_enabled(MockModelRunner(prefill_graph_enabled=False))

    # Prefill-phase batches classify as prefill-phase on NPU.
    import numpy as np

    input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([0]),
        num_prompt_tokens=np.array([128]),
        req_id_to_index={"r1": 0},
    )
    runner = SimpleNamespace(input_batch=input_batch)
    output_std = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r1")],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        beam_data={},
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r1": 1},
    )
    assert is_prefill_phase_batch(runner, output_std) is True


def test_multi_req_graph_buffers() -> None:
    runner = MockModelRunner()
    graph_runner = BeamPrefillGraphRunner(runner, buckets=[1024])
    # NPU replays a bucket only once its capture entry is registered.
    graph_runner.entries[1024] = object()
    buf = graph_runner.buffers[1024]

    # Initially empty
    assert not graph_runner.has_captured_graph(1024, num_reqs=1)
    assert not graph_runner.has_captured_graph(1024, num_reqs=4)

    # Set mock graphs for 1..8 requests
    for r in range(1, 9):
        buf.captured_graphs[r] = f"mock_graph_{r}"
        buf.output_bufs[r] = torch.zeros(1024)

    for r in range(1, 9):
        assert graph_runner.has_captured_graph(1024, num_reqs=r)
    # > 8 requests not captured
    assert not graph_runner.has_captured_graph(1024, num_reqs=9)


def test_platform_dispatcher(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.helpers.ascend_platform import AscendGRPlatform
    from tests.helpers.cuda_platform import CudaGRPlatform
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.v1.worker import prefill_graph_runner as dispatcher
    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    runner = MockModelRunner()
    monkeypatch.setattr(dispatcher, "get_current_gr_platform", AscendGRPlatform)
    assert dispatcher.get_active_v1_prefill_graph_runner_cls() is NPUPrefillGraphRunner
    assert isinstance(BeamPrefillGraphRunner(runner, buckets=[512]), NPUPrefillGraphRunner)

    # CUDA no longer provides a Prefill graph runner through the facade.
    monkeypatch.setattr(dispatcher, "get_current_gr_platform", CudaGRPlatform)
    with pytest.raises(NotImplementedError, match="cuda has no GR prefill graph runner"):
        dispatcher.get_active_v1_prefill_graph_runner_cls()

    vendor = GRPlatform()
    monkeypatch.setattr(dispatcher, "get_current_gr_platform", lambda: vendor)
    with pytest.raises(NotImplementedError, match="unspecified has no GR prefill graph runner"):
        BeamPrefillGraphRunner(runner)

    class VendorRunner:
        def __init__(self, **kwargs: Any) -> None:
            self.model_runner = kwargs["model_runner"]

    monkeypatch.setattr(vendor, "get_v1_prefill_graph_runner_cls", lambda: VendorRunner)
    custom = BeamPrefillGraphRunner(runner)
    assert isinstance(custom, VendorRunner)
    assert custom.model_runner is runner


class MockNPUAttnBuilder:
    def __init__(self) -> None:
        self.num_heads_q = 8
        self.num_kv_heads = 8
        self.block_size = 16
        self.npu_causal_atten_mask = None


@pytest.mark.parametrize(  # type: ignore[misc]
    ("bucket", "expected_reqs", "expected_lens", "expected_cols"),
    [
        # Small buckets: fewer tokens than the dummy width must not produce
        # zero-length requests, and the block table must still cover seq_len.
        (1, 1, [1], 1),
        (4, 4, [1, 1, 1, 1], 1),
        (16, 8, [2] * 8, 1),
        (128, 8, [16] * 8, 1),
        # Uneven split across a block boundary: the longest request needs an
        # extra block-table column even though base_len fits in one.
        (129, 8, [17] + [16] * 7, 2),
    ],
)
def test_npu_dummy_metadata_per_bucket(
    bucket: int, expected_reqs: int, expected_lens: list[int], expected_cols: int
) -> None:
    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    npu_runner = NPUPrefillGraphRunner(MockModelRunner(), buckets=[bucket])
    builder = MockNPUAttnBuilder()
    meta = npu_runner._build_dummy_metadata(bucket, builder, npu_runner.buffers[bucket])

    assert meta.num_reqs == expected_reqs
    assert meta.seq_lens_cpu == expected_lens
    assert meta.num_actual_tokens == bucket
    assert meta.query_start_loc_cpu[0] == 0
    assert meta.query_start_loc_cpu[-1] == bucket
    # Structural FIA input contract, checked for every bucket in the grid.
    assert all(length > 0 for length in meta.seq_lens_cpu)
    assert sum(meta.seq_lens_cpu) == bucket
    assert meta.block_table.shape[0] == meta.num_reqs
    assert meta.block_table.shape[1] == expected_cols
    assert meta.block_table.shape[1] * builder.block_size >= max(meta.seq_lens_cpu)


def test_build_update_lists_pad_absorption() -> None:
    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import build_update_lists

    # No padding: lists mirror the real per-request token counts.
    qlen_list, kvlen_list = build_update_lists([32, 32], 64)
    assert qlen_list == [32, 64]
    assert kvlen_list == [32, 32]

    # Padding absorbed by the last request (lists must sum to the bucket).
    qlen_list, kvlen_list = build_update_lists([48, 16], 128)
    assert qlen_list == [48, 128]
    assert kvlen_list == [48, 80]

    qlen_list, kvlen_list = build_update_lists([24, 20, 20], 64)
    assert qlen_list == [24, 44, 64]
    assert kvlen_list == [24, 20, 20]

    qlen_list, kvlen_list = build_update_lists([64], 128)
    assert qlen_list == [128]
    assert kvlen_list == [128]


def test_npu_dummy_metadata_and_bucket_registry() -> None:
    from types import SimpleNamespace

    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    runner = MockModelRunner()
    npu_runner = NPUPrefillGraphRunner(runner, buckets=[128])
    builder = MockNPUAttnBuilder()
    buf = npu_runner.buffers[128]

    meta = npu_runner._build_dummy_metadata(128, builder, buf)
    assert meta.num_reqs == 8
    assert meta.num_actual_tokens == 128
    assert meta.is_prefill_graph_exec is True
    assert meta.query_start_loc_cpu[0] == 0
    assert meta.query_start_loc_cpu[-1] == 128
    assert len(meta.query_start_loc_cpu) == 9
    assert len(meta.seq_lens_cpu) == 8
    assert sum(meta.seq_lens_cpu) == 128
    assert meta.block_table.shape == (8, 1)
    assert meta.num_heads == 8 and meta.num_kv_heads == 8 and meta.block_size == 16

    # No graph captured yet.
    assert npu_runner.has_captured_graph(128, 3) is False

    # One graph per bucket covers every supported num_reqs.
    buf.captured_graphs[1] = object()
    npu_runner.entries[128] = SimpleNamespace()
    assert npu_runner.has_captured_graph(128, 1) is True
    assert npu_runner.has_captured_graph(128, 8) is True
    assert npu_runner.has_captured_graph(128, 9) is False
    assert npu_runner.has_captured_graph(256, 1) is False

    # Replay without a real NPU capture falls back to None (no torch.npu calls).
    assert (
        npu_runner.execute_model_prefill(
            bucket=128,
            input_ids=torch.zeros(64, dtype=torch.int32),
            positions=torch.zeros(64, dtype=torch.int64),
            slot_mapping=torch.zeros(64, dtype=torch.int64),
            num_scheduled_tokens=[32, 32],
        )
        is None
    )


def test_build_update_lists_from_metadata() -> None:
    from types import SimpleNamespace

    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import (
        build_update_lists_from_metadata,
    )

    # Fresh prefill: metadata lists equal the token-count version.
    meta = SimpleNamespace(
        query_start_loc_cpu=[0, 30, 64],
        seq_lens_cpu=[30, 64],
        num_reqs=2,
        num_actual_tokens=64,
    )
    qlen_list, kvlen_list = build_update_lists_from_metadata(meta, [30, 34], 64)
    assert qlen_list == [30, 64]
    assert kvlen_list == [30, 64]

    # Padding absorbed by the last request (lists must sum to the bucket).
    qlen_list, kvlen_list = build_update_lists_from_metadata(meta, [30, 34], 128)
    assert qlen_list == [30, 128]
    assert kvlen_list == [30, 128]

    # Cached / chunked prefill: KV lens include already-computed tokens.
    meta = SimpleNamespace(
        query_start_loc_cpu=[0, 30, 64],
        seq_lens_cpu=[1024, 512],
        num_reqs=2,
        num_actual_tokens=64,
    )
    qlen_list, kvlen_list = build_update_lists_from_metadata(meta, [30, 34], 64)
    assert qlen_list == [30, 64]
    assert kvlen_list == [1024, 512]

    # Missing metadata lists fall back to the token-count version.
    meta = SimpleNamespace(
        query_start_loc_cpu=None, seq_lens_cpu=None, num_reqs=2, num_actual_tokens=64
    )
    qlen_list, kvlen_list = build_update_lists_from_metadata(meta, [48, 16], 64)
    assert qlen_list == [48, 64]
    assert kvlen_list == [48, 16]


def test_npu_capture_buffers_int32_slot_mapping() -> None:
    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    runner = MockModelRunner()
    npu_runner = NPUPrefillGraphRunner(runner, buckets=[128])
    buf = npu_runner.buffers[128]
    npu_runner._prepare_capture_buffers(buf, 128, runner)

    # NPU's ATB ReshapeAndCache op requires int32 slot mappings with valid
    # (non-negative) capture-time values; replay copies the real slots in.
    assert buf.slot_mapping_buf.dtype == torch.int32
    assert buf.slot_mapping_buf[0].item() == 0
    assert buf.slot_mapping_buf[-1].item() == 127
    assert buf.positions_buf.dtype == torch.int64
    assert buf.positions_buf[-1].item() == 127


def test_npu_shared_workspace_binding() -> None:
    from types import SimpleNamespace

    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    runner = MockModelRunner()
    npu_runner = NPUPrefillGraphRunner(runner, buckets=[128, 512])

    # Before any capture establishes the shared workspace, entries keep None
    # and size their own workspace during capture.
    entry = SimpleNamespace(workspace=None)
    npu_runner._bind_entry_workspace(entry)
    assert entry.workspace is None

    # After the largest bucket establishes the shared workspace, smaller
    # buckets reuse it instead of sizing their own.
    npu_runner.shared_workspace = "ws"
    npu_runner._bind_entry_workspace(entry)
    assert entry.workspace == "ws"


def test_bucket_clamp_to_max_num_batched_tokens() -> None:
    from types import SimpleNamespace

    from vllm_gr.v1.worker.prefill_graph_runner import BeamPrefillGraphRunner

    # Runner exposing the canonical scheduler config field.
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
    )
    graph_runner = BeamPrefillGraphRunner(runner)
    assert max(graph_runner.buckets) <= 512
    assert 512 in graph_runner.buckets
    assert 8192 not in graph_runner.buckets

    # Runner without the config field: buckets unchanged (no-op).
    graph_runner = BeamPrefillGraphRunner(MockModelRunner(), buckets=[256, 1024])
    assert graph_runner.buckets == [256, 1024]


def test_platform_bucket_config() -> None:
    from vllm_gr.v1.worker.prefill_graph_common import (
        DEFAULT_PREFILL_BUCKETS,
        get_default_buckets,
    )

    assert get_default_buckets() == DEFAULT_PREFILL_BUCKETS
    for buckets, bound, expected in (
        ([256, 512, 768, 1024], None, [256, 512, 768, 1024]),
        ([256, 512, 768, 1024], 1024, [1, 16, 256, 512, 768, 1024]),
        ([8], 1024, [1, 8]),
    ):
        config = engine_config(prefill_token_buckets=buckets, prefill_kv_bound=bound)
        assert get_default_buckets(config) == expected


@pytest.mark.parametrize(  # type: ignore[misc]
    "options,match",
    [
        ({"prefill_token_buckets": [0]}, "positive integer"),
        ({"prefill_token_buckets": []}, "nonempty"),
        ({"prefill_token_buckets": [256, 1024, 512]}, "strictly increasing"),
        ({"beam_batch_sizes": [9]}, "1..8"),
    ],
)
def test_prefill_bucket_config_validation(options: Any, match: Any) -> None:
    with pytest.raises(ValueError, match=match):
        engine_config(**options)


def test_opt_in_graded_b4_prefill_graph_config() -> None:
    from vllm_gr.v1.worker.prefill_graph_common import (
        get_default_buckets,
        get_prefill_graph_capture_num_reqs,
    )

    buckets = [256, 512, 1024, 2048, 4096, 8192, 12288, 24576]
    config = engine_config(prefill_token_buckets=buckets, beam_batch_sizes=[4])
    assert get_default_buckets(config) == buckets
    assert get_prefill_graph_capture_num_reqs(config) == (4,)


@pytest.mark.parametrize("sizes", [[1, 2, 4], [3, 5, 6, 7, 8]])  # type: ignore[misc]
def test_prefill_capture_policy_and_explicit_wider_sizes(sizes: Any) -> None:
    from vllm_gr.v1.worker.prefill_graph_common import (
        get_prefill_graph_capture_num_reqs,
    )

    assert get_prefill_graph_capture_num_reqs() == (1, 2, 4)
    assert get_prefill_graph_capture_num_reqs(engine_config(beam_batch_sizes=sizes)) == tuple(sizes)


def test_npu_explicit_buckets_clamp_to_max_model_len(monkeypatch: pytest.MonkeyPatch) -> None:
    """The NPU runner sizes explicit buckets per request, not per batch total."""
    from dataclasses import replace
    from types import SimpleNamespace

    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions

    runner = MockModelRunner()
    config = GRConfig(beam_max_width=4)
    config.write_to_vllm_config(runner.vllm_config)
    setattr(runner, "scheduler_config", SimpleNamespace(max_num_batched_tokens=24))
    setattr(runner, "model_config", SimpleNamespace(max_model_len=8))

    assert BeamPrefillGraphRunner(runner, buckets=[4, 8, 12, 24]).buckets == [4, 8]
    # A configured GR bucket list does not lift the per-request clamp.
    replace(
        config, deployment=DeploymentOptions(prefill_token_buckets=(4, 8, 12, 24))
    ).write_to_vllm_config(runner.vllm_config)
    assert BeamPrefillGraphRunner(runner, buckets=[4, 8, 12, 24]).buckets == [4, 8]


def test_npu_max_kvlen_from_model_config() -> None:
    from types import SimpleNamespace

    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    # Direct model_config attribute.
    runner: Any = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(max_model_len=40960),
    )
    assert NPUPrefillGraphRunner._get_max_kvlen(runner) == 40960

    # Fallback through vllm_config.
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=None,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=8192)),
    )
    assert NPUPrefillGraphRunner._get_max_kvlen(runner) == 8192

    # Missing config -> 0 (workspace sized from capture lengths).
    runner = MockModelRunner()
    assert NPUPrefillGraphRunner._get_max_kvlen(runner) == 0


def test_get_max_context_len() -> None:
    from types import SimpleNamespace

    from vllm_gr.v1.worker.prefill_graph_common import get_max_context_len

    runner: Any = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(max_model_len=40960),
    )
    assert get_max_context_len(runner) == 40960

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=None,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=8192)),
    )
    assert get_max_context_len(runner) == 8192

    assert get_max_context_len(MockModelRunner()) == 0


def test_prefill_runner_init_propagates_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Static buffer allocation failures propagate to worker startup."""
    from vllm_gr.v1.worker.prefill_graph_runner import BeamPrefillGraphRunner

    def fail_full(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("no memory")

    monkeypatch.setattr(torch, "full", fail_full)
    with pytest.raises(RuntimeError, match="no memory"):
        BeamPrefillGraphRunner(MockModelRunner(), buckets=[512])


def test_npu_bsnd_config_defaults_off() -> None:
    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    runner = NPUPrefillGraphRunner(MockModelRunner(), buckets=[128])
    assert runner._BSND_CAPTURE_SPECS == ()


def test_bsnd_metadata_resources_are_instance_owned() -> None:
    from vllm_gr.v1.attention.backends.ascend.metadata import (
        AscendBeamAttentionMetadata as BeamAttentionMetadata,
    )

    tensor = torch.empty(0)
    first = BeamAttentionMetadata(0, 0, tensor, 0, tensor, tensor, tensor)
    second = BeamAttentionMetadata(0, 0, tensor, 0, tensor, tensor, tensor)
    assert first.prefill_fia_layout == second.prefill_fia_layout == "TND"
    assert first.bsnd_resources == second.bsnd_resources == {}
    first.bsnd_resources["workspaces"] = {"probe": object()}
    assert second.bsnd_resources == {}


def test_npu_bsnd_config_validates_runner_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    runner = NPUPrefillGraphRunner(
        MockModelRunner(npu_bsnd_capture_specs="1024,4;512,4"), buckets=[512, 1024]
    )
    assert runner._BSND_CAPTURE_SPECS == ((512, 4), (1024, 4))
    with pytest.raises(ValueError, match="1024 is not in configured prefill buckets"):
        NPUPrefillGraphRunner(MockModelRunner(npu_bsnd_capture_specs="1024,4;512,4"), buckets=[512])


def test_npu_prefill_capture_skips_native_attention() -> None:
    from vllm_gr.v1.attention.backends.beam_attn_metadata import (
        BeamAttentionMetadataBuilder,
    )
    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    class NativeBuilder:
        pass

    class Group:
        def __init__(self, builder: object) -> None:
            self.builder = builder

        def get_metadata_builder(self, _index: int) -> object:
            return self.builder

    beam_builder = object.__new__(BeamAttentionMetadataBuilder)
    beam_runner = SimpleNamespace(attn_groups=[[Group(beam_builder)]])
    native_runner = SimpleNamespace(attn_groups=[[Group(NativeBuilder())]])
    assert NPUPrefillGraphRunner._supports_beam_prefill_capture(beam_runner) is True
    assert NPUPrefillGraphRunner._supports_beam_prefill_capture(native_runner) is False


def test_npu_prefill_capture_skips_mixed_attention_groups() -> None:
    from vllm_gr.v1.attention.backends.beam_attn_metadata import (
        BeamAttentionMetadataBuilder,
    )
    from vllm_gr.v1.worker.npu.npu_prefill_graph_runner import NPUPrefillGraphRunner

    class Group:
        def __init__(self, builder: object) -> None:
            self.builder = builder

        def get_metadata_builder(self, _index: int) -> object:
            return self.builder

    beam_builder = object.__new__(BeamAttentionMetadataBuilder)
    runner = SimpleNamespace(attn_groups=[[Group(beam_builder), Group(object())]])
    assert NPUPrefillGraphRunner._supports_beam_prefill_capture(runner) is False


@pytest.mark.l1  # type: ignore[misc]
def test_scheduled_requests_are_fresh() -> None:
    """Dense-Prefill graphs replay only when no scheduled request has computed tokens."""
    import numpy as np

    def batch(computed: list[int], scheduled: Any) -> tuple[Any, Any]:
        runner = SimpleNamespace(
            input_batch=SimpleNamespace(
                num_computed_tokens_cpu=np.array(computed),
                req_id_to_index={"rA": 2, "rB": 0},
            )
        )
        return runner, SimpleNamespace(num_scheduled_tokens=scheduled)

    fresh = prefill_graph_common.scheduled_requests_are_fresh
    # Scattered rows: the unscheduled row 1 carries context and is ignored.
    assert fresh(*batch([0, 300, 0], {"rA": 4, "rB": 4})) is True
    # A cached-Prefill suffix is a prefill-phase row but not fresh.
    assert fresh(*batch([0, 300, 32], {"rA": 4, "rB": 4})) is False
    assert fresh(*batch([0, 0, 0], {"rA": 4, "missing": 4})) is False
    assert fresh(*batch([0, 0, 0], {})) is False
    # Legacy positional list form.
    assert fresh(*batch([0, 0, 7], [4, 4])) is True
    assert fresh(*batch([0, 5, 0], [4, 4])) is False


pytestmark = pytest.mark.cpu_test
