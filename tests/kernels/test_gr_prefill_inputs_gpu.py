# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Check V2 Prefill tokens, KV slots and logits when the same slot is reused."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.kernels.v2_input_test_utils import (
    make_native_v2_worker,
    make_prefill_metadata,
)
from vllm_gr.v1.worker.cuda.v2.gpu_beam_stage_runner_v2 import CudaStageHooksV2

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


@pytest.mark.l2  # type: ignore[misc]
@pytest.mark.parametrize("block_size", [16, 64])  # type: ignore[misc]
@torch.inference_mode()  # type: ignore[misc]
def test_reuse_refreshes_current_tokens_blocks_and_preserves_previous_logits_indices(
    block_size: int,
) -> None:
    request_id = "session-0"
    prompt = list(range(7, block_size + 10))
    capacity = 2
    padded_tokens = 96
    worker = make_native_v2_worker(prompt, capacity=capacity, max_tokens=padded_tokens)
    states = worker.req_states
    original_row = states.req_id_to_index[request_id]
    worker.block_tables = BlockTables([block_size], capacity, padded_tokens, [2], worker.device)
    hooks = CudaStageHooksV2(worker)
    previous_indices: list[tuple[torch.Tensor, int]] = []

    for prefix_hit, block_ids in [(False, [3, 7]), (True, [17, 27])]:
        cached = block_size if prefix_hit else 0
        if prefix_hit:
            prompt = list(range(103, 103 + block_size + 5))
            assert states.remove_request(request_id) == original_row
            states.add_request(request_id, len(prompt), prompt, cached, max_tokens=3)
            states.apply_staged_writes()
            assert states.req_id_to_index[request_id] == original_row
        worker.block_tables.append_block_ids(original_row, (block_ids,), overwrite=True)
        worker.block_tables.apply_staged_writes()

        schedule = SchedulerOutput.make_empty()
        count = len(prompt) - cached
        schedule.total_num_scheduled_tokens = count
        schedule.num_scheduled_tokens = {request_id: count}
        schedule.gr_stage_metadata = {
            request_id: replace(
                make_prefill_metadata(),
                num_prompt_tokens=len(prompt),
                num_prompt_tokens_by_request=(len(prompt),),
            )
        }

        def run_prefill(runner: Any, scheduled: SchedulerOutput) -> None:
            desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, padded_tokens, 1)
            state, _ = runner.gather_batch_req_state(scheduled, dummy_run=False)
            batch = runner.prepare_inputs(scheduled, state, desc, num_active_loras=0)
            tables, slots = runner.prepare_attn(batch)
            positions = list(range(cached, len(prompt)))
            expected_slots = [
                block_ids[position // block_size] * block_size + position % block_size
                for position in positions
            ]
            assert batch.input_ids[:count].tolist() == prompt[cached:]
            assert batch.positions[:count].tolist() == positions
            assert batch.query_start_loc_np.tolist() == [0, count]
            assert batch.seq_lens.tolist() == [len(prompt)]
            assert tables[0][0].tolist() == block_ids
            assert slots[0].tolist() == expected_slots + [PAD_SLOT_ID] * (padded_tokens - count)
            indices = batch.logits_indices
            assert indices.tolist() == [count - 1]
            previous_indices.append((indices, count - 1))
            runner.execute_model_state = SimpleNamespace(
                input_batch=batch, hidden_states=batch.input_ids.float()[:, None]
            )

        assert hooks.prefill_logits(run_prefill, schedule).flatten().tolist() == [float(prompt[-1])]
        assert states.num_computed_tokens.gpu[original_row].item() == len(prompt)
        assert worker.execute_model_state is None

    for indices, expected in previous_indices:
        assert indices.tolist() == [expected]
