# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Tiny Qwen3 MoE checkpoint loading and native GR Beam stages on Ascend."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.l2, pytest.mark.npu_test, pytest.mark.model_test]


def test_qwen3_moe_beam_eager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256_cbor
    from vllm.utils.network_utils import get_distributed_init_method, get_open_port
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.core.kv_cache_utils import (
        get_request_block_hasher,
        init_none_hash,
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.core.sched.output import (
        CachedRequestData,
        NewRequestData,
        SchedulerOutput,
    )
    from vllm.v1.outputs import AsyncModelRunnerOutput
    from vllm.v1.request import Request

    from vllm_gr.platforms.npu.backend.beam.runner import AscendBeamExecution
    from vllm_gr.platforms.npu.backend.ops.xllm.xattention import is_available
    from vllm_gr.platforms.npu.backend.worker.worker import AscendWorker
    from vllm_gr.platforms.npu.gr import output as gr_output
    from vllm_gr.platforms.npu.gr import runner as gr_runner
    from vllm_gr.v1.beam.batch_contracts import (
        BEAM_BATCH_PROTOCOL_VERSION,
        BeamBatchItem,
        BeamBatchParams,
        BeamBatchRequest,
        BeamEngineCoreRequest,
        BeamOutputOptions,
    )
    from vllm_gr.v1.beam.dispatch import (
        GRDeviceStateRef,
        GRExecutionCapacity,
        GRStageKind,
        GRStageMetadata,
    )

    assert is_available(), "The target runtime must provide real xLLM XAttention"
    # Random weights exercise the real HF checkpoint loader. The geometry uses
    # 128-wide heads, eight KV heads, and the same block size as the OneRec test.
    torch.manual_seed(42)
    hf_config = Qwen3MoeConfig(
        vocab_size=2048,
        hidden_size=2048,
        intermediate_size=1024,
        moe_intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        norm_topk_prob=True,
        max_position_embeddings=512,
    )
    checkpoint = tmp_path / "tiny-qwen3-moe"
    model = Qwen3MoeForCausalLM(hf_config).to(torch.bfloat16)
    model.save_pretrained(checkpoint)
    del model

    config = EngineArgs(
        model=str(checkpoint),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=512,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        block_size=128,
        prefix_caching_hash_algo="sha256_cbor",
        gpu_memory_utilization=0.5,
    ).create_engine_config()
    worker = AscendWorker(
        config, 0, 0, get_distributed_init_method("127.0.0.1", get_open_port()), True
    )
    try:
        worker.init_device()
        worker.load_model()
        from vllm_gr.platforms.npu.backend.ops.moe import (
            AscendUnquantizedFusedMoEMethod,
        )

        experts = [
            layer for layer in worker.get_model().modules() if isinstance(layer, RoutedExperts)
        ]
        assert len(experts) == 1
        assert isinstance(experts[0].quant_method, AscendUnquantizedFusedMoEMethod)
        assert experts[0].w13_weight.shape == (4, 2048, 1024)
        assert experts[0].w2_weight.shape == (4, 512, 2048)
        from vllm_gr.platforms.npu.backend.ops.triton.beam_kernel import (
            BeamAdvanceWorkspace,
        )

        runner = worker.model_runner
        runner.stage_adapter = gr_runner
        runner.beam_workspace = BeamAdvanceWorkspace(2, 32, 32, 3, runner.device)
        layers = worker.get_kv_cache_layer_configs()
        assert len(layers) == 1
        layout = resolve_kv_cache_layout(
            config, [worker.get_supported_kv_cache_layouts()], layers.values()
        )
        assert layout.name == "LBNHC"
        worker.set_kv_cache_layout(layout.name, config.parallel_config.cp_kv_cache_interleave_size)
        memory = worker.determine_available_memory()
        groups = get_kv_cache_groups(config, layers)
        page_bytes = sum(layer.spec.page_size_bytes for layer in layers.values())
        num_blocks = min(16, memory // page_bytes)
        assert num_blocks > 0
        kv = get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
        assert kv.num_blocks == num_blocks
        kv.kv_cache_layout = config.cache_config.kv_cache_layout
        block_size, hash_size = resolve_kv_cache_block_sizes(kv, config)
        kv.hash_block_size = hash_size
        kv.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
            kv, config, block_size, hash_size
        )
        worker.initialize_from_config(kv)
        init_none_hash(sha256_cbor)
        hasher = get_request_block_hasher(hash_size, sha256_cbor)
        mgr = KVCacheManager(
            kv, config.model_config.max_model_len, block_size, hash_size, enable_caching=True
        )
        prompts = (tuple(range(1, 258)), tuple(range(1000, 1257)))
        for mode, widths, expected_hit in (
            ("fixed", (32, 32, 32), 0),
            ("dynamic", (16, 32, 16), 256),
        ):
            runner.beam_execution = AscendBeamExecution(
                runner,
                SimpleNamespace(beam_sid_stage_vocab=False, npu_xllm_beam_decision=True),
                {},
                output_handler=gr_output,
            )
            runner._gr_ready = True
            runner._gr_pending_stage_sample = False
            ids = (f"{mode}-0", f"{mode}-1")
            params = BeamBatchParams(
                beam_width=32,
                max_tokens=3,
                temperature=0.0,
                stop_token_ids=(),
                ignore_stop_tokens=True,
                dynamic_beam_widths=widths if mode == "dynamic" else None,
            )
            options = BeamOutputOptions(4, False, True, True)
            items = []
            requests = []
            for i, (rid, prompt) in enumerate(zip(ids, prompts)):
                sampling = SamplingParams(max_tokens=3, ignore_eos=True)
                wire = BeamEngineCoreRequest(
                    request_id=rid,
                    prompt_token_ids=np.asarray(prompt, dtype=np.int64),
                    mm_features=None,
                    sampling_params=sampling,
                    pooling_params=None,
                    arrival_time=0.0,
                    lora_request=None,
                    cache_salt=None,
                    data_parallel_rank=None,
                )
                items.append(BeamBatchItem(i, wire, 0))
                requests.append(Request(rid, list(prompt), sampling, None, block_hasher=hasher))
            batch = BeamBatchRequest(
                BEAM_BATCH_PROTOCOL_VERSION, ids[0], tuple(items), params, options
            )
            for index in range(3):
                frame = SchedulerOutput.make_empty()
                mgr.new_step_starts()
                for req in requests:
                    if index == 0:
                        reused, hit, _ = mgr.get_computed_blocks(req)
                        assert hit == expected_hit
                        count = len(req.prompt_token_ids) - hit
                        blocks = mgr.allocate_slots(
                            req,
                            count,
                            num_new_computed_tokens=hit,
                            new_computed_blocks=reused,
                            num_lookahead_tokens=2,
                            delay_cache_blocks=True,
                        )
                        req.num_computed_tokens = hit
                        frame.scheduled_new_reqs.append(
                            NewRequestData.from_request(
                                req, mgr.get_block_ids(req.request_id), req.prefill_token_ids
                            )
                        )
                    else:
                        count = 1
                        blocks = mgr.allocate_slots(req, 1, delay_cache_blocks=True)
                    assert blocks is not None
                    frame.num_scheduled_tokens[req.request_id] = count
                if index:
                    frame.scheduled_cached_reqs = CachedRequestData(
                        req_ids=list(ids),
                        new_token_ids=[],
                        new_block_ids=[None, None],
                        num_computed_tokens=[r.num_computed_tokens for r in requests],
                        num_output_tokens=[r.num_output_tokens for r in requests],
                    )
                frame.total_num_scheduled_tokens = sum(frame.num_scheduled_tokens.values())
                frame.new_block_ids_to_zero = mgr.take_new_block_ids() or None
                copies, retained = mgr.take_kv_cache_block_copies()
                frame.kv_cache_block_copies = copies or None
                metadata = GRStageMetadata(
                    session_id=ids[0],
                    dispatch_id=index,
                    stage_index=index,
                    kind=GRStageKind.PREFILL if index == 0 else GRStageKind.DECODE,
                    decode_step=None if index == 0 else index - 1,
                    is_last_stage=index == 2,
                    input_device_state=None if index == 0 else GRDeviceStateRef(ids[0], index - 1),
                    output_device_state=GRDeviceStateRef(ids[0], index),
                    beam_params=params,
                    output_options=options,
                    num_prompt_tokens=514,
                    session_init=batch if index == 0 else None,
                    owner_generation=1,
                    execution_capacity=GRExecutionCapacity(32),
                    request_ids=ids,
                    num_prompt_tokens_by_request=(257, 257),
                )
                frame.gr_stage_metadata = {ids[0]: metadata}
                assert worker.execute_model(frame) is None
                sampled = worker.sample_tokens(None)
                if index == 2:
                    assert isinstance(sampled, AsyncModelRunnerOutput)
                    sampled = sampled.get_output()
                else:
                    assert not isinstance(sampled, AsyncModelRunnerOutput)
                receipt = sampled.gr_worker_results[ids[0]]
                torch.npu.synchronize()
                if index < 2:
                    assert runner.beam_execution.beams.width == widths[index]
                if retained:
                    mgr.block_pool.free_blocks(retained)
                for req in requests:
                    req.num_computed_tokens += frame.num_scheduled_tokens[req.request_id]
                    if index == 0:
                        mgr.cache_blocks(req, len(req.prompt_token_ids))
                    req.append_output_token_ids(0)
            terminal = receipt.terminal_result
            assert receipt.resources_released and terminal.failure is None
            assert len(terminal.output.items) == len(prompts)
            for item in terminal.output.items:
                assert len(item.sequences) == 4
                for seq in item.sequences:
                    assert len(seq.token_ids) == 3 and np.isfinite(seq.cumulative_logprob)
            for req in requests:
                mgr.free(req)
            runner.beam_execution.close()
            runner.beam_execution = None
            assert runner._gr_pending_stage_sample is False
            runner._gr_ready = False
    finally:
        worker.shutdown()
