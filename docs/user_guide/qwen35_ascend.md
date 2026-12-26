# Qwen3.5 MoE Beam on Ascend

Use `GRLLM.beam_search()` with the unquantized Qwen3.5-35B-A3B checkpoint
and BF16 text inputs. The checkpoint retains its multimodal wrapper. Set both
image and video limits to zero. The runner skips the visual weights and
executes only the text decoder.

## Requirements

Follow the [native Ascend installation guide](../getting_started/installation/npu.md).
Use Ascend 950PR or 950DT for this path. CANN 9.3.0 supports the two GDN
operators on Atlas A2, but its causal convolution
[Prefill](https://gitcode.com/cann/ops-transformer/blob/9.3.0/mamba/causal_conv1d/docs/torchapi_causal_conv1d_fn.md)
and [Decode](https://gitcode.com/cann/ops-transformer/blob/9.3.0/mamba/causal_conv1d/docs/torchapi_causal_conv1d_update.md)
operators do not support Atlas A2. Check for the following native kernels
and Python bindings.

- Torch NPU must expose `npu_chunk_gated_delta_rule` for Prefill and
  `npu_recurrent_gated_delta_rule` for full-state Decode.
- The matching CANN transformer package must expose `causal_conv1d_fn` and
  `causal_conv1d_update` through `cann_ops_transformer.ops`. Check the active
  operator search path if another vendor also registers `CausalConv1d`.
- Full attention uses CANN fused inference attention (FIA) for both Prefill
  and Decode. Worker readiness reports `fia`. Eligible Decode steps can
  use xLLM Beam selection. Suffix KV and GDN share Beam parent indices.

This path requires no additional xLLM build targets, separate FLA package or
vLLM-Ascend plugin. Operator availability depends on the device and runtime.

## Configure a single request

Use a single Ascend NPU with the `uni` executor. Keep all parallel sizes
at one. Disable expert parallelism, chunked Prefill, prefix caching and
User KV. Use asynchronous scheduling, 128-token pages and `max_num_seqs=1`.

Leave `compilation_config` unset. For this decoder, the Ascend platform
defaults both `mode` and `cudagraph_mode` to `NONE`. GR captures and replays
its own ACL graphs with `prefill_graph_enabled` and `beam_graph_enabled`.
The CANN causal convolution wrapper cannot be traced by `torch.compile`.
Incompatible compilation modes are rejected during configuration.

The native GDN path requires BF16 convolution history and recurrent state.
Set `mamba_ssm_cache_dtype="bfloat16"` explicitly. With `auto`, vLLM can
select FP32 from the checkpoint's `mamba_ssm_dtype`. The backend rejects
incompatible state dtypes before loading weights. Changing the state dtype
can change scores and Beam rankings relative to an FP32 reference.

The example uses a three-stage SID catalog. Set `VLLM_GR_TEST_QWEN35_MODEL`
to the checkpoint directory and `VLLM_GR_TEST_QWEN35_SID_DIR` to the directory
containing the matching `qwen-sid-table.safetensors` and `qwen-sid-map.json`.
The map supplies the boundary tokens and the artifact and tokenizer digests.
The catalog must allow at least 128 distinct completions for this example.

```python
import json
import os
from pathlib import Path

from vllm.inputs import tokens_input

from vllm_gr import GRLLM
from vllm_gr.sampling_params import BeamSearchParams


def search(prompt_ids):
    catalog = Path(os.environ["VLLM_GR_TEST_QWEN35_SID_DIR"])
    meta = json.loads((catalog / "qwen-sid-map.json").read_text())
    width = 128
    length = len(prompt_ids) + 1  # The frontend appends the SID begin token.
    gr = {
        "beam_only": True,
        "worker_decision": True,
        "beam_width": [width] * 3,
        "candidate_width": [width] * 3,
        "max_decode_steps": 3,
        "beam_batch_sizes": [1],
        "prefill_graph_enabled": True,
        "beam_graph_enabled": True,
        "prefill_token_buckets": [length],
        "constraint_mode": "table",
        "constraint_table": {
            "format": "constraint_table_v1",
            "backend": "platform",
            "path": str(catalog / "qwen-sid-table.safetensors"),
            "max_top_k": width,
            "digests": {
                "artifact": meta["artifact_digest"],
                "tokenizer": meta["tokenizer_digest"],
            },
        },
    }
    params = BeamSearchParams(
        beam_width=width,
        max_tokens=5,  # Three SID tokens and two boundary tokens.
        temperature=0.0,
        ignore_eos=True,
        begin_token=meta["begin_token"],
        end_token=meta["end_token"],
    )
    with GRLLM(
        model=os.environ["VLLM_GR_TEST_QWEN35_MODEL"],
        gr=gr,
        dtype="bfloat16",
        mamba_cache_dtype="bfloat16",
        mamba_ssm_cache_dtype="bfloat16",
        tensor_parallel_size=1,
        distributed_executor_backend="uni",
        limit_mm_per_prompt={"image": 0, "video": 0},
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        async_scheduling=True,
        enforce_eager=False,
        attention_config={"backend": "CUSTOM"},
        max_num_seqs=1,
        max_model_len=length + 8,
        max_num_batched_tokens=max(length + 8, width),
        max_logprobs=width,
        block_size=128,
        gpu_memory_utilization=0.89,
    ) as llm:
        return llm.beam_search([tokens_input(prompt_ids)], params, output_mode="compact")
```

For the 10K case, pass 10,239 prompt tokens to `search`. Call it under a
Python main guard. Reuse the same engine for repeated requests
with the same shape. To run eagerly, set `enforce_eager=True`, disable both GR
graph options and omit `prefill_token_buckets`.

## Graph execution

GR captures one exact TND Prefill shape and two Decode stages. Each request
must match the configured prompt length, including the SID begin token, and
use the same Beam width at all three stages. The runner rejects incompatible
requests before dispatch. It retains full prompt KV. For prompts longer
than one KV page, the runner can compute just the last page of queries
when sampling from the final row. This requires a final full-attention
layer with output gating, bias-free QKV projection, no layer scaling and
no attention reduce-scatter. Otherwise the graph captures the complete
final layer.

For fixed Beam 128 on the 35B-A3B graph path, GDN Decode uses the Triton
runtime from the native Ascend installation. Each layer keeps one BF16
prompt matrix per value head. The first Decode records a key, an update
vector and a log decay per beam. The second Decode reads the selected
parent's record and discards the terminal state. Convolution history is
still gathered by parent. Check `incremental_gdn` in
`get_gr_beam_graph_runtime_stats` to verify the selected path.

Eager execution and other supported widths keep the CANN recurrent
operator and private BF16 states. Both paths use CANN for GDN Prefill.

The graph path uses the flat GDN projection layout and overlaps eligible
shared experts with routed experts. The upstream router is unchanged. Set
`VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` before engine startup to serialize the
shared experts.

## Verify the installation

Run the native operator tests first. Then run the model tests with the two
environment variables above and one visible Ascend 950 device.

```bash
python -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin --strict-test-levels \
    -m npu_test tests/ascend/test_qwen35_cann.py tests/ascend/test_qwen35_public_api.py
```

The public API test compares compact and full results across successive
requests and checks the Prefill and Decode replay counts in graph mode.
For accuracy evaluation, compare the ordered candidates and scores with a
reference using the same model, input tokens and catalog.
