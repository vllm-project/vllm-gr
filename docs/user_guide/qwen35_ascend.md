# Qwen3.5-0.8B Beam search on Ascend

Use the unquantized text decoder or its language-only wrapper on one Ascend 950.
The native worker requires BF16 model, convolution and recurrent state, one complete
prompt per request and TP=1. Disable prefix caching, chunked prefill, media inputs
and user KV. The 24 layers contain 18 Gated DeltaNet blocks and six attention blocks.
Only attention pages participate in the paged KV cache.

GDN Prefill uses a blocked PyTorch implementation on the NPU. It keeps the
original gates and carries the state in FP32 between blocks, then stores the
output and session state in BF16. This is slower than the fused CANN 9.3.0
operator, whose documented gate limits exclude values produced by this model.

Omit `worker_decision` to use the Ascend
default or set it to `True`. This worker cannot delegate selection to the host.

Use this single-request plan with the public offline API.

```python
from vllm_gr import GRLLM
from vllm_gr.sampling_params import BeamSearchParams

gr = dict(
    beam_only=True, worker_decision=True, beam_batch_sizes=[1],
    beam_width=[4, 16, 8], candidate_width=[4, 4, 4], max_decode_steps=3,
    constraint_mode="none", prefill_graph_enabled=True, beam_graph_enabled=True,
)
gr["prefill_token_buckets"] = [10240]
with GRLLM(
    model="/models/Qwen3.5-0.8B", gr=gr,
    dtype="bfloat16", mamba_cache_dtype="bfloat16", mamba_ssm_cache_dtype="bfloat16",
    enforce_eager=False, enable_prefix_caching=False, enable_chunked_prefill=False,
    max_num_seqs=1, max_model_len=10248, max_num_batched_tokens=10248,
    language_model_only=True, attention_config={"backend": "CUSTOM"},
    distributed_executor_backend="uni", block_size=128,
) as llm:
    params = BeamSearchParams(beam_width=16, max_tokens=3, temperature=0., ignore_eos=True)
    result = llm.beam_search([{"prompt_token_ids": [1000] * 10240}], params)
```

The first Decode stores per-beam updates to a shared GDN prompt state.
The next Decode consumes parent indices without materializing one full recurrent
matrix per child. Longer eager requests update a private state per beam in FP32,
then store it in BF16. This also handles sigmoid values rounded to one.

For a three-level SID table, set `constraint_mode="table"` and pass an
[artifact with tokenizer and artifact digests](../configuration/constraint_tables.md).
By default, retain the model's scoring mode. The optional model argument
`hf_overrides={"head_dtype": "float32"}` projects BF16 weights into FP32 logits.
It uses one contiguous scoring window across all three stages, which can change
the ranking relative to the default path. Validate thresholds before switching.

Set the request width to the maximum of the deployed schedule. The example
feeds four rows to Decode 1 and sixteen to Decode 2, returning eight paths.
Each of the four selected parents can produce four children.

Graph mode requires a single exact TND prompt bucket, three generation stages
and the configured beam and candidate widths at every stage. Include the optional begin token in the
prompt length. Capture each Decode at its actual input width. Both fixed and
dynamic schedules use native convolution. For incremental GDN, the second
Decode gathers parent histories into a writable buffer sized for its children.
The final selection requires no extra graph.
For a schedule of 16, 32 and 256, only 16 and 32 count toward the Decode
token budget. The prompt must also fit in the budget.

Set `VLLM_GR_TEST_QWEN35_MODEL` to the local model directory. The expansion
test in `tests/ascend/test_qwen35_expansion_npu.py` builds its own table to
check each child against private CANN states for the 4, 16, 8 schedule.
For `tests/ascend/test_qwen35_public_api.py`, also set
`VLLM_GR_TEST_QWEN35_SID_DIR` to the directory containing `qwen-sid-map.json`
and `qwen-sid-table.safetensors`. The graph case checks that a failure before or after
second Decode replay leaves the next request's paths and scores unchanged.
