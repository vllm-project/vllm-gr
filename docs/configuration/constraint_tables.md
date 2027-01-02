# Constraint tables

A constraint table limits each generated three-token semantic ID (SID) to a
path in a catalog. Use a single Trie when every prompt uses the same catalog.
Use a multi-Trie artifact when prompts need different catalogs, such as two
regions served by the same model and tokenizer.

## Build

From the repository root, use the [catalog example](../../examples/online_serving/catalog/README.md#extract-constraint-triples-from-the-catalog)
to convert each catalog into a triples JSON file. The examples below use a
trusted local OneRec snapshot. When using a remote model ID, specify its
revision with `--revision`.

For the offline Ascend example, pass a triples JSON file with `--catalog`.
To generate `video_constraint_triples.json` after checkout, follow
[Prepare the OneRec video task catalog](../../examples/offline_inference/beam_search/README.md#prepare-the-onerec-video-task-catalog).
For a quick check, use the
[two-SID sample](../../examples/offline_inference/beam_search/README.md#small-catalog-example).
With `--constraint-backend npu` alone, the example searches the full vocabulary.

Build the table with the same model snapshot and tokenizer you will use for
inference. The engine checks the tokenizer digest when it loads the artifact.

### Single Trie

Compile one triples file to produce a `constraint_table_v1` artifact.

```bash
python tools/constraints/build_constraint_table.py --model /models/OneRec \
  --triples video_triples.json --output video.safetensors --trust-remote-code
```

### Multiple Tries

Save this manifest as `tries.json`, next to the triples files. List the Tries
in ID order, starting at zero with no gaps. Relative paths resolve from the
manifest's directory.

```json
{
  "tries": [
    {"trie_id": 0, "triples_path": "trie0_triples.json"},
    {"trie_id": 1, "triples_path": "trie1_triples.json"}
  ]
}
```

Compile the manifest to produce a `constraint_table_v2` artifact.

```bash
python tools/constraints/build_constraint_table.py --model /models/OneRec \
  --tries tries.json --output regions.safetensors --trust-remote-code
```

## Configure the engine

For the single-Trie example, save this as `table.yaml` next to
`video.safetensors`. Replace both digest placeholders with the complete
`artifact_digest` and `tokenizer_digest` values printed by the builder,
including the `sha256:` prefix.

```yaml
attention-config:
  backend: CUSTOM
# CUDA OneRec only. Omit this block on Ascend.
compilation-config:
  ir_enable_torch_wrap: false
gr:
  worker_decision: true
  beam_width: [128, 128, 128]
  candidate_width: [128, 128, 128]
  constraint_mode: table
  constraint_table:
    path: ./video.safetensors
    backend: auto
    format: constraint_table_v1
    max_top_k: 128
    digests:
      artifact: "<artifact_digest>"
      tokenizer: "<tokenizer_digest>"
```

For the two-Trie example below, use `./regions.safetensors` as the path,
`constraint_table_v2` as the format, and the digests from the manifest build.

Leave `gr.constraint_table.backend` at `auto` to use the
[platform's canonical implementation](../design/module/platform_backend.md#platform-classes).
On Ascend, `auto` resolves to `platform`. The offline example's
`--constraint-backend npu` selects the device. Use `auto` or `platform` in YAML.
Vendor plugins can supply their own backend. The CPU implementation serves
as a reference.

## Requests

With a single Trie, omit `trie_ids`. With multiple Tries, omission also selects
Trie 0 for all prompts. To use other catalogs, supply one non-negative ID per
prompt in input order. IDs are local to the artifact. The caller maps business
identifiers, such as region names, to these IDs.

The entry points use the platform's ModelRunner V2 without a runner setting;
see [ModelRunner selection](README.md#modelrunner-selection).

### Python

With the two-Trie configuration, this call selects Trie 0 for the first prompt
and Trie 1 for the second. The request width matches the engine width of 128.
The token budget of five covers the begin marker, three SID tokens and the end
marker.

```python
from vllm_gr import GRLLM
from vllm_gr.sampling_params import BeamSearchParams

prompts = [{"prompt": "Recommend a video."}, {"prompt": "Recommend a video."}]
params = BeamSearchParams(
    beam_width=128,
    max_tokens=5,
    begin_token="<|sid_begin|>",
    end_token="<|sid_end|>",
    ignore_eos=True,
)
with GRLLM(model="/models/OneRec", config="table.yaml", trust_remote_code=True) as llm:
    outputs = llm.beam_search(prompts, params, trie_ids=[0, 1])
```

Both `full` and `compact` return results in prompt order. Keep the input ID
list if the caller needs the catalog for each result. The public output has
no `trie_id` field.

### HTTP completions

Load the two-Trie configuration when you
[start the server](../serving/README.md#start-and-verify-the-server). In the
[prompt-list request](../serving/completions.md#batching-several-prompts-in-one-http-request),
keep the first two prompts and add the `trie_ids` field shown below to the
existing `vllm_xargs` object alongside `begin_token` and `end_token`.
Supply exactly one Trie ID per prompt, in the same order as `prompt`.

```json
{
  "vllm_xargs": {
    "trie_ids": [0, 1]
  }
}
```

Selectors apply only to Beam completions. If the request is processed one
prompt at a time, each prompt keeps its selector. The engine rejects IDs
outside the loaded artifact.

### Excluding SIDs per prompt

To keep specific items out of a prompt's results, send its excluded SIDs with
the request. Each SID is three global token IDs of the model's tokenizer, the
same IDs the catalog stores, not codebook-local indices. With the OneRec
tokenizer, `<s_a_N>`, `<s_b_N>` and `<s_c_N>` are token IDs 151669 + N,
159861 + N and 168053 + N, so `<s_a_346><s_b_6566><s_c_5603>` is
`(152015, 166427, 173656)`.

```python
outputs = llm.beam_search(
    prompts,
    params,
    excluded_sids=[[(152015, 166427, 173656), (152015, 166427, 168070)], []],
)
```

`excluded_sids` holds one entry per prompt, in prompt order; an empty entry or
`None` (`null` over HTTP) means no exclusions for that prompt; a `null` field
means none for any prompt. An int32 `[n, 3]` NumPy array skips the list
conversion. For HTTP completions, add the field to
`vllm_xargs` with the exact key `excluded_sids` and one list per prompt, also
for a single prompt. Chat requests refuse the field, with or without Beam.
Over gRPC, each input carries its list as
[packed int32 bytes](../serving/grpc.md#exclude-sids-per-prompt).

```json
{
  "vllm_xargs": {
    "excluded_sids": [[[152015, 166427, 173656], [152015, 166427, 168070]], []]
  }
}
```

Rules:

- Only models whose SIDs have three tokens are supported. Each SID has
  exactly three integer token IDs, each below the model vocabulary size.
- A prompt may send at most 4,096 entries; duplicates count toward the limit.
- Excluded SIDs are never returned. A SID that is not in the prompt's catalog
  has no effect.
- Exclusion applies to the SID, not to an item. If several items map to one
  SID, excluding it removes all of them.
- Steps 0 and 1 ignore the list, so a prompt returns min(requested count,
  allowed SIDs under the `(a, b)` prefixes kept at step 1) results. The result
  is never padded, so counts can differ between prompts (see
  [Match results to inputs](../serving/completions.md#match-results-to-inputs)).
  If a prompt has no allowed SID left, the request fails.

CUDA supports `excluded_sids` once the operator sets
`gr.enable_sid_exclusions: true`; the default is `false`. There, a request
with a list must generate exactly three tokens besides the begin and end
tokens, for example `max_tokens: 5` with both, and `gr.max_decode_steps` must
be at least 3. The vocabulary may have at most 2,097,151 tokens. With
`constraint_mode: table`, a SID that the loaded catalog does not hold never
matches a candidate, so listing it has no effect. With the setting off and on
other platforms, a request with a non-empty list is refused. Requests without
the field are unaffected.

In unconstrained mode (`constraint_mode: none`), there is no catalog: the list
only removes the listed SIDs at the third token, and the model can still
return triples that are not items.

On CUDA, a kept SID keeps the score it has without the list, equal within
float rounding: excluded SIDs do not shift probability to their siblings. At
the last SID step, a CUDA session with exclusions does not use the tiled LM
head that `gr.head_slice` enables. It computes that step's logits window at
once, so it can use more memory than a session without them.

Over HTTP, each refusal is a 400 whose message names the field: a malformed
list (nesting, count, SID length, token type, a negative token, more than 4,096
entries) or a token outside the model vocabulary, named by prompt and entry
(`excluded_sids[1][0] has token 9, outside the model vocabulary [0, 6)`); and a
platform or setting without support, which includes a deployment that cannot
enforce lists. A prompt left with no allowed SID fails the whole request with a
400 that names the prompt. Offline `beam_search` raises the same messages, and
gRPC returns them as `INVALID_ARGUMENT`. If `gr.enable_sid_exclusions` is on but
the deployment refuses every list, for example because the vocabulary is too
large, startup logs a warning that names the reason.

The field extends the frontend-to-EngineCore batch message without a protocol
version change, as `trie_id` did. An EngineCore older than its frontend
rejects every batch from it, with or without lists, so upgrade both together.

## Validate and troubleshoot

The [offline sample catalog example](../../examples/offline_inference/beam_search/README.md#run-with-a-constraint-table)
builds a temporary table and runs a OneRec request. Compare each returned
`sid_tokens` list with the raw catalog, including the begin and end markers.
A small catalog can yield fewer candidates than the requested width.
For HTTP, use the [saved-response verifier](../../examples/online_serving/catalog/README.md#verify-a-saved-response).

| Symptom | Check |
| --- | --- |
| Table digest or tokenizer mismatch | Rebuild with the tokenizer used by the inference engine and update both digests. |
| Generation-step error | Set the request budget to cover three SID tokens plus any requested boundary markers. |
| Prefill admission error | Fit the full prompt into the [unchunked Prefill budget](README.md#batch-sizes-and-token-budgets). |
| A prompt list runs as independent Beam sessions | Check the [HTTP batching conditions](../serving/completions.md#batching-several-prompts-in-one-http-request). |

The [CUDA OneRec system test](../../tests/e2e/test_onerec_scheduler_gpu.py)
checks HTTP routing, graph reuse and cleanup on the CUDA ModelRunner V2.

## Device behavior and updates

- CUDA and native Ascend select legal tokens from the prompt's Trie and score
  them over a shared logits window. A compact Ascend head projects the union
  of tokens for the current stage across all Tries. CUDA can use a continuous
  slice spanning multiple stages. Combining catalogs can widen either window
  and change rankings. Different windows can yield different raw scores.
- With asynchronous Beam scheduling, CUDA and Ascend can replace the canonical
  table online. Both require the same number of Tries in the replacement.
  CUDA also requires the same vocabulary window (`vocab_slice`). Ascend can
  rebuild the stage projection at a different width or use the full LM head.
  Active Ascend sessions keep the table and projection they acquired at
  Prefill. See [serving prerequisites](../user_guide/weight_update.md#serving-prerequisites)
  for the management endpoint and deployment limits.

For tensor layout, backend execution and compatibility, see the
[constraint table design](../design/module/constraint_tables.md).
