# gRPC API

The experimental GR gRPC service accepts token IDs and returns ranked Beam
candidates grouped by input. Both `Generate` and `GenerateBatch` return token IDs
and cumulative scores directly. The server skips tokenizer text decoding.
For text prompts and server-side completion text, use
[`POST /v1/completions`](completions.md).

To exclude SIDs per prompt, pass
[`excluded_sids`](../configuration/constraint_tables.md#excluding-sids-per-prompt)
to HTTP completions or offline `beam_search`. For gRPC, set
[`excluded_sids_i32_le`](#exclude-sids-per-prompt) on the individual `GenerateRequest`.

## Where Beam text is decoded

| Path | Output handling |
| --- | --- |
| Offline Full | On the standard slotted vLLM sequence, first access to tokens, logprobs or text materializes that beam with `fast_decode`. |
| Offline Compact | Generated IDs and scores are ready without text decoding. Callers such as OneRec Recall use `fast_batch_decode` for all candidates of one input. |
| HTTP Beam completions | The server uses `fast_batch_decode` for each input's completions and `fast_decode` for prompt text when needed. |
| gRPC | The client can consume IDs and scores directly. The OneRec example uses `fast_batch_decode` only when it needs text. |

The [decode helpers](../../vllm_gr/entrypoints/common/detokenization.py) use
Rust `decode` when cleanup is disabled and the tokenizer inherits the standard
Hugging Face fast decoder methods. For vLLM's tokenizer pool, this check applies
to the wrapped class. `fast_batch_decode` resolves the decoder once per input
and decodes each beam in order, avoiding Rayon scheduling for short sequences.
When native decoding is unavailable,
the gRPC client, offline accuracy and latency callers retain per-beam
`decode` semantics. Recall and HTTP prefer a custom `batch_decode` when
it supports the requested options. Inherited Hugging Face batch methods
fall back to public `decode` per row.
The OneRec client preserves SID boundary markers in decoded text.

<a id="usage-and-tests"></a>

## Start the server

Follow the [CUDA OneRec gRPC example](../../examples/online_serving/grpc/README.md)
to install the `grpc` extra, prepare a constraint table and start the server on
`127.0.0.1:50051`.

!!! warning "gRPC transport security"

    The gRPC listener uses an unencrypted channel and does not enforce the
    HTTP API key. Keep it on a trusted network and use an authenticated gateway
    with TLS for remote access. See the [security policy](../../SECURITY.md).

## Send a request

Run the [OneRec gRPC client example](../../examples/online_serving/grpc/README.md)
against the configured server. It tokenizes locally, appends the SID begin
token, and decodes the three generated SID components with boundary markers
for catalog verification. The wire formats are defined below.

## RPC methods

| RPC | Use |
| --- | --- |
| `Generate` | Submit one tokenized request. |
| `GenerateBatch` | Submit multiple inputs with shared Beam and output options. Each input can select its own `trie_id` and send its own `excluded_sids_i32_le`. |
| `Abort` | Cancel an in-flight request. Aborting a member cancels its entire Beam batch. |
| `HealthCheck`, `GetModelInfo`, `GetServerInfo` | Inspect the running service. |

The server checks [`gr.beam_batch_sizes`](../configuration/README.md#batch-sizes-and-token-budgets)
on every backend. `Generate` requires 1. `GenerateBatch` requires the exact
number of inputs, including the last partial batch. An unlisted count returns
`INVALID_ARGUMENT` before submission. The default `[1, 2, 4]` rejects five
inputs even when the scheduler can fit eight.

<a id="protocol-and-input-handling"></a>

## Token inputs

Choose one input encoding per prompt.

| Encoding | Representation |
| --- | --- |
| Repeated token IDs | Unsigned 32-bit integers |
| `input_ids_i64_le` | Nonempty, contiguous little-endian signed 64-bit integers with nonnegative values. Encode one prompt with no shape or length prefix. The byte length is divisible by eight. |

Omitting `trie_id` selects Trie 0. With a multi-Trie table, different inputs
can select different Tries. A single-Trie or unconstrained deployment accepts
only ID 0. See [constraint tables](../configuration/constraint_tables.md).
The [service schema](../../vllm_gr/entrypoints/grpc/proto/vllm_engine.proto)
defines field types and optional metadata.

## Exclude SIDs per prompt

To keep SIDs out of one input's results, set `excluded_sids_i32_le` on its
`GenerateRequest`: one int32 token ID per token of the model's SIDs (three
today), as contiguous little-endian bytes with no count or shape prefix. The
SIDs need no order and can repeat.

```python
import numpy as np

sids = [(152015, 166427, 173656), (152015, 166427, 168070)]
request.excluded_sids_i32_le = np.asarray(sids, dtype="<i4").tobytes()
```

An absent or empty field means no exclusions for that input. Non-empty lists
require CUDA and `gr.enable_sid_exclusions: true` in both table and
unconstrained modes. The server applies the
[same rules as HTTP and offline requests](../configuration/constraint_tables.md#excluding-sids-per-prompt).
A refused list returns `INVALID_ARGUMENT` with the same message, and so does a
list that leaves its input without any SID. Either one fails the whole batch.

A server built before this field existed ignores it and can return the listed
SIDs. Upgrade every server before clients send lists. During a rolling upgrade,
call `GetServerInfo` on each server and read `excluded_sid_length`, the number of
tokens per SID that it expects. Send lists only to a server that returns your
SID length. Older servers, and servers whose configuration cannot apply lists,
return 0.

## Binary Beam results

Decode each batch item using the fields the server returned.

| Fields | Representation |
| --- | --- |
| `beams` | Flat token IDs with offsets that delimit candidates. |
| `binary_beams` | Little-endian int32 columns for eligible complete, equal-length sequences. Request this format with `binary_beam_output`. |

A batch can contain both formats because small, stopped, or variable-length
results may use `beams` when binary output was requested.

```python
import numpy as np

request.binary_beam_output = True
response = stub.GenerateBatch(request)
for item in response.items:
    if item.HasField("binary_beams"):
        columns = item.binary_beams
        ids = np.frombuffer(columns.output_ids_i32_le, dtype="<i4")
        candidates = ids.reshape(columns.count, columns.steps).tolist()
    else:
        beams = item.beams
        offsets = beams.output_offsets
        candidates = [
            list(beams.output_ids[start:end])
            for start, end in zip(offsets, offsets[1:])
        ]
```

Binary scores, when present, are little-endian FP32 with one value per
candidate. Parent indices, when requested and present, are little-endian int32
with the same shape as the tokens.
