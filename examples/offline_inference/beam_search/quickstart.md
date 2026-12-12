# Offline Beam Search quickstart

`quickstart.py` is a self-contained first example. It loads the tokenizer,
builds the GR Beam engine, and calls `GRLLM.beam_search` with a prompt at its
natural token length. It does not import the advanced, thinking, CoT, or
benchmark entrypoints.

Set `ONEREC_MODEL` to a local OneRec-1.7B snapshot with its tokenizer. See the
[model preparation steps](../../README.md#run-onerec-offline).

```bash
python examples/offline_inference/beam_search/quickstart.py --model "$ONEREC_MODEL"
```

The default prompt is `Recommend the next video.` The command runs the full
vocabulary and prints the first request followed by the highest-ranked
candidates:

```text
request=0 returned_beams=128
{"request": 0, "rank": 0, "cumulative_logprob": ..., "beam_token_ids": [...], "beam_tokens": [...]}
```

Use `--prompt` with a UTF-8 file to change the prompt, and `--print-beams` to
limit the printed rows. `--beam-width` sets the retained width and
`--candidate-width` sets the per-row candidate count.

## Constraint Table

Pass `--catalog` with constraint triples to restrict generation to catalog
tokens. The script compiles a temporary Constraint Table, still prints
`beam_token_ids` and `beam_tokens`, and removes the temporary artifact when it exits.

```bash
python examples/offline_inference/beam_search/quickstart.py \
  --model "$ONEREC_MODEL" \
  --catalog /absolute/path/to/constraint_triples.json
```

Generated steps default to 3. Constrained Beam Search requires
`--generated-steps 3`. See
[Run with a Constraint Table](README.md#run-with-a-constraint-table) for the
three-SID catalog format.

## Device backends

CUDA uses the default backend. On Ascend A2, add
`--constraint-backend npu`; Beam Decode graphs are enabled by default.
`--no-prefill-graph` disables GR Prefill graph capture.

Use `--enforce-eager` on any backend to disable graph capture for a diagnostic
reference. It usually runs slower than the default graph path.

Add `--stats` to print Beam graph capture and dispatch counters after the
request. The option queries the worker through
`get_gr_beam_graph_runtime_stats` and works on both CUDA and NPU.

Run `quickstart.py --help` for the complete quickstart flag list. For fixed
prompt lengths, dynamic Beam widths, profiling, or the full engine surface,
use [`offline_beam_search.py`](offline_beam_search.py) and the
[directory README](README.md#beam-search-v1). For latency measurement, use
[`benchmark.py`](benchmark.py).
