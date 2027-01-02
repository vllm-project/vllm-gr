# MiniOneRec accuracy recipe

This folder measures HR@K and NDCG@K of the public MiniOneRec Office and
Industrial checkpoints on vLLM-GR's Constraint Table path, and compares them with
MiniOneRec's own `evaluate.py` on the same rows. An
[unconstrained baseline](#unconstrained-baseline) runs the same prompts without the
Constraint Table on vLLM-GR and on vLLM's own Beam search.

## Requirements

- A CPU is enough for `prepare.py` and `check_prompts.py`.
- vLLM-GR installed from this checkout, with the vLLM version that
  `vllm_gr/platforms/compat.py` pins.
- Disk for one checkpoint folder (`Office_ckpt` holds a `model.safetensors` of about
  3.6 GB), plus the MiniOneRec checkout. `prepare.py` links the checkpoint files rather
  than copying them.
- For the prompt check and the reference run: a second environment with MiniOneRec's pins
  (no vLLM), because `check_prompts.py` imports MiniOneRec's own `data.py` and `evaluate.py`
  runs there on the GPU. MiniOneRec's pinned
  libraries are older than vLLM-GR's, so use a separate Python 3.12 environment:

```bash
uv venv --python 3.12 /path/to/venv-ref
uv pip install --python /path/to/venv-ref/bin/python \
  torch==2.6.0 transformers==4.57.1 tokenizers==0.22.1 accelerate==1.10.1 \
  bitsandbytes==0.48.1 numpy==1.26.3 pandas==2.2.2 fire==0.7.1 tqdm==4.67.1
```

The pins live in `upstream.py`:

- MiniOneRec `0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`
  (<https://github.com/AkaliKong/MiniOneRec>)
- Hugging Face `kkknight/MiniOneRec` revision
  `365a03fc6601ed36abd69cc9a0a59025a3d31cdc`

Categories are `Office_Products` (checkpoint folder `Office_ckpt`) and
`Industrial_and_Scientific` (`Industrial_ckpt`). `upstream.py` also pins the SHA-256 of
each `model.safetensors`, and lists the files a checkpoint folder needs to load; the
folders' training leftovers (RNG states, scheduler, trainer state, a DeepSpeed script)
are not downloaded.

## One command

```bash
REF_PYTHON=/path/to/venv-ref/bin/python \
  benchmarks/minionerec/run_recipe.sh Office_Products "$WORKDIR"
```

`CATEGORY` is `Office_Products` or `Industrial_and_Scientific`. Run it from the
vLLM-GR environment on a CUDA GPU. `REF_PYTHON` is the python of the MiniOneRec
environment (see [Requirements](#requirements)); use an absolute path. The script clones
MiniOneRec at its pin into `WORKDIR` if it is not there yet, and downloads the checkpoint
files at their pinned revision on every run, skipping finished files (the path of
`WORKDIR` must not contain `llama` or `gpt2`). It then runs prepare, the prompt check,
`run.py`, MiniOneRec's `evaluate.py` and `compare.py`. Results land in
`$WORKDIR/out/<category>/`: `full/` for the vLLM-GR run (`predictions.json`,
`run_meta.json`) and the report (`report.json`, `report.md`), `reference/reference.json` for
`evaluate.py`, and `timing.json` with the wall time of each side's command
(`vllm_gr_run_s` for `run.py`, `evaluate_py_s`), model load included. `evaluate.py`
builds its prompts and prefix tree inside its run; on the vLLM-GR side `prepare.py`
builds them beforehand and is not in `vllm_gr_run_s`. Report speed separately from
accuracy.

With `UNCONSTRAINED=1`, the script also runs the
[unconstrained baseline](#unconstrained-baseline) after the comparison and writes it to
`$WORKDIR/out/<category>/unconstrained/`: `vllm_gr/` and `vllm/` hold each side's run and
its report against `evaluate.py`, and `vllm_gr_vs_vllm/` the report of the two against each
other.

## convert_catalog.py

Convert a MiniOneRec item info file into the SID catalog JSON that the
`tools/constraints/` scripts compile into Constraint Tables.

This is separate from `benchmarks/open_one_rec/tools/convert_catalog.py`, which reads
OpenOneRec's integer SID keys. MiniOneRec's info files already hold `<a_i><b_j><c_k>`
SIDs, one item per line as `SID<TAB>title<TAB>item_id`. Items that share a SID are
written to the catalog once.

From the repository root:

```bash
python -m benchmarks.minionerec.convert_catalog \
  --info /path/to/MiniOneRec/data/Amazon/info/Office_Products_5_2016-10-2018-11.txt \
  --output-dir /path/to/output
```

The output directory gets four files:

- `catalog.json`: unique `["<a_i>", "<b_j>", "<c_k>"]` lists, sorted by SID.
- `constraint_triples.json`: the triples document built from the catalog.
- `sid_to_items.json`: `{sid: [item_id, ...]}` in info-file order.
- `catalog_report.json`: item and SID counts and the SHA-256 of the info file.

HR is at SID level: some SIDs map to two or three items, listed in
`sid_to_items.json`. A malformed or blank line, or an empty file, stops the run with
an error naming the file and line.

## Prepare

`prepare.py` needs no GPU. It exits unless the MiniOneRec checkout is at the pin with no
changed tracked file and `model.safetensors` has the pinned SHA-256. It then links the
checkpoint files into the work folder, converts the item info file into the catalog,
checks every SID token is one vocabulary entry, builds the Constraint Table and writes the
prompt token ids of every test row.

```bash
python -m benchmarks.minionerec.prepare \
  --minionerec-dir /path/to/MiniOneRec --hf-dir /path/to/hf \
  --category Office_Products --work /path/to/work/Office_Products
```

`--hf-dir` is the folder that holds `Office_ckpt` or `Industrial_ckpt`. All four flags are
required.

The work folder gets:

- `model/`: links to the checkpoint files and a real `config.json`. The upstream
  `config.json` has `"use_cache": null`, which vLLM refuses when it loads the model;
  the work folder's copy sets it to `true` and changes nothing else. The download is not
  modified, and no file is replaced: `prepare.py` exits if `model/` is a link or holds
  anything it did not write for this checkpoint.
- `catalog/`: the files of [convert_catalog.py](#convert_catalogpy).
- `constraint_table.safetensors`: the Constraint Table.
- `prompts.json`: `{"category", "rows": [{"row", "prompt_ids", "target"}, ...]}` for every
  test row, in CSV order. `prompts.py` ports MiniOneRec's prompt template and tokenization.
- `prepare.json`: the pins, row count, `window` (inclusive `[min_id, max_id]` of the SID
  token ids), whether `use_cache` was patched, the catalog report and the SHA-256 digests
  of the table, the tokenizer, `prompts.json`, the weights and the prepared copy of
  `model/config.json` after any `use_cache` change.

## Prompt check

The recipe builds its prompts itself, so check them against the ones MiniOneRec's
`evaluate.py` feeds the model. `check_prompts.py` imports MiniOneRec's own `data.py`
(`EvalSidDataset`), so run it with MiniOneRec's python, from the vLLM-GR repository root:

```bash
/path/to/venv-ref/bin/python -m benchmarks.minionerec.check_prompts \
  --minionerec-dir /path/to/MiniOneRec --category Office_Products \
  --prompts /path/to/work/Office_Products/prompts.json \
  --tokenizer /path/to/work/Office_Products/model
```

It compares all rows and prints `OK: N of N prompts identical`, or the number of
differing prompts and up to five rows, and exits 1.

## Run

```bash
python -m benchmarks.minionerec.run --work /path/to/work/Office_Products --out-dir /path/to/out
```

`run.py` reads the work folder that `prepare` wrote and calls `GRLLM.beam_search`
on the Constraint Table path (beam width 50, three steps). It needs a CUDA GPU with
compute capability 8.0 or higher. It owns every engine setting. Flags: `--work` and
`--out-dir` (required); `--limit N` runs the first N rows; `--batch-size` (default 8,
1 to 8); `--enforce-eager`; `--max-model-len` (default 1024); `--gpu-memory-utilization`
(default 0.8); `--constraint-mode` (`table`, the default, or `none` for the
[unconstrained baseline](#unconstrained-baseline), which sets `gr.constraint_mode: none`,
drops `gr.constraint_table` and changes no other setting).

Before starting the engine, `run.py` checks the prepared configuration against the
digest in `prepare.json`. Rerun `prepare.py` for older work folders without this
digest. If the configuration has changed, prepare a fresh work folder.

It writes `predictions.json` and `run_meta.json`. In `predictions.json`, `output` and
`predict` are as in MiniOneRec's `evaluate.py` output, and each row also has `row`, `ids`,
`scores`, `invalid`, `unique` and `reordered`. The beams of a row are ranked by score
(`cum_logprob`), highest first, keeping the engine's order for equal scores; `reordered`
says whether that ranking differs from the order the engine returned them in.

`run_meta.json` has the versions, GPU and driver, engine settings, UTC times, timings,
`rows_reordered`, and the graph evidence. `graph_mode` is `eager`, `graphs enabled, replay
not observed`, or `graphs, replay observed`. Replay counts as observed only when the
engine's Beam graph dispatch counters (`get_gr_beam_graph_runtime_stats`) grew during the
measured batches; `graph_replay.dispatch_deltas` lists the counters that changed.

`ranking_metrics.py` is a port of MiniOneRec's `calc.py`: HR@K and NDCG@K for
K in 1, 3, 5, 10, 20, 50.

## Run over gRPC

`run.py --url` sends the same batches to a `vllm serve --gr --grpc` server instead of a local
engine and writes the same files, so [Compare](#compare) shows whether serving changes the
results. Write the server's settings, then start it. `--gr` needs the
[CLI dispatch patch](../../docs/cli/README.md#enable-gr-dispatch), and the
[gRPC server](../../docs/serving/grpc.md) the `grpc` extra (`pip install -e ".[grpc]"`):

```bash
GRPC="$WORKDIR/out/$CATEGORY/grpc"
python -m benchmarks.minionerec.run --work "$WORKDIR/work/$CATEGORY" \
  --out-dir "$GRPC" --write-server-config
vllm serve --gr --grpc --host 127.0.0.1 --port 50051 --config "$GRPC/server.yaml"
```

When the server logs `Server is ready to accept requests`, run the rows from a second
terminal:

```bash
python -m benchmarks.minionerec.run --work "$WORKDIR/work/$CATEGORY" \
  --out-dir "$GRPC" --url grpc://127.0.0.1:50051
```

Give both `run.py` commands the same other flags: `server.yaml` holds the settings they
select. `run_meta.json` records those settings without asking the server, and no GPU.

The server returns each beam's score, so the records have the same fields as a local run's.
Two things differ from a local run. A request has no cache salt, so all rows share the
prefix cache. The service does not expose the graph counters, so `graph_mode` never
reports a replay, and `graph_replay.error` says why.

## Load over gRPC

`grpc_load.py` measures the latency and throughput of the same server when several callers
send at once. Start it with the `server.yaml` of [Run over gRPC](#run-over-grpc) and two
overrides: every batch size the test sends, and no prefix cache, so that a row the test
repeats costs as much as a new one.

```bash
vllm serve --gr --grpc --host 127.0.0.1 --port 50051 --config "$GRPC/server.yaml" \
  --gr.beam_batch_sizes '[1, 2, 4, 8]' --no-enable-prefix-caching
```

```bash
python -m benchmarks.minionerec.grpc_load --work "$WORKDIR/work/$CATEGORY" \
  --out-dir "$GRPC/load" --url grpc://127.0.0.1:50051
```

The test is a closed loop: each caller sends its next request when the last one returns. It
measures every pair of `--batch-sizes` (rows per request, default 1, 2, 4 and 8) and
`--concurrency` (callers, default 1, 2, 4, 8 and 16) with `--requests` requests (default
300), no row twice within a pair. Each batch size first runs once, one request at a time and
untimed, which compiles the kernels its prompt shapes need.

It prints a table and writes `load.json` with every latency. A latency is what a caller sees:
building the request, waiting behind the other callers, the server's work and reading the
beams back. `changed_results` counts the requests whose beams or scores differ from the
untimed pass. A refused or failed request stops the test.

The engine [runs one Beam request at a time](../../docs/design/feature/async_scheduling.md#batch-ownership)
and never merges two, so rows share a batch only if the caller sends them together. The test
does not cover overload or arrivals at a fixed rate. Report speed separately from accuracy.

## Reference run

The reference is MiniOneRec's own `evaluate.py`, unmodified, in the MiniOneRec environment
described under [Requirements](#requirements). `run_recipe.sh` holds the command. To run it
by hand:

- Run it from inside the MiniOneRec checkout.
- Pass the original checkpoint folder (`$WORKDIR/hf/Office_ckpt` or `Industrial_ckpt`,
  `use_cache` untouched), not the patched copy in the work folder. Its path must not contain
  `llama` or `gpt2`, which change how `evaluate.py` builds its constraint tree.
- Create the output folder first: it writes its result file only at the end.

## Compare

```bash
python -m benchmarks.minionerec.compare \
  --minionerec-dir "$WORKDIR/MiniOneRec" \
  --candidate "$WORKDIR/out/$CATEGORY/full/predictions.json" \
  --reference "$WORKDIR/out/$CATEGORY/reference/reference.json" \
  --catalog "$WORKDIR/work/$CATEGORY/catalog/catalog.json" \
  --category "$CATEGORY" --out-dir "$WORKDIR/out/$CATEGORY/full"
```

`compare.py` pairs rows by `row` or by position if labels are absent. It rejects
mismatched targets and requires each `predict` to be a list of strings. It reads
`user_id` from the category's test CSV under `--minionerec-dir`, checks the ordered
IDs against the SHA-256 in `upstream.py` and looks up the user for each paired row.
This also works with saved predictions. A `--limit` run compares only the selected
rows against the reference, without a [verdict](#verdict).

For each metric, the report gives the mean paired difference (candidate minus
reference) and a 95% percentile bootstrap interval. Each of 10,000 resamples draws
as many users as appear in the paired rows, with replacement. Each selected user
contributes all their paired rows together, including repeated draws of that user.
Dividing the sum of the differences by the number of interactions in the draw
keeps the same weighting as the reported mean. The seeds are 0-5 for HR at
K = 1, 3, 5, 10, 20, 50 and 6-11 for NDCG, even if shorter lists omit larger K.

## Verdict

`noninferior_at_10` is true when vLLM-GR is no worse than `evaluate.py` at K=10 by more
than the margin: the lower 95% bounds of the HR@10 and NDCG@10 differences must both be
above `-margin` (0.5 points). Otherwise the report says "not shown".
It is `null`, "not evaluated" with the reason, for a partial test split, a row with fewer
than 10 beams, or a beam score that is NaN or infinite, on either side. A file without
`scores`, like `evaluate.py`'s, has nothing to check there. If any of the first 10
reference predictions in a paired row is empty after cleaning, the report keeps
the metrics but withholds the verdict. An empty prediction can replace a reference
hit and make the candidate look better. The verdict is also `null` when a file
without `row` labels, again like `evaluate.py`'s, does not hold the pinned split's histories
and targets in order (a SHA-256 in `upstream.py`): users can share a target, so matching
targets do not show that two rows are the same user's. If no row on one side reaches 10
beams, there is no K=10 to compare: `compare.py` stops with an error and writes no report.

- The rule and its margin are fixed in `compare.py`. A run that misses them is reported
  as "not shown", never judged again with another margin.
- K=10 is the largest K that the MiniOneRec paper reports. The report still gives every
  K with its interval.
- 0.5 points is about 3% of the HR@10 these checkpoints reach on these splits.
- The verdict is one-sided on purpose: the two sides score beams by different rules
  ([below](#why-the-rankings-differ)), so a difference in either direction is expected
  and reported, and vLLM-GR scoring higher is not a claim of better accuracy.

## Unconstrained baseline

The baseline runs the same prompts with no catalog constraint, on vLLM-GR
(`run.py --constraint-mode none`) and on vLLM's own `LLM.beam_search` (`native_beam.py`),
with the same checkpoint, beam width 50, three steps, temperature 0, `ignore_eos` and no
length penalty. `native_beam.py` runs in the vLLM-GR environment, so both sides use the same
vLLM. It sets `VLLM_PLUGINS` to an empty string before vLLM loads, so vLLM loads no plugin,
vLLM-GR's included, and it stops if a vLLM-GR module was loaded anyway. `run_recipe.sh`
runs both with `UNCONSTRAINED=1`; by hand, from the repository root:

```bash
UNC="$WORKDIR/out/$CATEGORY/unconstrained"
python -m benchmarks.minionerec.run --work "$WORKDIR/work/$CATEGORY" \
  --out-dir "$UNC/vllm_gr" --constraint-mode none
python -m benchmarks.minionerec.native_beam --work "$WORKDIR/work/$CATEGORY" \
  --out-dir "$UNC/vllm"
```

`native_beam.py` takes `--limit`, `--max-model-len` and `--gpu-memory-utilization` like
`run.py`, and `--concurrency` (default 512), the rows per `beam_search` call, which bounds
memory; each row keeps its own cache salt, as in `run.py`. Its `predictions.json` has
`run.py`'s record shape. Unlike vLLM-GR's, vLLM's Beam search does not repeat bit for bit,
even on the same GPU: two runs in one session gave different top-10 lists on 103 of 512 Office
rows, with the same HR@10 and NDCG@10 within 0.0003.

Compare each side with `evaluate.py` as in [Compare](#compare), and the two sides with
each other by passing vLLM's `predictions.json` as `--reference`; there the
[verdict](#verdict) asks whether vLLM-GR is no worse than vLLM's Beam search at K=10.
Neither side is expected to meet the verdict against `evaluate.py`, which constrains its
decoding to catalog SIDs: without a catalog, most beams are not catalog SIDs, and
`compare.py` counts them.

## CI accuracy gate

The [nightly GPU test](../../tests/e2e/minionerec/test_accuracy_gpu.py) runs `prepare.py`
and `run.py` on both full test splits. It does not run `evaluate.py`: each HR@10 and
NDCG@10 must reach the `evaluate.py` value in the
[baseline](../../tests/baseline/minionerec_accuracy.json) minus the same 0.5 points.
Equality passes. This is a looser check than the [verdict](#verdict): it compares the
averages only, with no interval, so a run that passes here can still be "not shown" there.
Run the recipe to judge a change against the verdict. The test also checks the row count
and the `prompts.json` digest, and it fails on any SID outside the catalog, any beam score
that is NaN or infinite, any row with fewer than 50 distinct beams, or graph replay that
was not observed. It needs `MINIONEREC_ACCURACY_OUTPUT_DIR`:

```bash
MINIONEREC_ACCURACY_OUTPUT_DIR=minionerec_accuracy_results \
  pytest -sv --run-slow --strict-test-levels \
  -m 'l4 and gpu_test' tests/e2e/minionerec/test_accuracy_gpu.py
```

Set `MINIONEREC_DIR` to use an existing MiniOneRec checkout at the pin instead of a
shallow fetch. Each category writes `run_meta.json`, `predictions.json` and `gate.json`
under the output folder.

## Why the rankings differ

The two runs score beams by different rules. The Constraint Table backend normalizes
each step over the catalog's token-id window and sums 3 terms, one per SID token.
`evaluate.py` normalizes over the full vocabulary and sums 5 terms (it adds the newline
and EOS). So the two top-10 lists differ on nearly every row even where HR and NDCG
agree. In the December 21 recheck the top-10 sets differ on 4,862 of 4,866 Office rows
and 4,474 of 4,533 Industrial rows. On average the two sides share 4.9 of 10 items on
Office and 6.4 on Industrial, and the top item agrees on 57% and 62% of rows.
`compare.py` reports metrics only; these counts come from the saved per-row predictions
of both sides. This recipe does not change scoring.
