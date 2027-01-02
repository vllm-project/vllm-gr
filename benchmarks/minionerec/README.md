# MiniOneRec accuracy recipe

Prepares the public MiniOneRec Office and Industrial checkpoints for vLLM-GR's Constraint
Table path: the model folder, the item catalog, the table and the prompts of both test splits.

## Requirements

- A CPU is enough for `prepare.py`.
- vLLM-GR installed from this checkout, with the vLLM version that
  `vllm_gr/platforms/compat.py` pins.
- Disk for one checkpoint folder (`Office_ckpt` holds a `model.safetensors` of about
  3.6 GB), plus the MiniOneRec checkout. `prepare.py` links the checkpoint files rather
  than copying them.

The pins live in `upstream.py`:

- MiniOneRec `0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`
  (<https://github.com/AkaliKong/MiniOneRec>)
- Hugging Face `kkknight/MiniOneRec` revision
  `365a03fc6601ed36abd69cc9a0a59025a3d31cdc`

Categories are `Office_Products` (checkpoint folder `Office_ckpt`) and
`Industrial_and_Scientific` (`Industrial_ckpt`). `upstream.py` also lists the files a
checkpoint folder needs to load and pins their SHA-256; the folders' training leftovers
(RNG states, scheduler, trainer state, a DeepSpeed script) are not downloaded.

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
changed tracked file and the weights, config and tokenizer files have the pinned SHA-256.
It then links the checkpoint files into the work folder, converts the item info file into
the catalog, checks every SID token is one vocabulary entry, builds the Constraint Table
and writes the prompt token ids of every test row.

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
