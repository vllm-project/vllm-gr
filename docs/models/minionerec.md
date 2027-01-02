# MiniOneRec

MiniOneRec is a Qwen2-based recommendation model that generates the semantic ID
(SID) of the next item a user may want. Its public checkpoints, `Office_ckpt` and
`Industrial_ckpt` in the Hugging Face repository
[`kkknight/MiniOneRec`](https://huggingface.co/kkknight/MiniOneRec), are trained
on the Office Products and Industrial and Scientific categories of Amazon
Reviews 2018. vLLM-GR runs them offline on
[CUDA](../getting_started/installation/gpu.md) through Beam search and the
[constraint table](../configuration/constraint_tables.md), without model code
changes. Ascend NPU has not been run for this model: the Ascend V2 model runner
currently accepts Qwen3 models only.

## Inputs and outputs

The input is a token-id prompt: a fixed instruction followed by the user's
chronological history, written as the SIDs of the items the user interacted
with. The [recipe](../../benchmarks/minionerec/README.md) builds these prompts
with a port of MiniOneRec's `data.py` and checks them against MiniOneRec's own
on every test row; reuse it for your own data rather than writing the prompt by
hand.

The output is a ranked list of SIDs of three tokens each, such as
`<a_12><b_103><c_7>`, with no begin or end sentinel. A SID is not a business
item ID, and some SIDs map to two or three items: resolve them with the
`sid_to_items.json` that the recipe's catalog converter writes.

## Download the model

Download one checkpoint folder at the revision that `upstream.py` pins.
Its `config.json` has `"use_cache": null`, which vLLM refuses when it loads
the model. The recipe's prepare step therefore serves a work folder that
links the checkpoint files and sets `use_cache` to `true` in its own copy of
`config.json`; the download itself is not changed. See
[Prepare](../../benchmarks/minionerec/README.md#prepare).

## Model configuration

The settings live in the recipe's `run.py` and follow the
[Beam settings](../configuration/README.md#beam-settings) and the
[constraint table configuration](../configuration/constraint_tables.md#configure-the-engine):

| Setting | Value |
| --- | --- |
| Beam width and candidate width | 50 at each of 3 steps |
| `max_decode_steps` | 3 |
| `constraint_mode` | `table`, built from the category's item info file |
| `BeamSearchParams` | `max_tokens=3`, `begin_token=None`, `end_token=None`, `length_penalty=0.0` |

## Offline inference

Call `GRLLM.beam_search()` with token-id prompts. The recipe's
[Run](../../benchmarks/minionerec/README.md#run) step is a complete example: it
submits the prompts in batches of up to 8 and writes the beams, ranked by
score, to `predictions.json`.

## Online serving

This offline benchmark does not exercise HTTP serving. For the interface in
general, see the [HTTP Completions API](../serving/completions.md).

## Evaluation

The [recipe](../../benchmarks/minionerec/README.md) runs MiniOneRec's own
`evaluate.py` and vLLM-GR on the same Amazon test rows and compares HR@K and
NDCG@K. The paired 95% intervals [resample users](../../benchmarks/minionerec/README.md#compare)
with replacement, keeping each user's interactions together. The
[verdict](../../benchmarks/minionerec/README.md#verdict) asks whether vLLM-GR is
no worse than `evaluate.py` at K=10 by more than 0.5 points.
A [nightly GPU test](../../benchmarks/minionerec/README.md#ci-accuracy-gate)
is a looser check without intervals: HR@10 and NDCG@10 on both splits must be
no more than 0.5 points below the stored `evaluate.py` values.

Measured on December 21, 2026 on one NVIDIA A100-SXM4-80GB with vLLM 0.36.0rc0
and vLLM-GR main at 3896165, CUDA graphs on (replay observed), over the full
test splits. `evaluate.py` does not use vLLM, so its results are from the first
run, on December 17. Differences are in percentage points, vLLM-GR minus
`evaluate.py`. The intervals below use the saved predictions for 2,024 Office
users and 1,987 Industrial users.

| Split | Rows | Metric | vLLM-GR | `evaluate.py` | Difference |
| --- | --- | --- | --- | --- | --- |
| Office | 4,866 | HR@10 | 0.1673 | 0.1587 | +0.86 [+0.31, +1.42] |
| Office | 4,866 | NDCG@10 | 0.1300 | 0.1247 | +0.53 [+0.22, +0.82] |
| Industrial | 4,533 | HR@10 | 0.1593 | 0.1582 | +0.11 [-0.40, +0.63] |
| Industrial | 4,533 | NDCG@10 | 0.1167 | 0.1176 | -0.08 [-0.35, +0.20] |

vLLM-GR is no worse than `evaluate.py` at K=10 on both splits. On Office it is
higher at every K, and only the HR@3 and HR@5 intervals include zero. On
Industrial every interval includes zero. The first run (vLLM 0.34.0, a 40 GB
A100) gave the same verdict. Its Industrial differences at K=20 were
-0.60 [-1.20, 0.00] for HR and -0.25 [-0.52, +0.02] for NDCG. Both sides return only
SIDs from the catalog, with 50 distinct beams on every row. Eager mode changes
the top-10 set on about one row in five but moves HR@10 and NDCG@10 by at most
0.04 points.

The per-row outputs of both sides (in the zip files), the reports for every K, the
run settings and checksums for both dates are in
[minionerec-vllm-gr-results](https://github.com/lisawocado/minionerec-vllm-gr-results/tree/390002b4579393126342b88fc87362a9c20f3acd).
The archived reports resampled individual rows. To reproduce the intervals
above, run the current comparison on the archived predictions and reference.

On vLLM 0.36.0rc0, Qwen2 checkpoints load through vLLM's Transformers backend,
so the first run used different model code. The recipe keeps vLLM's default IR
wrapping (`ir_enable_torch_wrap` on), while the
[OneRec CUDA settings](../configuration/README.md#onerec-on-cuda) turn it off to
stabilize BF16 Beam candidate ordering. All offline runs reported here used
`ir_enable_torch_wrap=true`.

For context only, the MiniOneRec paper (arXiv 2510.24431, Table 1) reports
HR@10 0.1634 and NDCG@10 0.1242 for Office, and 0.1586 and 0.1167 for
Industrial, without saying which backbone size produced them. The recipe
therefore compares with `evaluate.py` on the same checkpoints and rows.

Speed is reported apart from accuracy. In the first run, with a batch size of 8
on both sides and model load included, `run.py` took 189 s (Office) and 158 s
(Industrial), and `evaluate.py` took 776 s and 725 s. On December 21 `run.py`
took 220.5 s on Office. `evaluate.py` builds its prompts and prefix tree inside
its time; the vLLM-GR side builds them beforehand in `prepare.py` (about 18 s
per split), which these times leave out.

Neither side removes items the user has already seen. On these splits the
target's SID is already in the user's history in 154 of 4,866 Office rows
(3.16%) and 215 of 4,533 Industrial rows (4.74%), and both sides count a hit
there like any other.

In the December 21 recheck vLLM-GR's first item was already in the history on 41.6%
of Office rows and 37.3% of Industrial rows, against 25.2% and 14.6% for
`evaluate.py`. The recipe's
[unseen-items report](../../benchmarks/minionerec/README.md#unseen-items) removes
such items from both lists after the run and scores the rows whose target is new to
the user. The intervals below come from the original row bootstrap. The current
report resamples users, keeping each user's scored rows together.

| Split | Rows | Metric | vLLM-GR | `evaluate.py` | Difference |
| --- | --- | --- | --- | --- | --- |
| Office | 4,712 | HR@10 | 0.1481 | 0.1377 | +1.04 [+0.49, +1.61] |
| Office | 4,712 | NDCG@10 | 0.1138 | 0.1071 | +0.67 [+0.33, +1.00] |
| Industrial | 4,318 | HR@10 | 0.1239 | 0.1197 | +0.42 [-0.09, +0.95] |
| Industrial | 4,318 | NDCG@10 | 0.0817 | 0.0782 | +0.35 [+0.08, +0.61] |

On the same rows with the seen items left in, vLLM-GR's HR@10 is 0.1437 on Office
and 0.1190 on Industrial. At least 40 of the 50 beams are left on every row, so
the top 10 stays full.

The two sides rank beams by different scores, so their top-10 sets differ on
nearly every row even though the metrics agree: in the December 21 recheck they
share 4.9 of 10 items on average on Office and 6.4 on Industrial. See
[Why the rankings differ](../../benchmarks/minionerec/README.md#why-the-rankings-differ).
