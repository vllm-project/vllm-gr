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
| `constraint_mode` | `table`, built from the category's item info file (`none` for the [unconstrained baseline](#unconstrained-beam-search)) |
| `BeamSearchParams` | `max_tokens=3`, `begin_token=None`, `end_token=None`, `length_penalty=0.0` |

## Offline inference

Call `GRLLM.beam_search()` with token-id prompts. The recipe's
[Run](../../benchmarks/minionerec/README.md#run) step is a complete example: it
submits the prompts in batches of up to 8 and writes the beams, ranked by
score, to `predictions.json`.

## Online serving

The recipe can [run the test rows over gRPC](../../benchmarks/minionerec/README.md#run-over-grpc)
with the same engine settings. Measured that way on December 22, 2026 on one
NVIDIA L4 with vLLM 0.36.0rc0 and vLLM-GR main at 4aaaaec, CUDA graphs on (replay
observed), over the full test splits, and compared with `evaluate.py` using the
row-based intervals from that run:

| Split | Metric | gRPC | `evaluate.py` | Difference |
| --- | --- | --- | --- | --- |
| Office | HR@10 | 0.1677 | 0.1587 | +0.90 [+0.33, +1.46] |
| Office | NDCG@10 | 0.1302 | 0.1247 | +0.55 [+0.27, +0.85] |
| Industrial | HR@10 | 0.1588 | 0.1582 | +0.07 [-0.42, +0.55] |
| Industrial | NDCG@10 | 0.1165 | 0.1176 | -0.11 [-0.35, +0.14] |

vLLM-GR is no worse than `evaluate.py` at K=10 on both splits. The top-10 set is the
same as in a local run on 79% of Office rows and 81% of Industrial rows. A gRPC request
has no cache salt: on the first 512 Office rows, a local run without salts returned the
same ranked beams with the same scores on every row. The files are in
[2026-12-22-l4-grpc](https://github.com/lisawocado/minionerec-vllm-gr-results/tree/4974dea070e7f3e1a3d72edf049762f612674733/2026-12-22-l4-grpc).

For the interfaces in general, see the [HTTP Completions API](../serving/completions.md)
and the [gRPC API](../serving/grpc.md).

### Speed under load

Speed is reported apart from accuracy. The recipe's
[load test](../../benchmarks/minionerec/README.md#load-over-grpc) sends Office rows from
1 to 16 callers at once, each waiting for its result before it sends the next request.
Measured on December 22, 2026 on one NVIDIA L4 with vLLM 0.36.0rc0 and vLLM-GR main at
4aaaaec, CUDA graphs on (prefill replay observed on every request) and the prefix cache
off, with 300 requests per cell. Rows/s is the range over all callers and two sweeps;
latencies are the mean of the two sweeps, p50 / p99 in ms:

| Rows per request | Rows/s | 1 caller | 4 callers | 16 callers |
| --- | --- | --- | --- | --- |
| 1 | 22-23 | 45 / 46 | 175 / 177 | 699 / 702 |
| 2 | 36-40 | 53 / 56 | 211 / 216 | 852 / 858 |
| 4 | 53-55 | 73 / 81 | 298 / 319 | 1203 / 1235 |
| 8 | 68-69 | 115 / 133 | 463 / 500 | 1854 / 1919 |

The engine runs one Beam request at a time, so more callers add waiting, not throughput.
For throughput, put more rows in a request: 8 rows give three times the rows/s of one.
None of the 12,000 requests returned other beams or scores than the same request sent
alone. The two sweeps differ by up to 10%, most at 2 rows per request.

The full Office split, 8 rows per request from one caller, took 71 s on this server and
53 s in the accuracy run above, which kept the prefix cache on. With the cache off, all
4,866 rows had the same ranked beams and scores as the recipe's local run with a cache
salt per row: HR@10 0.1683 and NDCG@10 0.1301, the same verdict. The files are in
[2026-12-22-l4-grpc-load](https://github.com/lisawocado/minionerec-vllm-gr-results/tree/07bf90bf65f18b24af724b27d0ce014d2ada013d/2026-12-22-l4-grpc-load).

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
`ir_enable_torch_wrap=true`. Turning it off made no difference on the Office
split over gRPC (one L4, prefix cache off). Every row had the same ranked beams and scores,
and rows/s stayed within 3% of the [load test](#speed-under-load).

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

The two sides rank beams by different scores, so their top-10 sets differ on
nearly every row even though the metrics agree: in the December 21 recheck they
share 4.9 of 10 items on average on Office and 6.4 on Industrial. See
[Why the rankings differ](../../benchmarks/minionerec/README.md#why-the-rankings-differ).

### Unconstrained Beam search

The recipe's [unconstrained baseline](../../benchmarks/minionerec/README.md#unconstrained-baseline)
runs the same prompts and Beam settings without the constraint table, on vLLM-GR
(`gr.constraint_mode: none`) and on vLLM's own `LLM.beam_search` with vLLM's plugins
turned off. Measured on December 22, 2026 on one NVIDIA L4 with vLLM 0.36.0rc0 and
vLLM-GR at 1b70631, vLLM-GR with CUDA graphs on (replay observed), over the full test
splits; that vLLM run used a separate environment without vLLM-GR. The difference is vLLM-GR minus vLLM, in percentage points, with
paired 95% intervals from the original row bootstrap. The constraint table run is from the same session.

| Split | Metric | vLLM-GR, no table | vLLM `beam_search` | Difference | vLLM-GR, table | `evaluate.py` |
| --- | --- | --- | --- | --- | --- | --- |
| Office | HR@10 | 0.1017 | 0.1025 | -0.08 [-0.18, +0.02] | 0.1683 | 0.1587 |
| Office | NDCG@10 | 0.0702 | 0.0710 | -0.08 [-0.14, -0.03] | 0.1301 | 0.1247 |
| Industrial | HR@10 | 0.1061 | 0.1057 | +0.04 [+0.00, +0.11] | 0.1586 | 0.1582 |
| Industrial | NDCG@10 | 0.0718 | 0.0715 | +0.03 [-0.01, +0.07] | 0.1166 | 0.1176 |

Without the table, vLLM-GR is no worse than vLLM's Beam search at K=10 on both
splits by the recipe's verdict, with vLLM as the reference, and the two return
the same top item on 98% of Office rows and 97% of Industrial rows. Neither
meets the verdict against `evaluate.py`, which constrains its decoding to
catalog SIDs: both are 5.2 to 5.7 points lower on HR@10. Without a catalog the
checkpoints often generate text, such as a brand name, instead of a SID, so
77% of the top-10 beams on Office and 74% on Industrial are not catalog SIDs,
on both engines. Serve these checkpoints with the constraint table. The per-row
outputs, reports and run settings are in
[2026-12-22-l4-unconstrained](https://github.com/lisawocado/minionerec-vllm-gr-results/tree/6cd631d0aaf13ad373340b15e7e1c851cdd7ffcc/2026-12-22-l4-unconstrained).
