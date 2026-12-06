# A100 FA2 Beam decode evaluation

The short-prefix tile reduced fused GPU time in all three tested batch sizes.
Production dispatch exceeded the 1% request latency budget on the fixed
1,024-token graph workload. The three-round SID Recall@32 gate **failed** for
video and interactive. These results do not establish a default-enable gain.

## Revision and workload

The candidate was tested on top of `7ba998e9`. The [source hashes and Recall
results](recall.json) identify the ten changed files as tested. The archived
native control used optimized FA2 with short-suffix merging at `cf2735ec`
(upstream merge base `b014b827`). The host used an NVIDIA A100 PCIe 40 GB,
driver 580.82.07, CUDA 13.0, PyTorch 2.13.0+cu130, vLLM 0.30.0, Triton 3.7.1
and Python 3.12.3. The model and tokenizer were OneRec-1.7B at
`cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b`, using BF16 and the V1 runner.

Performance runs used beam width 128, three generated SID tokens, batch sizes
1, 2 and 4, eager and CUDA Graph. Prefix caching and chunked prefill were off.
Each request included prefill, both incremental steps, metadata and output
materialization. L=1024 used 10 warmups and 20 measured requests per batch
size. L=128 used 2 warmups and 5 measurements. Native graph data at L=1024
comprised two earlier runs of 20 requests per batch size. The candidate and
native samples were not interleaved.

## Production dispatch

| L | B | Graph p50 / p99 (ms) | Requests/s | Fused launches / 56 | Eager p50 / p99 (ms) |
|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 35.588 / 36.527 | 28.05 | 56 | 101.757 / 113.153 |
| 1024 | 2 | 59.207 / 60.577 | 33.78 | 0 | 106.102 / 116.183 |
| 1024 | 4 | 106.404 / 110.715 | 37.48 | 0 | 117.713 / 125.705 |
| 128 | 1 | 39.975 / 50.427 | 24.30 | 56 | 102.238 / 105.014 |
| 128 | 2 | 55.046 / 59.473 | 37.38 | 56 | 105.572 / 106.950 |
| 128 | 4 | 52.118 / 64.035 | 73.30 | 0 | 113.043 / 115.300 |

All six eager auto traces took the native path. Only L=1024 Graph had a
matching independent native archive. A rise over 1% in any of mean, p50 or
p90 exceeds the budget. The baseline p50 was 35.223, 58.572 and 105.504 ms
for B=1, 2 and 4 respectively.

| B | Mean change | p50 change | p90 change | Over budget |
|---:|---:|---:|---:|---|
| 1 | +1.164% | +1.035% | +2.193% | Mean, p50, p90 |
| 2 | +0.961% | +1.084% | +1.127% | p50, p90 |
| 4 | +1.129% | +0.853% | +0.809% | Mean |

For B=2 and B=4 both decode steps selected native FA2. The archived native
run recorded whole requests only. A secondary comparison with the previous
auto revision, also selecting native, localized the B=2 increase to the
interval before the first decode preparation (+1.097 ms); both decode
intervals together decreased by 0.160 ms. For B=4 the three intervals grew by
0.840, 0.778 and 0.250 ms. No separate CPU timer isolated plan lookup.
The [24 timing records](timing.csv) include throughput and decode p50/p99.
[Raw request samples](request-samples-ms.json) are in milliseconds;
directories represented by keys ending in `-w128` correspond to L=128.

## Fused kernel duration

For L=128, only the second suffix step changed tiles. The reference tile was
BM/BN/warps/stages = 32/128/4/2. Each independently profiled call showed one
fused attention launch per layer per decode step. Times below sum 28 layers.

| B | New tile | Graph old / new (ms) | Eager old / new (ms) |
|---:|---|---:|---:|
| 1 | 16/128/4/2 | 0.387 / 0.297 | 0.508 / 0.390 |
| 2 | 16/64/4/1 | 0.468 / 0.394 | 0.623 / 0.518 |
| 4 | 32/128/8/2 | 0.871 / 0.667 | 1.510 / 1.176 |

[Both suffix steps and both prefix lengths](kernel-duration.csv) include
single-layer medians. Each number comes from one trace per revision and shape.
The earlier tuning sweep on the same patch checked 1,131 eager/graph
configurations against independent FP32 attention with maximum absolute
error 0.00403131. The policy and kernel suites passed 69 CPU and 35 GPU
cases; four FA3 cases were skipped on A100.

## Five-task quality gate

All quality runs used force_fused, B=4, W=128, temperature 0.6 and the same
1,000 ordered inputs per task. All opening-round batches had ragged prefixes
and used the general fused tile. Round three resumed the product group
separately and reused the four completed task files after SHA-256 verification.
The repository comparator returned exit code 1 with three complete rounds.
All three rounds returned the same score for each task.

| Task | A100 floor | Fused SID Recall@32 | Difference (percentage points) |
|---|---:|---:|---:|
| video | 3.752103% | 3.708492% | -0.043611 |
| ad | 7.055754% | 7.197421% | +0.141667 |
| label_cond | 2.414683% | 2.439683% | +0.025000 |
| interactive | 21.032897% | 20.927897% | -0.105000 |
| product | 6.640278% | 6.681111% | +0.040833 |

Compared with the paired native archive, product also declined from
6.762738% despite clearing the floor. The repository comparator command was:

```sh
V1_RECALL_BASELINE_FILE=tests/baseline/beam_v1_recall.json \
  python benchmarks/beam_search/compare_recall_baseline.py \
  --result-dir "$RECALL_RESULTS" --repeats 3
```

## Targeted replay of the missed SIDs

Five failing samples were replayed in their original four-request batches.
The ordinary-reduction control used the same candidate source and general
tile, replacing only the 16 deferred prefix denominator sums with a row sum
per tile. Both variants ran 56 fused launches per request batch. Each replay
matched all four rows of its respective archive in candidate IDs and scores.

| Video sample position (zero-based) | Native rank | Ordinary reduction | Deferred reduction |
|---:|---:|---:|---:|
| 334 | 32 | 42 | 40 |
| 485 | 27 | 31 | 35 |
| 824 | 24 | 24 | 34 |
| 828 | 28 | 33 | 33 |

Ordinary reduction restored two of the four selected hits. This selected
subset cannot estimate a full-task gain. Across the original video workload,
four ground-truth SIDs left the top 32 and one entered (304 to 301 hits).

Interactive kept 434 hits in both arms. The task averages per-sample recall;
a single-target sample at position 373 contributed -0.100000 percentage
points by moving from rank 32 to 35. The remaining 999 samples contributed
-0.005000 points. For that sample, the native and fused logits below were
aligned by the actual parent token sequence.

| Step | Target logit, native / fused | Local logprob, native / fused | Beam score, native / fused | Rank, native / fused |
|---|---:|---:|---:|---:|
| Prefill | 23.625 / 23.625 | -5.790241 / -5.790241 | -5.790241 / -5.790241 | 8 / 8 |
| Decode 1 | 26.000 / 26.000 | -0.019939 / -0.019547 | -5.810181 / -5.809788 | 112 / 111 |
| Decode 2 | 24.375 / 24.500 | -0.955391 / -1.080975 | -6.765572 / -6.890762 | 32 / 35 |

All 24,576 prefill logits matched. Decode 1 first diverged with identical
incoming beam scores. At decode 2 the target's temperature-scaled logit rose
by 0.208332 while its parent's logsumexp rose by 0.333916. The resulting
local logprob loss of 0.125584 explains the drop. Per-layer activations were
not captured. [Replay measurements](replay.json) include score and rank
checks against the archives. This evaluation covers A100/FA2; H800/FA3
remains pending.
