# Weekly OneRec accuracy regression

Create a [Buildkite schedule](https://buildkite.com/docs/pipelines/configure/workflows/scheduled-builds)
on `main` with `WEEKLY_RECALL=1` and a weekly interval. For example,
`0 19 * * 0 UTC` starts at 03:00 on Monday in Shanghai. A maintainer can
also start a manual main build at the desired commit with the same variable.
The two additional jobs use the existing CUDA L4 and Ascend presets.
The schedule is configured in Buildkite. Ordinary PRs cannot opt in.

Each job runs the pinned OneRec-1.7B model at batch size 4 and beam width
128 with temperatures 0.6 and 1.0. Each configuration evaluates every
row of the video, ad, label_cond, interactive and product test splits.
The runner checks row IDs, Parquet digests and batch counts including tail
batches. It requires matching per-task input fingerprints, runtime, engine
settings and graph profiles across temperatures. The summary checks the
recorded replay counts against the number of full batches. Tail batches
contribute to Recall but fall outside the graph measurement window.

From the checkout in the prepared device environment, use a fresh output
directory. Choose the corresponding command.

```bash
python3 -m tools.ci.weekly_recall --device cuda --output weekly-recall/cuda
python3 -m tools.ci.weekly_recall --device npu --output weekly-recall/npu
```

Inspect `summary.md` and `summary.json` under each device directory.
The JSON links to the original metrics, including runtime versions,
engine and graph settings. Group logs are retained for failed runs.
Compare SID and PID Recall@32 separately across revisions for the same
task, hardware, settings and input digests. A missing or invalid measurement
fails the job. Score changes are for review until full-split thresholds
are calibrated. The 1,000-row Ready gate, L4 samples and L5 stability
classification stay unchanged.
