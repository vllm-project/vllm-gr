---
name: vllm-gr-benchmark-dashboard
description: Use when adding a daily performance dashboard, visualizing nightly benchmarks, or tracking post-merge vLLM-GR latency regressions on new hardware.
---

# Daily performance dashboard

Build a visual dashboard that makes day-to-day inference latency changes easy
to spot and trace to merged PRs. Reuse the benchmarks and site builder from the
[community dashboard repository](https://github.com/DINGEde/vllm-gr-performance-dashboard).
See the [live vLLM-GR dashboard](https://dingede.github.io/vllm-gr-performance-dashboard/vllm-gr/).

## Choose a setup

Use details the user already supplied. Before choosing a producer or setting up
publishing, ask only for choices that remain open.

| Choice | What to establish |
| --- | --- |
| Hardware and backend | Device model, runtime, and where the benchmark can run. |
| Workload | Model, input data, and beam width, input length, and batch size matrix. Use the [benchmark skill](../vllm-gr-benchmark/SKILL.md) to help choose a workload. |
| Publication | Local preview or GitHub Pages in a repository the user controls. |
| Schedule | Daily start time, time zone, and when the device is available. |

For post-merge tracking, measure upstream vLLM-GR `main` as resolved at job
start. Keep the workload and timing protocol stable and show the measured SHA
on the dashboard.

## Choose a producer

- **CUDA GPU:** Follow the [GPU daily benchmark guide](https://github.com/DINGEde/vllm-gr-performance-dashboard/blob/main/tools/daily_benchmark/README.md).
  Review the [host settings and summary metadata](https://github.com/DINGEde/vllm-gr-performance-dashboard/blob/main/tools/daily_benchmark/README.md#settings-to-review-on-a-different-host)
  and the [hardware and timeline settings](https://github.com/DINGEde/vllm-gr-performance-dashboard#running-on-different-hardware-or-a-different-timeline).
  Check the measured device metadata, release grouping, and both date cutoffs
  in the builder and charts.
- **Ascend:** Use only the [NPU V2 runner](https://github.com/DINGEde/vllm-gr-performance-dashboard/blob/main/tools/daily_benchmark/npu_v2_daily_runner.sh)
  and its [generated NPU V2 page](https://github.com/DINGEde/vllm-gr-performance-dashboard/blob/main/docs/npu-vllm-gr-v2.md).
  V2 here names the `raw.v2` paired E2E cache miss/hit protocol. ModelRunner V2
  is a separate runtime setting. Follow the [Ascend setup guide](https://github.com/DINGEde/vllm-gr-performance-dashboard/blob/main/tools/daily_benchmark/npu-v2.md)
  for runner paths, device labels, and an isolated single-scenario smoke test.
- **Other backends:** Confirm that inference and timing work on the intended
  checkout and backend. Schedule its own benchmark and adapt the
  [daily summary schema](https://github.com/DINGEde/vllm-gr-performance-dashboard/blob/main/schemas/vllm-gr-daily-summary.schema.json),
  including CUDA-specific fields. Check `discover_runs()` and
  `dashboard_release()` in `scripts/build_vllm_gr_dashboard.py` for filtering and
  grouping, and the hardware labels and trend grouping in
  `docs/javascripts/vllm-gr-dashboard.js`.

## Verify and publish

Run GPU `preflight.sh` for CUDA, then smoke-test one scenario with
`PUSH_DASHBOARD=0`. For Ascend, check the source SHA before the smoke test
and use disposable clones. The no-push setting still writes NPU archives and snapshots.
Use the strict MkDocs build in the
[local preview guide](https://github.com/DINGEde/vllm-gr-performance-dashboard#view-the-dashboard-locally).
Check the displayed hardware, date, scenario, latency units, and measured SHA
against the run artifact.

For hosted output, follow the [deployment guide](https://github.com/DINGEde/vllm-gr-performance-dashboard#deploy-your-own-copy).
Set Pages Source to GitHub Actions. CI rebuilds the GPU page and data from
`runs/`. The Ascend runner builds the NPU V2 snapshots that Pages serves.

Offer a PR to the community dashboard repository for setups others may want
to compare. Get the user's approval before opening it. Confirm that the host
label and sample data can be public. Keep `benchmark.env` and credentials local.
