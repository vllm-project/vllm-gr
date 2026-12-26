# Qwen3.5 Beam serving measurements

Run this HTTP client from the checkout root with Python 3.11+ and `aiohttp`.
Start a GR server separately with the same served model name, Beam width and
generation budget. Each request sends one token-ID prompt to `/v1/completions`.
Concurrency controls the number of simultaneous HTTP requests.

```bash
python -m benchmarks.qwen.measure_serving \
  --base-url http://127.0.0.1:8000 --model Qwen/Qwen3.5-0.8B \
  --context-len 200 --beam-width 4 --steps 3 --concurrency 2 \
  --rates 10 20 40 --warmup 3 --requests 100 --output results/serving.json
```

Use `--context-len 100`, `128` or `200`. Synthetic IDs use the offline generator
with interval `[1000, 2000)` and seed 0 by default. For recorded prompts, use
`--workload-jsonl` with an `input_ids` array per line. Each rate replays the
first `--requests` prompts in order. The SHA-256 covers the compact JSON array
of these ordered token lists. Keep the server revision, device, model and
tokenizer revisions, catalog digest, cache and graph settings with the report.

The client records the first HTTP request separately, then runs sequential
warmup requests from the same prompts. The server may already be warm.
Server startup, internal queue time, GPU stages and peak memory need separate
server instrumentation. HTTP latency starts at the scheduled arrival, includes
client queueing and ends after reading and validating the response. Each
sample records elapsed milliseconds, client queue time and any error.
Checks cover token usage, Beam count, echoed prompt IDs, output IDs and length.
They do not establish catalog membership or Recall.

The report uses successful responses for latency percentiles and divides their
count by total elapsed seconds including drain time for throughput. Any failed
or malformed response causes a nonzero exit after writing the report. The
finite-run stability check requires at least 100 measured requests, zero
errors, at least 95% of offered QPS achieved, and median client queue time in
the last quarter no more than one arrival interval above the first quarter.
Only those runs are evaluated against the 55 ms P99 planning target.
`best_stable_qps_at_55ms` is the highest measured qualifying throughput or
`null` if none qualifies. Repeat with longer runs and more rates around the
observed limit before estimating serving capacity.
