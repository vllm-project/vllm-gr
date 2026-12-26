# Benchmarks

Use a [source checkout that matches the installed runtime](../docs/cli/bench.md).
Follow the [GR dispatch setup](../docs/cli/README.md#enable-gr-dispatch) to run
`vllm bench --gr --list` and invoke the registered scenarios.

The CUDA OneRec Recall, offline Beam throughput and cold/warm runners set
`compilation_config.ir_enable_torch_wrap=False`. For HTTP benchmarks, use the
[OneRec server configuration](../docs/configuration/README.md#onerec-on-cuda).
The client cannot change the compilation settings of a running server.

| Directory | Workloads | Guides |
| --- | --- | --- |
| `beam_search/` | `beam-performance`, `beam-performance-ab`, `beam-recall` | [Benchmark guides](../docs/benchmarking/README.md#choose-a-benchmark), [Recall gate](../docs/contributing/ci/benchmark_acceptance.md#gpu-five-task-recall) |
| `minionerec/` | MiniOneRec Office and Industrial accuracy comparison with MiniOneRec's `evaluate.py`; run by its own recipe, not a `vllm bench --gr` workload | [MiniOneRec recipe](minionerec/README.md) |
| `open_one_rec/` | `open-one-rec` throughput, `ab-offline` cold/warm latency, OneRec accuracy, dataset and catalog tools | [OneRec benchmarks](../docs/benchmarking/README.md), [Offline A/B](../tools/AB_Tests/README.md), [Accuracy](../docs/benchmarking/accuracy.md), [Catalog tools](open_one_rec/tools/README.md) |
| `qwen/` | `qwen-v1` offline Beam performance and profiling | [Qwen benchmark](qwen/README.md) |

[`metrics.py`](metrics.py) contains shared latency statistics for the OneRec
benchmarks, Beam latency gate, and Qwen benchmark.
