# Offline Dense HSTU Ranking

This example runs a dense HSTU ranking model through vLLM-GR. The model
scores a batch of candidate items from an interleaved user-history prompt and
returns one ranking value per candidate.

The current implementation supports CUDA and Ascend A5 and requires
ModelRunner V2. The initial Ascend path is eager, synchronous, single-UID, and
TP=1.

## Prerequisites

- Linux with a CUDA toolkit supported by the installed PyTorch and vLLM
  runtime.
- An NVIDIA A100, L20, H20, or another GPU architecture for which the FBGEMM
  HSTU kernels are compiled, or an Ascend A5 device with the `hstu_v2`
  operator from `ops-rec`.
- Python 3.11, 3.12, or 3.13.
- vLLM-GR installed from this checkout. See
  [CUDA installation](../../../docs/getting_started/installation/gpu.md).
- The FBGEMM HSTU attention operators built as described below.
- The converted model directory and a sequence CSV file.

Install vLLM-GR in the target environment before building the HSTU operators:

```bash
VLLM_GR_TARGET_DEVICE=cuda python -m pip install -e .
python -m pip check
```

## HSTU model

HSTU is a sequential recommendation architecture used by DLRMv3-style
recommendation models. Unlike an autoregressive language model, this path does
not generate one token at a time. It processes the complete interaction
history and candidate list in one prefill, then produces a candidate score for
each target position.

### Input layout

One request contains a single UID and one candidate block:

```text
[item_0, action_0, item_1, action_1, ..., item_H-1, action_H-1,
 candidate_0, ..., candidate_K-1]
```

Here, `H` is `--history-length` and `K` is `--candidate-length`.

- Item IDs use the item embedding table.
- History actions are encoded as `item_vocab_size + action`.
- `action` is a bitmask over the configured action weights.
- The trailing `K` item IDs are the candidates.
- `gr_params.uid` and `gr_params.candidate_num` describe the request.

The model folds each `[item, action]` pair into one sequence position:

```text
raw prompt length:        2H + K
HSTU sequence length:     H + K + contextual_seq_len
returned scores:          K
```

The candidate scores are written back to the final `K` rows of the original
prompt. vLLM-GR transports them through `prompt_logprobs` instead of running
the native token sampler.

### Model structure

The implementation is in
[hstu.py](../../../vllm_gr/models/model/hstu.py) and has these stages:

1. **Embedding tables.** Item, user, and category lookup tables are declared
   independently in `task_config.embedding_configs`.
2. **Input preprocessor.** Item and category embeddings pass through
   Swish-LayerNorm MLPs. History actions use a bitmask encoder. Candidates
   receive the target-action embedding.
3. **Context token.** The user embedding is projected and prepended as a
   contextual token.
4. **Positional and time encoding.** Relative position and time-bucket
   embeddings are added to token embeddings.
5. **HSTU layers.** Each layer contains an input LayerNorm, fused UVQK
   projection, HSTU pointwise attention, output LayerNorm, projection, and
   residual connection.
6. **Prediction head.** Candidate embeddings pass through the item MLP and are
   combined with the candidate hidden states. The multitask output produces the
   final sigmoid score.

The converter-generated configuration used by this example has five HSTU
layers, four attention heads, `head_dim=128`, `hidden_size=512`, and
512-dimensional lookup tables.

### vLLM-GR integration

The ranking path uses these components:

- [HSTU attention contracts](../../../vllm_gr/v1/attention/backends/hstu_attn.py)
  provide the platform-neutral backend, implementation, metadata, and runtime
  validation.
- The [CUDA implementation](../../../vllm_gr/v1/attention/backends/cuda/hstu_attn.py)
  calls the FBGEMM HSTU variable-length attention operator.
- The [Ascend implementation](../../../vllm_gr/v1/attention/backends/ascend/hstu_attn.py)
  calls `torch.ops.ops_rec.hstu_forward_v2`.
- [ranking_v2.py](../../../vllm_gr/v1/worker/ranking_v2.py)
  records ranking parameters and converts packed model output into candidate
  scores for each request.
- The scheduler marks ranking requests as stopped after their prompt scores
  are available, without producing output tokens.

### Source boundaries

The HSTU model mathematics and configuration schema have one shared source.
Device-specific code is selected only at the operator, attention backend,
platform policy, and V2 Runner hook boundaries:

```text
models/model/hstu.py                  shared model structure
models/config/hstu.py                 shared model configuration
models/registry.py                    per-device backend selection
attention/backends/hstu_attn.py       shared attention contract and metadata
attention/backends/cuda/hstu_attn.py  FBGEMM attention
attention/backends/ascend/hstu_attn.py ops_rec attention
worker/ranking_v2.py                  shared ranking request/output logic
worker/cuda/v2/ranking.py             CUDA V2 runner hooks
worker/npu/v2/ranking.py              Ascend V2 runner hooks
```

The model structure is not duplicated by device. OpenOneRec follows the same
pattern: its model architecture is shared while CUDA and Ascend provide
different ModelRunner, attention/KV, and graph implementations.

## Build CUDA HSTU operators

Skip this section for Ascend and install the `ops-rec` package described below.

This example uses the HSTU kernels from the `recsys-examples-dev` branch of
FBGEMM, pinned to the tested revision `d6249db`. Build only the standalone HSTU
extension under `fbgemm_gpu/experimental/hstu`; building all of FBGEMM compiles
far more than this example needs. Torch 2.14 needs C++20, but the extension's
`setup.py` hard-codes C++17, so the commands below patch that flag.

```bash
git clone https://github.com/jiayus-nvidia/FBGEMM
cd FBGEMM
git checkout --detach d6249db
git submodule update --init --recursive
cd fbgemm_gpu/experimental/hstu

pip install setuptools_git_versioning scikit-build cmake patchelf
pip install psutil packaging ninja

# torch 2.14 needs C++20, but setup.py hard-codes C++17.
sed -i 's/-std=c++17/-std=c++20/g' setup.py
```

Check the target GPU compute capability before selecting `HSTU_ARCH_LIST`:

```bash
python -c "import torch; print(torch.cuda.get_device_capability())"
```

`HSTU_ARCH_LIST` selects the kernel family; only `8.0`, `9.0`, `10.0`, and
`12.0` are accepted. Use the matching row:

| GPU | Capability | `HSTU_ARCH_LIST` | Extra variables |
| --- | --- | --- | --- |
| A100 | `(8, 0)` | `8.0` | none |
| L20, L4 | `(8, 9)` | `8.0` | `HSTU_DISABLE_86OR89=FALSE` |
| H20 | `(9, 0)` | `9.0` | none |
| Blackwell RTX | `(12, 0)` | `12.0` | `HSTU_DISABLE_120=FALSE` |

The build block below uses the L20/L4 row: the SM80 binaries also run on SM89
devices, and `HSTU_DISABLE_86OR89=FALSE` adds the SM89 kernel variants. For the
`(12, 0)` row also set `HSTU_DISABLE_120=FALSE`. The build targets the GPU
visible on the build machine unless `TORCH_CUDA_ARCH_LIST` is exported.

The following command builds the inference kernels used by this example. It
disables backward, DRAB, FP8, and the arbitrary mask family, and builds every
dtype and head dimension so one install covers all models in this example. Set
the `HSTU_DISABLE_*` flags for the dtypes and head dimensions you do not need
to `TRUE`; each enabled one adds compile steps. `MAX_JOBS` and `NVCC_THREADS`
bound the parallel compile: each compile job can use 5 GB or more of memory, so
adjust both to what the build machine can hold.

```bash
export HSTU_ARCH_LIST="8.0"
export HSTU_DISABLE_86OR89=FALSE
export HSTU_DISABLE_120=TRUE
# Parallel compile limits: each compile job can use 5 GB or more of memory,
# so adjust MAX_JOBS and NVCC_THREADS to the build machine.
export MAX_JOBS=32 NVCC_THREADS=32

export HSTU_DISABLE_BACKWARD=TRUE
export HSTU_DISABLE_DETERMINISTIC=TRUE
export HSTU_DISABLE_DRAB=TRUE          # DRAB requires backward
export HSTU_DISABLE_RAB=FALSE
export HSTU_DISABLE_LOCAL=FALSE
export HSTU_DISABLE_CAUSAL=FALSE
export HSTU_DISABLE_CONTEXT=FALSE
export HSTU_DISABLE_TARGET=FALSE
export HSTU_DISABLE_ARBITRARY=TRUE
export HSTU_ARBITRARY_NFUNC=3
export HSTU_DISABLE_FP8=TRUE
# Keep both dtypes and all head dimensions to support every scenario in this
# example. Set the ones your model does not need to TRUE; each one adds compile steps.
export HSTU_DISABLE_BF16=FALSE
export HSTU_DISABLE_FP16=FALSE
export HSTU_DISABLE_HDIM32=FALSE
export HSTU_DISABLE_HDIM64=FALSE
export HSTU_DISABLE_HDIM128=FALSE
export HSTU_DISABLE_HDIM256=FALSE

python setup.py install
```

Verify the operator import. The standalone build installs the module as `hstu`,
which is also the module the vLLM-GR attention backend imports:

```bash
python -c "from hstu import hstu_attn_varlen_func; print(hstu_attn_varlen_func)"
```

Run this build in the same Python environment that will run vLLM-GR. Rebuild
when changing the CUDA architecture, PyTorch ABI, or CUDA runtime. If you change
any `HSTU_*` setting, delete `build/` and the generated
`src/hstu_*/instantiations/` directories before compiling again.

## Install Ascend HSTU operators

The Ascend path uses the `hstu_v2` operators from
[`ops-rec`](https://gitcode.com/Ascend/ops-rec) rather than the FBGEMM
operator. Build the operators against the same CANN, PyTorch, and torch-npu
ABI as the vLLM-GR environment.

Load the Ascend toolchain and install vLLM-GR for NPU:

```bash
source "${ASCEND_TOOLKIT_HOME}/set_env.sh"
VLLM_GR_TARGET_DEVICE=npu \
  python -m pip install -e . --no-build-isolation
```

Clone and build the pinned `ops-rec` revision:

```bash
git clone https://gitcode.com/Ascend/ops-rec.git
cd ops-rec
git checkout ca317102c
git submodule update --init --recursive third_party/catlass

source "${ASCEND_TOOLKIT_HOME}/set_env.sh"

# Select the value matching the target device: atlas_a2, atlas_a3, or atlas_950.
HSTU_SOC=atlas_950
bash build.sh --socs "${HSTU_SOC}" \
  --ops hstu_v2,arbitrary_func,block_sparse_func,packed_block_sparse,atten_metadata
```

The build takes approximately ten minutes.

Valid `--socs` values are:

| Value | Usage |
| --- | --- |
| `atlas_a2` | Select for devices requiring the `atlas_a2` operator build. |
| `atlas_a3` | Select for devices requiring the `atlas_a3` operator build. |
| `atlas_950` | Select for devices requiring the `atlas_950` operator build. |

Choose the value from the actual device model and runtime environment. The
operator build must match the target SoC; rebuild and reinstall `ops-rec`
when moving the wheel to a different SoC.

Install the generated wheel into the vLLM-GR Python environment:

```bash
python -m pip install dist/ops-rec*.whl
```

Verify that importing the complete `ops_rec` package registers the HSTU v2
operator:

```bash
python3 -c \
  "import torch, torch_npu, ops_rec; print(torch.ops.ops_rec.hstu_forward_v2.default._schema)"
```

The initial HSTU implementation rejects devices other than Ascend A5 and
requires `torch.ops.ops_rec.hstu_forward_v2`. It does not use the CUDA FBGEMM
build or load the operator from an environment-variable path.

## Convert the checkpoint

Download the MLCommons DLRMv3 dense checkpoint:

```bash
export HSTU_CHECKPOINT=/absolute/path/to/non_sparse.ckpt
mkdir -p "$(dirname "$HSTU_CHECKPOINT")"
curl -L \
  https://inference.mlcommons-storage.org/dlrmv3_trained_checkpoint/non_sparse.ckpt \
  -o "$HSTU_CHECKPOINT"
```

Run the converter from the vLLM-GR repository root:

```bash
python tools/model_converters/convert_hstu.py \
  --checkpoint "$HSTU_CHECKPOINT" \
  --output-dir /absolute/path/to/models/hstu_ckpt \
  --item-vocab-size 1000000 \
  --user-vocab-size 1024 \
  --category-vocab-size 128 \
  --max-seq-len 8192
```

The item table must be larger than every item ID and the user table larger
than every user ID in the dataset: the offline script raises an error for an
out-of-range ID instead of wrapping it into another item.

### Converter parameters

| Parameter | Required | Default | Description |
| --- | --- | --- | --- |
| `--checkpoint` | Yes | None | Path to `non_sparse.ckpt`. |
| `--output-dir` | Yes | None | Directory for `model.safetensors` and `config.json`. |
| `--item-vocab-size` | No | `4096` | Item table size. Must exceed the largest item ID in the dataset. |
| `--user-vocab-size` | No | `1024` | User table size. Must exceed the largest user ID in the dataset. |
| `--category-vocab-size` | No | `128` | Category table size. |
| `--max-seq-len` | No | `8192` | Maximum model sequence length written to `config.json`. |

The converter rewrites the 86 tensors stored in the checkpoint's `dense_dict`.
It also creates deterministic random item, user, and category embedding tables
because those lookup tables are not present in `non_sparse.ckpt`.

The generated directory is therefore sufficient for loading, smoke, and
latency validation. For accuracy validation, replace the generated lookup
weights in `model.safetensors` with the corresponding trained sparse embedding
tables before running the model.

The generated `config.json` stores embedding declarations under
`task_config.embedding_configs`. Keep the item table size aligned with the
token IDs in the dataset and action-token offset.

## Prepare the sequence data

Pass the CSV file itself, not its parent directory. The example commands below
use `data/processed_seqs.csv`; replace it with your own sequence CSV. The file
must contain:

| Column | Required | Format |
| --- | --- | --- |
| `user_id` | Yes | Scalar integer UID. |
| `video_id` | Yes | JSON list of item IDs. |
| `action_weights` | No | JSON list aligned with `video_id`. |

Rows are grouped by `user_id`. For `--batch-size N`, the script builds N
requests from N distinct users: it starts at the user selected by `--uid`, or
the first user in the file when `--uid` is omitted, and then takes the
following users in file order, wrapping to the start of the file when needed.
The dataset must contain at least N users; requests are never duplicated to
fill a batch. It accumulates each user's rows until it has enough item IDs for
the requested history and candidate lengths, crops or zero-pads each row's
`action_weights`, and pads short sequences by cycling existing items and
appending zero actions. Item ids must stay below the item table and user ids
below the user table; out-of-range ids raise instead of wrapping.

## Run offline ranking

Run from the vLLM-GR repository root:

```bash
python examples/offline_inference/ranking/offline_ranking.py \
  --device gpu \
  --model-path ../models/hstu_ckpt \
  --dataset data/processed_seqs.csv \
  --async \
  --history-length 1848 \
  --candidate-length 200 \
  --batch-size 1 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --warmup-runs 5 \
  --repeat 30 \
  --output-json results/benchmark/latency.json
```

`--model-path` must name the model directory generated by the converter.
Pass the directory, not its `config.json` file.

Graph mode is not supported yet: HSTU attention has not been adapted to CUDA
graph capture, so the HSTU path runs eager in this version.

For Ascend A5, run the same command with `--device npu`:

```bash
source "${ASCEND_TOOLKIT_HOME}/set_env.sh"

python examples/offline_inference/ranking/offline_ranking.py \
  --device npu \
  --model-path ../models/hstu_ckpt \
  --dataset data/processed_seqs.csv \
  --async \
  --history-length 1848 \
  --candidate-length 200 \
  --batch-size 1 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --warmup-runs 5 \
  --repeat 30 \
  --output-json results/benchmark/latency-npu.json
```

The Ascend path currently requires one UID, `candidate_num <= 512`, TP=1,
and one complete uncached prompt. HSTU attention declares no ACL graph support.

The 512 limit is the documented valid range of the `hstu_v2`
`hstu_forward_v2(num_target=...)` argument, not a vLLM scheduler choice. The
operator also accepts folded sequences up to 20480 tokens; the example remains
bounded by its configured `--max-model-len`.

### Command parameters

| Parameter | Required | Default | Description |
| --- | --- | --- | --- |
| `--device` | No | `gpu` | Target device. Use `gpu` for CUDA or `npu` for Ascend A5. |
| `--model-path` | Yes | None | Converted HSTU model directory containing `config.json` and `model.safetensors`. |
| `--dataset` | Yes | None | Sequence CSV file itself, for example `data/processed_seqs.csv`. |
| `--uid` | No | First `user_id` in the CSV | Select the first user for the batch. With `--batch-size N`, the batch uses this user and the following users in file order, wrapping to the start when needed. |
| `--history-length` | No | `1848` | Number of history interactions. The prompt consumes two tokens per interaction. |
| `--candidate-length` | No | `200` | Number of trailing items to score. |
| `--top-k` | No | `10` | Number of highest-scoring candidates printed per request. |
| `--batch-size` | No | `1` | Number of requests submitted in each measured batch. Every request uses a distinct user, so the dataset must contain at least this many users. |
| `--repeat` | No | `10` | Number of measured runs. |
| `--runs` | No | `10` | Alias of `--repeat`. Do not pass both with different values. |
| `--max-model-len` | No | Model config value | vLLM maximum model length. It must cover the full prompt plus one token. |
| `--gpu-memory-utilization` | No | `0.9` | Fraction of accelerator memory reserved for the engine. Must be in `(0, 1]` and applies to both GPU and NPU runs. |
| `--async` | No | Off | Enable vLLM asynchronous scheduling. Supported by both the CUDA and Ascend A5 runs. |
| `--profile` | No | Off | Start the vLLM Worker PyTorch profiler around the measured runs. |
| `--profile-dir` | No | `ranking_profile` | Profiler output directory. Used only with `--profile`. |
| `--warmup-runs` | No | `0` | Number of untimed warmup batches before the measured runs. |
| `--output-json` | No | None | Write the benchmark report to this JSON file. Parent directories are created automatically. |

For the example, the required model length is at least:

```text
2 * 1848 + 200 + 1 = 3897
```

`--max-model-len 8192` satisfies this requirement.

### Expected output

Each run prints a batch latency:

```text
run=1/30 batch_size=1 history_len=1848 candidate_num=200 latency_ms=...
```

After all runs, the script prints a `ranking_benchmark` JSON object containing
mean, p50, p95, minimum, and maximum batch latency, throughput, and per-run
details. It then prints the top candidates:

```text
request_id=0 uid=... top_10_of_200 (score descending):
  rank= 1 item_id=... score=...
```

When `--output-json` is set, the same benchmark report is written to the
requested file.

## Troubleshooting

- `ModuleNotFoundError` for HSTU attention: rebuild and verify the FBGEMM
  operators in the active Python environment.
- `task_config.embedding_configs is missing a positive item table`: regenerate
  the model directory with the current `convert_hstu.py`.
- `model max length ... is smaller than required`: increase
  `--max-model-len` or reduce the history and candidate lengths.
- `--device npu` fails: verify Ascend A5, the installed `ops-rec` wheel, the
  `torch.ops.ops_rec.hstu_forward_v2` import, and `candidate_num <= 512`.
- Ranking scores are not meaningful: confirm that trained item, user, and
  category lookup weights replaced the deterministic random tables generated
  by the converter.

See the model configuration in
[hstu.py](../../../vllm_gr/models/config/hstu.py) and the converter in
[convert_hstu.py](../../../tools/model_converters/convert_hstu.py).
