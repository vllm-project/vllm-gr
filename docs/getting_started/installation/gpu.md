# CUDA installation

Install vLLM-GR in a CUDA environment and verify the selected runtime.

## Prerequisites

- Python 3.11, 3.12, or 3.13
- pip 23 or later
- An NVIDIA driver compatible with the CUDA build of the vLLM wheel
- 32 GB of host RAM (recommended)

For the shared checkout, target-flag, and interpreter steps, see
[Installation](../installation.md).

## Setup

### Create a virtual environment

Create an environment or activate one that already meets the prerequisites.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip --version
```

### Install vLLM-GR

The CUDA install resolves the [supported vLLM version](../installation.md#runtime-compatibility)
from the [CUDA requirements](../../../requirements/cuda.txt). The published
vLLM 0.34.0 Linux CUDA wheels use CUDA 13.0. See the [PyPI release] and the
[official CUDA 13.0 wheel index]. The
[Buildkite image](../../../docker/Dockerfile.ci) instead starts from the
matching upstream vLLM container. Set the target explicitly so the build
selects CUDA dependencies during package installation.

[PyPI release]: https://pypi.org/project/vllm/0.34.0/#files
[official CUDA 13.0 wheel index]: https://wheels.vllm.ai/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/cu130/vllm/

```bash
VLLM_GR_TARGET_DEVICE=cuda python -m pip install -e .
python -m pip check
```

Run `vllm download-kernels` in the active environment after installing or
upgrading vLLM to prefetch the FlashInfer kernels for its CUDA and
FlashInfer versions. Record whether these kernels were prefetched when
comparing startup times. For offline deployments, prefetch them when
preparing the image.

For development tools such as pytest and Ruff, use the `dev` extra.

```bash
VLLM_GR_TARGET_DEVICE=cuda python -m pip install -e ".[dev]"
```

### Enable the GR CLI and verify the runtime

Run the environment check in the same shell.

```bash
python -m vllm_gr.entrypoints.cli.main check-env --gr
```

The report should show `platform: cuda`. See [check-env](../../cli/check_env.md)
for the output format and failure conditions.

To use `vllm ... --gr`, follow the
[CLI dispatch patch instructions](../../cli/README.md#enable-gr-dispatch)
for the active environment. Then confirm that the native executable can
dispatch to vLLM-GR.

```bash
vllm check-env --gr
```

## Upgrade from 0.30

Rebuild catalog constraint tables with the tokenizer in the target environment.
Verify both the artifact and tokenizer digests before switching serving traffic.

## Quick start

[Run OneRec on CUDA](../quickstart.md#cuda) to verify model inference.
