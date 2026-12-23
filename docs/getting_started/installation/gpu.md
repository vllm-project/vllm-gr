# CUDA installation

Install vLLM-GR in a CUDA environment and verify the selected runtime.

## Prerequisites

- Python 3.11, 3.12, or 3.13
- pip 23 or later
- CUDA 13.0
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
from the [CUDA requirements](../../../requirements/cuda.txt). Set the target
explicitly so the build selects the CUDA dependencies even when the build
environment lacks Torch. The following commands use the Linux x86-64
release candidate wheel pinned in the CUDA CI image.

```bash
python -m pip install 'https://wheels.vllm.ai/86057816a993ee69884bd171e6dc5def9497b5ac/vllm-0.36.0rc0-cp311-abi3-manylinux_2_28_x86_64.whl#sha256=743da6043c5500f4833b239bca3b1dbed42ed4617b69c72778b6880d2eabde78'
VLLM_GR_TARGET_DEVICE=cuda python -m pip install -e .
python -c 'from importlib.metadata import version; assert version("vllm").split("+")[0] == "0.36.0rc0"'
python -m pip check
```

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

To roll back, drain active requests and restore the previous GR checkout
with its matching vLLM environment, CLI patch and constraint tables.
Keep the startup plan cache separate for each deployment.

## Upgrade from 0.30

Rebuild catalog constraint tables with the tokenizer in the target environment.
Verify both the artifact and tokenizer digests before switching serving traffic.

## Quick start

[Run OneRec on CUDA](../quickstart.md#cuda) to verify model inference.
