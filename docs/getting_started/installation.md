# Installation

Install vLLM-GR from a source checkout. Choose the guide for the accelerator
and vendor runtime you will use.

## Supported hardware

| Device | Guide |
| --- | --- |
| CUDA (NVIDIA GPU) | [CUDA installation](installation/gpu.md) |
| AMD Instinct and Radeon GPU (ROCm) | [ROCm installation](installation/rocm.md) |
| Ascend NPU | [Ascend NPU installation](installation/npu.md) |
| MLU | [MLU runtime](#mlu-runtime) |

## Runtime compatibility

The built-in CUDA, ROCm and Ascend platforms require **vLLM 0.34.0**. The
runtime check compares the public package version and accepts a local build
suffix. The CUDA install resolves the pinned vLLM package. The Ascend install
uses vLLM and its companion packages from the vendor image.

| Additional Ascend NPU runtime | Supported version |
| --- | --- |
| `vllm-ascend` | `0.34.0rc1` |
| `triton-ascend` | `3.6.0.post2` |

The executable pins live in [platform compatibility checks](../../vllm_gr/platforms/compat.py)
and the [CUDA requirements](../../requirements/cuda.txt). See the
[Ascend image and runtime details](installation/npu.md#vendor-images) for the rest of the
validated vendor stack.

### MLU runtime

Install GR into a prepared Cambricon environment. The MLU target uses the
following paired runtime versions and leaves their installation to that
environment.

| Runtime component | Version |
| --- | --- |
| vLLM | `0.33.0+mlu0.18.0.pt214` |
| vLLM-MLU | `0.18.0+vllm0.33.0.pt214` |
| PyTorch | `2.14.0+cpu` |
| Torch-MLU | `1.35.1+torch2.14.0` |
| Torch-MLU Ops | `1.15.1+torch2.14.0` |
| Triton | `3.4.0+mlu2.1.4` |

From a checkout of vLLM-GR, install against the prepared environment and
check that the native MLU platform resolves to the GR integration.

```bash
VLLM_GR_TARGET_DEVICE=mlu python -m pip install .
python -I - <<'PY_MLU'
from vllm_gr.platforms import get_current_gr_platform

platform = get_current_gr_platform()
if platform.backend_id != "mlu":
    raise RuntimeError(f"Expected the MLU platform, found {platform.backend_id}")
for name, version in platform.check_cli_environment().items():
    print(f"{name}: {version}")
PY_MLU
```

## Shared steps

The device setup guides assume a checkout of this repository:

```bash
git clone https://github.com/vllm-project/vllm-gr.git
cd vllm-gr
```

When installing or building a wheel, set `VLLM_GR_TARGET_DEVICE` to match your
accelerator. When the variable is unset, `setup.py` tries to detect the Torch
backend. An isolated build may have no Torch installation, in which case the
build defaults to CUDA.

After installing in the target environment, check the active interpreter and
the installed distribution metadata. A missing distribution raises
`PackageNotFoundError`.

```bash
python --version
python -c 'from importlib.metadata import version; print(version("vllm-gr"))'
```

Dependency and Python constraints belong to `pyproject.toml`, `setup.py`,
`requirements/`, and `vllm_gr/platforms/compat.py`. See the
[dependency and version policy](../contributing/dependency_policy.md) for
release tags, overrides, and package versions.

## Next

After verifying the runtime with [check-env](../cli/check_env.md), return
to the [quickstart](quickstart.md) for your first offline request.
