# Ascend NPU installation

Use the official vLLM-Ascend 0.34.0rc1 runtime with vLLM 0.34.0. The GR
A2 image targets Linux ARM64 and requires an Ascend 910B host with a driver
compatible with CANN 9.3.0. See [Installation](../installation.md) for the
shared checkout and interpreter steps.

## Vendor images

The vendor publishes the following 0.34.0rc1 tags under
`quay.io/ascend/vllm-ascend`. The operating system in the table describes
the image user space.

| Vendor tag | Hardware | Image OS | GR 0.34 integration |
| --- | --- | --- | --- |
| `v0.34.0rc1` | A2 (910B) | Ubuntu 22.04 | GR A2 build and device test target |
| `v0.34.0rc1-openeuler` | A2 (910B) | openEuler 24.03 | Unverified |
| `v0.34.0rc1-a5` | A5 (950DT) | Ubuntu 22.04 | Unverified |
| `v0.34.0rc1-a5-openeuler` | A5 (950DT) | openEuler 24.03 | Unverified |

The A2 stack uses Python 3.12, CANN `9.3.0_20261128161700`, PyTorch
`2.10.0`, `torch-npu==2.10.0.post7` and `triton-ascend==3.6.0.post2`.
The vendor installs `flash-linear-attention-npu-a2==26.11.0.dev20261126`
from the Ascend wheel index. See the
[vendor release](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1)
and the [GR runtime compatibility table](../installation.md#runtime-compatibility).

## Build the A2 image

From the GR checkout, run the following command on a Linux ARM64 Docker
Buildx builder. Bake builds the vendor's
[A2 Ubuntu Dockerfile](https://github.com/vllm-project/vllm-ascend/blob/f76408ca5744871adfe43a15a31a458d973b45fd/Dockerfile)
and then builds the GR layer with six xLLM operators. For a cold build,
refresh the base image and rebuild every layer.

```bash
docker buildx bake -f docker/npu-ci.hcl --pull --no-cache --load \
  --set npu.tags=vllm-gr:ascend-0.34.0rc1 npu
```

Buildkite uses the `npu-release` target to build the GR layer from the
published A2 Ubuntu image pinned in `docker/npu-ci.hcl`. Both targets check
the vendor source revisions and install native `vllm ... --gr` dispatch.

```bash
docker buildx bake -f docker/npu-ci.hcl --load \
  --set npu-release.tags=vllm-gr:ascend-0.34.0rc1 npu-release
```

Set `VLLM_GR_NPU_PIP_INDEX_URL` in the Buildkite build environment to use a
public HTTPS package index for the GR dependency installation. For example,
use `https://pypi.tuna.tsinghua.edu.cn/simple`. Omit the variable or leave it
empty to use the existing pip index configuration.

Start the resulting image with the assigned devices and host driver mounts
from the [vendor A2 container guide](https://github.com/vllm-project/vllm-ascend/blob/f76408ca5744871adfe43a15a31a458d973b45fd/docs/source/getting_started/quick_start/ascend_image/atlas-a2.inc.md).
GR is installed at `/opt/vllm-gr`. Continue with [runtime verification](#verify-the-runtime).

## Install in an existing A2 vendor environment

Start the vendor A2 Ubuntu image, mount the GR checkout, and confirm that
`npu-smi info` reports the assigned 910B. From the GR checkout, build
the six custom operators and their Python binding against the active CANN
installation. Earlier builds use the same `custom_ops==1.0` package
identifier, so force the rebuild when preparing this environment.

An editable install reads Git tags to determine the package version. If Git
reports `dubious ownership` when the container user differs from the owner of a
bind-mounted checkout, add the trusted checkout from inside the container as
the user running the install. Run this from the checkout root.

```bash
git config --global --add safe.directory "$(pwd -P)"
```

```bash
source "${ASCEND_TOOLKIT_HOME}/set_env.sh"
XLLM_OPS_FORCE_REBUILD=1 bash tools/npu/install_xllm_ops.sh
source tools/npu/xllm_env.sh
load_xllm_env
VLLM_GR_TARGET_DEVICE=npu python -m pip install -e . --no-build-isolation
python tools/packaging/apply_gr_cli_patch.py
```

The installer pins xLLM to `d5694d2248e24902b5a6331aa909b283a38f5bd6`
and checks that the binding exports all six functions. For development
tools, install `".[dev]"` in the same environment. The last command enables
[CLI dispatch](../../cli/README.md#enable-gr-dispatch) in the active vLLM
installation and can be rerun after reinstalling vLLM.

## Verify the runtime

In the GR image, load the environments supplied by CANN and the installed
custom operators. For a source installation, use `load_xllm_env` from the
previous step to locate your OPP.

```bash
source "${ASCEND_TOOLKIT_HOME}/set_env.sh"
source /opt/xllm-opp/bin/set_env.bash
vllm check-env --gr --npu
python -c "import numpy, cv2; print('numpy', numpy.__version__, 'cv2', cv2.__version__)"
python - <<'PY'
import torch_npu
from vllm_gr.ops.npu import beam_ops

if not beam_ops.is_available():
    raise SystemExit(beam_ops.unavailable_reason())
print("Beam execution operators available")
PY
```

Before enabling native CLI dispatch in a source installation, the module
entry point is `python -m vllm_gr.entrypoints.cli.main check-env --gr --npu`.
Expect `platform: npu`, the A2 FLA distribution version, and
`fla_npu.ops.ascendc: available`. To run the [OneRec quickstart](../quickstart.md#ascend)
inside the GR image, mount the checkout used to build the image and the model
directory when creating the container. Along with the vendor's device and
driver arguments, pass the following options to `docker run`.

```bash
--mount "type=bind,src=$GR_SOURCE,dst=/workspace/vllm-gr,readonly" \
--mount "type=bind,src=$ONEREC_MODEL,dst=/model,readonly" \
--workdir /workspace/vllm-gr
```

Set `GR_SOURCE` and `ONEREC_MODEL` to absolute host paths before launching the
container. Inside the container, set `ONEREC_MODEL=/model` and run the Ascend
quickstart command from `/workspace/vllm-gr`. The
[XAttention output binding](../../design/feature/npu_decode_execution.md#optional-xattention-output-binding)
documents direct writes into the caller's attention buffer.

## Dependency checking on Ascend

Save the output of `python -m pip check` with the device results. GR pins
NumPy 2.2.6 for the Python 3.12 OpenCV wheel, while Triton-Ascend
3.6.0.post2 declares `numpy==1.26.4`. Check the actual NumPy/OpenCV imports
and review any additional dependency errors. The GR environment check also
imports `triton._C.libtriton.ascend` to detect a standard Triton installation
that displaced the Ascend backend. See [check-env](../../cli/check_env.md)
and the [Ascend test runtime](../../contributing/ci/local_runner.md#ascend-test-runtime).
