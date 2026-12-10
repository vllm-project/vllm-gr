# Ascend NPU installation

The built-in Ascend backend uses the independent platform, Worker and
ModelRunner V2 under [`vllm_gr/platforms/npu/`](../../../vllm_gr/platforms/npu/).
It does not require or load vLLM-Ascend.

## Runtime requirements

| Component | Supported version |
| --- | --- |
| vLLM (empty target) | 0.34.0 |
| PyTorch | 2.10.0 |
| Torch-NPU | 2.10.0.post7 |
| CANN | 9.3.0 |
| Triton-Ascend | 3.6.0.post2 |
| NumPy | 2.2.6 |

The Ascend A2 image builds the three required xLLM operators:
`cache_unshared_kv`, `x_attention`, and `rec_constrained_top_k`, together
with the Python binding. Host drivers and compatible CANN libraries remain
required. The native runtime has been tested on Ascend 910B1; Ascend 950
build support is not a hardware qualification claim.

## Build the A2 image

From the root of the matching source checkout:

```bash
docker buildx bake -f docker/npu-ci.hcl --load \
  --set npu.tags=vllm-gr:ascend-0.34.0 npu
```

The [Dockerfile](../../../docker/Dockerfile.npu.ci) defines the pinned CANN
base, vLLM empty-target build, Torch-NPU and Triton-Ascend installation, xLLM
revision and operator subset. It also installs the GR CLI dispatch patch.
Run the image with the assigned Ascend devices and matching host-driver
integration for the deployment environment.

## Install from source

In a prepared environment with the versions and operators above:

```bash
VLLM_GR_TARGET_DEVICE=npu python -m pip install -e . --no-build-isolation
python tools/packaging/apply_gr_cli_patch.py
export VLLM_PLUGINS=vllm_gr_ascend,vllm_gr
```

Activate the matching CANN environment and installed xLLM operator package
before importing Torch-NPU. Building the Python package alone cannot provision
the device runtime. Do not install vLLM-Ascend in this environment or select
ModelRunner V1.

## Verify the runtime

```bash
vllm check-env --gr --npu
```

The check verifies native runtime versions, CANN, NPU availability, HCCL and the
required xLLM operators. See the [environment check](../../cli/check_env.md).
Device inference requires a real allocated NPU; a successful image build is
not device qualification.

## Dependency checking on Ascend

Use the same numerical and operator stack as the Dockerfile. Its dependency
validation explicitly accounts for the Triton-Ascend package metadata conflict
with NumPy 2.2.6. Do not downgrade NumPy or replace the Triton overlay to make
the resolver pass.

Continue to the [feature compatibility guide](../../user_guide/feature_compatibility.md)
and [GR configuration](../../configuration/README.md).

<a id="install-in-an-existing-a2-vendor-environment"></a>
<a id="vendor-images"></a>
