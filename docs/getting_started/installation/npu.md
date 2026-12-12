# Ascend NPU installation

The native Ascend backend runs Beam search on one NPU with vLLM ModelRunner
V2. The platform, Worker, attention backend and graph runner ship in the
`vllm-gr` wheel. Use a clean environment without `vllm-ascend` or the old
standalone `vllm-gr-ascend` plugin.

## Native runtime

The [A2 image](../../../docker/Dockerfile.npu.ci) targets Linux ARM64 and
Ascend 910B. It builds vLLM 0.34.0 with `VLLM_TARGET_DEVICE=empty` and
uses CANN 9.3.0, Torch 2.10.0, torch-npu 2.10.0.post7 and HCCL.
The [runtime constraints](../../../docker/ascend/runtime-constraints.txt)
pin the Python packages. The build installs Triton 3.6.0 followed by
Triton-Ascend 3.6.0.post2 and provides the xLLM CANN operators and
`custom_ops_lib` binding.

## Build the A2 image

From the repository root, use an ARM64 Docker Buildx builder.

```bash
docker buildx bake -f docker/npu-ci.hcl --load \
  --set npu.tags=vllm-gr:ascend-native npu
```

Run the image on a host with a compatible driver. Expose the assigned NPU
and its driver libraries to the container. The image includes the GR CLI
dispatch patch and installs the checkout in `/opt/vllm-gr`.

## Install in an existing native A2 environment

If the runtime and operators above are already available, install GR from
the repository root. The Python package alone cannot provision CANN,
the host driver or the xLLM operators.

```bash
export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
python -m pip install -e . --no-build-isolation -c docker/ascend/runtime-constraints.txt
```

Use the same plugin selection in every driver and worker process.
`vllm_gr_ascend` is the vLLM platform entry point registered by GR.
For `vllm ... --gr`, also enable [CLI dispatch](../../cli/README.md#enable-gr-dispatch).

## Verify the runtime

```bash
export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
npu-smi info
python -m vllm_gr.entrypoints.cli.main check-env --gr --npu
```

Expect `platform: ascend` and the native runtime versions. For an
end-to-end check, set `ONEREC_MODEL` to the local OneRec checkpoint and
run the [Ascend quickstart](../quickstart.md#ascend). Use complete Prefill,
128-token KV blocks and a Beam configuration. Ordinary sampling requests
are unsupported. The native backend uses XAttention for Beam Decode.

## Dependency checking on Ascend

The image retains NumPy 2.2.6 for OpenCV. Triton-Ascend 3.6.0.post2
declares a conflicting NumPy 1.26.4 dependency. The image checks this
specific exception and fails on other dependency conflicts. Installing
upstream Triton again can overwrite the Ascend overlay. Verify that
`triton.backends.backends` contains `ascend` after updating the environment.
