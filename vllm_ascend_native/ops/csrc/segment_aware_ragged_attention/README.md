<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project -->

# Ascend 950 segment-aware ragged prefill

This optional Ascend C operator serves eager scoring calls that supply packed
BF16 Q/K/V and explicit segment metadata. Prefix pages, when supplied, are
read-only. The public entry point is `segment_aware_ragged_prefill` in
`vllm_ascend_native.ops.segment_aware_ragged_attention`. It prepares the ABI
tensors and calls the Torch operator on the current NPU stream. Attention executes
in the Ascend C kernel.

## Build and activate

Use a Linux Ascend 950 environment with a CANN toolkit and its matching PyTorch
and torch-npu. Activate the same Python environment for build and execution.
Build dependencies are CMake, a C++ compiler, setuptools, and the pinned
[CATLASS headers](https://gitcode.com/cann/catlass/tree/1483c7d245b200c62571a4130e24453bc81c31ed).
The package is built from the source checkout.

Run from the vLLM-GR repository root after sourcing the CANN toolkit's
`set_env.sh`. Set `CATLASS_ROOT` to a checkout of the pinned revision.

```bash
src="$PWD/vllm_ascend_native/ops/csrc/segment_aware_ragged_attention"
build="$PWD/build/segment_attention"

cmake -S "$src" -B "$build" \
  -DCATLASS_INCLUDE_DIR="$CATLASS_ROOT/include" \
  -DPython3_EXECUTABLE="$(command -v python)"
cmake --build "$build" --target binary --parallel
cmake --build "$build" --target package --parallel
cmake --build "$build" --target binding --parallel

sh "$build"/custom_opp_*.run --quiet --install-path="$build"
source "$build/vendors/vllm_gr_segment_attention/bin/set_env.bash"
export VLLM_GR_SEGMENT_ATTENTION_BINDING="$build/binding/_vllm_gr_segment_attention.so"
```

The custom OPP registers `VllmGrSegmentAwareRaggedAttention` and the
extension registers `torch.ops.vllm_gr.segment_aware_ragged_attention`.
The package and binding are optional for installations that do not use this
entry point. See [NOTICE](NOTICE) for the kernel source attribution.

## Test

The cold and paged scoring examples compare against an independent CPU float64
dense reference. They also perturb a candidate's value and verify that other
rows remain unchanged.

```bash
python -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin \
  --strict-test-levels -rs -m 'l2 and npu_test' \
  tests/ascend/test_segment_aware_ragged_attention.py
```
