#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

phase=${1:-ready}
case "$phase" in
    ready|merge|nightly) ;;
    *) echo "Usage: $0 [ready|merge|nightly]" >&2; exit 2 ;;
esac

export VLLM_GR_TARGET_DEVICE=npu
export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# This is a prepared native NPU image, not a legacy vendor runtime.
# Do not select physical devices here: CI provides device visibility.
python3 -c 'import importlib.util; import torch, torch_npu, custom_ops_lib; assert importlib.util.find_spec("vllm_ascend") is None; assert torch.npu.is_available()'
runtime_spec=$(mktemp)
if ! python3 tools/ci/resolve_runtime.py resolve --device npu --output "$runtime_spec"; then
    rm -f "$runtime_spec"
    exit 1
fi
rm -f "$runtime_spec"

if [[ "$phase" == ready ]]; then
    # Host contracts and representative real device kernels; no weights.
    exec python3 -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin \
        --strict-test-levels --durations=10 -sv -m 'l1 or (l2 and not model_test)' tests/ascend
fi

# Required model qualification must not silently skip because weights are
# missing. A CI-provided checkpoint avoids downloading the same model again.
if [[ -z "${ONEREC_MODEL:-}" ]]; then
    # The offline CI cache is populated with the OneRec recall gate revision.
    ONEREC_MODEL=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("OpenOneRec/OneRec-1.7B", revision="cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"))')
fi
test -d "$ONEREC_MODEL"
export ONEREC_MODEL HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

levels='l2 or l3'
if [[ "$phase" == nightly ]]; then
    levels='l1 or l2 or l3'
fi

python3 -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin \
    --strict-test-levels --durations=10 -sv -m "$levels" tests/ascend \
    --ignore=tests/ascend/test_installed_gr_runtime.py

# Use the pinned checkpoint with the source-tree public API and Worker extensions.
e2e=(tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_user_kv_graph_b1)
if [[ "$phase" == nightly ]]; then
    e2e+=(tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_graph_shape_switch
          tests/e2e/test_dynamic_beam_npu.py::test_npu_dynamic_beam_full_model_eager_graph)
fi
VLLM_GR_TEST_MODEL="$ONEREC_MODEL" python3 -m pytest --run-slow --strict-test-levels \
    -sv -m 'npu_test and (l3 or l4)' "${e2e[@]}"

exec bash tools/ci/run_npu_wheel_tests.sh -v
