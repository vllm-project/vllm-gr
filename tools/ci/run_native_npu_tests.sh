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
    ONEREC_MODEL=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("OpenOneRec/OneRec-1.7B", revision="be2a2a5bb3bf913f0e72e3ab0d5385797d8b11a2"))')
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

# The public API smoke test must exercise an actual wheel, not the editable
# source tree. Keep the installed artifact isolated from the base image.
root=$PWD
wheel_dir=$(mktemp -d)
trap 'rm -rf -- "$wheel_dir"' EXIT
python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "$wheel_dir" .
python3 -m pip install --no-deps --target "$wheel_dir/site" "$wheel_dir"/*.whl
cd "$wheel_dir"
PYTHONPATH="$wheel_dir/site${PYTHONPATH:+:$PYTHONPATH}" python3 -m pytest \
    -c "$root/tests/ascend/pytest.ini" -o pythonpath= --durations=10 -sv \
    "$root/tests/ascend/test_installed_gr_runtime.py"
