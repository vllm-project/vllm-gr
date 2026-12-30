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

# CUDA's unit suite already covers these host contracts. On NPU-only PRs
# run them once, preferring Ready over Merge (including the extra Ready L3 job).
host_phase=
labels=$(sed -E 's/[[:space:]]*,[[:space:]]*/,/g' <<< ",${BUILDKITE_PULL_REQUEST_LABELS:-},")
case "$labels" in
    *,ready,*|*,merge-test,*) ;;
    *,ready-npu,*) host_phase=ready ;;
    *,merge-test-npu,*) host_phase=merge ;;
esac
if [[ "$phase" == "$host_phase" ]]; then
    python3 -m pytest --strict-test-levels -sv -m 'l1 and cpu_test' \
        tests/patch/test_patch_initialization.py::test_npu_spawn_patch_wraps_upstream_force_spawn_and_both_bindings \
        tests/patch/test_patch_initialization.py::test_npu_spawn_patch_forces_spawn_only_when_npu_initialized \
        tests/platforms/test_ascend_startup_plan.py tests/platforms/test_runtime_boundaries.py \
        tests/platforms/test_runtime_wiring.py::test_partial_platform_failure_stops_common_plan_and_retains_cause \
        'tests/platforms/test_runtime_wiring.py::test_plugin_routes_validation_and_patches_through_selected_integration[npu]' \
        tests/utils/test_engine_shutdown.py::test_ascend_engine_cleanup_window \
        tests/utils/test_engine_shutdown.py::test_shutdown_budget_follows_the_selected_npu_backend \
        tests/v1/engine/test_user_kv_init.py \
        tests/engine/test_*_npu.py tests/v1/{beam,engine,worker}/test_*_npu.py \
        tests/benchmarks/beam_search/test_*_npu.py tests/e2e/test_*_npu.py
fi

if [[ "$phase" == ready ]]; then
    # Host contracts and representative real device kernels; no weights.
    python3 -m pytest --strict-test-levels -sv -m 'l2 and npu_test' \
        tests/engine/test_native_engine_args_example.py \
        tests/v1/worker/test_ascend_v2_terminal_npu.py
    exec python3 -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin \
        --strict-test-levels --durations=10 -sv -m 'l1 or (l2 and not model_test)' tests/ascend
fi

# The gRPC entrypoint is optional for local runs and required in this image.
python3 -c 'import smg_grpc_servicer'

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

# Exercise the public entrypoints with a tiny local model and the pinned OneRec checkpoint.
e2e=(tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_user_kv_graph_b1
     tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_public_api_end_to_end
     tests/e2e/test_onerec_sessions_npu.py
     tests/e2e/test_engine_entrypoint_startup_npu.py)
if [[ "$phase" == nightly ]]; then
    e2e+=(tests/e2e/test_onerec_public_api_npu.py::test_onerec_npu_graph_shape_switch
          tests/e2e/test_dynamic_beam_npu.py::test_npu_dynamic_beam_full_model_eager_graph
          tests/v1/worker/test_ascend_v2_terminal_npu.py)
fi
VLLM_GR_TEST_MODEL="$ONEREC_MODEL" python3 -m pytest --run-slow --strict-test-levels \
    -sv -m 'npu_test and (l3 or l4)' "${e2e[@]}"

exec bash tools/ci/run_npu_wheel_tests.sh -v
