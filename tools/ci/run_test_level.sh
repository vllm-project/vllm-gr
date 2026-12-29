#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -uo pipefail

usage() {
  echo "Usage: $0 {pr|pr-device|l1|l2|l3|l4|l5} [pytest arguments...]" >&2
}

level=${1:-pr}
if [[ $# -gt 0 ]]; then shift; fi
case "$level" in
  pr) expression='l1 or l2' ;;
  pr-device) expression='l2 or (l1 and (gpu_test or npu_test or mlu_test))' ;;
  l1|l2|l3|l4|l5) expression="$level" ;;
  *) usage; exit 2 ;;
esac

# Choose the suite and marker filter from the same backend pytest will use.
# Leave SKU validation to the plugin and forward the original arguments.
resolve_hardware_backend() {
  local target="" backend
  while (( $# )); do
    case "$1" in
      --) break ;;
      --test-hardware=*) target=${1#*=} ;;
      --test-hardware)
        if (( $# < 2 )); then usage; return 2; fi
        shift
        target=$1
        ;;
    esac
    shift
  done
  case "$target" in
    cuda:*|npu:*) backend=${target%%:*} ;;
    *) return 0 ;;
  esac
  if [[ -n "${VLLM_GR_TARGET_DEVICE:-}" && "$VLLM_GR_TARGET_DEVICE" != "$backend" ]]; then
    echo "Conflicting VLLM_GR_TARGET_DEVICE=$VLLM_GR_TARGET_DEVICE and --test-hardware=$target" >&2
    return 2
  fi
  export VLLM_GR_TARGET_DEVICE="$backend"
}
resolve_hardware_backend "$@" || exit 2

# Hardware tiers describe eligibility, while levels describe CI cost. Run
# CPU tests alongside tests for the selected accelerator. A function-level
# accelerator marker overrides a module-level cpu_test marker.
cpu_expression='cpu_test and not gpu_test and not npu_test and not mlu_test'
case "${VLLM_GR_TARGET_DEVICE:-}" in
  cuda) expression="($expression) and (($cpu_expression) or gpu_test)" ;;
  npu) expression="($expression) and (($cpu_expression) or npu_test)" ;;
  mlu) expression="($expression) and (($cpu_expression) or mlu_test)" ;;
  cpu) expression="($expression) and ($cpu_expression)" ;;
  '') ;;  # Preserve unfiltered local runs when no platform was selected.
  *) echo "Unsupported VLLM_GR_TARGET_DEVICE: $VLLM_GR_TARGET_DEVICE" >&2; exit 2 ;;
esac

if [[ "${VLLM_GR_TARGET_DEVICE:-}" == cuda &&
      "${VLLM_GR_EXCLUDE_MIGRATED_GPU_TESTS:-}" == 1 ]]; then
  expression="($expression) and not ((l2 or l3) and gpu_test)"
fi

if [[ "${VLLM_GR_EXCLUDE_CPU_TESTS:-}" == 1 ]]; then
  expression="($expression) and not ($cpu_expression)"
fi

# Pytest expands PYTEST_ADDOPTS and @files itself. Give it the selected
# backend so it can check the final target without reparsing those inputs here.
runner_backend="--gr-runner-backend=${VLLM_GR_TARGET_DEVICE:-unfiltered}"
pytest_args=("$runner_backend" -x --run-slow --strict-test-levels --durations=10 -s -m "$expression")

# The opt-in tiny-model tests inspect the in-process vLLM engine directly.
# Isolate them from tests that exercise the multiprocess engine, preserving
# the same pytest arguments and level selection in both invocations.
if [[ "${VLLM_GR_TARGET_DEVICE:-}" == npu ]]; then
  export VLLM_PLUGINS=vllm_gr,vllm_gr_ascend
  if [[ "$level" == l4 ]]; then
    # The system tests use the root configuration and its --run-slow option.
    python3 -m pytest "${pytest_args[@]}" \
      tests/e2e/test_beam_search_recall_npu.py tests/e2e/test_onerec_video_benchmark.py \
      tests/e2e/test_onerec_public_api_npu.py tests/e2e/test_dynamic_beam_npu.py "$@"
  else
    python3 -m pytest -c tests/ascend/pytest.ini -p tests.level_plugin \
      -p tests.hardware_plugin "$runner_backend" \
      -x --strict-test-levels --durations=10 -s -m "$expression" tests/ascend \
      --ignore=tests/ascend/test_installed_gr_runtime.py "$@"
  fi
  status=$?
  if [[ "$level" == l3 && -n "${ONEREC_MODEL:-}" ]]; then
    # A filter can select only the installed tests or only the source tests.
    if [[ $status -ne 0 && $status -ne 5 ]]; then exit "$status"; fi
    bash tools/ci/run_npu_wheel_tests.sh "$runner_backend" -x -m "$expression" "$@"
    wheel_status=$?
    if [[ $wheel_status -ne 5 ]]; then status=$wheel_status; fi
  fi
elif [[ "${VLLM_GR_RUN_MODEL_SMOKE:-}" == 1 ]]; then
  selection_plugin=(-p tools.ci.inproc_test_selection)
  VLLM_GR_INPROC_TEST_SELECTION=exclude python3 -m pytest "${selection_plugin[@]}" \
    "${pytest_args[@]}" tests "$@"
  status=$?
  # Exit code 5 means no tests matched; the isolated subset may still match.
  if [[ $status -ne 0 && $status -ne 5 ]]; then
    exit "$status"
  fi
  VLLM_GR_INPROC_TEST_SELECTION=include VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    python3 -m pytest "${selection_plugin[@]}" "${pytest_args[@]}" tests "$@"
  inproc_status=$?
  if [[ $inproc_status -ne 0 && $inproc_status -ne 5 ]]; then
    exit "$inproc_status"
  fi
  if [[ $status -eq 0 || $inproc_status -eq 0 ]]; then
    status=0
  else
    status=5
  fi
else
  python3 -m pytest "${pytest_args[@]}" tests "$@"
  status=$?
fi
if [[ "$level" == l5 && $status -eq 5 ]]; then
  message='No L5 tests are currently collected; no stability tests were run.'
  echo "::warning::$message"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    echo "$message" >> "$GITHUB_STEP_SUMMARY"
  fi
  exit 0
fi
exit "$status"
