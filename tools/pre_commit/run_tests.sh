#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -e

# CI can select a level without changing the documented local full-suite
# default used by pre-commit and tools/run_test.sh.
if [[ -n "${VLLM_GR_TEST_LEVEL:-}" ]]; then
  exec bash tools/ci/run_test_level.sh "$VLLM_GR_TEST_LEVEL" "$@"
fi

if [[ "${VLLM_GR_TARGET_DEVICE:-}" == npu || ",${VLLM_PLUGINS:-}," == *,vllm_gr_ascend,* ]]; then
  exec bash tools/ci/run_native_npu_tests.sh ready
fi

exec python3 -m pytest -x --run-slow --strict-test-levels --durations=10 -s tests "$@"
