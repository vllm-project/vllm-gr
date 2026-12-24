#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project


# Ensure the xllm-ops custom operator library is available on an Ascend NPU
# server. If it is missing, clone the upstream repository, initialize its
# submodules, source the Ascend Toolkit environment, build the operators, and
# run the Python operator checks. Custom build overrides remain supported.

set -Eeuo pipefail

log() {
    printf '[xllm-ops] %s\n' "$*"
}

die() {
    printf '[xllm-ops] ERROR: %s\n' "$*" >&2
    exit 1
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
XLLM_OPS_REPOSITORY="${XLLM_OPS_REPOSITORY:-https://github.com/xLLM-AI/xllm-ops.git}"
XLLM_OPS_DIR="${XLLM_OPS_DIR:-${REPO_ROOT}/third_party/xllm-ops}"
XLLM_OPS_PIN="${XLLM_OPS_REVISION:-d5694d2248e24902b5a6331aa909b283a38f5bd6}"

# Set XLLM_OPS_SKIP_NPU_CHECK=1 when the script is invoked by a scheduler that
# has already selected an Ascend device but does not expose npu-smi in PATH.
is_npu_server() {
    if [[ "${XLLM_OPS_SKIP_NPU_CHECK:-0}" == "1" ]]; then
        return 0
    fi

    if command -v npu-smi >/dev/null 2>&1; then
        return 0
    fi

    if command -v python3 >/dev/null 2>&1; then
        python3 - <<'PY' >/dev/null 2>&1
try:
    import torch
    import torch_npu  # noqa: F401
    raise SystemExit(0 if hasattr(torch, "npu") and torch.npu.is_available() else 1)
except Exception:
    raise SystemExit(1)
PY
        return $?
    fi

    return 1
}

# shellcheck source=tools/npu/xllm_env.sh
source "${SCRIPT_DIR}/xllm_env.sh"

probe_xllm_ops() (
    command -v python3 >/dev/null 2>&1 || return 1
    # Re-sourcing the vendor can prepend xLLM and hide a broken worker search order.
    if [[ ${1:-} != --check-device ]]; then
        if [[ -n ${ASCEND_TOOLKIT_ENV:-} ]]; then
            # shellcheck disable=SC1090
            source "${ASCEND_TOOLKIT_ENV}" || return 1
        fi
        load_xllm_env --if-installed || return 1
    fi
    python3 - "$@" <<'PY'
import sys

# Import Torch first, as the runtime does, to load the binding's dependencies.
import torch

check_device = sys.argv[1:] == ["--check-device"]
if check_device:
    import torch_npu  # noqa: F401 - register torch.npu even when autoload is disabled

try:
    import custom_ops_lib
except (ImportError, OSError):
    if not check_device:
        raise
    # Match the Ascend worker's lazy loader without sourcing vendor scripts.
    import ctypes

    try:
        ctypes.CDLL("libxllm_ops.so", mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass  # The binding may resolve the library itself on retry.
    import custom_ops_lib

required = (
    "beam_search_group",
    "cache_unshared_kv",
    "select_unshared_kv",
    "x_attention",
    "beam_search_rec_final_select",
    "rec_constrained_topk",
)
missing = [name for name in required if not callable(getattr(custom_ops_lib, name, None))]
if missing:
    sys.exit(f"custom_ops_lib is missing callable operators: {', '.join(missing)}")

if check_device:
    # One legal three-token SID (7, 8, 9). At step zero its log probability is zero.
    def i32(values):
        return torch.tensor(values, device="npu", dtype=torch.int32)

    logits = torch.zeros((1, 128), device="npu", dtype=torch.float32)
    ids, scores = custom_ops_lib.rec_constrained_topk(
        logits, i32([[[0, 0, 0]]]), i32([7]), i32([0] * 8 + [1] * 121), i32([8]),
        torch.tensor([7 * 128 + 8], device="npu", dtype=torch.int64),
        i32([0, 1]), i32([9]), torch.ones(1, device="npu", dtype=torch.float32),
        0, 1, 1, 1,
    )
    # Match build_constraint_output before item() discards the tensor metadata.
    for name, value, dtype in (("token_ids", ids, torch.int32), ("logprobs", scores, torch.float32)):
        if not isinstance(value, torch.Tensor):
            sys.exit(f"{name} must be a tensor, got {type(value).__name__}")
        if value.shape != (1, 1):
            sys.exit(f"{name} must have shape (1, 1), got {tuple(value.shape)}")
        if value.dtype != dtype:
            sys.exit(f"{name} must have dtype {dtype}, got {value.dtype}")
        if value.device != logits.device:
            sys.exit(f"{name} must be on {logits.device}, got {value.device}")
    result = (ids.item(), scores.item())
    if result != (7, 0.0):
        sys.exit(f"expected token 7 with log probability 0, got {result}")
PY
)

run_build() {
    if [[ -n "${XLLM_OPS_BUILD_SCRIPT:-}" ]]; then
        [[ -z "${XLLM_OPS_REVISION:-}" ]] ||
            die "XLLM_OPS_REVISION requires the built-in build path; unset XLLM_OPS_BUILD_SCRIPT"
        [[ -f "${XLLM_OPS_BUILD_SCRIPT}" ]] || die "build script not found: ${XLLM_OPS_BUILD_SCRIPT}"
        log "Running build script: ${XLLM_OPS_BUILD_SCRIPT}"
        bash "${XLLM_OPS_BUILD_SCRIPT}"
        return
    fi

    command -v git >/dev/null 2>&1 || die "git is required to clone xllm-ops"

    if [[ -e "${XLLM_OPS_DIR}" && ! -d "${XLLM_OPS_DIR}" ]]; then
        die "xllm-ops target path exists but is not a directory: ${XLLM_OPS_DIR}"
    fi

    if [[ ! -e "${XLLM_OPS_DIR}/.git" ]]; then
        if [[ -e "${XLLM_OPS_DIR}" && -n "$(find "${XLLM_OPS_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
            die "xllm-ops directory is not an empty Git checkout: ${XLLM_OPS_DIR}"
        fi
        mkdir -p "$(dirname "${XLLM_OPS_DIR}")"
        log "Cloning ${XLLM_OPS_REPOSITORY} into ${XLLM_OPS_DIR}"
        git clone "${XLLM_OPS_REPOSITORY}" "${XLLM_OPS_DIR}"
        git -C "${XLLM_OPS_DIR}" checkout --detach "${XLLM_OPS_PIN}"
    else
        log "Using existing xllm-ops checkout: ${XLLM_OPS_DIR}"
    fi

    local actual expected
    actual=$(git -C "${XLLM_OPS_DIR}" rev-parse --verify HEAD) || die "xllm-ops checkout has no HEAD"
    expected=$(git -C "${XLLM_OPS_DIR}" rev-parse --verify "${XLLM_OPS_PIN}^{commit}") ||
        die "xllm-ops revision ${XLLM_OPS_PIN} is missing from this checkout"
    [[ $actual == "$expected" ]] || die "xllm-ops checkout is $actual; expected $expected"

    log "Initializing xllm-ops submodules"
    (cd "${XLLM_OPS_DIR}" && git submodule init && git submodule update)

    local ascend_toolkit_env="${ASCEND_TOOLKIT_ENV:-}"
    if [[ -z "${ascend_toolkit_env}" ]]; then
        [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]] || die \
            "ASCEND_TOOLKIT_HOME is not set; cannot locate Ascend Toolkit set_env.sh"
        ascend_toolkit_env="${ASCEND_TOOLKIT_HOME}/set_env.sh"
    fi
    [[ -f "${ascend_toolkit_env}" ]] || die \
        "Ascend Toolkit environment script not found: ${ascend_toolkit_env}"
    [[ -f "${XLLM_OPS_DIR}/build.sh" ]] || die \
        "xllm-ops build script not found: ${XLLM_OPS_DIR}/build.sh"
    [[ -f "${XLLM_OPS_DIR}/test/python_test/RegisterOps.cpp" ]] || die \
        "xllm-ops binding not found: ${XLLM_OPS_DIR}/test/python_test/RegisterOps.cpp"

    log "Sourcing Ascend Toolkit environment: ${ascend_toolkit_env}"
    log "Building xllm-ops"
    (
        cd "${XLLM_OPS_DIR}"
        # shellcheck disable=SC1090
        source "${ascend_toolkit_env}"
        # The A2 image exports a chip identifier, whereas xLLM's compiler
        # accepts the family name. Other runtimes retain upstream detection.
        local chip_args=()
        if [[ ${SOC_VERSION:-} == ascend910b* ]]; then
            chip_args=(-c ascend910b)
        fi
        bash build.sh "${chip_args[@]}" \
            -n 'beam_search_group;cache_unshared_kv;select_unshared_kv;x_attention;onerec_final_beam_select;rec_constrained_top_k' \
            --no-build-transformer --no-build-flash
        load_xllm_env
        cd test/python_test
        local wheel_dir
        wheel_dir=$(mktemp -d)
        trap 'rm -rf -- "$wheel_dir"' EXIT
        TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "${SCRIPT_DIR}/build_xllm_binding.py" \
            build --build-base "$wheel_dir/build" bdist_wheel --dist-dir "$wheel_dir"
        python3 -m pip install --no-deps --force-reinstall "$wheel_dir"/custom_ops-*.whl
    )
}

if (( $# )); then
    [[ $# == 1 && $1 == --check-device ]] || die "Usage: $0 [--check-device]"
    if ! probe_xllm_ops --check-device; then
        die "rec_constrained_topk device check failed: ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH-<unset>}"
    fi
    log "Verified rec_constrained_topk on the selected NPU."
    exit 0
fi

is_npu_server || {
    log "No Ascend NPU detected; skipping xllm-ops installation."
    exit 0
}

# The symbol probe cannot identify the revision of an installed binding.
if [[ ${XLLM_OPS_FORCE_REBUILD:-0} != 1 && -z ${XLLM_OPS_REVISION:-} ]] && probe_xllm_ops; then
    log "xllm-ops is already installed; nothing to do."
    exit 0
fi

log "Building the xllm-ops kernels and Python binding."
run_build

probe_xllm_ops || die \
    "the build command completed, but xllm-ops could not be detected afterwards"

log "xllm-ops installation verified successfully."
