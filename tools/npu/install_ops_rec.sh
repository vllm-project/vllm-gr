#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
set -Eeuo pipefail
log() { printf '[ops-rec] %s\n' "$*"; }
die() { printf '[ops-rec] ERROR: %s\n' "$*" >&2; exit 1; }
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
OPS_REC_REPOSITORY="${OPS_REC_REPOSITORY:-https://gitcode.com/Ascend/ops-rec.git}"
OPS_REC_PIN="${OPS_REC_REVISION:-24eb9cdd57b4a04905ef6560d044b3d218085b28}"
# The installer keeps one checkout per pinned revision, so a new pin never
# meets a directory that holds another one. A checkout named by the caller
# must already contain the pinned revision.
ops_rec_dir_supplied=${OPS_REC_DIR+set}
OPS_REC_DIR="${OPS_REC_DIR:-${REPO_ROOT}/third_party/ops-rec-${OPS_REC_PIN:0:12}}"
# OPS_REC_SKIP_NPU_CHECK=1 is for schedulers that already selected a device.
is_npu_server() {
    if [[ "${OPS_REC_SKIP_NPU_CHECK:-0}" == "1" ]]; then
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
# shellcheck source=tools/npu/ops_rec_env.sh
source "${SCRIPT_DIR}/ops_rec_env.sh"
probe_ops_rec() (
    command -v python3 >/dev/null 2>&1 || return 1
    if [[ -n ${ASCEND_TOOLKIT_ENV:-} ]]; then
        # shellcheck disable=SC1090
        source "${ASCEND_TOOLKIT_ENV}" || return 1
    fi
    load_ops_rec_env --if-installed || return 1
    python3 - <<'PY'
import sys
import torch  # noqa: F401
import ops_rec  # noqa: F401
required = {
    "cache_unshared_kv": ("cache_unshared_kv",),
    "select_unshared_kv": ("select_unshared_kv",),
    "x_attention": ("x_attention",),
    "beam_search_group": ("beam_search_group",),
    "beam_search_rec_final_select": (
        "onerec_final_beam_select",
        "beam_search_rec_final_select",
    ),
    "rec_constrained_topk": ("rec_constrained_top_k", "rec_constrained_topk"),
}
namespace = torch.ops.ops_rec
missing = [
    name
    for name, candidates in required.items()
    if not any(callable(getattr(namespace, candidate, None)) for candidate in candidates)
]
if missing:
    sys.exit(f"ops_rec is missing registered operators: {', '.join(missing)}")
PY
)
# Build only the detected chip family unless the caller names the variants;
# a host whose chip cannot be detected requires every variant.
resolve_ops_rec_socs() {
    [[ -z ${OPS_REC_SOCS:-} ]] || return 0
    local soc_version="${SOC_VERSION:-}"
    if [[ -z "${soc_version}" ]] && command -v python3 >/dev/null 2>&1; then
        soc_version="$(python3 -c 'import acl; print(acl.get_soc_name())' 2>/dev/null || true)"
    fi
    local soc_lower
    soc_lower="$(printf '%s' "${soc_version}" | tr '[:upper:]' '[:lower:]')"
    case "${soc_lower}" in
        ascend910b*|atlas_a2*) OPS_REC_SOCS="atlas_a2" ;;
        ascend910_93*|atlas_a3*) OPS_REC_SOCS="atlas_a3" ;;
        ascend950*|atlas_950*) OPS_REC_SOCS="atlas_950" ;;
        *) log "Could not determine SOC from '${soc_version:-unset}'; every variant is required" ;;
    esac
}
# Fail before the installed wheel is replaced when this run cannot build.
prepare_ops_rec_build() {
    if [[ -n "${OPS_REC_BUILD_SCRIPT:-}" ]]; then
        [[ -z ${OPS_REC_REVISION:-} ]] ||
            die "OPS_REC_REVISION requires the built-in build path; unset OPS_REC_BUILD_SCRIPT"
        [[ -f "${OPS_REC_BUILD_SCRIPT}" ]] || die "build script not found: ${OPS_REC_BUILD_SCRIPT}"
        return
    fi
    command -v git >/dev/null 2>&1 || die "git is required to clone ops-rec"
    if [[ -e "${OPS_REC_DIR}" && ! -d "${OPS_REC_DIR}" ]]; then
        die "ops-rec target path exists but is not a directory: ${OPS_REC_DIR}"
    fi
    if [[ ! -e "${OPS_REC_DIR}/.git" ]]; then
        if [[ -e "${OPS_REC_DIR}" && -n "$(find "${OPS_REC_DIR}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
            die "ops-rec directory is not an empty Git checkout: ${OPS_REC_DIR}"
        fi
        mkdir -p "$(dirname "${OPS_REC_DIR}")"
        log "Cloning ${OPS_REC_REPOSITORY} into ${OPS_REC_DIR}"
        git clone "${OPS_REC_REPOSITORY}" "${OPS_REC_DIR}"
        git -C "${OPS_REC_DIR}" checkout --detach "${OPS_REC_PIN}"
    else
        log "Using existing ops-rec checkout: ${OPS_REC_DIR}"
    fi
    local actual expected
    actual=$(git -C "${OPS_REC_DIR}" rev-parse --verify HEAD) || die "ops-rec checkout has no HEAD"
    expected=$(git -C "${OPS_REC_DIR}" rev-parse --verify "${OPS_REC_PIN}^{commit}") ||
        die "ops-rec revision ${OPS_REC_PIN} is missing from this checkout"
    if [[ $actual != "$expected" ]]; then
        local hint="; remove ${OPS_REC_DIR} so that it is cloned again"
        [[ -z ${ops_rec_dir_supplied} ]] ||
            hint="; check out ${OPS_REC_PIN} there, or unset OPS_REC_DIR to let the installer manage the checkout"
        die "ops-rec checkout is ${actual}; expected ${expected}${hint}"
    fi
    local ascend_toolkit_env="${ASCEND_TOOLKIT_ENV:-}"
    if [[ -z "${ascend_toolkit_env}" ]]; then
        [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]] || die \
            "ASCEND_TOOLKIT_HOME is not set; cannot locate Ascend Toolkit set_env.sh"
        ascend_toolkit_env="${ASCEND_TOOLKIT_HOME}/set_env.sh"
    fi
    [[ -f "${ascend_toolkit_env}" ]] || die \
        "Ascend Toolkit environment script not found: ${ascend_toolkit_env}"
    [[ -f "${OPS_REC_DIR}/build.sh" ]] || die \
        "ops-rec build script not found: ${OPS_REC_DIR}/build.sh"
}
run_build() {
    if [[ -n "${OPS_REC_BUILD_SCRIPT:-}" ]]; then
        log "Running build script: ${OPS_REC_BUILD_SCRIPT}"
        bash "${OPS_REC_BUILD_SCRIPT}"
        return
    fi
    local ascend_toolkit_env="${ASCEND_TOOLKIT_ENV:-${ASCEND_TOOLKIT_HOME:-}/set_env.sh}"
    log "Initializing ops-rec submodules"
    # Only ops-rec's own submodules are needed. catlass nests the sources of
    # its Python DSL samples, and fetching those recursively downloads an LLVM
    # tree that the operator build never reads and that can time out.
    (cd "${OPS_REC_DIR}" && git submodule update --init)
    log "Sourcing Ascend Toolkit environment: ${ascend_toolkit_env}"
    log "Building ops-rec"
    (
        cd "${OPS_REC_DIR}"
        # shellcheck disable=SC1090
        source "${ascend_toolkit_env}"
        local -a socs_args=()
        if [[ -n ${OPS_REC_SOCS:-} ]]; then
            socs_args=(--socs "${OPS_REC_SOCS}")
        fi
        bash build.sh ${socs_args[@]+"${socs_args[@]}"}
    )
    # build.sh clears dist/ before it builds, so the wheel left behind is the
    # one this run produced. The installer installs it itself; see
    # ops_rec_install_wheel in ops_rec_env.sh for why.
    local -a wheels=("${OPS_REC_DIR}/dist/ops_rec-"*.whl)
    [[ ${#wheels[@]} -eq 1 && -f ${wheels[0]} ]] ||
        die "expected exactly one ops_rec wheel in ${OPS_REC_DIR}/dist after the build"
    log "Installing ${wheels[0]}"
    ops_rec_install_wheel "${wheels[0]}" || die "could not install ${wheels[0]}; see the message above"
}
if ! is_npu_server; then
    if [[ -n "${ASCEND_TOOLKIT_HOME:-}" || -n "${ASCEND_HOME_PATH:-}" || -n "${ASCEND_TOOLKIT_ENV:-}" ]] \
        || compgen -G "/dev/davinci*" >/dev/null 2>&1; then
        die "Ascend NPU environment is not ready; source the CANN environment and retry"
    fi
    log "No Ascend NPU detected; skipping ops-rec installation."
    exit 0
fi
# The chip family decides which wheel may be reused, so resolve it first.
resolve_ops_rec_socs
if [[ ${OPS_REC_FORCE_REBUILD:-0} != 1 && -z ${OPS_REC_REVISION:-} ]] && probe_ops_rec; then
    # Registered operators alone do not prove that the wheel was built from the
    # pinned source for this run's chip: reuse it only when its marker names
    # that revision, covers the requested variants and carries the digest of
    # the files that are installed now.
    package_dir="$(ops_rec_package_dir)" || package_dir=""
    stamp_status=1
    if [[ -n ${package_dir} ]]; then
        stamp_status=0
        ops_rec_stamp_matches "${package_dir}" "${OPS_REC_PIN}" "${OPS_REC_SOCS:-}" ||
            stamp_status=$?
    fi
    if [[ ${stamp_status} -eq 0 ]]; then
        log "ops-rec ${OPS_REC_PIN} is already installed; nothing to do."
        exit 0
    elif [[ ${stamp_status} -eq 2 ]]; then
        log "The installed ops-rec package differs from the wheel its build marker" \
            "was written for; rebuilding it."
    else
        log "The installed ops-rec wheel was not built from ${OPS_REC_PIN}" \
            "for ${OPS_REC_SOCS:-every variant}; rebuilding it."
    fi
fi
log "Building and installing the ops-rec operator wheel."
# The checkout and the toolkit are checked before the installed wheel is
# touched, and the built-in path removes the marker only once the new wheel
# exists (see ops_rec_install_wheel): a run that cannot build leaves the
# marker that vouches for the installed wheel.
prepare_ops_rec_build
# A custom build script replaces the installed wheel by its own means, so the
# marker must stop vouching for it before the script runs.
if [[ -n ${OPS_REC_BUILD_SCRIPT:-} ]] && package_dir="$(ops_rec_package_dir)"; then
    ops_rec_forget_build "${package_dir}"
fi
run_build
probe_ops_rec || die \
    "the build command completed, but ops-rec could not be detected afterwards"
# A custom build script owns its provenance; only the built-in path is stamped.
if [[ -z "${OPS_REC_BUILD_SCRIPT:-}" ]]; then
    package_dir="$(ops_rec_package_dir)" || package_dir=""
    ops_rec_stamp_build "${package_dir}" "${OPS_REC_PIN}" "${OPS_REC_SOCS:-}" ||
        log "Warning: could not record the build marker; the next run rebuilds the wheel"
fi
load_ops_rec_env --if-installed
log "ops-rec installation verified successfully."
