#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# Build the vllm-gr source distribution and build its wheel from that archive.
# Usage: ./build_wheel.sh [--python PYTHON] [--skip-clean]

set -euo pipefail

PYTHON="python3"
SKIP_CLEAN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --python)
            [[ $# -ge 2 ]] || { echo "Error: --python requires a value" >&2; exit 1; }
            PYTHON="$2"
            shift 2
            ;;
        --skip-clean)
            SKIP_CLEAN=true
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--python PYTHON] [--skip-clean]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Usage: $0 [--python PYTHON] [--skip-clean]" >&2
            exit 1
            ;;
    esac
done

echo "Building wheel with Python: $PYTHON"

cd "$(dirname "$0")/.."

if [[ "${SKIP_CLEAN}" == "true" ]]; then
    echo "Skipping cleanup as requested"
else
    echo "Cleaning previous build artifacts"
    # setuptools may produce either vllm-gr.egg-info or vllm_gr.egg-info
    # depending on version; clean both.
    rm -rf dist/ build/ vllm-gr.egg-info vllm_gr.egg-info
fi

"$PYTHON" -m pip install --quiet build wheel setuptools-scm

if [[ -n "${VLLM_GR_TARGET_DEVICE:-}" ]]; then
    echo "Building wheel with VLLM_GR_TARGET_DEVICE=${VLLM_GR_TARGET_DEVICE}"
else
    # setup.py auto-detects the device from the ambient torch install. In a
    # driverless NPU container (torch.npu.is_available() is False) or with a
    # CPU-only torch, that detection silently yields a CPU wheel with no vLLM
    # dependency — the source of stale-metadata installs downstream. Resolve
    # the same detection here and surface it instead of leaving it implicit.
    detected="$("$PYTHON" - <<'PY'
import importlib.util

spec = importlib.util.spec_from_file_location("vllm_gr_setup", "setup.py")
module = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(module)
    print(module.detect_target_device())
except Exception as error:
    print(f"unknown ({error})")
PY
)"
    echo "WARNING: VLLM_GR_TARGET_DEVICE is not set; setup.py auto-detects the" >&2
    echo "  target device from the ambient torch install. Resolved device: ${detected}." >&2
    echo "  In a driverless NPU container or with a CPU-only torch this silently" >&2
    echo "  produces a CPU wheel (no vllm dependency). Set VLLM_GR_TARGET_DEVICE" >&2
    echo "  explicitly for reproducible wheels." >&2
    echo "Building wheel with VLLM_GR_TARGET_DEVICE=<auto-detected: ${detected}>"
fi
"$PYTHON" -m build

echo "Built source and wheel distributions:"
ls -lh dist/*.tar.gz dist/*.whl

if command -v unzip >/dev/null 2>&1; then
    echo "Requires-Dist from wheel metadata:"
    for whl in dist/*.whl; do
        if [[ -f "$whl" ]]; then
            metadata=$(unzip -p "$whl" "*/METADATA") || {
                echo "ERROR: failed to read METADATA from wheel $whl" >&2
                exit 1
            }
            echo "$metadata" | grep -E '^Requires-Dist:' || echo "(no Requires-Dist found in $whl)"
        fi
    done
fi
