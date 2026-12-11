#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

case "${VLLM_GR_TARGET_DEVICE:-}" in
    cuda|npu) ;;
    *) echo "Set VLLM_GR_TARGET_DEVICE to cuda or npu." >&2; exit 2 ;;
esac

build_env=$(mktemp -d)
trap 'rm -rf "$build_env"' EXIT
uv venv --python 3.12 --seed "$build_env/venv"
python="$build_env/venv/bin/python"
uv pip install --python "$python" 'setuptools>=77.0.3,<81.0.0' \
    'packaging>=24.2' pytest pytest-timeout regex
bash tools/packaging/run_wheel_smoke_test.sh --python "$python"

artifact_dir="artifacts/$VLLM_GR_TARGET_DEVICE"
mkdir -p "$artifact_dir"
cp dist/*.whl dist/*.tar.gz "$artifact_dir/"
(cd "$artifact_dir" && sha256sum -- *.whl *.tar.gz > SHA256SUMS)
