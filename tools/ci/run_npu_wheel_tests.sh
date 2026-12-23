#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

# Resolve the checkpoint while relative paths still refer to the checkout.
ONEREC_MODEL=$(realpath -- "${ONEREC_MODEL:?Set ONEREC_MODEL to a local checkpoint}")
test -d "$ONEREC_MODEL"
export ONEREC_MODEL

# Keep both the working directory and pytest's pythonpath out of the checkout.
root=$PWD
wheel_dir=$(mktemp -d)
trap 'rm -rf -- "$wheel_dir"' EXIT
python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "$wheel_dir" .
python3 -m pip install --no-deps --target "$wheel_dir/site" "$wheel_dir"/*.whl
cd "$wheel_dir"
PYTHONPATH="$wheel_dir/site${PYTHONPATH:+:$PYTHONPATH}" python3 -m pytest \
    -c "$root/tests/ascend/pytest.ini" -o pythonpath= --durations=10 -s \
    "$root/tests/ascend/test_installed_gr_runtime.py" "$@"
