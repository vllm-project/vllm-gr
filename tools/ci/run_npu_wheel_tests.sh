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

# Spawned workers resolve extension classes by the test module's qualified
# name. Stage it at the pytest root so a fresh interpreter can import it too.
cp tests/ascend/pytest.ini tests/ascend/test_installed_gr_runtime.py "$wheel_dir/"
mkdir -p "$wheel_dir/tests/helpers"
touch "$wheel_dir/tests/__init__.py" "$wheel_dir/tests/helpers/__init__.py"
cp tests/hardware_plugin.py "$wheel_dir/tests/"
cp tests/helpers/hardware.py "$wheel_dir/tests/helpers/"

# Preserve external runtime dependencies while excluding inherited source paths.
checkout=$(realpath -- "$root")
wheel_path="$wheel_dir/site"
IFS=: read -r -a paths <<< "${PYTHONPATH:-}"
# Bash 3.2 treats an empty array as unset under nounset. Resolve only
# existing entries so BSD realpath can canonicalize them without GNU -m.
for entry in "${paths[@]:-}"; do
    [[ -e "$entry" ]] || continue
    entry=$(realpath -- "$entry")
    if [[ "$entry" != "$checkout" && "$entry" != "$checkout/"* ]]; then
        wheel_path+=":$entry"
    fi
done
cd "$wheel_dir"
PYTHONPATH="$wheel_path" python3 -m pytest -p tests.hardware_plugin --import-mode=importlib \
    -c "$wheel_dir/pytest.ini" -o pythonpath= --durations=10 -s \
    "$wheel_dir/test_installed_gr_runtime.py" "$@"
