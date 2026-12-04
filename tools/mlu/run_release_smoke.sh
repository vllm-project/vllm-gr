#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: $0 {qwen3|onerec} MODEL WIDTH REPORT_DIR [SID_CATALOG]" >&2
  exit 2
fi

profile=$1
model=$(cd -- "$2" && pwd -P)
width=$3
mkdir -p -- "$4"
report_dir=$(cd -- "$4" && pwd -P)
output=$(mktemp -d "$report_dir/mlu-smoke.XXXXXXXX")
tools=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
options=(--profile "$profile" --width "$width")
execution=()
startup=()
mode=${MLU_SMOKE_GRAPH_MODE:-eager}
case "$mode" in
  eager) ;;
  decode) execution+=(--decode-graph) ;;
  combined) execution+=(--decode-graph --prefill-graph) ;;
  *) echo "MLU_SMOKE_GRAPH_MODE must be eager, decode, or combined" >&2; exit 2 ;;
esac
default_paged_decode=0
if [[ $profile == onerec && $width == 4 ]]; then
  default_paged_decode=1
fi
paged_decode=${MLU_SMOKE_PAGED_DECODE:-$default_paged_decode}
case "$paged_decode" in
  0) ;;
  1) execution+=(--paged-decode) ;;
  *) echo "MLU_SMOKE_PAGED_DECODE must be 0 or 1" >&2; exit 2 ;;
esac
if [[ $width != 4 && $mode != eager ]]; then
  echo "GR graphs require width 4" >&2
  exit 2
fi
if [[ $paged_decode == 1 && $width != 4 && $width != 32 && $width != 128 ]]; then
  echo "Paged Decode requires width 4, 32, or 128" >&2
  exit 2
fi
if [[ -n ${MLU_IMAGE_DIGEST:-} ]]; then
  startup+=(--image-digest "$MLU_IMAGE_DIGEST")
fi

reference=(--native-reference)
if [[ ${MLU_SMOKE_FUNCTIONAL_ONLY:-0} == 1 ]]; then
  reference=()
fi
if [[ $profile == qwen3 && ${MLU_SMOKE_QWEN_SEPARATED_CATALOG:-0} == 1 ]]; then
  options+=(--qwen-separated-catalog)
fi
catalog=()
if [[ $# -eq 5 ]]; then
  catalog_dir=$(cd -- "$(dirname -- "$5")" && pwd -P)
  catalog+=(--sid-catalog "$catalog_dir/$(basename -- "$5")")
fi

# Keep the installed wheel on the import path and make the probe's Worker
# extensions importable in the spawned engine without adding the checkout.
export PYTHONPATH="$tools${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_GR_TARGET_DEVICE=mlu
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
cd -- "$output"

run_logged() {
  local name=$1
  shift
  echo "Running $name. Log $output/$name.log"
  if "$@" > "$name.log" 2>&1; then
    return 0
  else
    local status=$?
    tail -n 30 -- "$name.log" >&2
    return "$status"
  fi
}

run_probe() {
  local name=$1
  local script=$2
  shift 2
  run_logged "$name" python3 "$tools/$script" --model "$model" "$@"
  python3 - "$name" <<'PY'
import json
import sys
from pathlib import Path

name = sys.argv[1]
for line in reversed(Path(f"{name}.log").read_text().splitlines()):
    try:
        result = json.loads(line)
    except json.JSONDecodeError:
        continue
    if isinstance(result, dict) and "status" in result:
        if result["status"] != "passed":
            raise SystemExit(f"{name} reported {result['status']}")
        Path(f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        break
else:
    raise SystemExit(f"No terminal report in {name}.log")
PY
}

run_logged environment vllm check-env --gr
if [[ $profile == onerec && $width == 4 && $mode == eager ]]; then
  run_probe startup probe_gr_startup.py "${startup[@]}"
fi
run_probe offline probe_gr_beam.py "${options[@]}" "${catalog[@]}" "${execution[@]}" "${reference[@]}" --exercise-failure
if [[ $profile == qwen3 && $width != 4 && $paged_decode == 1 &&
  ${MLU_SMOKE_FUNCTIONAL_ONLY:-0} != 1 && ${MLU_SMOKE_QWEN_SEPARATED_CATALOG:-0} != 1 ]]; then
  run_probe precision probe_qwen_matched_precision.py --width "$width" --paged-decode --canonical-cold-reference
fi
run_probe http probe_gr_beam_http.py "${options[@]}" "${catalog[@]}" "${execution[@]}" --offline-report "$output/offline.json" --gr-cli
if [[ $width == 4 || $width == 32 || $width == 128 ]]; then
  lifecycle_case=lifecycle
  if [[ $mode == eager ]]; then
    lifecycle_case=all
  fi
  run_probe lifecycle probe_gr_beam_lifecycle.py --profile "$profile" --width "$width" "${catalog[@]}" "${execution[@]}" --case "$lifecycle_case"
fi

python3 - "$profile" "$width" "$mode" "$paged_decode" "${MLU_IMAGE_DIGEST:-}" <<'PY'
import json
import sys
from importlib import metadata
from pathlib import Path

profile, width, mode, paged_decode, image_digest = sys.argv[1:]
reports = {path.stem: path.name for path in sorted(Path(".").glob("*.json"))}
offline = json.loads(Path(reports["offline"]).read_text())
summary = {
    "status": "passed",
    "profile": profile,
    "batch_size": 1,
    "width": int(width),
    "candidate_width": int(width),
    "effective_tokens": 3,
    "dtype": "bfloat16",
    "graph_mode": mode,
    "paged_decode": paged_decode == "1",
    "native_reference": offline["native_reference"] is not None,
    "image_digest": image_digest or None,
    "catalog_digest": offline["artifact_digest"],
    "tokenizer_digest": offline["tokenizer_digest"],
    "runtime": {
        name: metadata.version(name)
        for name in ("vllm-gr", "vllm", "vllm-mlu", "torch", "torch-mlu", "torch-mlu-ops")
    },
    "environment_log": "environment.log",
    "reports": reports,
}
Path("summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
echo "MLU $profile width $width $mode smoke passed. Reports in $output"
