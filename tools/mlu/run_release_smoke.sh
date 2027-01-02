#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "Usage: $0 {qwen3|onerec} MODEL WIDTH REPORT_DIR [SID_CATALOG]" >&2
  exit 2
fi

width=$3
case "$width" in
  1|4|32|128) ;;
  *)
    printf 'MLU release smoke WIDTH must be one of 1, 4, 32, or 128 (got %q)\n' "$width" >&2
    exit 2
    ;;
esac

python3 - <<'PY'
import sys

if sys.flags.optimize:
    raise SystemExit("MLU release smoke requires Python assertions. Unset PYTHONOPTIMIZE.")
PY

profile=$1
model=$(cd -- "$2" && pwd -P)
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
if [[ $width != 4 && ( $paged_decode == 1 || $mode != eager ) ]]; then
  echo "Paged Decode and GR graphs require width 4" >&2
  exit 2
fi
auto_kv_budget=${MLU_SMOKE_AUTO_KV_BUDGET:-0}
case "$auto_kv_budget" in
  0) ;;
  1)
    # A reused startup plan supplies an explicit KV budget and skips profiling.
    export MLU_SMOKE_AUTO_KV_BUDGET=1 VLLM_ENABLE_STARTUP_PLAN=0 VLLM_LOGGING_LEVEL=INFO
    ;;
  *) echo "MLU_SMOKE_AUTO_KV_BUDGET must be 0 or 1" >&2; exit 2 ;;
esac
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

# Make the probe's Worker extensions importable in the spawned engine.
# Check the resulting import path before running any runtime probes.
export PYTHONPATH="$tools${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_GR_TARGET_DEVICE=mlu
unset VLLM_USE_V2_MODEL_RUNNER
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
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

run_probe installed_origin probe_gr_startup.py --installed-origin-only
run_logged environment vllm check-env --gr
# Older Bash versions apply nounset to empty arrays without an expansion guard.
if [[ $profile == onerec && $width == 4 && $mode == eager ]]; then
  run_probe startup probe_gr_startup.py ${startup[@]+"${startup[@]}"}
fi
run_probe offline probe_gr_beam.py "${options[@]}" \
  ${catalog[@]+"${catalog[@]}"} ${execution[@]+"${execution[@]}"} \
  ${reference[@]+"${reference[@]}"} --exercise-failure
run_probe http probe_gr_beam_http.py "${options[@]}" \
  ${catalog[@]+"${catalog[@]}"} ${execution[@]+"${execution[@]}"} \
  --offline-report "$output/offline.json" --gr-cli
if [[ $width == 4 ]]; then
  lifecycle_case=lifecycle
  if [[ $mode == eager ]]; then
    lifecycle_case=all
  fi
  run_probe lifecycle probe_gr_beam_lifecycle.py --profile "$profile" ${catalog[@]+"${catalog[@]}"} ${execution[@]+"${execution[@]}"} --case "$lifecycle_case"
fi

python3 - "$profile" "$width" "$mode" "$paged_decode" "$auto_kv_budget" "${MLU_IMAGE_DIGEST:-}" <<'PY'
import json
import re
import sys
from importlib import metadata
from pathlib import Path

profile, width, mode, paged_decode, auto_kv_budget, image_digest = sys.argv[1:]
reports = {path.stem: path.name for path in sorted(Path(".").glob("*.json"))}
offline = json.loads(Path(reports["offline"]).read_text())
reserved_workspace_bytes = None
if auto_kv_budget == "1":
    kv_mode = "paged" if paged_decode == "1" else "split"
    reservation = re.search(
        rf"Reserved ([1-9][0-9]*) bytes from native KV memory for {kv_mode} Beam Decode",
        Path("offline.log").read_text(),
    )
    if reservation is None:
        raise SystemExit(f"No {kv_mode} Beam workspace reservation recorded in offline.log")
    reserved_workspace_bytes = int(reservation.group(1))
    workspace_bytes = offline["requests"][0]["trace"]["device_memory"]["private_kv_bytes"]
    if reserved_workspace_bytes != workspace_bytes:
        raise SystemExit(
            f"Reserved {reserved_workspace_bytes} bytes for a {workspace_bytes}-byte Beam workspace"
        )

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
    "automatic_kv_budget": auto_kv_budget == "1",
    "reserved_workspace_bytes": reserved_workspace_bytes,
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
