#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

# One command for the MiniOneRec accuracy recipe: clone MiniOneRec and download one
# checkpoint at their pins, prepare, check the prompt ids, run vLLM-GR, run MiniOneRec's
# own evaluate.py, compare, and record both wall times. Needs a CUDA GPU and vLLM-GR in
# the active python. With UNCONSTRAINED=1 it also runs the unconstrained baseline.

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: REF_PYTHON=/path/to/venv-ref/bin/python [UNCONSTRAINED=1] $0 Office_Products|Industrial_and_Scientific WORKDIR" >&2
  exit 2
fi
CATEGORY="$1"
: "${REF_PYTHON:?set REF_PYTHON to the python of the MiniOneRec environment}"
[[ "${REF_PYTHON}" != */* || "${REF_PYTHON}" = /* ]] || REF_PYTHON="${PWD}/${REF_PYTHON}"  # the script cd's below
"${REF_PYTHON}" -c 'import fire, transformers' \
  || { echo "REF_PYTHON must be the python of the MiniOneRec environment" >&2; exit 2; }
WORKDIR="$(mkdir -p "$2" && cd "$2" && pwd)"

# Run from the repository root so `benchmarks` resolves, whatever the caller's cwd.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# The pins and the checkpoint folder live in upstream.py only: one python call.
pins="$(python -c '
import shlex, sys
from pathlib import Path
from benchmarks.minionerec import upstream as u
workdir, c = Path(sys.argv[1]), sys.argv[2]
ckpt = u.checkpoint_dir(workdir / "hf", c)
# evaluate.py builds a different constraint tree when the checkpoint path has these.
if any(name in str(ckpt).lower() for name in ("llama", "gpt2")):
    print("WORKDIR must not contain llama or gpt2", file=sys.stderr)
    sys.exit(2)
for k, v in zip(
    "URL COMMIT HF_REPO HF_REVISION CKPT INFO TEST_CSV".split(),
    (u.MINIONEREC_URL, u.MINIONEREC_COMMIT, u.HF_REPO, u.HF_REVISION,
     ckpt, u.info_path(Path("."), c), u.eval_csv_path(Path("."), c)),
):
    print(f"{k}={shlex.quote(str(v))}")
' "${WORKDIR}" "${CATEGORY}")"
eval "${pins}"

# Wall clock in seconds, and seconds since a reading of it.
now() { python -c 'import time; print(time.time())'; }
seconds_since() { python -c 'import sys, time; print(round(time.time() - float(sys.argv[1]), 1))' "$1"; }

MR_DIR="${WORKDIR}/MiniOneRec"
WORK="${WORKDIR}/work/${CATEGORY}"
OUT="${WORKDIR}/out/${CATEGORY}"

echo "== MiniOneRec at ${COMMIT}"
if [[ ! -d "${MR_DIR}/.git" ]]; then
  git clone "${URL}" "${MR_DIR}"
  git -C "${MR_DIR}" checkout --quiet "${COMMIT}"
fi

echo "== ${HF_REPO}@${HF_REVISION}, $(basename "${CKPT}")"
# Runs every time: it skips finished files and resumes an interrupted download.
python -c "
import sys
from huggingface_hub import snapshot_download
from benchmarks.minionerec import upstream as u
snapshot_download(u.HF_REPO, revision=u.HF_REVISION, allow_patterns=u.checkpoint_patterns(sys.argv[1]), local_dir=sys.argv[2])
" "${CATEGORY}" "${WORKDIR}/hf"

echo "== prepare"
python -m benchmarks.minionerec.prepare \
  --minionerec-dir "${MR_DIR}" --hf-dir "${WORKDIR}/hf" \
  --category "${CATEGORY}" --work "${WORK}"

echo "== check prompt ids (MiniOneRec environment)"
"${REF_PYTHON}" -m benchmarks.minionerec.check_prompts \
  --minionerec-dir "${MR_DIR}" --category "${CATEGORY}" \
  --prompts "${WORK}/prompts.json" --tokenizer "${WORK}/model"

# Each side's wall time covers its command, model load included. vLLM-GR's leaves out
# prepare.py above, which builds its prompts and Constraint Table once; evaluate.py
# builds its own inside its run. run.py's run_meta.json also times its measured batches.
echo "== run vLLM-GR"
started="$(now)"
python -m benchmarks.minionerec.run --work "${WORK}" --out-dir "${OUT}/full"
vllm_gr_s="$(seconds_since "${started}")"

# evaluate.py, unmodified, on the original checkpoint folder (not the patched copy in
# WORK). It writes its result only at the end, so the output folder must exist first,
# and it runs from the checkout: evaluate.py, INFO and TEST_CSV are relative to it.
echo "== evaluate.py"
mkdir -p "${OUT}/reference"
started="$(now)"
(
  cd "${MR_DIR}"
  "${REF_PYTHON}" evaluate.py \
    --base_model "${CKPT}" --info_file "${INFO}" --category "${CATEGORY}" \
    --test_data_path "${TEST_CSV}" --result_json_data "${OUT}/reference/reference.json" \
    --batch_size 8 --num_beams 50 --max_new_tokens 256 --length_penalty 0.0
)
evaluate_s="$(seconds_since "${started}")"
printf '{\n  "vllm_gr_run_s": %s,\n  "evaluate_py_s": %s\n}\n' "${vllm_gr_s}" "${evaluate_s}" > "${OUT}/timing.json"
echo "wall time: vLLM-GR ${vllm_gr_s} s, evaluate.py ${evaluate_s} s"

echo "== compare"
python -m benchmarks.minionerec.compare \
  --minionerec-dir "${MR_DIR}" \
  --candidate "${OUT}/full/predictions.json" --reference "${OUT}/reference/reference.json" \
  --catalog "${WORK}/catalog/catalog.json" --category "${CATEGORY}" --out-dir "${OUT}/full"

if [[ "${UNCONSTRAINED:-0}" == 1 ]]; then
  # Unconstrained baseline: vLLM-GR without the Constraint Table and vLLM's own
  # LLM.beam_search on the same prompts, each compared with evaluate.py and with each other.
  UNC="${OUT}/unconstrained"
  echo "== unconstrained: vLLM-GR"
  python -m benchmarks.minionerec.run --work "${WORK}" --out-dir "${UNC}/vllm_gr" \
    --constraint-mode none
  echo "== unconstrained: vLLM beam search"
  python -m benchmarks.minionerec.native_beam --work "${WORK}" --out-dir "${UNC}/vllm"
  for side in vllm_gr vllm; do
    echo "== compare: unconstrained ${side} vs evaluate.py"
    python -m benchmarks.minionerec.compare \
      --minionerec-dir "${MR_DIR}" \
      --candidate "${UNC}/${side}/predictions.json" --reference "${OUT}/reference/reference.json" \
      --catalog "${WORK}/catalog/catalog.json" --category "${CATEGORY}" --out-dir "${UNC}/${side}"
  done
  echo "== compare: unconstrained vLLM-GR vs vLLM"
  python -m benchmarks.minionerec.compare \
    --minionerec-dir "${MR_DIR}" \
    --candidate "${UNC}/vllm_gr/predictions.json" --reference "${UNC}/vllm/predictions.json" \
    --catalog "${WORK}/catalog/catalog.json" --category "${CATEGORY}" \
    --out-dir "${UNC}/vllm_gr_vs_vllm"
fi
echo "== done: ${OUT}"
