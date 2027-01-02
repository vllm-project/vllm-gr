# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Run a prepared MiniOneRec category through vLLM's own ``LLM.beam_search`` (needs a GPU).

The baseline for ``run.py --constraint-mode none``: the same token-id prompts and model
folder, beam width 50, 3 steps, temperature 0, ``ignore_eos`` and no length penalty, with no
catalog constraint. It runs in the vLLM-GR environment, so both sides use the same vLLM, with
``VLLM_PLUGINS`` set to an empty string before vLLM loads: vLLM then loads no plugin,
vLLM-GR's included, in any of its processes. ``predictions.json`` has ``run.py``'s record
shape, so ``compare.py`` reads it on either side.

    python -m benchmarks.minionerec.native_beam --work W --out-dir O
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from benchmarks.baseline import write_json
from benchmarks.minionerec.common import (
    BEAM_WIDTH,
    DECODE_STEPS,
    check_model,
    gpu_info,
    load_prompts,
    row_record,
    utc_now,
)

BEAM_SEARCH_PARAMS = {
    "beam_width": BEAM_WIDTH,
    "max_tokens": DECODE_STEPS,
    "ignore_eos": True,
    "temperature": 0.0,
    "length_penalty": 0.0,
    "include_stop_str_in_output": True,
}


def vllm_gr_modules() -> list[str]:
    """The vLLM-GR modules loaded in this process; loading its plugin would import them."""
    return sorted(m for m in sys.modules if m.split(".", 1)[0] == "vllm_gr")


def engine_kwargs(model_dir: Path, *, max_model_len: int, gpu_memory_utilization: float) -> dict:
    return dict(
        model=str(model_dir),
        max_model_len=max_model_len,
        enable_prefix_caching=True,
        max_logprobs=2 * BEAM_WIDTH,  # beam_search asks for 2 x beam_width logprobs per step
        gpu_memory_utilization=gpu_memory_utilization,
        seed=0,
    )


def requests(prompts: Sequence[Sequence[int]], rows: Sequence[int], salt: str) -> list[dict]:
    """Token prompts with ``run.py``'s cache salts: a prompt shares cache with its own beams."""
    return [{"prompt_token_ids": list(prompts[r]), "cache_salt": f"{salt}{r}"} for r in rows]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", type=Path, required=True, help="prepare.py output folder")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--concurrency",
        type=int,
        default=512,
        help="rows per beam_search call; bounds memory, each row keeps its own cache salt",
    )
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be at least 1")
    if args.concurrency < 1:
        p.error("--concurrency must be at least 1")
    args.out_dir.mkdir(parents=True, exist_ok=True)  # fail before any GPU time
    started = utc_now()

    work = args.work.resolve()
    prepared = json.loads((work / "prepare.json").read_text(encoding="utf-8"))
    check_model(work / "model", prepared)
    rows = load_prompts(work / "prompts.json", prepared)[: args.limit]
    prompts = [r["prompt_ids"] for r in rows]
    if max(map(len, prompts)) + DECODE_STEPS > args.max_model_len:
        raise SystemExit(f"longest prompt {max(map(len, prompts))} does not fit --max-model-len")
    catalog = json.loads((work / "catalog" / "catalog.json").read_text(encoding="utf-8"))
    catalog_sids = {"".join(t) for t in catalog}
    size = args.concurrency
    chunks = [list(range(i, min(i + size, len(rows)))) for i in range(0, len(rows), size)]
    kw = engine_kwargs(
        work / "model",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["VLLM_PLUGINS"] = ""  # no vLLM plugin loads; engine processes inherit it

    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.sampling_params import BeamSearchParams

    params = BeamSearchParams(**BEAM_SEARCH_PARAMS)
    tokenizer = AutoTokenizer.from_pretrained(str(work / "model"))
    records: list[dict] = []
    chunk_s: list[float] = []
    t0 = time.perf_counter()
    llm = LLM(**kw)
    engine_start_s = time.perf_counter() - t0
    if loaded := vllm_gr_modules():  # vLLM loads its plugins while it starts
        raise SystemExit(f"vLLM-GR was loaded ({loaded[0]}); this baseline must run without it")
    t1 = time.perf_counter()
    llm.beam_search(requests(prompts, [0], "warmup"), params)
    warmup_s = time.perf_counter() - t1
    t_loop = time.perf_counter()
    for chunk in chunks:
        tc = time.perf_counter()
        outs = llm.beam_search(requests(prompts, chunk, "row"), params)
        chunk_s.append(time.perf_counter() - tc)
        for r, out in zip(chunk, outs, strict=True):
            records.append(
                row_record(r, rows[r]["target"], prompts[r], out, tokenizer, catalog_sids)
            )
    loop_wall_s = time.perf_counter() - t_loop

    # json.dumps, not write_json: a non-finite score must not fail after the GPU run.
    (args.out_dir / "predictions.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    write_json(
        args.out_dir / "run_meta.json",
        {
            "runner": "benchmarks.minionerec.native_beam",
            "started_utc": started,
            "finished_utc": utc_now(),
            "category": prepared["category"],
            "rows": len(rows),
            "concurrency": args.concurrency,
            "rows_reordered": sum(r["reordered"] for r in records),
            "versions": {
                "vllm": vllm.__version__,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "transformers": transformers.__version__,
            },
            "gpu": gpu_info(),
            "engine_kwargs": kw,
            "beam_search_params": BEAM_SEARCH_PARAMS,
            "engine_start_s": round(engine_start_s, 2),
            "warmup_s": round(warmup_s, 3),
            "loop_wall_s": round(loop_wall_s, 3),
            "chunk_s": [round(s, 3) for s in chunk_s],
            "out_dir": str(args.out_dir.resolve()),
        },
    )
    print(f"{len(records)} rows in {loop_wall_s:.1f} s; wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
