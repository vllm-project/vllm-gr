# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify native cold and cached generation from a pinned local model on MLU."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
from contextlib import suppress
from pathlib import Path

KV_CACHE_BYTES = 512 * 1024**2
GENERATION_TOKENS = 3


def class_name(obj):
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def observe_worker(worker):
    import torch

    runner = worker.model_runner
    model = runner.model
    device = runner.device
    if device.type != "mlu":
        raise RuntimeError(f"Expected MLU Worker, got {device}")
    if hasattr(runner, "_p0_logit_metadata"):
        raise RuntimeError("Logit observation is already installed")

    logit_metadata = []
    runner._p0_logit_metadata = logit_metadata
    runner._p0_original_compute_logits = model.compute_logits
    original = model.compute_logits

    def observe_logits(*args, **kwargs):
        logits = original(*args, **kwargs)
        if logits is not None:
            logit_metadata.append(
                {
                    "shape": list(logits.shape),
                    "dtype": str(logits.dtype),
                    "device": str(logits.device),
                }
            )
        return logits

    model.compute_logits = observe_logits
    embeddings = model.model.embed_tokens.weight
    lm_head = model.lm_head.weight
    torch.mlu.reset_peak_memory_stats(device)
    return {
        "worker": class_name(worker),
        "runner": class_name(runner),
        "model": class_name(model),
        "device": str(device),
        "process": os.getpid(),
        "parent_process": os.getppid(),
        "start_method": multiprocessing.get_start_method(),
        "vocab_size": runner.vocab_size,
        "embedding_dtype": str(embeddings.dtype),
        "embedding_device": str(embeddings.device),
        "tied_storage": embeddings.data_ptr() == lm_head.data_ptr(),
        "allocated_after_load_bytes": torch.mlu.memory_allocated(device),
    }


def collect_observation(worker):
    import torch

    runner = worker.model_runner
    runner.model.compute_logits = runner._p0_original_compute_logits
    logit_metadata = runner._p0_logit_metadata
    del runner._p0_original_compute_logits
    del runner._p0_logit_metadata
    return {
        "logits": logit_metadata,
        "peak_allocated_bytes": torch.mlu.max_memory_allocated(runner.device),
    }


class NativeModelProbeExtension:
    p0_observe_worker = observe_worker
    p0_collect_observation = collect_observation


def _worker_extension_path() -> str:
    if __spec__ is not None:
        module = __spec__.name
    elif __name__ == "__main__":
        # A direct script has no module spec. Spawn inherits the script's import path.
        module = Path(__file__).stem
    else:
        module = __name__
    return f"{module}.{NativeModelProbeExtension.__name__}"


def prompt_for(profile):
    if profile == "onerec":
        video = "<|sid_begin|><s_a_346><s_b_6566><s_c_5603><|sid_end|>"
        history = " ".join([video] * 12)
        return f"Video history: {history}. Recommend the next video."
    return (
        "You are answering a short geography question. Use the provided context to "
        "give a direct answer. France is a country in Europe and Paris is its capital. "
        "What is the capital of France?"
    )


def run(model, profile, revision):
    from vllm import LLM, SamplingParams

    config = json.loads((model / "config.json").read_text())
    head_dim = config.get("head_dim")
    if head_dim is None:
        head_dim = config["hidden_size"] // config["num_attention_heads"]
    engine = LLM(
        model=str(model),
        tokenizer=str(model),
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=True,
        enable_chunked_prefill=False,
        async_scheduling=True,
        tensor_parallel_size=1,
        max_model_len=512,
        max_num_seqs=1,
        kv_cache_memory_bytes=KV_CACHE_BYTES,
        worker_extension_cls=_worker_extension_path(),
        disable_log_stats=True,
        seed=0,
    )
    try:
        tokenizer = engine.get_tokenizer()
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_for(profile)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        (worker,) = engine.collective_rpc("p0_observe_worker", timeout=30)
        samples = []
        params = SamplingParams(temperature=0, max_tokens=GENERATION_TOKENS, ignore_eos=True)
        for label in ("cold", "cached"):
            output = engine.generate([{"prompt_token_ids": token_ids}], params, use_tqdm=False)[0]
            completion = output.outputs[0]
            samples.append(
                {
                    "request": label,
                    "cached_tokens": output.num_cached_tokens,
                    "completion_ids": list(completion.token_ids),
                }
            )
        (observation,) = engine.collective_rpc("p0_collect_observation", timeout=30)
    except BaseException:
        # The probe owns this engine. A failed worker cannot reliably restore or report.
        with suppress(Exception):
            engine.llm_engine.engine_core.shutdown(timeout=20)
        raise
    else:
        engine.llm_engine.engine_core.shutdown(timeout=20)

    worker_device = worker["device"]
    checks = {
        "native_mlu_worker": (
            worker_device.split(":", 1)[0] == "mlu" and worker["embedding_device"] == worker_device
        ),
        "bf16_model": worker["embedding_dtype"] == "torch.bfloat16",
        "cold_and_cached_prefix": (
            (samples[0]["cached_tokens"] or 0) == 0 and (samples[1]["cached_tokens"] or 0) > 0
        ),
        "three_tokens_per_request": all(
            len(item["completion_ids"]) == GENERATION_TOKENS for item in samples
        ),
        "same_cold_and_cached_tokens": samples[0]["completion_ids"] == samples[1]["completion_ids"],
        "full_vocab_mlu_logits": (
            len(observation["logits"]) >= len(samples) * GENERATION_TOKENS
            and all(
                item["shape"][-1] == config["vocab_size"] and item["device"] == worker["device"]
                for item in observation["logits"]
            )
        ),
        "tied_embeddings": not config.get("tie_word_embeddings") or worker["tied_storage"],
    }
    return {
        "checkpoint_revision": revision,
        "profile": profile,
        "geometry": {
            "head_dim": head_dim,
            **{
                key: config[key]
                for key in (
                    "num_attention_heads",
                    "num_key_value_heads",
                    "num_hidden_layers",
                    "vocab_size",
                )
            },
        },
        "prompt_tokens": len(token_ids),
        "kv_cache_budget_bytes": KV_CACHE_BYTES,
        "worker": worker,
        "samples": samples,
        **observation,
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--profile", choices=("onerec", "qwen3"), required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    stdout_fd = sys.stdout.fileno()
    sys.stdout.flush()
    with os.fdopen(os.dup(stdout_fd), "w", encoding="utf-8") as report_stream:
        # Keep native import, Worker, and exit diagnostics away from the report.
        os.dup2(sys.stderr.fileno(), stdout_fd)
        report = run(args.model, args.profile, args.revision)
        print("P0_NATIVE_MODEL " + json.dumps(report, allow_nan=False), file=report_stream)
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
