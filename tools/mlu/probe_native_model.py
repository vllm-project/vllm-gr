# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Verify native cold and cached generation from a pinned local model on MLU."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from pathlib import Path

import torch
from vllm import LLM, SamplingParams

KV_CACHE_BYTES = 512 * 1024**2
GENERATION_TOKENS = 3


def class_name(obj):
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def observe_worker(worker):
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
    config = json.loads((model / "config.json").read_text())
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
        worker_extension_cls="probe_native_model.NativeModelProbeExtension",
        disable_log_stats=True,
        seed=0,
    )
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
    try:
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
    finally:
        (observation,) = engine.collective_rpc("p0_collect_observation", timeout=30)

    checks = {
        "native_mlu_worker": worker["device"] == "mlu:0" and worker["embedding_device"] == "mlu:0",
        "bf16_model": worker["embedding_dtype"] == "torch.bfloat16",
        "cold_and_cached_prefix": (
            samples[0]["cached_tokens"] == 0 and (samples[1]["cached_tokens"] or 0) > 0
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
            key: config[key]
            for key in (
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "num_hidden_layers",
                "vocab_size",
            )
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
    report = run(args.model, args.profile, args.revision)
    print("P0_NATIVE_MODEL " + json.dumps(report, allow_nan=False), flush=True)
    return 0 if all(report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
