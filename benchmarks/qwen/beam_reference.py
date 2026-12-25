# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Generate a fixed-length Beam reference by recomputing every live prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from vllm_gr.constraints.artifact import load_constraint_table_artifact
from vllm_gr.constraints.table import ConstraintTable, token_id_window
from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
from vllm_gr.v1.beam.cpu_reference import (
    BeamItemCandidates,
    normalize_constraint_candidates,
    select_final_sequences,
    select_initial_beams,
    select_next_beams,
)

Prefix = tuple[int, ...]
NextLogits = Callable[[Prefix], torch.Tensor]


@dataclass(frozen=True)
class BeamRow:
    token_ids: Prefix
    parent: int
    logprob: float
    cumulative_logprob: float


def _children(table: ConstraintTable, prefix: Prefix) -> np.ndarray:
    """Look up a single path directly in the three-level single-Trie table."""
    if not prefix:
        return table.first_token_ids
    if len(prefix) == 1:
        i = prefix[0]
        return table.prefix1_values[table.prefix1_offsets[i] : table.prefix1_offsets[i + 1]]
    key = prefix[0] * table.metadata.vocab_size + prefix[1]
    i = np.searchsorted(table.prefix1_pair_keys, key)
    if i == len(table.prefix1_pair_keys) or table.prefix1_pair_keys[i] != key:
        return table.prefix2_values[:0]
    offsets = table.prefix2_value_offsets
    return table.prefix2_values[offsets[i] : offsets[i + 1]]


def _candidates(
    logits_for: NextLogits,
    prompt: Prefix,
    prefixes: list[Prefix],
    width: int,
    table: ConstraintTable | None,
    window: tuple[int, int],
) -> BeamItemCandidates:
    start, end = window
    tokens = np.zeros((len(prefixes), width), dtype=np.int64)
    scores = np.zeros_like(tokens, dtype=np.float32)
    valid = np.zeros_like(tokens, dtype=bool)
    for row, prefix in enumerate(prefixes):
        logits = logits_for(prompt + prefix)
        if logits.ndim != 1 or end > logits.numel():
            raise ValueError("expected one logits vector covering the projection window")
        values = logits[start:end].detach().float().cpu()
        if not torch.isfinite(values).all():
            raise ValueError(f"non-finite logits for suffix {prefix}")
        # Compute the denominator before restricting eligibility. A parent
        # with just one legal child must still pay the model's logprob.
        # Sum the long vocabulary tail in FP64 to preserve close cross-parent
        # rankings. Assigning the chosen scores below rounds them to FP32.
        logprobs = values.log_softmax(0, dtype=torch.float64).numpy()
        ids = np.arange(start, end) if table is None else _children(table, prefix)
        order = np.argsort(-values.numpy()[ids - start], kind="stable")[:width]
        chosen = ids[order]
        tokens[row, : len(chosen)] = chosen
        scores[row, : len(chosen)] = logprobs[chosen - start]
        valid[row, : len(chosen)] = True
    return normalize_constraint_candidates(
        item_index=0,
        parent_beam_indices=np.arange(len(prefixes)),
        token_ids=tokens,
        logprobs=scores,
        valid_mask=valid,
    )


def reference_trace(
    logits_for: NextLogits,
    prompt: Prefix,
    *,
    vocab_size: int,
    width: int,
    steps: int = 3,
    table: ConstraintTable | None = None,
    slice_head: bool = False,
) -> list[list[BeamRow]]:
    """Return active rows in execution order, then final sequences in rank order."""
    if not prompt or any(type(t) is not int or not 0 <= t < vocab_size for t in prompt):
        raise ValueError("expected non-empty prompt token IDs inside the vocabulary")
    if width < 1 or steps < 1:
        raise ValueError("width and steps must be positive")
    if table is not None:
        if steps != 3 or table.metadata.trie_count != 1:
            raise ValueError("expected a single Trie and exactly three steps")
        if table.metadata.vocab_size != vocab_size:
            raise ValueError("table and model vocabulary sizes differ")
    window = (0, vocab_size)
    if slice_head:
        if table is None:
            raise ValueError("slicing requires a constraint table")
        start, size = token_id_window(
            table.first_token_ids, table.prefix1_values, table.prefix2_values
        )
        window = (start, start + size)

    state = None
    prefixes: list[Prefix] = [()]
    trace = []
    for step in range(steps):
        candidates = _candidates(logits_for, prompt, prefixes, width, table, window)
        if step == steps - 1:
            output = select_final_sequences(
                state, (candidates,), beam_width=width, num_return_sequences=width
            )
            survivors = output.items[0].sequences
        else:
            state = (
                select_initial_beams((candidates,), beam_width=width)
                if state is None
                else select_next_beams(state, (candidates,))
            )
            survivors = tuple(beam for beam in state.items[0].beams if beam.is_active)

        rows = []
        for beam in survivors:
            parent = beam.parent_beam_indices[-1]
            match = candidates.valid_mask[parent] & (
                candidates.token_ids[parent] == beam.token_ids[-1]
            )
            (increment,) = candidates.logprobs[parent, match]
            rows.append(
                BeamRow(beam.token_ids, parent, float(increment), float(beam.cumulative_logprob))
            )
        trace.append(rows)
        prefixes = [row.token_ids for row in rows]
    return trace


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def main() -> None:
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--prompt-ids", required=True, type=int, nargs="+")
    parser.add_argument("--beam-width", required=True, type=int)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--table", type=Path, help="Single-Trie constraint_table_v1 artifact")
    parser.add_argument("--slice-head", action="store_true", help="Score over the table ID window")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model_dir, local_files_only=True, use_safetensors=True, dtype="auto"
        )
        .eval()
        .to(args.device)
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer_digest = compute_tokenizer_digest(tokenizer)
    vocab_size = model.config.get_text_config().vocab_size
    table = None
    if args.table:
        table = load_constraint_table_artifact(
            args.table,
            expected_digest=_digest(args.table),
            expected_tokenizer_digest=tokenizer_digest,
            expected_vocab_size=vocab_size,
        )

    def next_logits(ids: Prefix) -> torch.Tensor:
        inputs = torch.tensor([ids], device=args.device)
        return model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[0, -1]

    trace = reference_trace(
        next_logits,
        tuple(args.prompt_ids),
        vocab_size=vocab_size,
        width=args.beam_width,
        steps=args.steps,
        table=table,
        slice_head=args.slice_head,
    )
    files = [args.model_dir / "config.json", *sorted(args.model_dir.glob("model*.safetensors"))]
    index = args.model_dir / "model.safetensors.index.json"
    if index.exists():
        files.append(index)
    result = {
        "model_files": {path.name: _digest(path) for path in files},
        "tokenizer_digest": tokenizer_digest,
        "table_digest": table.metadata.artifact_digest if table else None,
        "slice_head": args.slice_head,
        "vocab_size": vocab_size,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": args.device,
        "dtype": str(model.dtype),
        "prompt_ids": args.prompt_ids,
        "beam_width": args.beam_width,
        "candidate_width": args.beam_width,
        "steps": args.steps,
        "temperature": 1.0,
        "length_penalty": 1.0,
        "ignore_eos": True,
        "trace": [[asdict(row) for row in step] for step in trace],
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
