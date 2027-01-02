# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Prepare one MiniOneRec category for a vLLM-GR run (CPU only).

Checks the checkpoint files against their pinned SHA-256, then writes ``model/`` (links to the
checkpoint files and a patched ``config.json``), ``catalog/``,
``constraint_table.safetensors``, ``prompts.json`` and ``prepare.json`` into the work
folder::

    python -m benchmarks.minionerec.prepare --minionerec-dir MiniOneRec --hf-dir hf \\
        --category Office_Products --work work/Office_Products
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from benchmarks.baseline import write_json
from benchmarks.minionerec import upstream
from benchmarks.minionerec.convert_catalog import convert
from benchmarks.minionerec.prompts import prompt_ids
from tools.constraints.build_constraint_table import build_constraint_table


def link_checkpoint(src: Path, dst: Path) -> bool:
    """Link a checkpoint folder's ``CHECKPOINT_FILES`` into ``dst``; ``config.json`` is a real file.

    The upstream config leaves ``use_cache`` null, which the engine refuses: in ``dst``
    only, null becomes ``true``. Any other value leaves the file byte-identical. Returns
    whether ``config.json`` was patched. Never deletes or replaces a file: exits, with
    nothing written, if ``dst`` is a link or holds anything but this function's own output
    for ``src``.
    """
    src = src.resolve()
    links = {
        name: src / name
        for name in upstream.CHECKPOINT_FILES
        if name != "config.json" and (src / name).is_file()
    }
    raw = (src / "config.json").read_bytes()
    config = json.loads(raw)
    patched = "use_cache" in config and config["use_cache"] is None
    if patched:
        config["use_cache"] = True
        raw = (json.dumps(config, indent=2) + "\n").encode("utf-8")

    def ours(entry: Path) -> bool:
        if entry.is_symlink():
            return entry.readlink() == links.get(entry.name)
        return entry.name == "config.json" and entry.read_bytes() == raw

    dst.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or not all(map(ours, dst.iterdir())):
        raise SystemExit(f"{dst} has files this recipe did not write for {src}: use another --work")
    for name, file in links.items():
        if not (dst / name).is_symlink():
            (dst / name).symlink_to(file)
    (dst / "config.json").write_bytes(raw)
    return patched


def check_checkpoint(checkpoint: Path, category: str) -> str:
    """Return the SHA-256 of ``model.safetensors``; exit unless all files are the pinned ones."""
    if upstream.config_files_sha256(checkpoint) != upstream.CONFIG_FILES_SHA256[category]:
        raise SystemExit(
            f"the config and tokenizer files in {checkpoint} are not the pinned"
            f" {upstream.HF_REPO}@{upstream.HF_REVISION} files: download them again"
        )
    digest = upstream.file_sha256(checkpoint / "model.safetensors")
    if digest != upstream.WEIGHTS_SHA256[category]:
        raise SystemExit(
            f"{checkpoint / 'model.safetensors'} has SHA-256 {digest}: not the pinned"
            f" {upstream.HF_REPO}@{upstream.HF_REVISION} weights"
        )
    return digest


def check_sid_tokens(tokenizer: Any, catalog: Sequence[Sequence[str]]) -> tuple[int, int]:
    """Check every SID token is one known vocabulary id; return the inclusive id window."""
    ids: dict[str, int] = {}
    for token in sorted({t for triple in catalog for t in triple}):
        ident = tokenizer.convert_tokens_to_ids(token)
        if ident is None or ident == tokenizer.unk_token_id:
            raise ValueError(f"SID token {token} is not in the tokenizer vocabulary")
        encoded = list(tokenizer.encode(token, add_special_tokens=False))
        if encoded != [ident]:
            raise ValueError(f"SID token {token} is not a single token: encodes to {encoded}")
        ids[token] = ident
    return min(ids.values()), max(ids.values())


def prepare(minionerec_dir: Path, hf_dir: Path, category: str, work: Path) -> dict:
    upstream.check_checkout(minionerec_dir)
    checkpoint = upstream.checkpoint_dir(hf_dir, category)
    weights = check_checkpoint(checkpoint, category)
    patched = link_checkpoint(checkpoint, work / "model")
    report = convert(upstream.info_path(minionerec_dir, category), work / "catalog")

    tokenizer = AutoTokenizer.from_pretrained(str(work / "model"))
    catalog = json.loads((work / "catalog" / "catalog.json").read_text(encoding="utf-8"))
    window = check_sid_tokens(tokenizer, catalog)
    artifact, tokenizer_digest, _ = build_constraint_table(
        triples_path=work / "catalog" / "constraint_triples.json",
        model=str(work / "model"),
        revision=None,
        output_path=work / "constraint_table.safetensors",
    )

    test_rows = upstream.read_test_rows(upstream.eval_csv_path(minionerec_dir, category))
    prompts = {
        "category": category,
        "rows": [
            {"row": i, "prompt_ids": prompt_ids(tokenizer, r.history), "target": r.target}
            for i, r in enumerate(test_rows)
        ],
    }
    prompts_path = work / "prompts.json"
    prompts_path.write_text(json.dumps(prompts) + "\n", encoding="utf-8")
    record = {
        "category": category,
        "minionerec_commit": upstream.MINIONEREC_COMMIT,
        "hf_revision": upstream.HF_REVISION,
        "checkpoint_dir": str(checkpoint),
        "rows": len(test_rows),
        "window": list(window),
        "use_cache_patched": patched,
        "catalog": report,
        "digests": {
            "artifact": artifact,
            "config": "sha256:" + upstream.file_sha256(work / "model" / "config.json"),
            "tokenizer": tokenizer_digest,
            "prompts": "sha256:" + upstream.file_sha256(prompts_path),
            "weights": "sha256:" + weights,
        },
    }
    write_json(work / "prepare.json", record)
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minionerec-dir", type=Path, required=True)
    parser.add_argument("--hf-dir", type=Path, required=True, help="folder holding <name>_ckpt")
    parser.add_argument("--category", choices=sorted(upstream.CATEGORIES), required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args(argv)
    prepare(args.minionerec_dir, args.hf_dir, args.category, args.work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
