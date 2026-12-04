# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Eager Torch constraint selection on MLU."""

from __future__ import annotations

import torch

from vllm_gr.config.models import ConstraintBackendKind
from vllm_gr.constraints.backend import (
    ConstraintBackendInfo,
    ConstraintMetadata,
    ConstraintOutput,
    build_constraint_output,
    validate_select_inputs,
)
from vllm_gr.constraints.scoring import score_selected_tokens
from vllm_gr.constraints.table import ConstraintTable, validate_constraint_table


class MLUConstraintBackend:
    """Own one canonical table and select candidates on the MLU device."""

    def __init__(
        self,
        table: ConstraintTable,
        *,
        device: torch.device,
        max_rows: int,
        max_top_k: int,
    ) -> None:
        if device.type != "mlu":
            raise ValueError(f"MLU constraint backend requires an MLU device, got {device}")
        if type(max_rows) is not int or max_rows < 1:
            raise ValueError("max_rows must be a positive integer")
        if type(max_top_k) is not int or max_top_k < 1:
            raise ValueError("max_top_k must be a positive integer")
        validate_constraint_table(table)
        root_offsets = table.root_offsets
        self._max_root_degree = int((root_offsets[1:] - root_offsets[:-1]).max())
        tensors = {
            name: torch.from_numpy(getattr(table, name).copy()).to(device)
            for name in table.tensor_names
        }
        self._tensors: dict[str, torch.Tensor] | None = tensors
        self._device = tensors["first_token_ids"].device
        self._info = ConstraintBackendInfo(
            table_metadata=table.metadata,
            backend=ConstraintBackendKind.PLATFORM,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=0,
            device_memory_bytes=sum(
                tensor.numel() * tensor.element_size() for tensor in tensors.values()
            ),
        )

    @property
    def info(self) -> ConstraintBackendInfo:
        return self._info

    def _candidates(
        self,
        tensors: dict[str, torch.Tensor],
        metadata: ConstraintMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefixes = metadata.prefix_token_ids
        table = self._info.table_metadata
        trie_ids = metadata.trie_ids if table.trie_count > 1 else None
        if metadata.current_step == 0:
            values = tensors["first_token_ids"]
            max_degree = self._max_root_degree
            if trie_ids is None:
                starts = torch.zeros(prefixes.shape[0], dtype=torch.long, device=self._device)
                counts = torch.full_like(starts, max_degree)
            else:
                offsets = tensors["first_token_offsets"]
                roots = trie_ids.long()
                starts = offsets.index_select(0, roots).long()
                counts = offsets.index_select(0, roots + 1).long() - starts
        else:
            vocab_size = table.vocab_size
            first = prefixes[:, 0].long()
            has_prefix = (first >= 0) & (first < vocab_size)
            prefix_row = first.clamp(0, vocab_size - 1)
            if trie_ids is not None:
                prefix_row = trie_ids.long() * vocab_size + prefix_row
            if metadata.current_step == 1:
                positions = prefix_row
                offsets = tensors["prefix1_offsets"]
                values = tensors["prefix1_values"]
                max_degree = table.max_prefix1_degree
            else:
                second = prefixes[:, 1].long()
                has_prefix = has_prefix & (second >= 0) & (second < vocab_size)
                # Check the components independently to exclude invalid pairs
                # whose encoded key aliases a real prefix.
                keys = prefix_row * vocab_size + second.clamp(0, vocab_size - 1)
                pair_keys = tensors["prefix1_pair_keys"]
                positions = torch.searchsorted(pair_keys, keys).clamp_max(pair_keys.numel() - 1)
                has_prefix = has_prefix & (pair_keys.index_select(0, positions) == keys)
                offsets = tensors["prefix2_value_offsets"]
                values = tensors["prefix2_values"]
                max_degree = table.max_prefix2_degree

            starts = offsets.index_select(0, positions).long()
            ends = offsets.index_select(0, positions + 1).long()
            counts = (ends - starts).masked_fill(~has_prefix, 0)

        width = max(metadata.top_k, max_degree)
        slots = torch.arange(width, dtype=torch.long, device=self._device)
        mask = slots < counts[:, None]
        indices = (starts[:, None] + slots).clamp_max(values.numel() - 1)
        return values.index_select(0, indices.flatten()).reshape_as(indices), mask

    def select(self, logits: torch.Tensor, metadata: ConstraintMetadata) -> ConstraintOutput:
        return self._select(logits, metadata, check_trie_id_range=True)

    def projection_candidates(
        self, metadata: ConstraintMetadata
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return legal IDs and validity for an admitted streamed Decode stage."""
        tensors = self._tensors
        if tensors is None:
            raise RuntimeError("MLU constraint backend is closed")
        return self._candidates(tensors, metadata)

    def select_admitted(
        self, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> ConstraintOutput:
        """Select for a Beam whose Trie selector was checked by EngineCore."""
        return self._select(logits, metadata, check_trie_id_range=False)

    @torch.no_grad()
    def _select(
        self,
        logits: torch.Tensor,
        metadata: ConstraintMetadata,
        *,
        check_trie_id_range: bool,
    ) -> ConstraintOutput:
        tensors = self._tensors
        if tensors is None:
            raise RuntimeError("MLU constraint backend is closed")
        if logits.device != self._device:
            raise ValueError(f"logits must be on {self._device}, got {logits.device}")
        validate_select_inputs(
            logits, metadata, self._info, check_trie_id_range=check_trie_id_range
        )

        candidate_ids, candidate_mask = self._candidates(tensors, metadata)
        scores = logits.gather(1, candidate_ids.long()).float()
        scores.masked_fill_(~candidate_mask | scores.isnan(), float("-inf"))
        # Canonical buckets contain ascending legal IDs followed by padding.
        # Stable sorting preserves that order for ties, including valid -inf.
        order = scores.argsort(dim=1, descending=True, stable=True)[:, : metadata.top_k]
        valid_mask = candidate_mask.gather(1, order).contiguous()
        token_ids = candidate_ids.gather(1, order).masked_fill(~valid_mask, 0).contiguous()
        logprobs = score_selected_tokens(logits, token_ids, valid_mask, metadata.temperatures)
        return build_constraint_output(
            token_ids,
            logprobs.contiguous(),
            valid_mask,
            logits=logits,
            top_k=metadata.top_k,
        )

    def close(self) -> None:
        self._tensors = None
