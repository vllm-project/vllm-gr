# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Constraint table ownership and legal candidate selection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from vllm_gr.config import ConstraintBackendKind
from vllm_gr.constraints.backend import (
    BackendState,
    Capabilities,
    ConstraintBackendInfo,
    ConstraintMetadata,
    ConstraintOutput,
    HostRoots,
    SelectionRequest,
    SelectionResult,
    build_constraint_output,
    metadata_from_request,
    result_from_output,
    validate_select_inputs,
)
from vllm_gr.constraints.layout.csr3 import csr3_table_set
from vllm_gr.constraints.layout.trie import TrieLayout
from vllm_gr.constraints.readiness import readiness_cases, run_device_readiness
from vllm_gr.constraints.scoring import score_selected_tokens
from vllm_gr.constraints.table import CONSTRAINT_TABLE_TENSOR_NAMES, ConstraintTable
from vllm_gr.platforms.npu.gr.options import MAX_CONSTRAINED_TOP_K

from .projection import StageProjection, StageVocabulary
from .routing import select_compact_rows

ConstraintOp = Callable[..., tuple[torch.Tensor, torch.Tensor]]


def npu_trie_arrays(table: ConstraintTable, trie_id: int) -> tuple[NDArray[Any], ...]:
    """Rebase one root's CSR arrays without changing the canonical artifact."""
    tables = csr3_table_set(table, trie_id)
    return tuple(tables[name] for name in CONSTRAINT_TABLE_TENSOR_NAMES)


@dataclass(frozen=True, slots=True)
class ConstraintStageVocabulary(StageVocabulary):
    """Shared global stage maps and isolated root-local compact CSR tables."""

    prefix_token_maps: tuple[torch.Tensor, torch.Tensor]
    trie_tables: tuple[tuple[torch.Tensor, ...], ...]

    def local_prefixes(self, prefixes: torch.Tensor, step: int) -> torch.Tensor:
        padding = self.vocab_size - 1
        if step and prefixes.device.type == "npu" and prefixes.is_contiguous():
            from vllm_gr.platforms.npu.gr.beam.catalog_scoring import local_prefixes

            return local_prefixes(prefixes, self.prefix_token_maps, padding, step)

        local = torch.zeros_like(prefixes)
        for index in range(step):
            ids = prefixes[:, index].to(torch.int64)
            mapping = self.prefix_token_maps[index]
            in_range = ids.ge(0) & ids.lt(mapping.numel())
            mapped = mapping[ids.clamp(0, mapping.numel() - 1)]
            local[:, index] = torch.where(in_range, mapped, padding)
        return local

    def global_tokens(
        self, token_ids: torch.Tensor, valid_mask: torch.Tensor, step: int
    ) -> torch.Tensor:
        ids = self.stage_token_ids[step]
        mapped = ids[token_ids.to(torch.int64).clamp(0, ids.numel() - 1)].to(torch.int32)
        return torch.where(valid_mask, mapped, 0).contiguous()


def _build_constraint_stage_vocab(
    table: ConstraintTable, upload: Callable[[NDArray[Any]], torch.Tensor]
) -> ConstraintStageVocabulary | None:
    first, second, third = (
        np.unique(table.first_token_ids),
        np.unique(table.prefix1_values),
        np.unique(table.prefix2_values),
    )
    # xllm cannot use vocab_size - 1 as a first-prefix token.
    max_stage_size = max(first.size, second.size, third.size)
    vocab_size = ((max_stage_size + 1 + 127) // 128) * 128
    if vocab_size >= table.metadata.vocab_size:
        return None
    trie_tables = []
    for root in range(table.metadata.trie_count):
        root_first, offsets1, values1, _, offsets2, values2 = npu_trie_arrays(table, root)
        local_first = np.searchsorted(first, root_first).astype(np.int32)
        degrees = offsets1[root_first + 1] - offsets1[root_first]
        offsets = np.zeros(vocab_size + 1, dtype=np.int32)
        offsets[local_first + 1] = degrees
        offsets = np.cumsum(offsets, dtype=np.int64).astype(np.int32)
        second_values = np.searchsorted(second, values1).astype(np.int32)
        arrays = (
            local_first,
            offsets,
            second_values,
            np.repeat(local_first.astype(np.int64), degrees) * vocab_size
            + second_values.astype(np.int64),
            offsets2,
            np.searchsorted(third, values2).astype(np.int32),
        )
        trie_tables.append(tuple(upload(array) for array in arrays))
    prefix_maps = []
    for ids in (first, second):
        mapping = np.full(table.metadata.vocab_size, vocab_size - 1, dtype=np.int32)
        mapping[ids] = np.arange(ids.size, dtype=np.int32)
        prefix_maps.append(upload(mapping))
    stage_token_ids = (
        upload(first.astype(np.int64)),
        upload(second.astype(np.int64)),
        upload(third.astype(np.int64)),
    )
    return ConstraintStageVocabulary(
        full_vocab_size=table.metadata.vocab_size,
        vocab_size=vocab_size,
        stage_token_ids=stage_token_ids,
        prefix_token_maps=(prefix_maps[0], prefix_maps[1]),
        trie_tables=tuple(trie_tables),
    )


def _constraint_candidate_counts(
    prefixes: torch.Tensor, tables: tuple[torch.Tensor, ...], step: int, vocab_size: int
) -> torch.Tensor:
    """Derive validity from canonical legality, never from score sentinels."""
    first_ids, offsets1, _, pair_keys, offsets2, _ = tables
    if step == 0:
        return torch.full(
            (prefixes.shape[0],), first_ids.numel(), dtype=torch.int64, device=prefixes.device
        )
    first = prefixes[:, 0].to(torch.int64)
    first_valid = (first >= 0) & (first < vocab_size)
    safe_first = first.clamp(0, vocab_size - 1)
    if step == 1:
        counts = offsets1[safe_first + 1] - offsets1[safe_first]
        return torch.where(first_valid, counts, 0).to(torch.int64)
    second = prefixes[:, 1].to(torch.int64)
    valid = first_valid & (second >= 0) & (second < vocab_size)
    if pair_keys.numel() == 0:
        return torch.zeros_like(first)
    queries = safe_first * vocab_size + second.clamp(0, vocab_size - 1)
    positions = torch.searchsorted(pair_keys, queries)
    safe_positions = positions.clamp(0, pair_keys.numel() - 1)
    found = (positions < pair_keys.numel()) & (pair_keys[safe_positions] == queries)
    counts = offsets2[safe_positions + 1] - offsets2[safe_positions]
    return torch.where(valid & found, counts, 0).to(torch.int64)


def _resolve_constraint_op() -> ConstraintOp:
    # Import only at Ascend backend creation, not during plugin discovery.
    from vllm_ascend_native.ops.xllm.loader import require_ops

    return require_ops("rec_constrained_topk").rec_constrained_topk


def _score_catalog(
    window: torch.Tensor,
    token_ids: torch.Tensor,
    mask: torch.Tensor,
    temperatures: torch.Tensor,
    stage_ids: torch.Tensor | None = None,
) -> ConstraintOutput:
    """Score legal selections over the shared window before mapping local IDs."""
    if stage_ids is not None:
        window = window[:, : stage_ids.numel()]
    scorer: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    scorer = score_selected_tokens
    if window.device.type == "npu":
        from .catalog_scoring import (
            MAX_WINDOW,
            score_compact_candidates,
            score_wide_candidates,
        )

        if window.shape[1] > MAX_WINDOW and window.stride(1) == 1:
            scorer = score_wide_candidates
        elif stage_ids is not None and 0 < window.shape[1] <= MAX_WINDOW:
            tokens, scores = score_compact_candidates(
                window, token_ids, mask, temperatures, stage_ids
            )
            return ConstraintOutput(tokens, scores, mask)
    scores = scorer(window, token_ids, mask, temperatures)
    if stage_ids is not None:
        mapped = stage_ids[token_ids.long().clamp(0, stage_ids.numel() - 1)]
        token_ids = torch.where(mask, mapped.to(torch.int32), 0).contiguous()
    return ConstraintOutput(token_ids, scores, mask)


@dataclass(frozen=True, slots=True)
class TrieStageVocabulary(StageVocabulary):
    """Only logits use local columns. Prefixes and selected token IDs stay global."""

    token_to_column: tuple[torch.Tensor, ...]


def _narrow_levels(
    levels: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...], step: int
) -> bool:
    return len(levels) in (3, 4) and all(
        0 < cols.numel() <= 128 for _, _, cols in levels[: step + 1]
    )


def _supports_narrow_trie(
    logits: torch.Tensor,
    metadata: ConstraintMetadata,
    levels: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
) -> bool:
    """Check only kernel limits. The common selector validates the tensor ABI."""
    return (
        logits.device.type == "npu"
        and metadata.top_k <= MAX_CONSTRAINED_TOP_K
        and logits.numel() < 2**31
        and _narrow_levels(levels, metadata.current_step)
    )


def _select_legal_columns(
    values: torch.Tensor, columns: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep legal children in stable token order on ties, without local normalization."""
    ranked, order = torch.sort(values, dim=-1, descending=True, stable=True)
    count = min(values.shape[1], k)
    valid = torch.isfinite(ranked[:, :count])
    tokens = columns.gather(1, order[:, :count]).masked_fill(~valid, 0)
    if count < k:
        tokens = torch.nn.functional.pad(tokens, (0, k - count))
        valid = torch.nn.functional.pad(valid, (0, k - count))
    return tokens.contiguous(), valid.contiguous()


def _select_trie(
    logits: torch.Tensor,
    metadata: ConstraintMetadata,
    levels: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...],
    projection: TrieStageVocabulary | None = None,
) -> ConstraintOutput:
    """Walk the parent-gathered prefix on one root's device tables."""
    rows = logits.shape[0]
    nodes = torch.zeros(rows, dtype=torch.int32, device=logits.device)
    live = torch.ones(rows, dtype=torch.bool, device=logits.device)
    for step in range(metadata.current_step + 1):
        offsets, tokens, columns = levels[step]
        indices = offsets.index_select(0, nodes)[:, None] + columns
        valid = live[:, None] & (indices < offsets.index_select(0, nodes + 1)[:, None])
        indices = indices.masked_fill(~valid, 0)
        ids = tokens.index_select(0, indices.flatten()).view_as(indices)
        if step == metadata.current_step:
            children, legal = ids, valid
            break
        matches = valid & (ids == metadata.prefix_token_ids[:, step, None])
        live = matches.any(dim=1)
        nodes = indices.masked_fill(~matches, 0).amax(dim=1)
        del matches, indices, valid, ids
    # Restrict selection to legal children, then score over all real stage columns.
    columns = children
    if projection is not None:
        mapping = projection.token_to_column[metadata.current_step]
        columns = mapping.index_select(0, children.flatten()).view_as(children)
    values = logits.gather(1, columns.long()).masked_fill(~legal, -torch.inf)
    values = values.float().masked_fill(~torch.isfinite(values), -torch.inf)
    tokens, mask = _select_legal_columns(values, columns, metadata.top_k)
    stage_ids = projection.stage_token_ids[metadata.current_step] if projection else None
    return _score_catalog(logits, tokens, mask, metadata.temperatures, stage_ids)


class AscendConstraintBackend:
    """Own per-root tables, readiness and legal-set selection."""

    def __init__(
        self,
        table: ConstraintTable | TrieLayout,
        *,
        device: torch.device,
        max_top_k: int,
        max_rows: int,
        op: ConstraintOp | None = None,
        dtype: torch.dtype = torch.float32,
        defer_readiness: bool = False,
    ) -> None:
        if not 1 <= max_top_k <= MAX_CONSTRAINED_TOP_K or max_rows < 1:
            raise ValueError("unsupported Ascend constraint capacity")
        device_bytes = 0

        def upload(array: NDArray[Any]) -> torch.Tensor:
            nonlocal device_bytes
            tensor = torch.from_numpy(np.array(array, copy=True)).to(device=device)
            device_bytes += tensor.numel() * tensor.element_size()
            return tensor

        self._rank_temperature: torch.Tensor | None = None
        self.enable_narrow_trie = False
        self._chunk = max_rows
        self._op: ConstraintOp | None = None
        self._root_tables: tuple[tuple[torch.Tensor, ...], ...] = ()
        self._trie_levels: list[tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]] = []
        self._build_stage_vocab: (
            Callable[[], tuple[ConstraintStageVocabulary | TrieStageVocabulary | None, int]] | None
        ) = None
        self.profile_roots: tuple[int, ...] = ()
        if isinstance(table, TrieLayout):
            meta = table.meta
            widest = max(meta.max_degrees)
            self._chunk = min(max_rows, max(1, (1 << 20) // widest))
            columns = upload(np.arange(widest, dtype=np.int32))
            roots = [0] * meta.depth
            for root in range(meta.trie_count):
                levels = []
                for step, (offsets, tokens) in enumerate(table.table_set(root)):
                    degree = int(np.diff(offsets).max())
                    if degree == meta.max_degrees[step]:
                        roots[step] = root
                    levels.append((upload(offsets), upload(tokens), columns[:degree]))
                self._trie_levels.append(tuple(levels))
            self.profile_roots = tuple(roots)

            def build_trie_vocab() -> tuple[TrieStageVocabulary | None, int]:
                # Prepare only the opted-in path. Do not retain the host layout.
                vocab = meta.vocab_size
                host_ids = []
                for step in range(meta.depth):
                    used = np.zeros(vocab, dtype=np.bool_)
                    for root_levels in self._trie_levels:
                        for chunk in root_levels[step][1].split(1 << 20):
                            used[chunk.cpu().numpy()] = True
                    host_ids.append(np.flatnonzero(used))
                width = ((max(map(len, host_ids)) + 127) // 128) * 128
                if width >= vocab:
                    return None, device_bytes
                maps = []
                for ids in host_ids:
                    mapping = np.zeros(vocab, dtype=np.int32)
                    mapping[ids] = np.arange(len(ids), dtype=np.int32)
                    maps.append(upload(mapping))
                return TrieStageVocabulary(
                    vocab, width, tuple(upload(ids) for ids in host_ids), tuple(maps)
                ), device_bytes

            self._build_stage_vocab = build_trie_vocab
        else:
            vocab = table.metadata.vocab_size
            for root in range(table.metadata.trie_count):
                last = (root + 1) * vocab - 1
                if table.prefix1_offsets[last] != table.prefix1_offsets[last + 1]:
                    raise ValueError("xllm does not support an active prefix at vocab_size - 1")
            self._rank_temperature = upload(np.ones(1, dtype=np.float32))
            self._op = op if op is not None else _resolve_constraint_op()
            self._root_tables = tuple(
                tuple(upload(array) for array in npu_trie_arrays(table, root))
                for root in range(table.metadata.trie_count)
            )

            # Only the existing three-stage operator accepts compact tables.
            def build_stage_vocab() -> tuple[ConstraintStageVocabulary | None, int]:
                return _build_constraint_stage_vocab(table, upload), device_bytes

            self._build_stage_vocab = build_stage_vocab
        self._stage_vocab: ConstraintStageVocabulary | TrieStageVocabulary | None = None
        self._stage_projection: StageProjection | None = None
        self._info = ConstraintBackendInfo(
            table_metadata=table.metadata,
            backend=ConstraintBackendKind.PLATFORM,
            max_top_k=max_top_k,
            max_rows=max_rows,
            host_memory_bytes=0,
            device_memory_bytes=device_bytes,
            capabilities=Capabilities(fixed_output=not self._trie_levels, host_routing=True),
        )
        self._state = BackendState.INITIALIZING
        self._device = device
        self._dtype = dtype
        self._readiness_cases = tuple(
            case
            for root in range(table.metadata.trie_count)
            for case in readiness_cases(table, max_top_k, root)
        )
        if not defer_readiness:
            try:
                self.verify()
            except BaseException:
                self.close()
                raise

    def verify(self) -> None:
        """Run the initial probe once, after the factory drops its host layout."""
        if self._state is not BackendState.INITIALIZING:
            raise RuntimeError("Ascend readiness requires an initializing backend")
        self._verify()
        self._state = BackendState.READY

    def prepare_stage_vocab(self, enabled: bool) -> None:
        if self.state is not BackendState.READY:
            raise RuntimeError("Ascend constraint backend is not ready")
        build, self._build_stage_vocab = self._build_stage_vocab, None
        if enabled and build is not None:
            self._state = BackendState.INITIALIZING
            try:
                self._stage_vocab, device_bytes = build()
                self._info = replace(
                    self._info,
                    device_memory_bytes=device_bytes,
                    capabilities=replace(
                        self._info.capabilities, sliced_logits=self._stage_vocab is not None
                    ),
                )
                if self._stage_vocab is not None:
                    self._verify()
            except BaseException:
                self.close()
                raise
            self._state = BackendState.READY
        self._readiness_cases = ()

    def _verify(self) -> None:
        run_device_readiness(
            self,
            cases=self._readiness_cases,
            device=self._device,
            dtype=self._dtype,
            max_rows=self.info.max_rows,
            normalize_over_candidates=False,
            stage_vocab=self._stage_vocab,
        )

    @property
    def state(self) -> BackendState:
        return self._state

    @property
    def info(self) -> ConstraintBackendInfo:
        return self._info

    @property
    def stage_vocab(self) -> ConstraintStageVocabulary | TrieStageVocabulary | None:
        return self._stage_vocab

    @property
    def stage_projection(self) -> StageProjection | None:
        return self._stage_projection

    def refresh_stage_projection(self, model: torch.nn.Module) -> None:
        if self.stage_vocab is None:
            raise ValueError("Stage LM Head needs an available stage vocabulary")
        projection = StageProjection.from_model(model, self.stage_vocab)
        if self._stage_projection is not None:
            self._stage_projection.close()
        self._stage_projection = projection

    def compact_probes(self) -> dict[tuple[int, bool], tuple[int, int]]:
        """Map each (step, narrow) to the widest (degree, root) for that path."""
        if not self.enable_narrow_trie or not self._trie_levels:
            return {(step, False): (0, root) for step, root in enumerate(self.profile_roots)}
        probes: dict[tuple[int, bool], tuple[int, int]] = {}
        for root, levels in enumerate(self._trie_levels):
            for step, (_, _, cols) in enumerate(levels):
                key = (step, _narrow_levels(levels, step))
                probes[key] = max(probes.get(key, (0, 0)), (cols.numel(), root))
        return probes

    def _active_stage_vocab(
        self, logits: torch.Tensor
    ) -> ConstraintStageVocabulary | TrieStageVocabulary | None:
        vocab = self._stage_vocab
        if vocab is not None and logits.ndim == 2 and logits.shape[1] == vocab.vocab_size:
            return vocab
        return None

    def _invoke(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, root: int
    ) -> ConstraintOutput:
        if self._trie_levels:
            levels = self._trie_levels[root]
            if logits.device != levels[0][0].device:
                raise ValueError("Trie tables and logits must be on the same device")
            compact = self._active_stage_vocab(logits)
            assert compact is None or isinstance(compact, TrieStageVocabulary)
            if (
                self.enable_narrow_trie
                and compact is not None
                and _supports_narrow_trie(logits, metadata, levels)
            ):
                from .narrow_trie import select_narrow_trie

                values, columns = select_narrow_trie(logits, metadata, levels, compact)
                tokens, mask = _select_legal_columns(values, columns, metadata.top_k)
                return _score_catalog(
                    logits,
                    tokens,
                    mask,
                    metadata.temperatures,
                    compact.stage_token_ids[metadata.current_step],
                )
            return _select_trie(logits, metadata, levels, compact)
        if self._op is None or self._rank_temperature is None:
            raise RuntimeError("Ascend constraint backend is closed")
        tables = self._root_tables[root]
        stage_vocab = self._active_stage_vocab(logits)
        assert stage_vocab is None or isinstance(stage_vocab, ConstraintStageVocabulary)
        prefix = metadata.prefix_token_ids
        op_tables = tables
        if stage_vocab is not None:
            prefix = stage_vocab.local_prefixes(prefix, metadata.current_step)
            op_tables = stage_vocab.trie_tables[root]
        # xLLM replaces any slot below -3e38 with the level's first ID.
        # A positive temperature preserves order but can overflow in either
        # direction. Rank with bounded FP32 keys and score the original logits.
        if logits.device.type == "npu":
            from vllm_gr.platforms.npu.gr.beam.catalog_scoring import ranking_logits

            op_logits = ranking_logits(logits)
        else:
            op_logits = (logits.float() * 0.5).clamp_(-2.0e38, 2.0e38)
        args = (
            prefix.unsqueeze(1),
            *op_tables,
            self._rank_temperature,
            metadata.current_step,
            metadata.top_k,
            self.info.table_metadata.max_prefix1_degree,
            self.info.table_metadata.max_prefix2_degree,
        )
        token_ids, logprobs = self._op(op_logits, *args)
        del op_logits
        if logits.device.type == "npu":
            from vllm_gr.platforms.npu.gr.beam.catalog_mask import canonical_valid_mask

            # Compact projections remap the operator inputs, but validity is
            # defined by the original prefixes and the selected root's CSR.
            mask = canonical_valid_mask(
                metadata.prefix_token_ids,
                tables,
                self.info.table_metadata,
                metadata.current_step,
                metadata.top_k,
            )
        else:
            counts = _constraint_candidate_counts(
                metadata.prefix_token_ids,
                tables,
                metadata.current_step,
                self.info.table_metadata.vocab_size,
            )
            mask = (
                torch.arange(metadata.top_k, device=logits.device)[None, :] < counts[:, None]
            ).contiguous()
        build_constraint_output(token_ids, logprobs, mask, logits=logits, top_k=metadata.top_k)
        if logits.dtype == torch.float32:
            # Halving preserves the entire negative tail but can tie subnormals.
            # A second ordering preserves the upper range and ties only the tail.
            # Both sorts put the same number of upper keys first, so splice by
            # slot without a host readback or two live vocabulary-sized buffers.
            cutoff = -(2.0**127)
            upper_ids, upper_scores = self._op(
                logits.clamp(cutoff, torch.finfo(torch.float32).max), *args
            )
            build_constraint_output(
                upper_ids, upper_scores, mask, logits=logits, top_k=metadata.top_k
            )
            safe = token_ids.long().clamp_(0, logits.shape[1] - 1)
            token_ids = torch.where(logits.gather(1, safe) > cutoff, upper_ids, token_ids)
        stage_ids = stage_vocab.stage_token_ids[metadata.current_step] if stage_vocab else None
        return _score_catalog(logits, token_ids, mask, metadata.temperatures, stage_ids)

    def _select_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, roots: tuple[int, ...]
    ) -> ConstraintOutput:
        parts = []
        start = 0
        while start < len(roots):
            stop = start + 1
            limit = min(len(roots), start + self._chunk)
            while stop < limit and roots[stop] == roots[start]:
                stop += 1
            temperatures = metadata.temperatures
            part = replace(
                metadata,
                prefix_token_ids=metadata.prefix_token_ids[start:stop],
                temperatures=temperatures
                if temperatures.numel() == 1
                else temperatures[start:stop],
                trie_ids=None,
            )
            parts.append(self._invoke(logits[start:stop], part, roots[start]))
            start = stop
        if len(parts) == 1:
            return parts[0]
        return ConstraintOutput(
            torch.cat([part.token_ids for part in parts], dim=0),
            torch.cat([part.logprobs for part in parts], dim=0),
            torch.cat([part.valid_mask for part in parts], dim=0),
        )

    def select_for_rows(
        self, logits: torch.Tensor, metadata: ConstraintMetadata, trie_ids: tuple[int, ...]
    ) -> ConstraintOutput:
        """Route immutable host root IDs in request-major physical row order."""
        if self.state is not BackendState.READY:
            raise RuntimeError("Ascend constraint backend is not ready or is closed")
        if not isinstance(trie_ids, tuple) or len(trie_ids) != logits.shape[0]:
            raise ValueError("trie_ids must be a tuple with one ID per logits row")
        if any(
            type(root) is not int or not 0 <= root < self.info.table_metadata.trie_count
            for root in trie_ids
        ):
            raise ValueError("trie_id is outside the constraint table")
        unrooted = replace(metadata, trie_ids=None)
        info = replace(self.info, table_metadata=replace(self.info.table_metadata, trie_count=1))
        stage_vocab = self._active_stage_vocab(logits)
        validate_select_inputs(
            logits,
            unrooted,
            info,
            expected_logits_vocab_size=stage_vocab.vocab_size if stage_vocab is not None else None,
        )
        if stage_vocab is None:
            return self._select_rows(logits, unrooted, trie_ids)
        return select_compact_rows(logits, unrooted, trie_ids, self._select_rows)

    def _select_checked(
        self, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> ConstraintOutput:
        stage_vocab = self._active_stage_vocab(logits)
        validate_select_inputs(
            logits,
            metadata,
            self.info,
            expected_logits_vocab_size=stage_vocab.vocab_size if stage_vocab is not None else None,
        )
        if self.info.table_metadata.trie_count == 1:
            if logits.shape[0] > self._chunk:
                return self._select_rows(logits, metadata, (0,) * logits.shape[0])
            return self._invoke(logits, metadata, 0)
        assert metadata.trie_ids is not None
        roots = tuple(metadata.trie_ids.to(device="cpu").tolist())
        return self._select_rows(logits, metadata, roots)

    def select(self, logits: torch.Tensor, metadata: ConstraintMetadata) -> ConstraintOutput:
        if self.state is not BackendState.READY:
            raise RuntimeError("Ascend constraint backend is not ready or is closed")
        return self._select_checked(logits, metadata)

    def select_for_readiness(
        self, logits: torch.Tensor, metadata: ConstraintMetadata
    ) -> ConstraintOutput:
        if self.state is not BackendState.INITIALIZING:
            raise RuntimeError("Ascend readiness requires an initializing backend")
        return self._select_checked(logits, metadata)

    def select_request(self, logits: torch.Tensor, request: SelectionRequest) -> SelectionResult:
        if isinstance(request.routing, HostRoots):
            metadata = ConstraintMetadata(
                request.prefixes, request.temperatures, request.step, request.top_k
            )
            output = self.select_for_rows(logits, metadata, request.routing.roots)
        else:
            output = self.select(logits, metadata_from_request(request))
        return result_from_output(output)

    def close(self) -> None:
        if self._stage_projection is not None:
            self._stage_projection.close()
            self._stage_projection = None
        self._root_tables = ()
        self._trie_levels.clear()
        self._rank_temperature = None
        self._build_stage_vocab = None
        self._stage_vocab = None
        self._op = None
        self._readiness_cases = ()
        self._state = BackendState.CLOSED
