# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-any-return"
"""The step-2 SID exclusion kernels around the real select ops, against the numpy oracle.

Each case runs the runner's sequence on a realistic window: mask, the unchanged
select op (the table op through ``select_out_unchecked`` at step 2, or the
unconstrained op), rescore.
"""

from __future__ import annotations

import contextlib
import functools
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest
import torch

from tests.helpers.sid_exclusion_oracle import oracle_step2
from vllm_gr.constraints.backend import ConstraintMetadata
from vllm_gr.constraints.scoring import INVALID_LOGIT
from vllm_gr.ops.cuda import sid_exclusions as ops
from vllm_gr.ops.cuda import unconstrained_topk_mcap as mcap
from vllm_gr.ops.cuda.sid_exclusions import (
    SID_TOKEN_BITS,
    SidExclusionTable,
    Step2Catalog,
    Step2Mask,
    empty_step2_mask,
    mask_sid_exclusions_,
    no_step2_catalog,
    rescore_sid_exclusions_,
)

# test_real_ops_match_oracle runs one top_k and temperature per op and dtype at L2 and the rest
# of its matrix at L4 (tests/level_inventory.json); every other test here is L2.
pytestmark = [
    pytest.mark.gpu_test,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
]

_DEVICE = torch.device("cuda")
# Table vocabulary and the window its SIDs span: global tokens [1,000, 9,192).
_VOCAB, _OFFSET, _COLS = 10_000, 1_000, 8_192
# Step-2 prefixes (a, b) and how many legal children each has in the catalog.
_PREFIXES = ((1_100, 1_200), (1_101, 1_200), (1_102, 1_200), (1_103, 1_200), (1_104, 1_200))
_DEGREES = (4_200, 300, 200, 40, 3)
# Prefix per row, prompt by prompt (width 4). Prompt 1 sends no list and shares the
# prefixes; its last row's ``a`` overflows into the prompt field (None), so without the
# range check it would pack onto prompt 3's group of prefix 0.
_ROWS = ((0, 1, 2, 3), (0, 1, 2, None), (1, 1, 2, 4), (0, 2, 3, 4))
_GROUP_4096, _GROUP_129 = 0, 10  # prompt 0 on prefix 0 (104 kept); prompt 2 on prefix 2


@functools.cache
def _world() -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray | None, ...]]:
    """Legal child columns per prefix, and each prompt's canonical list with ``c`` as a column.

    Prompt 0 bans 4,096 children of prefix 0; prompt 2 every child of prefix 1 and 129
    of prefix 2 (one outside the catalog, one outside the window); prompt 3 one child
    under each of about 3,000 prefixes.
    """
    rng = np.random.default_rng(7)
    children = tuple(np.sort(rng.choice(_COLS, degree, replace=False)) for degree in _DEGREES)

    def sids(a: int, b: int, columns: Any) -> np.ndarray:
        columns = np.asarray(columns).reshape(-1)
        return np.column_stack([np.full(columns.size, a), np.full(columns.size, b), columns])

    outside = np.setdiff1d(np.arange(_COLS), children[2])[0]
    prompt2 = [
        sids(*_PREFIXES[1], children[1]),
        sids(*_PREFIXES[2], [*rng.choice(children[2], 127, replace=False), outside, _COLS + 5]),
    ]
    pairs = rng.choice(_COLS * _COLS, 3_000, replace=False)
    prompt3 = [np.column_stack([pairs // _COLS, pairs % _COLS, rng.integers(_COLS, size=3_000)])]
    prompt3[0][:, :2] += _OFFSET
    prompt3 += [sids(*_PREFIXES[p], rng.choice(children[p])) for p in (0, 2, 3, 4)]
    lists = (
        sids(*_PREFIXES[0], rng.choice(children[0], 4_096, replace=False)),
        None,
        np.concatenate(prompt2),
        np.concatenate(prompt3),
    )
    canonical = tuple(None if rows is None else np.unique(rows, axis=0) for rows in lists)
    return children, canonical


@pytest.fixture(scope="module")
def table_backend() -> Iterator[Any]:
    """The table op over the catalog of ``_world``; its SIDs span exactly the window."""
    from tests.constraints.test_multi_catalog import DIGEST, ToyTokenizer
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.loader import _upload_cuda_backend

    children, _ = _world()
    catalog = [(_OFFSET, _OFFSET + _COLS - 1, _OFFSET)]
    catalog += [(*prefix, _OFFSET + c) for prefix, cs in zip(_PREFIXES, children) for c in cs]
    compiler = ConstraintTableArtifactCompiler(ToyTokenizer(), _VOCAB, tokenizer_digest=DIGEST)
    table = compiler.compile_catalog([[str(token) for token in sid] for sid in catalog])
    backend, _ = _upload_cuda_backend(table, device=_DEVICE, max_top_k=256, max_rows=16)
    assert backend.projected_vocab_window == (_OFFSET, _COLS)
    backend.mark_ready()
    yield backend
    backend.close()


@dataclass(frozen=True)
class _Case:
    op: str  # "table", or the unconstrained op's "i64" or "flash" path
    logits: torch.Tensor  # [rows, cols] window; column 0 is global token `offset`
    prefixes: torch.Tensor  # int32 [rows, 3]
    row_prompts: torch.Tensor  # int32 [rows]
    temperatures: torch.Tensor  # float32 [rows], [1], or empty for 1.0
    excluded_sids: list[np.ndarray | None]
    legal: np.ndarray  # bool [rows, cols]: catalog children (unconstrained: the finite logits)
    offset: int
    top_k: int


def _case(
    op: str, *, dtype: torch.dtype = torch.float32, top_k: int = 128, temperature: str = "per_row"
) -> _Case:
    """Table mode reads the window at offset 1,000; unconstrained mode the whole vocabulary.

    Unconstrained, a catalog row's other columns are -inf, so the op leaves slots invalid.
    """
    children, lists = _world()
    offset = _OFFSET if op == "table" else 0
    rows = [prefix for prompt in _ROWS for prefix in prompt]
    prefixes = np.zeros((len(rows), 3), dtype=np.int64)
    prefixes[:, :2] = [_PREFIXES[p or 0] for p in rows]
    prefixes[rows.index(None), 0] += 1 << (SID_TOKEN_BITS + 1)
    legal = np.zeros((len(rows), _COLS), dtype=bool)
    rng = np.random.default_rng(11)
    logits = rng.standard_normal((len(rows), _COLS), dtype=np.float32)
    for row, p in enumerate(rows):
        if p is not None:
            legal[row, children[p]] = True
            logits[row, ~legal[row]] = logits[row, ~legal[row]] if op == "table" else -np.inf
    legal = legal if op == "table" else np.isfinite(logits)
    choices = [0.0, 1.0] if op == "flash" else [0.0, 0.5, 1.0, 1.7]
    temperatures = {"shared": choices[-1:], "per_row": rng.choice(choices, len(rows))}[temperature]
    return _Case(
        op,
        torch.from_numpy(logits).to(device=_DEVICE, dtype=dtype),
        torch.tensor(prefixes, dtype=torch.int32, device=_DEVICE),
        torch.tensor(np.repeat(np.arange(len(_ROWS)), 4), dtype=torch.int32, device=_DEVICE),
        torch.tensor(temperatures, dtype=torch.float32, device=_DEVICE),
        [None if sids is None else (sids + [0, 0, offset]).astype(np.int32) for sids in lists],
        legal,
        offset,
        top_k,
    )


def _select(case: _Case, logits: torch.Tensor, backend: Any) -> tuple[torch.Tensor, ...]:
    """The real select op, called as the runner calls it at SID step 2."""
    rows = logits.shape[0]
    out = (
        torch.empty((rows, case.top_k), dtype=torch.int32, device=_DEVICE),
        torch.empty((rows, case.top_k), dtype=torch.float32, device=_DEVICE),
        torch.empty((rows, case.top_k), dtype=torch.bool, device=_DEVICE),
        torch.empty(rows, dtype=torch.int32, device=_DEVICE),
    )
    if case.op == "table":
        backend.select_out_unchecked(
            logits,
            ConstraintMetadata(case.prefixes, case.temperatures, 0, case.top_k),
            out_token_ids=out[0],
            out_logprobs=out[1],
            out_valid_mask=out[2],
            out_valid_counts=out[3],
            device_step=torch.full((1,), 2, dtype=torch.int32, device=_DEVICE),
            specialize_steps=True,
        )
        return out
    flash = case.op == "flash"
    scratch = mcap.allocate_mcap_topk_scratch(
        rows,
        _COLS,
        case.top_k,
        _DEVICE,
        select=case.op,
        flash_logits=mcap.allocate_flash_logits(rows, _COLS, logits.dtype, _DEVICE)
        if flash
        else None,
    )
    mcap.unconstrained_topk_mcap_out(
        logits, case.temperatures, case.top_k, scratch, *out, unit_temperature=flash
    )
    return out


def _run(
    case: _Case,
    backend: Any,
    *,
    guard: Callable[[], Any] = contextlib.nullcontext,
) -> tuple[torch.Tensor, Step2Mask, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Return the masked logits, the mask's output, and the op's output before and after
    the rescore; ``guard`` wraps each launcher."""
    table = SidExclusionTable.build(case.excluded_sids, device=_DEVICE)
    assert table is not None
    logits = case.logits.clone()
    # Longer than the rows, as the runner allocates it once.
    step2 = empty_step2_mask(32, device=_DEVICE)
    with guard():
        mask_sid_exclusions_(
            table,
            logits,
            case.prefixes,
            case.row_prompts,
            case.temperatures,
            vocab_offset=case.offset,
            poison_non_finite=case.op == "table",
            out=step2,
        )
    out = _select(case, logits, backend)
    selected = tuple(tensor.clone() for tensor in out)
    with guard():
        rescore_sid_exclusions_(
            table,
            step2,
            logits,
            token_ids=out[0],
            logprobs=out[1],
            valid_mask=out[2],
            valid_counts=out[3],
            temperatures=case.temperatures,
            vocab_offset=case.offset,
            prefixes=case.prefixes,
            catalog=(
                Step2Catalog(*backend.tables()[3:], _VOCAB, None)
                if case.op == "table"
                else no_step2_catalog(_DEVICE)
            ),
        )
    return logits, step2, selected, out


def _table_order(backend: Any, prefix: tuple[int, int]) -> np.ndarray:
    """The window columns of ``prefix``'s children in the table, the op's tie order."""
    pair_keys, child_offsets, children = (table.cpu().numpy() for table in backend.tables()[3:])
    pair = np.searchsorted(pair_keys, prefix[0] * _VOCAB + prefix[1])
    return children[child_offsets[pair] : child_offsets[pair + 1]] - _OFFSET


def _also_banning(case: _Case, prompt: int, prefix: tuple[int, int], column: int) -> _Case:
    """``case`` with one more SID on ``prompt``'s list: ``prefix`` then window ``column``."""
    lists = list(case.excluded_sids)
    extra = np.array([[*prefix, column + case.offset]], dtype=np.int32)
    lists[prompt] = np.unique(np.vstack([lists[prompt], extra]), axis=0)
    return replace(case, excluded_sids=lists)


def _expected_mask(case: _Case) -> tuple[np.ndarray, np.ndarray]:
    """Banned in-window columns, bool ``[rows, cols]``, and each row's group size."""
    banned = np.zeros(case.logits.shape, dtype=bool)
    lengths = np.zeros(banned.shape[0], dtype=np.int64)
    prefixes = case.prefixes.cpu().numpy()
    for row, prompt in enumerate(case.row_prompts.tolist()):
        sids = case.excluded_sids[prompt]
        if sids is not None:
            columns = sids[(sids[:, 0] == prefixes[row, 0]) & (sids[:, 1] == prefixes[row, 1]), 2]
            columns = columns - case.offset
            banned[row, columns[(columns >= 0) & (columns < _COLS)]] = True
            lengths[row] = columns.size
    return banned, lengths


def _assert_matches_oracle(
    case: _Case,
    selected: tuple[torch.Tensor, ...],
    out: tuple[torch.Tensor, ...],
    *,
    nan_rows: tuple[int, ...] = (),
) -> None:
    """Kept picks lead each row in oracle order; the rescore only clears and rescores picks.

    Rows in ``nan_rows`` keep at least one valid pick, and every one of them is NaN.
    """
    token_ids, logprobs, valid, counts = (tensor.cpu() for tensor in out)
    want_ids, want_logprobs, want_counts = oracle_step2(
        case.logits.float().cpu().numpy(),
        case.prefixes.cpu().numpy(),
        case.row_prompts.cpu().numpy(),
        case.excluded_sids,
        case.temperatures.cpu().numpy() if case.temperatures.numel() else 1.0,
        case.top_k,
        vocab_offset=case.offset,
        legal_children=case.legal if case.op == "table" else None,
    )
    rows = np.setdiff1d(np.arange(len(want_counts)), nan_rows)
    np.testing.assert_array_equal(valid.sum(1).numpy()[rows], want_counts[rows])
    np.testing.assert_array_equal(torch.where(valid, token_ids, -1).numpy()[rows], want_ids[rows])
    np.testing.assert_allclose(
        torch.where(valid, logprobs, float("-inf")).numpy()[rows],
        want_logprobs[rows],
        rtol=1e-6,
        atol=1e-5,
    )
    for row in nan_rows:
        assert bool(valid[row].any()) and bool(logprobs[row][valid[row]].isnan().all())
    # Slots the select op left invalid keep its values; cleared picks read INVALID_LOGIT.
    picked_ids, picked, picked_valid, picked_counts = (tensor.cpu() for tensor in selected)
    cleared = picked_valid & ~valid
    assert torch.equal(token_ids, picked_ids)
    assert not bool((valid & ~picked_valid).any())
    assert torch.equal(logprobs[~picked_valid], picked[~picked_valid])
    assert bool((logprobs[cleared] == INVALID_LOGIT).all())
    assert torch.equal(counts, picked_counts - cleared.sum(1, dtype=torch.int32))


@pytest.mark.parametrize("temperature", ["shared", "per_row"])
@pytest.mark.parametrize("top_k", [1, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("op", ["table", "i64", "flash"])
def test_real_ops_match_oracle(
    monkeypatch: pytest.MonkeyPatch,
    table_backend: Any,
    op: str,
    dtype: torch.dtype,
    top_k: int,
    temperature: str,
) -> None:
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bf16 is unsupported on this device")
    flash: list[Any] = []
    if op == "flash":
        if mcap.allocate_flash_logits(1, 1, dtype, _DEVICE) is None:
            pytest.skip("FlashInfer Top-K is unavailable on this device")
        real = mcap._flash_topk_out

        def spy(*args: Any, **kwargs: Any) -> Any:
            flash.append(real(*args, **kwargs))
            return flash[-1]

        monkeypatch.setattr(mcap, "_flash_topk_out", spy)
    case = _case(op, dtype=dtype, top_k=top_k, temperature=temperature)
    logits, step2, selected, out = _run(case, table_backend)
    # The FlashInfer path ran, rather than falling back to i64.
    assert all(result is not None for result in flash) and len(flash) == (op == "flash")

    # The mask hides exactly the listed children inside the window and sums them per row.
    banned, lengths = _expected_mask(case)
    hidden = torch.from_numpy(banned).to(_DEVICE)
    assert torch.equal(logits, case.logits.masked_fill(hidden, float("-inf")))
    rows = len(lengths)
    assert step2.length[:rows].tolist() == lengths.tolist()
    temperatures = case.temperatures.double().cpu().numpy().reshape(-1, 1)
    scaled = case.logits.double().cpu().numpy() / np.where(temperatures == 0, 1.0, temperatures)
    mass = [np.logaddexp.reduce(scaled[row, banned[row]], initial=-np.inf) for row in range(rows)]
    np.testing.assert_allclose(step2.mass[:rows].cpu().numpy(), mass, rtol=1e-6, atol=1e-5)

    _assert_matches_oracle(case, selected, out)
    # Rows without a group keep every output bit for bit, and a prompt without a list
    # gets what it gets alone.
    quiet = torch.from_numpy(lengths == 0).to(_DEVICE)
    alone = _select(case, case.logits.clone(), table_backend)
    for got, picked, single in zip(out, selected, alone, strict=True):
        assert torch.equal(got[quiet], picked[quiet])
        assert torch.equal(got[case.row_prompts == 1], single[case.row_prompts == 1])
    # Prompt 2 bans every child of prefix 1, so its rows 8 and 9 offer nothing.
    assert not bool(out[2][8:10].any())
    if op == "table":
        # The table op keeps masked legal children as -inf picks; the rescore clears them.
        assert bool((selected[2] & ~out[2]).any())


@pytest.mark.l2
@pytest.mark.parametrize("where", ["banned", "kept"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), 100.0])
@pytest.mark.parametrize("op", ["table", "i64"])
def test_one_extreme_logit_in_a_listing_row(
    table_backend: Any, op: str, value: float, where: str
) -> None:
    """The table op turns a NaN or +inf logit into a NaN row, with or without the list; the
    unconstrained op drops it. A dominant banned logit takes softplus's linear branch."""
    case = _case(op, top_k=8)
    banned, _ = _expected_mask(case)
    row = _GROUP_4096
    candidates = np.flatnonzero(
        banned[row] if where == "banned" else ~banned[row] & case.legal[row]
    )
    column = candidates[case.logits[row, candidates].argmin().item()]
    logits = case.logits.clone()
    logits[row, column] = value
    _, step2, selected, out = _run(replace(case, logits=logits), table_backend)
    poisoned = op == "table" and not math.isfinite(value)
    if poisoned:
        # The op alone on the unmasked logits surfaces the row the same way: every pick NaN.
        _, alone, kept, _ = _select(case, logits, table_backend)
        assert bool(kept[row].any()) and bool(alone[row][kept[row]].isnan().all())
    elif where == "banned" and value == 100.0:
        # The hidden mass tops the masked window's by more than softplus's threshold (20).
        divisor = case.temperatures[row].item() or 1.0
        hidden = torch.from_numpy(banned[row]).to(_DEVICE)
        masked = logits[row].double().masked_fill(hidden, -math.inf) / divisor
        assert step2.mass[row].item() - torch.logsumexp(masked, 0).item() > 20
    clean = torch.where(logits.isfinite(), logits, float("-inf"))
    _assert_matches_oracle(
        replace(case, logits=clean), selected, out, nan_rows=(row,) if poisoned else ()
    )


@pytest.mark.l2
@pytest.mark.parametrize(("top_k", "dead"), [(128, "every"), (1, "every"), (128, "last")])
@pytest.mark.parametrize("value", [float("nan"), float("-inf")])
def test_dead_legal_row_with_a_list_still_signals_the_merge(
    table_backend: Any, value: float, top_k: int, dead: str
) -> None:
    """Legal children that are NaN or -inf reach the merge as valid non-finite picks, as
    without a list, so it reports the dead row. The rescore clears by token id only and
    keeps the op's dead legal picks. Banned children tie with them at -inf, and the row's
    first child is banned: at Top-K 1 it takes the only slot, and with one dead child
    ("last") banned picks crowd it out. The rescore then puts that child back."""
    row = _GROUP_129
    order = _table_order(table_backend, _PREFIXES[2])
    case = _also_banning(_case("table", top_k=top_k), 2, _PREFIXES[2], order[0])
    banned, _ = _expected_mask(case)
    legal = order[~banned[row, order]]
    logits = case.logits.clone()
    logits[row, legal if dead == "every" else legal[-1:]] = value
    _, _, selected, (token_ids, logprobs, valid, counts) = _run(
        replace(case, logits=logits), table_backend
    )
    picked_ids, picked_logprobs, picked_valid, picked_counts = (t[row].cpu() for t in selected)
    picked = picked_ids[picked_valid].numpy() - case.offset
    hit = picked_valid & torch.from_numpy(banned[row, picked_ids.numpy() - case.offset])
    kept = valid[row].cpu()
    columns = token_ids[row].cpu()[kept].numpy() - case.offset
    finite = logprobs[row].cpu()[kept].isfinite()
    assert bool(kept.any()) and not bool(finite.all())
    assert not bool(finite.any()) or dead == "last"
    assert not banned[row, columns].any()
    # Where the op returned no dead legal child, the rescore puts the first one back.
    if top_k == 1:
        assert picked.tolist() == [order[0]]
        back = [legal[0]]
    elif dead == "last" and value == float("-inf"):
        assert legal[-1] not in picked and bool(picked_logprobs[picked_valid].isfinite().any())
        back = [legal[-1]]
    else:
        assert np.isin(legal, picked).any()
        back = []
    assert np.setdiff1d(columns, picked).tolist() == back
    if back:
        slot = int(torch.nonzero(hit).min())
        assert int(token_ids[row, slot]) - case.offset == back[0] and bool(valid[row, slot])
        # With no legal child above -inf, the op scores its dead picks -inf, NaN or not.
        assert float(logprobs[row, slot]) == -math.inf
    assert int(counts[row]) == int(picked_counts) - int(hit.sum()) + len(back)


@pytest.mark.l2
def test_launchers_do_not_sync_with_the_host(table_backend: Any) -> None:
    case = _case("table", dtype=torch.bfloat16)
    _run(case, table_backend)  # compiles every kernel
    torch.accelerator.synchronize()

    @contextlib.contextmanager
    def no_sync() -> Iterator[None]:
        torch.cuda.set_sync_debug_mode("error")
        try:
            yield
        finally:
            torch.cuda.set_sync_debug_mode("default")

    _run(case, table_backend, guard=no_sync)
    torch.accelerator.synchronize()


def _first_rows(case: _Case, rows: int) -> _Case:
    """The case cut to its first ``rows`` rows; a shared or absent temperature stays as is."""
    temperatures = case.temperatures
    if temperatures.numel() > 1:
        temperatures = temperatures[:rows]
    return replace(
        case,
        logits=case.logits[:rows].clone(),
        prefixes=case.prefixes[:rows].clone(),
        row_prompts=case.row_prompts[:rows].clone(),
        temperatures=temperatures,
        legal=case.legal[:rows],
    )


@pytest.mark.l2
def test_prewarm_leaves_nothing_to_compile(
    monkeypatch: pytest.MonkeyPatch, table_backend: Any
) -> None:
    """After prewarm_sid_exclusions, no row count, Top-K, temperature form or list compiles,
    around either op."""
    from triton.runtime import JITFunction

    for name in ("_mask_sid_exclusions_kernel", "_rescore_sid_exclusions_kernel"):
        production = getattr(ops, name)
        # A cold copy with the production policy, so a warm process cache cannot hide a compile.
        kernel = JITFunction(
            production.fn,
            do_not_specialize=[p.name for p in production.params if p.do_not_specialize],
        )
        monkeypatch.setattr(ops, name, kernel)
    dtypes = [torch.float32, torch.float16]
    if torch.cuda.is_bf16_supported():
        dtypes.append(torch.bfloat16)
    ops.prewarm_sid_exclusions(_DEVICE, logits_dtypes=dtypes, poison_values=(True, False))

    def unexpected_compile(*args: Any, **kwargs: Any) -> None:
        pytest.fail("a SID exclusion kernel compiled after prewarm")

    for name in ("_mask_sid_exclusions_kernel", "_rescore_sid_exclusions_kernel"):
        monkeypatch.setattr(getattr(ops, name), "_do_compile", unexpected_compile)
    for op in ("table", "i64"):
        for dtype in dtypes:
            for top_k, temperature, rows in (
                (1, "shared", 16),
                (128, "per_row", 7),
                (256, None, 4),
            ):
                case = _case(op, dtype=dtype, top_k=top_k, temperature=temperature or "shared")
                if temperature is None and op == "table":
                    # Only the table op reads absent temperatures as 1.0.
                    case = replace(case, temperatures=case.temperatures[:0])
                _run(_first_rows(case, rows), table_backend)
    torch.accelerator.synchronize()
