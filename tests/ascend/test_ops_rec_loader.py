# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host contract tests that drive the real ops-rec adapter with recording packets."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

from vllm_gr.platforms.npu.ops import ops_rec_loader as loader
from vllm_gr.platforms.npu.ops import xllm

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

# Every schema spelling that the pinned ops-rec Torch plugins register.
REGISTERED_NAMES = (
    "cache_unshared_kv",
    "x_attention",
    "select_unshared_kv",
    "beam_search_group",
    "onerec_final_beam_select",
    "beam_search_rec_final_select",
    "rec_constrained_top_k",
    "rec_constrained_topk",
)

# Operators whose ops-rec schema keeps the historical argument order:
# public name, registered spelling the resolver prefers, argument count.
FORWARDED_OPERATORS = (
    ("cache_unshared_kv", "cache_unshared_kv", 6),
    ("beam_search_group", "beam_search_group", 6),
    ("beam_search_rec_final_select", "onerec_final_beam_select", 6),
    ("rec_constrained_topk", "rec_constrained_top_k", 13),
)

# Renamed operators: public name, canonical spelling, legacy spelling.
RENAMED_OPERATORS = (
    ("beam_search_rec_final_select", "onerec_final_beam_select", "beam_search_rec_final_select"),
    ("rec_constrained_topk", "rec_constrained_top_k", "rec_constrained_topk"),
)

# Historical (call site) argument names of the two operators with a different schema.
X_ATTENTION_ARGUMENTS = (
    "query",
    "shared_key_block",
    "shared_value_block",
    "unshared_key_block",
    "unshared_value_block",
    "shared_block_tables",
    "unshared_block_tables",
    "shared_kv_lens",
    "decode_step",
    "scale_value",
)
SELECT_UNSHARED_KV_ARGUMENTS = (
    "beam_index",
    "block_table",
    "group_token_num",
    "decode_step",
    "beam_size",
    "layer_num",
)


class Packet:
    """Stand-in for one ``torch.ops.ops_rec`` packet that records every call."""

    def __init__(self, effect: Callable[..., Any] | None = None) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.effect = effect
        self.result: Any = object()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        return self.effect(*args, **kwargs) if self.effect else self.result


@pytest.fixture(autouse=True)  # type: ignore[misc]
def _isolated_loader() -> Iterator[None]:
    """Keep the one-shot probe state local to each case."""
    loader.reset()
    yield
    loader.reset()


@pytest.fixture  # type: ignore[misc]
def ops_rec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[SimpleNamespace]:
    """Install a fake ``ops_rec`` wheel and stub its ``torch.ops.ops_rec`` packets."""
    wheel = ModuleType("ops_rec")
    wheel.__file__ = str(tmp_path / "ops_rec" / "__init__.py")
    # The OPP path was exported before the import, so no lazy-import warning fires.
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/opt/ascend/opp/vendors/ops_rec")
    monkeypatch.setitem(sys.modules, "ops_rec", wheel)
    namespace = SimpleNamespace()
    for name in REGISTERED_NAMES:
        setattr(namespace, name, Packet())
    monkeypatch.setattr(torch.ops, "ops_rec", namespace, raising=False)
    yield SimpleNamespace(namespace=namespace, wheel=wheel)


def test_cache_unshared_kv_updates_the_callers_pool_in_place(ops_rec: SimpleNamespace) -> None:
    def cache(
        x_key_block: list[Any],
        x_value_block: list[Any],
        curr_key: Any,
        curr_value: Any,
        block_table: Any,
        decode_step: Any,
    ) -> tuple[list[Any], list[Any]]:
        x_key_block.append(curr_key)
        x_value_block.append(curr_value)
        return x_key_block, x_value_block

    packet = Packet(cache)
    ops_rec.namespace.cache_unshared_kv = packet
    key_pool: list[Any] = []
    value_pool: list[Any] = []
    curr_key, curr_value, block_table, decode_step = (object() for _ in range(4))

    returned = xllm.require_ops("cache_unshared_kv").cache_unshared_kv(
        key_pool, value_pool, curr_key, curr_value, block_table, decode_step
    )

    assert returned == ([curr_key], [curr_value])
    assert returned[0] is key_pool
    assert returned[1] is value_pool
    assert packet.calls == [
        ((key_pool, value_pool, curr_key, curr_value, block_table, decode_step), {})
    ]


def test_x_attention_passes_block_tables_in_ops_rec_order(ops_rec: SimpleNamespace) -> None:
    sentinels = SimpleNamespace(**{name: object() for name in X_ATTENTION_ARGUMENTS})
    packet = ops_rec.namespace.x_attention

    result = xllm.require_ops("x_attention").x_attention(
        query=sentinels.query,
        shared_key_block=sentinels.shared_key_block,
        shared_value_block=sentinels.shared_value_block,
        unshared_key_block=sentinels.unshared_key_block,
        unshared_value_block=sentinels.unshared_value_block,
        shared_block_tables=sentinels.shared_block_tables,
        unshared_block_tables=sentinels.unshared_block_tables,
        shared_kv_lens=sentinels.shared_kv_lens,
        decode_step=sentinels.decode_step,
        scale_value=sentinels.scale_value,
    )

    assert result is packet.result
    # ops-rec takes the unshared block table before the shared one.
    assert packet.calls == [
        (
            (
                sentinels.query,
                sentinels.shared_key_block,
                sentinels.shared_value_block,
                sentinels.unshared_key_block,
                sentinels.unshared_value_block,
                sentinels.unshared_block_tables,
                sentinels.shared_kv_lens,
                sentinels.decode_step,
                sentinels.shared_block_tables,
                sentinels.scale_value,
            ),
            {},
        )
    ]


def test_select_unshared_kv_passes_layer_pools_after_the_block_table(
    ops_rec: SimpleNamespace,
) -> None:
    sentinels = SimpleNamespace(**{name: object() for name in SELECT_UNSHARED_KV_ARGUMENTS})
    key_blocks = (object(), object())
    value_blocks = (object(), object())
    packet = ops_rec.namespace.select_unshared_kv

    result = xllm.require_ops("select_unshared_kv").select_unshared_kv(
        beam_index=sentinels.beam_index,
        key_blocks=key_blocks,
        value_blocks=value_blocks,
        block_table=sentinels.block_table,
        group_token_num=sentinels.group_token_num,
        decode_step=sentinels.decode_step,
        beam_size=sentinels.beam_size,
        layer_num=sentinels.layer_num,
    )

    assert result is None
    assert packet.calls == [
        (
            (
                sentinels.beam_index,
                sentinels.block_table,
                list(key_blocks),
                list(value_blocks),
                sentinels.group_token_num,
                sentinels.decode_step,
                sentinels.beam_size,
                sentinels.layer_num,
            ),
            {},
        )
    ]


@pytest.mark.parametrize(("name", "registered", "argc"), FORWARDED_OPERATORS)
def test_matching_schema_forwards_arguments_and_result_unchanged(
    ops_rec: SimpleNamespace, name: str, registered: str, argc: int
) -> None:
    args = tuple(object() for _ in range(argc))
    packet = getattr(ops_rec.namespace, registered)
    ops = xllm.require_ops(name)

    assert getattr(ops, name)(*args) is packet.result
    assert packet.calls == [(args, {})]


@pytest.mark.parametrize(("public", "canonical", "legacy"), RENAMED_OPERATORS)
@pytest.mark.parametrize("registered", ["canonical", "legacy", "both"])
def test_resolves_canonical_and_legacy_spellings(
    ops_rec: SimpleNamespace, public: str, canonical: str, legacy: str, registered: str
) -> None:
    keep = {"canonical": (canonical,), "legacy": (legacy,), "both": (canonical, legacy)}[registered]
    for candidate in (canonical, legacy):
        if candidate not in keep:
            delattr(ops_rec.namespace, candidate)
    args = tuple(object() for _ in range(6))

    getattr(xllm.require_ops(public), public)(*args)

    # The canonical spelling wins whenever the wheel registers it.
    expected = canonical if canonical in keep else legacy
    for candidate in (canonical, legacy):
        if candidate in keep:
            assert getattr(ops_rec.namespace, candidate).calls == (
                [(args, {})] if candidate == expected else []
            )


def test_missing_registration_is_reported_per_operator(ops_rec: SimpleNamespace) -> None:
    delattr(ops_rec.namespace, "rec_constrained_top_k")
    delattr(ops_rec.namespace, "rec_constrained_topk")
    ops = xllm.require_ops("x_attention")

    assert xllm.has_op("x_attention")
    assert not xllm.has_op("rec_constrained_topk")
    assert getattr(ops, "rec_constrained_topk", None) is None
    with pytest.raises(AttributeError, match="rec_constrained_topk"):
        getattr(ops, "rec_constrained_topk")
    with pytest.raises(RuntimeError, match="does not register rec_constrained_topk"):
        xllm.require_ops("rec_constrained_topk")


def test_unknown_operator_is_not_an_attribute(ops_rec: SimpleNamespace) -> None:
    ops = xllm.require_ops("x_attention")

    assert not xllm.has_op("missing_op")
    assert getattr(ops, "missing_op", None) is None
    with pytest.raises(AttributeError, match="missing_op"):
        getattr(ops, "missing_op")


def test_incomplete_namespace_reports_the_imported_package(ops_rec: SimpleNamespace) -> None:
    delattr(ops_rec.namespace, "cache_unshared_kv")

    assert xllm.custom_ops() is None
    assert "torch.ops.ops_rec is incomplete" in xllm.reason()
    assert ops_rec.wheel.__file__ in xllm.reason()
    with pytest.raises(RuntimeError, match="torch.ops.ops_rec is incomplete"):
        xllm.require_ops("x_attention")


def test_trace_logs_the_first_call_not_the_lookup(
    ops_rec: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    logger = Mock()
    monkeypatch.setattr(loader, "_LOGGER", logger)
    packet = ops_rec.namespace.rec_constrained_top_k
    ops = xllm.require_ops("rec_constrained_topk")

    # Without the switch a lookup hands out the packet itself.
    monkeypatch.delenv("VLLM_GR_OPS_REC_TRACE", raising=False)
    assert ops.rec_constrained_topk is packet

    # A constrained-decoding backend resolves the operator once and keeps the
    # callable, so the trace has to wait for a call instead of the lookup.
    monkeypatch.setenv("VLLM_GR_OPS_REC_TRACE", "1")
    traced = ops.rec_constrained_topk
    logger.info.assert_not_called()

    args = (object(),) * 13
    assert traced(*args) is packet.result
    assert traced(*args) is packet.result

    assert packet.calls == [(args, {}), (args, {})]
    logger.info.assert_called_once_with(
        "ops-rec dispatch -> torch.ops.ops_rec.%s", "rec_constrained_top_k"
    )


def test_import_failure_keeps_the_library_name_in_the_diagnostic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "ops_rec.py").write_text(
        "import ctypes\nctypes.CDLL('libops_rec_contract_missing.so')\n", encoding="utf-8"
    )
    monkeypatch.delitem(sys.modules, "ops_rec", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))

    assert xllm.custom_ops() is None
    assert not xllm.has_op("x_attention")
    with pytest.raises(RuntimeError, match="libops_rec_contract_missing.so") as caught:
        xllm.require_ops("x_attention")
    assert "requires the ops-rec operator wheel" in str(caught.value)
