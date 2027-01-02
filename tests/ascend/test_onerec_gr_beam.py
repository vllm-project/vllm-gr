# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Real OneRec GR Beam stages with native vLLM KV management."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = [pytest.mark.npu_test, pytest.mark.model_test]


@pytest.mark.l2  # type: ignore[misc]
def test_onerec_gr_beam_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    _run_onerec_gr_beam(monkeypatch, compile_model=False, capture_graph=False)


def _check_trie_scores(monkeypatch: pytest.MonkeyPatch) -> set[int]:
    """Check the actual model logits independently of the device scorer."""
    from vllm_gr.platforms.npu.gr.beam.constraints import AscendConstraintBackend

    seen: set[int] = set()
    select = AscendConstraintBackend.select_request

    def checked(backend: Any, logits: Any, request: Any) -> Any:
        result = select(backend, logits, request)
        seen.add(request.step)
        full = logits.cpu().double()
        temperature = request.temperatures.cpu().double().reshape(-1, 1)
        temperature[temperature == 0] = 1
        reference = (full / temperature).log_softmax(dim=1)
        mask = result.valid_mask.cpu()
        ids = result.token_ids.cpu().long().masked_fill(~mask, 0)
        np.testing.assert_allclose(
            result.logprobs.cpu()[mask].numpy(),
            reference.gather(1, ids)[mask].numpy(),
            atol=2e-5,
            rtol=2e-5,
        )
        return result

    monkeypatch.setattr(AscendConstraintBackend, "select_request", checked)
    return seen


@pytest.mark.l3  # type: ignore[misc]
@pytest.mark.parametrize("depth", [4, 5, 6])  # type: ignore[misc]
def test_onerec_synthetic_trie_eager_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int
) -> None:
    """Compare real model forwards and synthetic Trie routing across execution modes."""
    import hashlib

    model = os.environ.get("ONEREC_MODEL")
    if not model or not Path(model).is_dir():
        pytest.skip("Set ONEREC_MODEL to a local OneRec-1.7B checkpoint")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from transformers import AutoConfig, AutoTokenizer
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from vllm_gr import GRLLM
    from vllm_gr.config.models import TRIE_TABLE_FORMAT
    from vllm_gr.constraints.artifact import build_trie_artifact
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
    from vllm_gr.sampling_params import BeamSearchParams

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    digest = compute_tokenizer_digest(tokenizer)
    vocab = tokenizer.get_vocab()

    def sid(a: int, c: int, fourth: int) -> tuple[int, ...]:
        # OneRec has three families. Reuse A IDs for synthetic deeper tokens.
        return (
            vocab[f"<s_a_{a}>"],
            vocab["<s_b_3>"],
            vocab[f"<s_c_{c}>"],
            vocab[f"<s_a_{fourth}>"],
            *(vocab[f"<s_a_{fourth + i}>"] for i in range(1, depth - 3)),
        )

    catalogs = [
        [sid(1, 4, 5 + i), sid(1, 4, 7 + i), sid(1, 6, 8 + i), sid(2, 4, 9 + i)] for i in range(2)
    ]
    # Keep four leaves. Each late split has two siblings with no further choices.
    for root, catalog in enumerate(catalogs):
        if depth >= 5:
            catalog[2] = (*catalog[0][:4], vocab[f"<s_a_{13 + root}>"], *catalog[0][5:])
        if depth == 6:
            catalog[3] = (*catalog[1][:5], vocab[f"<s_a_{17 + root}>"])
    data = build_trie_artifact(
        catalogs, vocab_size=AutoConfig.from_pretrained(model).vocab_size, tokenizer_digest=digest
    )
    path = tmp_path / "trie.safetensors"
    path.write_bytes(data)
    gr = {
        "constraint_mode": "table",
        "constraint_table": {
            "path": str(path),
            "format": TRIE_TABLE_FORMAT,
            "backend": "auto",
            "max_top_k": 4,
            "digests": {
                "artifact": "sha256:" + hashlib.sha256(data).hexdigest(),
                "tokenizer": digest,
            },
        },
        "beam_width": [4] * depth,
        "candidate_width": [4] * depth,
        "max_decode_steps": 6,  # Cover a catalog shorter than the startup capacity.
        "beam_batch_sizes": [1, 4],
        "worker_decision": True,
    }

    reference = []
    for graph in (False, True):
        with GRLLM(
            model=model,
            dtype="bfloat16",
            enforce_eager=not graph,
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
            ),
            enable_prefix_caching=False,
            max_model_len=512,
            max_num_seqs=4,
            max_num_batched_tokens=1024,
            gpu_memory_utilization=0.5,
            block_size=128,
            enable_chunked_prefill=False,
            gr={
                **gr,
                "beam_graph_enabled": graph,
                "decode_graph_batch_size": 4,
                "prefill_graph_enabled": graph,
                "prefill_token_buckets": [32, 128],
            },
        ) as llm:
            params = BeamSearchParams(
                beam_width=4, max_tokens=depth, temperature=0.7, ignore_eos=True
            )
            batches = []
            # Keep B4 prompts and graph shape fixed while swapping only the root IDs.
            for roots in ([0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [0]):
                prompts = [
                    {"prompt_token_ids": [123] * 30 + [72 + i, vocab["<|sid_begin|>"]]}
                    for i in range(len(roots))
                ]
                if graph:
                    before = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
                with monkeypatch.context() as probe:
                    seen = _check_trie_scores(probe)
                    result = llm.beam_search(prompts, params, trie_ids=roots, output_mode="compact")
                    assert seen == set(range(depth))
                if graph:
                    after = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
                    assert after["replays"]["TND"] - before["replays"]["TND"] == 1, after
                    assert after["full_dispatches"] - before["full_dispatches"] == depth - 1, after
                    assert after["fallbacks"] == before["fallbacks"], after
                for output, root in zip(result, roots, strict=True):
                    assert len(output.sequences) == 4
                    catalog = catalogs[root]
                    by_path = {tuple(s.token_ids): s.cumulative_logprob for s in output.sequences}
                    assert set(by_path) == set(catalog)
                    # Zero logits would give both siblings the same cumulative score.
                    if depth >= 5:
                        assert by_path[catalog[0]] != pytest.approx(by_path[catalog[2]], abs=1e-4)
                    if depth == 6:
                        assert by_path[catalog[1]] != pytest.approx(by_path[catalog[3]], abs=1e-4)
                    scores = [seq.cumulative_logprob for seq in output.sequences]
                    assert scores == sorted(scores, reverse=True)
                    assert np.isfinite(scores).all()
                batches.append(result)
                assert not llm.llm_engine.has_unfinished_requests()
        assert batches[0] == batches[-1]
        assert batches[1] == batches[3]
        if not graph:
            reference = batches
            continue
        for expected, actual in zip(reference, batches, strict=True):
            for left, right in zip(expected, actual, strict=True):
                assert [s.token_ids for s in left.sequences] == [
                    s.token_ids for s in right.sequences
                ]
                assert [s.cumulative_logprob for s in right.sequences] == pytest.approx(
                    [s.cumulative_logprob for s in left.sequences], abs=1e-4, rel=1e-5
                )


@pytest.mark.l3  # type: ignore[misc]
def test_offline_eight_prompt_prefill_with_xllm_decisions_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = os.environ.get("ONEREC_MODEL")
    if not model or not Path(model).is_dir():
        pytest.skip("Set ONEREC_MODEL to a local OneRec-1.7B checkpoint")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    from tests.e2e.run_offline_benchmark_npu import observe_prefix_cache
    from vllm_ascend_native.ops.xllm import beam as xllm_beam
    from vllm_gr import GRLLM
    from vllm_gr.sampling_params import BeamSearchParams

    # Exercise startup warmup and real workspace allocation before the first Prefill.
    monkeypatch.setattr(xllm_beam, "require_ops", lambda name: pytest.fail(name))

    def run(enabled: bool) -> list[list[tuple[tuple[int, ...], float]]]:
        with GRLLM(
            model=model,
            dtype="bfloat16",
            enforce_eager=False,
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
            ),
            max_model_len=512,
            max_num_seqs=8,
            max_num_batched_tokens=2048,
            enable_prefix_caching=True,
            gpu_memory_utilization=0.5,
            block_size=128,
            enable_chunked_prefill=False,
            gr={
                "beam_width": [32] * 3,
                "candidate_width": [32] * 3,
                "beam_batch_sizes": [8],
                "beam_graph_enabled": True,
                "decode_graph_batch_size": 8,
                "prefill_graph_enabled": True,
                "prefill_token_buckets": [128, 1024, 2048],
                "prefill_kv_bound": 256,
                "npu_cached_prefill_specs": ["8x128+123"] if enabled else [],
                "npu_xllm_beam_decision": False,
                "worker_decision": True,
                "constraint_mode": "none",
                "sid_stage_vocab": True,
            },
        ) as llm:
            params = BeamSearchParams(beam_width=32, max_tokens=3, temperature=0.0, ignore_eos=True)
            before = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]["replays"]
            outputs = llm.beam_search(
                [{"prompt_token_ids": [1, 2, 3, i + 10]} for i in range(8)],
                params,
                output_mode="compact",
            )
            after = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
            assert [tuple(shape) for shape in after["decode_shapes"]] == [(8, 32)]
            assert after["replays"]["TND"] - before["TND"] == 1
            assert after["replays"]["decode"] - before["decode"] == 2
            assert len(outputs) == 8
            for i, output in enumerate(outputs):
                assert output.prompt_token_ids == (1, 2, 3, i + 10)
                assert len(output.sequences) == 32
                assert all(len(seq.token_ids) == 3 for seq in output.sequences)

            # A hit leaves 984 query tokens. TND padding would extend the last
            # KV length to 291, past the 256-token bound.
            prompts = [{"prompt_token_ids": [i + 10] * 251} for i in range(8)]
            with observe_prefix_cache(llm) as prime:
                llm.beam_search(prompts, params, output_mode="compact")
            assert prime is not None and [hit for hit, _ in prime.values()] == [0] * 8
            cold = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
            assert cold["replays"].get("BNSD", 0) == 0
            with observe_prefix_cache(llm) as observed:
                outputs = llm.beam_search(prompts, params, output_mode="compact")
            assert observed is not None and [hit for hit, _ in observed.values()] == [128] * 8
            hot = llm.collective_rpc("get_gr_beam_graph_runtime_stats")[0]
            assert hot["replays"].get("BNSD", 0) == int(enabled)
            assert hot["misses"] - cold["misses"] == int(not enabled)
            for layout in ("TND", "BSND"):
                assert hot["replays"][layout] == cold["replays"][layout]
            assert hot["replays"]["decode"] - cold["replays"]["decode"] == 2
            assert len(outputs) == 8
            assert all(len(output.sequences) == 32 for output in outputs)
            return [
                [(seq.token_ids, seq.cumulative_logprob) for seq in output.sequences]
                for output in outputs
            ]

    eager = run(enabled=False)
    assert run(enabled=True) == eager


@pytest.mark.l3  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("compile_model", "capture_graph"),
    [(True, False), (False, True), (True, True)],
    ids=["compile-only", "graph-only", "compile-and-graph"],
)
def test_onerec_gr_beam_qualification(
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
    compile_model: bool,
    capture_graph: bool,
) -> None:
    evidence = _run_onerec_gr_beam(monkeypatch, compile_model, capture_graph)
    record_property("execution_evidence", str(evidence))


@pytest.mark.l3  # type: ignore[misc]
def test_onerec_gr_beam_piecewise_decode(
    monkeypatch: pytest.MonkeyPatch, record_property: Callable[[str, object], None]
) -> None:
    evidence = _run_onerec_gr_beam(
        monkeypatch, compile_model=True, capture_graph=False, capture_piecewise=True
    )
    record_property("execution_evidence", str(evidence))


@pytest.mark.l3  # type: ignore[misc]
@pytest.mark.parametrize("stage_lm_head", [False, True])  # type: ignore[misc]
def test_onerec_gr_beam_online_table_reload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stage_lm_head: bool
) -> None:
    _run_onerec_gr_beam(
        monkeypatch,
        compile_model=False,
        capture_graph=False,
        online_reload_path=tmp_path,
        stage_lm_head=stage_lm_head,
    )


def _run_onerec_gr_beam(
    monkeypatch: pytest.MonkeyPatch,
    compile_model: bool,
    capture_graph: bool,
    online_reload_path: Path | None = None,
    stage_lm_head: bool = True,
    capture_piecewise: bool = False,
) -> dict[str, Any]:
    model_path = os.environ.get("ONEREC_MODEL")
    if not model_path or not Path(model_path).is_dir():
        pytest.skip("Set ONEREC_MODEL to a local OneRec-1.7B checkpoint")
    monkeypatch.setenv("VLLM_PLUGINS", "vllm_gr_ascend")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("torch_npu")
    import torch

    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    from vllm.compilation.counter import compilation_counter
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
    from vllm.engine.arg_utils import EngineArgs
    from vllm.sampling_params import SamplingParams
    from vllm.tokenizers import get_tokenizer
    from vllm.utils.hashing import sha256_cbor
    from vllm.utils.network_utils import get_distributed_init_method, get_open_port
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.core.kv_cache_utils import (
        get_request_block_hasher,
        init_none_hash,
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.core.sched.output import (
        CachedRequestData,
        NewRequestData,
        SchedulerOutput,
    )
    from vllm.v1.outputs import AsyncModelRunnerOutput
    from vllm.v1.request import Request

    from vllm_ascend_native.ops.triton.beam_kernel import (
        BeamAdvanceWorkspace,
    )
    from vllm_ascend_native.ops.xllm.xattention import is_available
    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest
    from vllm_gr.platforms.npu.gr import output as gr_output
    from vllm_gr.platforms.npu.gr import runner as gr_runner
    from vllm_gr.platforms.npu.gr.beam.constraints import AscendConstraintBackend
    from vllm_gr.platforms.npu.gr.beam.runner import (
        AscendBeamExecution,
        prepare_constraint_backend,
    )
    from vllm_gr.platforms.npu.gr.beam.warmup import validate_constraint_activation
    from vllm_gr.platforms.npu.gr.worker import AscendGRWorker
    from vllm_gr.v1.beam.batch_contracts import (
        BEAM_BATCH_PROTOCOL_VERSION,
        BeamBatchItem,
        BeamBatchParams,
        BeamBatchRequest,
        BeamEngineCoreRequest,
        BeamOutputOptions,
    )
    from vllm_gr.v1.beam.dispatch import (
        GRDeviceStateRef,
        GRExecutionCapacity,
        GRStageKind,
        GRStageMetadata,
    )
    from vllm_gr.v1.worker.hot_update import versioned_constraint_table

    assert is_available(), "The target runtime must provide real xLLM XAttention"
    graphs_before = compilation_counter.num_graphs_seen
    backends_before = compilation_counter.num_backend_compilations
    compilation = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE if compile_model else CompilationMode.NONE,
        cudagraph_mode=CUDAGraphMode.PIECEWISE if capture_piecewise else CUDAGraphMode.NONE,
        cudagraph_capture_sizes=[64] if capture_piecewise else [],
        compile_sizes=[2, 32, 64, 128, 514, 640] if compile_model else [],
    )
    config = EngineArgs(
        model=model_path,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=not compile_model,
        compilation_config=compilation,
        max_model_len=1024 if capture_graph else 512,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        enable_chunked_prefill=False,
        enable_prefix_caching=True,
        block_size=128,
        prefix_caching_hash_algo="sha256_cbor",
        gpu_memory_utilization=0.5,
    ).create_engine_config()
    worker = AscendGRWorker(
        config, 0, 0, get_distributed_init_method("127.0.0.1", get_open_port()), True
    )
    backend = None
    try:
        worker.init_device()
        worker.load_model()
        runner = worker.model_runner
        runner.stage_adapter = gr_runner
        runner.beam_workspace = BeamAdvanceWorkspace(2, 32, 32, 3, runner.device)
        if capture_graph or capture_piecewise:
            from vllm_gr.platforms.npu.gr.graph import build_graph_manager

            gr = GRConfig(
                beam_max_width=32,
                beam_max_decode_steps=3,
                beam_graph_enabled=capture_graph,
                beam_graph_batch_size=2,
                beam_graph_widths=(16, 32),
                deployment=DeploymentOptions(
                    beam_batch_sizes=(2,),
                    prefill_graph_enabled=capture_graph,
                    prefill_token_buckets=(128, 640),
                    npu_bsnd_capture_specs="640,2" if capture_graph else "",
                ),
            )
            gr.write_to_vllm_config(config)
            runner.graph_manager = build_graph_manager(runner, gr, {})
            if capture_piecewise:
                assert config.compilation_config.is_attention_compiled_piecewise()
                assert runner.graph_manager.piecewise_shape == (2, 32)
        layers = worker.get_kv_cache_layer_configs()
        assert len(layers) == 28
        layout = resolve_kv_cache_layout(
            config, [worker.get_supported_kv_cache_layouts()], layers.values()
        )
        assert layout.name == "LBNHC"
        worker.set_kv_cache_layout(layout.name, config.parallel_config.cp_kv_cache_interleave_size)
        memory = worker.determine_available_memory()
        groups = get_kv_cache_groups(config, layers)
        page_bytes = sum(layer.spec.page_size_bytes for layer in layers.values())
        num_blocks = min(16, memory // page_bytes)
        assert num_blocks > 0
        kv = get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
        assert kv.num_blocks == num_blocks
        kv.kv_cache_layout = config.cache_config.kv_cache_layout
        block_size, hash_size = resolve_kv_cache_block_sizes(kv, config)
        kv.hash_block_size = hash_size
        kv.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(
            kv, config, block_size, hash_size
        )
        worker.initialize_from_config(kv)
        worker.compile_or_warm_up_model()
        init_none_hash(sha256_cbor)
        hasher = get_request_block_hasher(hash_size, sha256_cbor)
        mgr = KVCacheManager(
            kv, config.model_config.max_model_len, block_size, hash_size, enable_caching=True
        )
        tokenizer = get_tokenizer(model_path)
        vocab_size = config.model_config.hf_config.vocab_size

        compiler = ConstraintTableArtifactCompiler(
            tokenizer, vocab_size, tokenizer_digest=compute_tokenizer_digest(tokenizer)
        )

        def make_catalog(offsets: tuple[int, int]) -> tuple[Any, list[set[tuple[int, ...]]]]:
            roots = [
                [
                    (f"<s_a_{i + offset}>", f"<s_b_{j + offset}>", f"<s_c_{k + offset}>")
                    for i in range(4)
                    for j in range(2)
                    for k in range(2)
                ]
                for offset in offsets
            ]
            allowed = [
                {tuple(tokenizer.convert_tokens_to_ids(list(triple))) for triple in root}
                for root in roots
            ]
            assert all(len(root) == 16 for root in allowed)
            return compiler.compile_tries(
                [compile_relations_json([list(triple) for triple in root]) for root in roots]
            ), allowed

        table, allowed = make_catalog((0, 16))
        if online_reload_path is None:
            initial_backend = AscendConstraintBackend(
                table, device=worker.device, max_top_k=32, max_rows=64
            )
        else:
            from vllm_gr.config.models import (
                ConstraintConfig,
                ConstraintMode,
                ConstraintTableSpec,
            )
            from vllm_gr.constraints.artifact import save_constraint_table_artifact
            from vllm_gr.constraints.loader import load_constraint_backend

            # Keep the number of roots and artifact ABI, but replace every
            # legal SID and the compact projection's token domain.
            replacement_table, replacement_allowed = make_catalog((32, 48))
            assert all(old.isdisjoint(new) for old, new in zip(allowed, replacement_allowed))
            initial_path = online_reload_path / "old.safetensors"
            replacement_path = online_reload_path / "new.safetensors"
            initial_digest = save_constraint_table_artifact(table, initial_path)
            replacement_digest = save_constraint_table_artifact(replacement_table, replacement_path)
            assert initial_digest != replacement_digest
            spec = ConstraintTableSpec(
                path=str(initial_path),
                enabled=True,
                backend="platform",
                max_top_k=32,
                format=table.metadata.format,
                artifact_digest=initial_digest,
                tokenizer_digest=table.metadata.tokenizer_digest,
            )
            GRConfig(
                beam_max_width=32,
                beam_max_decode_steps=3,
                beam_graph_enabled=False,
                constraint=ConstraintConfig(ConstraintMode.TABLE, spec),
                deployment=DeploymentOptions(
                    beam_batch_sizes=(2,),
                    prefill_graph_enabled=False,
                    trie_retention_seconds=0,
                ),
            ).write_to_vllm_config(config)
            initial_backend = load_constraint_backend(
                spec,
                device=worker.device,
                vocab_size=vocab_size,
                dtype=config.model_config.dtype,
                max_rows=64,
            )
            assert initial_backend is not None
        # Keep the initial backend owned by the runner if preparation fails.
        runner.constraint_backend = initial_backend
        backend = versioned_constraint_table(
            runner,
            initial_backend,
            prepare_backend=lambda runner, backend: prepare_constraint_backend(
                runner, backend, stage_lm_head=stage_lm_head
            ),
            validate_activation=validate_constraint_activation,
        )
        runner.constraint_backend = backend
        if online_reload_path is not None:
            old_version = backend.version
            old_backend = backend.get()
            old_projection = old_backend.stage_projection
            assert (old_projection is not None) is stage_lm_head
            assert (old_backend.stage_vocab is not None) is stage_lm_head
            if stage_lm_head:
                old_stage_tokens = tuple(
                    tuple(int(token) for token in ids)
                    for ids in old_backend.stage_vocab.stage_token_ids
                )
            new_version = "online-v2"

        prompts = (tuple(range(1, 258)), tuple(range(1000, 1257)))
        sessions = [
            ("unconstrained", (32, 32, 32), 0),
            ("multi-trie", (16, 32, 16), 256),
        ]
        if online_reload_path is not None:
            sessions.append(("multi-trie-reload", (16, 32, 16), 256))
        for mode, widths, expected_hit in sessions:
            constrained = mode.startswith("multi-trie")
            opts = {"stage_lm_head": stage_lm_head} if constrained else {}
            runner.beam_execution = AscendBeamExecution(
                runner,
                GRConfig.from_vllm_config(config),
                opts,
                backend if constrained else None,
                output_handler=gr_output,
            )
            runner._gr_ready = True
            ids = (f"{mode}-0", f"{mode}-1")
            p = BeamBatchParams(
                beam_width=32,
                max_tokens=3,
                temperature=0.0,
                stop_token_ids=(),
                ignore_stop_tokens=True,
                dynamic_beam_widths=widths,
                per_parent_beam_widths=widths if not constrained else None,
            )
            # Full fixed-width output exercises the xLLM group/reorder/final path.
            # The partial, dynamic constrained cases retain the generic path.
            result_width = 4 if constrained else p.beam_width
            options = BeamOutputOptions(result_width, False, True, True)
            items = []
            requests = []
            for i, (rid, prompt) in enumerate(zip(ids, prompts)):
                sampling = SamplingParams(max_tokens=3, ignore_eos=True)
                wire = BeamEngineCoreRequest(
                    request_id=rid,
                    prompt_token_ids=np.asarray(prompt, dtype=np.int64),
                    mm_features=None,
                    sampling_params=sampling,
                    pooling_params=None,
                    arrival_time=0.0,
                    lora_request=None,
                    cache_salt=None,
                    data_parallel_rank=None,
                )
                items.append(BeamBatchItem(i, wire, i if constrained else 0))
                requests.append(Request(rid, list(prompt), sampling, None, block_hasher=hasher))
            batch = BeamBatchRequest(BEAM_BATCH_PROTOCOL_VERSION, ids[0], tuple(items), p, options)
            for index in range(3):
                frame = SchedulerOutput.make_empty()
                mgr.new_step_starts()
                for req in requests:
                    if index == 0:
                        reused, hit, _ = mgr.get_computed_blocks(req)
                        assert hit == expected_hit
                        count = len(req.prompt_token_ids) - hit
                        blocks = mgr.allocate_slots(
                            req,
                            count,
                            num_new_computed_tokens=hit,
                            new_computed_blocks=reused,
                            num_lookahead_tokens=2,
                            delay_cache_blocks=True,
                        )
                        assert blocks is not None
                        req.num_computed_tokens = hit
                        frame.scheduled_new_reqs.append(
                            NewRequestData.from_request(
                                req, mgr.get_block_ids(req.request_id), req.prefill_token_ids
                            )
                        )
                    else:
                        count = 1
                        blocks = mgr.allocate_slots(req, 1, delay_cache_blocks=True)
                        assert blocks is not None
                    frame.num_scheduled_tokens[req.request_id] = count
                if index:
                    frame.scheduled_cached_reqs = CachedRequestData(
                        req_ids=list(ids),
                        new_token_ids=[],
                        new_block_ids=[None, None],
                        num_computed_tokens=[r.num_computed_tokens for r in requests],
                        num_output_tokens=[r.num_output_tokens for r in requests],
                    )
                frame.total_num_scheduled_tokens = sum(frame.num_scheduled_tokens.values())
                frame.new_block_ids_to_zero = mgr.take_new_block_ids() or None
                copies, retained = mgr.take_kv_cache_block_copies()
                frame.kv_cache_block_copies = copies or None
                m = GRStageMetadata(
                    session_id=ids[0],
                    dispatch_id=index,
                    stage_index=index,
                    kind=GRStageKind.PREFILL if index == 0 else GRStageKind.DECODE,
                    decode_step=None if index == 0 else index - 1,
                    is_last_stage=index == 2,
                    input_device_state=None if index == 0 else GRDeviceStateRef(ids[0], index - 1),
                    output_device_state=GRDeviceStateRef(ids[0], index),
                    beam_params=p,
                    output_options=options,
                    num_prompt_tokens=514,
                    session_init=batch if index == 0 else None,
                    owner_generation=1,
                    execution_capacity=GRExecutionCapacity(32),
                    request_ids=ids,
                    num_prompt_tokens_by_request=(257, 257),
                )
                frame.gr_stage_metadata = {ids[0]: m}
                assert worker.execute_model(frame) is None
                sampled = worker.sample_tokens(None)
                if index == 2:
                    assert isinstance(sampled, AsyncModelRunnerOutput)
                    sampled = sampled.get_output()
                else:
                    assert not isinstance(sampled, AsyncModelRunnerOutput)
                receipt = sampled.gr_worker_results[ids[0]]
                torch.npu.synchronize()
                if online_reload_path is not None and constrained and index < 2:
                    if mode == "multi-trie":
                        assert runner.beam_execution._active_version == old_version
                        assert runner.beam_execution._active_backend is old_backend
                        assert old_backend.stage_projection is old_projection
                        if index == 0:
                            assert worker.reload_trie(str(replacement_path), new_version) == {
                                "version": new_version,
                                "ready": True,
                            }
                            new_backend = backend.get()
                            assert backend.version == new_version
                            assert backend.current is new_backend
                            assert (
                                new_backend.info.table_metadata.artifact_digest
                                == replacement_digest
                            )
                            # TTL=0: the lease, not a grace period, must keep
                            # the old table and old projection live.
                            assert backend.get(old_version) is old_backend
                            assert (new_backend.stage_projection is not None) is stage_lm_head
                            assert (new_backend.stage_vocab is not None) is stage_lm_head
                            if stage_lm_head:
                                assert new_backend.stage_projection is not old_projection
                                assert (
                                    tuple(
                                        tuple(int(token) for token in ids)
                                        for ids in new_backend.stage_vocab.stage_token_ids
                                    )
                                    != old_stage_tokens
                                )
                    else:
                        assert runner.beam_execution._active_version == new_version
                        assert runner.beam_execution._active_backend is new_backend
                if retained:
                    mgr.block_pool.free_blocks(retained)
                for req in requests:
                    req.num_computed_tokens += frame.num_scheduled_tokens[req.request_id]
                    if index == 0:
                        mgr.cache_blocks(req, len(req.prompt_token_ids))
                    req.append_output_token_ids(0)  # logical placeholders, never model inputs
            terminal = receipt.terminal_result
            assert receipt.resources_released and terminal.failure is None
            for i, item in enumerate(terminal.output.items):
                assert len(item.sequences) == result_width
                for seq in item.sequences:
                    assert len(seq.token_ids) == 3 and np.isfinite(seq.cumulative_logprob)
                    if constrained:
                        expected = replacement_allowed if mode == "multi-trie-reload" else allowed
                        assert seq.token_ids in expected[i]
            if online_reload_path is not None and mode == "multi-trie":
                assert backend.get() is new_backend
                assert old_version not in backend.tables
            for req in requests:
                mgr.free(req)
            assert runner.beam_execution.pending_stage_sample is False
            runner.beam_execution.close()
            runner.beam_execution = None
            runner._gr_ready = False

        graph_status = runner.graph_status()
        graphs_seen = compilation_counter.num_graphs_seen - graphs_before
        backend_calls = compilation_counter.num_backend_compilations - backends_before
        if compile_model:
            assert (
                config.compilation_config.backend
                == "vllm_ascend_native.compilation.compiler.AscendCompiler"
            )
            assert graphs_seen > 0 and backend_calls > 0
        else:
            assert graphs_seen == backend_calls == 0
        if capture_piecewise:
            assert graph_status["piecewise_decode_shape"] == (2, 32)
            assert graph_status["piecewise_fragments"] > 0
            assert graph_status["piecewise_fragment_replays"] > 0
            assert graph_status["replays"]["piecewise_decode"] == 3
        elif capture_graph:
            assert graph_status["mode"] == "acl_graph"
            assert graph_status["decode_shapes"] == [(2, 16), (2, 32)]
            assert graph_status["prefill_shapes"] == [
                ("BSND", 640, 2),
                ("TND", 128, 0),
                ("TND", 640, 0),
            ]
            assert graph_status["replays"] == {"decode": 4, "TND": 1, "BSND": 1}
            assert graph_status["misses"] == 0
        else:
            assert graph_status == {"mode": "eager"}
        return {
            "graph_status": graph_status,
            "compiler_graphs": graphs_seen,
            "compiler_backend_calls": backend_calls,
        }
    finally:
        worker.shutdown()
