# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Host contracts on the pinned vendor Python environment."""

from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, main, skipUnless
from unittest.mock import patch, sentinel

import pytest

pytestmark = [pytest.mark.mlu_test, pytest.mark.l1]


@skipUnless(find_spec("vllm_mlu") is not None, "requires the Cambricon vLLM runtime")
class PlatformTest(TestCase):
    def test_prepare_loads_the_vendor_hooks(self) -> None:
        from vllm_gr.platforms.mlu import platform

        with (
            patch.object(platform, "import_module") as load,
            patch(
                "vllm_gr.platforms.mlu.config_patch.apply_mlu_config_patch", return_value=1
            ) as install,
        ):
            self.assertEqual(platform.MLUGRPlatform().prepare_gr_engine(), 1)
            load.assert_called_once_with("vllm_mlu.mlu_hijack")
            install.assert_called_once_with()

    def test_accepts_exact_runtime_versions_and_only_recorded_ops_builds(self) -> None:
        from vllm_gr.platforms import compat
        from vllm_gr.platforms.mlu.platform import MLUGRPlatform

        versions = {
            "vllm": "0.33.0+mlu0.18.0.pt214",
            "vllm-mlu": "0.18.0+vllm0.33.0.pt214",
            "torch": "2.14.0+cpu",
            "torch-mlu": "1.35.1+torch2.14.0",
            "triton": "3.4.0+mlu2.1.4",
            "torch_mlu_ops": "1.15.1+torch2.14.0",
        }
        with patch.object(compat, "installed_version", side_effect=versions.get):
            service = MLUGRPlatform()
            self.assertEqual(service.check_environment(), versions)

            versions["torch_mlu_ops"] = "1.14.1+torch2.14.0"
            with self.assertLogs(compat.__name__, "WARNING") as logs:
                self.assertEqual(service.check_environment(), versions)
            self.assertIn("provisional", logs.output[0])

            versions["vllm"] = "0.33.0"
            with self.assertRaisesRegex(RuntimeError, "requires vllm build"):
                service.check_environment()

    def test_native_attention_delegates_and_gr_custom_resolves_to_beam(self) -> None:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_gr.platforms import interface
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform
        with (
            patch.object(
                platform.MLUPlatform, "get_attn_backend_cls", return_value="native"
            ) as native,
            patch.object(interface, "_building_gr_attention_engine", return_value=False) as marker,
        ):
            for selected in (None, AttentionBackendEnum.CUSTOM):
                self.assertEqual(
                    service.get_attn_backend_cls(selected, sentinel.geometry, 16), "native"
                )
                native.assert_called_once_with(
                    selected, attn_selector_config=sentinel.geometry, num_heads=16
                )
                native.reset_mock()

            marker.return_value = True
            self.assertEqual(
                service.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, sentinel.geometry, 16),
                "vllm_gr.v1.attention.backends.beam_attn_mlu.MLUBeamAttentionBackend",
            )
            native.assert_not_called()

    def test_validate_fixed_width_against_catalog_request_and_physical_rows(self) -> None:
        from vllm_gr.platforms.errors import GRDeviceRequestError
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform()
        config = SimpleNamespace(
            use_v2_model_runner=True,
            model_config=SimpleNamespace(
                enforce_eager=True,
                dtype="torch.bfloat16",
                max_model_len=256,
                hf_config=SimpleNamespace(model_type="qwen3"),
            ),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=256),
        )
        with (
            patch.object(platform.GRConfig, "from_vllm_config") as from_config,
            patch.object(platform, "runtime_constraint_table") as get_table,
            patch("vllm_gr.v1.core.sched.mlu_scheduler.configure_gr_scheduler") as setup_scheduler,
        ):
            for width in (1, 4, 32, 128):
                with self.subTest(width=width):
                    deployment = SimpleNamespace(
                        beam_batch_sizes=(1,),
                        beam_width=(width,) * 3,
                        candidate_width=(width,) * 3,
                        result_width=1,
                        prefill_graph_enabled=False,
                        mlu_paged_decode=False,
                        mlu_streaming_head=False,
                        head_slice=0,
                    )
                    from_config.return_value = SimpleNamespace(
                        beam_max_width=width,
                        beam_candidate_width=None,
                        attention_backend=platform.GRAttentionBackend.CUSTOM,
                        deployment=deployment,
                        beam_max_decode_steps=3,
                        beam_worker_decision=True,
                        beam_graph_enabled=False,
                        beam_sid_stage_vocab=None,
                        constraint=SimpleNamespace(mode=platform.ConstraintMode.TABLE),
                    )
                    get_table.return_value = SimpleNamespace(
                        enabled=True,
                        backend=platform.ConstraintBackendKind.PLATFORM,
                        format=platform.CONSTRAINT_TABLE_FORMAT,
                        max_top_k=width,
                    )
                    self.assertIsNone(service.check_and_update_gr_config(config))
                    request = SimpleNamespace(
                        items=(SimpleNamespace(trie_id=0),),
                        beam_params=SimpleNamespace(
                            beam_width=width,
                            candidate_width=width,
                            dynamic_beam_widths=None,
                            per_parent_beam_widths=None,
                            max_tokens=3,
                            temperature=0.0,
                        ),
                        output_options=SimpleNamespace(num_return_sequences=1),
                    )
                    self.assertIsNone(service.validate_gr_request(config, request))
                    request.items[0].trie_id = 1
                    with self.assertRaisesRegex(GRDeviceRequestError, "single-Trie"):
                        service.validate_gr_request(config, request)
                    with patch.object(
                        get_table.return_value,
                        "format",
                        platform.MULTI_TRIE_CONSTRAINT_TABLE_FORMAT,
                    ):
                        self.assertIsNone(service.check_and_update_gr_config(config))
                        self.assertIsNone(service.validate_gr_request(config, request))
                    request.items[0].trie_id = 0
                    request.beam_params.beam_width = width + 1
                    with self.assertRaises(GRDeviceRequestError):
                        service.validate_gr_request(config, request)
                    deployment.mlu_paged_decode = True
                    if width > 1:
                        self.assertIsNone(service.check_and_update_gr_config(config))
                        with (
                            patch.object(config.model_config.hf_config, "model_type", "qwen2"),
                            self.assertRaisesRegex(ValueError, "mlu_paged_decode requires"),
                        ):
                            service.check_and_update_gr_config(config)
                    else:
                        with self.assertRaisesRegex(ValueError, "mlu_paged_decode requires"):
                            service.check_and_update_gr_config(config)
                    deployment.mlu_paged_decode = False

            self.assertEqual(setup_scheduler.call_count, 11)
            config.scheduler_config.max_num_batched_tokens = 127
            with self.assertRaisesRegex(ValueError, "128 physical Decode rows"):
                service.check_and_update_gr_config(config)
            get_table.return_value.max_top_k = 32
            with self.assertRaisesRegex(ValueError, "max_top_k >= 128"):
                service.check_and_update_gr_config(config)

    def test_admit_catalog_eager_beam_batch(self) -> None:
        from vllm_gr.platforms.errors import GRDeviceRequestError
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform()
        scheduler = SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=4)
        config = SimpleNamespace(
            use_v2_model_runner=True,
            model_config=SimpleNamespace(
                enforce_eager=True,
                dtype="torch.bfloat16",
                max_model_len=256,
                hf_config=SimpleNamespace(model_type="qwen3"),
            ),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            scheduler_config=scheduler,
        )
        deployment = SimpleNamespace(
            beam_batch_sizes=(1, 2, 4),
            beam_width=(4, 4, 4),
            candidate_width=(4, 4, 4),
            result_width=4,
            prefill_graph_enabled=False,
            mlu_paged_decode=True,
            mlu_streaming_head=False,
            head_slice=0,
        )
        gr = SimpleNamespace(
            beam_max_width=4,
            beam_candidate_width=None,
            attention_backend=platform.GRAttentionBackend.CUSTOM,
            deployment=deployment,
            beam_max_decode_steps=3,
            beam_worker_decision=True,
            beam_graph_enabled=False,
            beam_sid_stage_vocab=None,
            constraint=SimpleNamespace(mode=platform.ConstraintMode.TABLE),
        )
        table = SimpleNamespace(
            enabled=True,
            backend=platform.ConstraintBackendKind.PLATFORM,
            format=platform.CONSTRAINT_TABLE_FORMAT,
            max_top_k=4,
        )
        request = SimpleNamespace(
            items=(),
            beam_params=SimpleNamespace(
                beam_width=4,
                candidate_width=4,
                dynamic_beam_widths=None,
                per_parent_beam_widths=None,
                max_tokens=3,
                temperature=0.0,
            ),
            output_options=SimpleNamespace(num_return_sequences=4),
        )
        with (
            patch.object(platform.GRConfig, "from_vllm_config", return_value=gr),
            patch.object(platform, "runtime_constraint_table", return_value=table),
            patch("vllm_gr.v1.core.sched.mlu_scheduler.configure_gr_scheduler"),
        ):
            service.check_and_update_gr_config(config)
            self.assertEqual(service.get_beam_limits(config).max_decode_rows, 16)
            for size in (1, 2, 4):
                request.items = tuple(SimpleNamespace(trie_id=0) for _ in range(size))
                service.validate_gr_request(config, request)
            request.items[-1].trie_id = 1
            with self.assertRaisesRegex(GRDeviceRequestError, "single-Trie"):
                service.validate_gr_request(config, request)
            with patch.object(table, "format", platform.MULTI_TRIE_CONSTRAINT_TABLE_FORMAT):
                service.validate_gr_request(config, request)
            with patch.object(deployment, "beam_batch_sizes", (1, 2)):
                self.assertEqual(service.get_beam_limits(config).max_decode_rows, 8)
                with self.assertRaisesRegex(GRDeviceRequestError, "startup Beam batch size"):
                    service.validate_gr_request(config, request)
            with (
                patch.object(deployment, "beam_batch_sizes", (1, 9)),
                self.assertRaisesRegex(ValueError, "supports Beam batch sizes"),
            ):
                service.check_and_update_gr_config(config)
            with (
                patch.object(deployment, "mlu_paged_decode", False),
                self.assertRaisesRegex(ValueError, "requires gr.mlu_paged_decode: true"),
            ):
                service.check_and_update_gr_config(config)
            with (
                patch.object(deployment, "prefill_graph_enabled", True),
                self.assertRaisesRegex(ValueError, "Prefill graphs require GR Decode graphs"),
            ):
                service.check_and_update_gr_config(config)
            with (
                patch.object(deployment, "mlu_streaming_head", True),
                self.assertRaisesRegex(ValueError, "mlu_streaming_head requires"),
            ):
                service.check_and_update_gr_config(config)
            for width in (32, 128):
                with (
                    self.subTest(width=width),
                    patch.object(gr, "beam_max_width", width),
                    patch.object(deployment, "mlu_streaming_head", True),
                    patch.object(table, "max_top_k", width),
                    patch.object(scheduler, "max_num_batched_tokens", 4 * width),
                    patch.object(request.beam_params, "beam_width", width),
                    patch.object(request.beam_params, "candidate_width", width),
                ):
                    service.check_and_update_gr_config(config)
                    self.assertEqual(service.get_beam_limits(config).max_decode_rows, 4 * width)
                    with (
                        patch.object(gr, "beam_graph_enabled", True),
                        patch.object(config.model_config, "max_model_len", 1024),
                    ):
                        service.check_and_update_gr_config(config)
                        config.model_config.max_model_len = 1025
                        with self.assertRaisesRegex(ValueError, "max-model-len <= 1024"):
                            service.check_and_update_gr_config(config)
                    for size in (2, 4):
                        request.items = tuple(SimpleNamespace(trie_id=0) for _ in range(size))
                        service.validate_gr_request(config, request)
            request.beam_params.dynamic_beam_widths = (4, 2, 3)
            request.beam_params.per_parent_beam_widths = (4, 2, 2)
            request.output_options.num_return_sequences = 3
            self.assertIsNone(service.validate_gr_request(config, request))
            with (
                patch.object(table, "max_top_k", 3),
                self.assertRaisesRegex(GRDeviceRequestError, "exceeds Catalog max_top_k"),
            ):
                service.validate_gr_request(config, request)
            with (
                patch.object(scheduler, "max_num_batched_tokens", 15),
                self.assertRaisesRegex(ValueError, "16 physical Decode rows"),
            ):
                service.check_and_update_gr_config(config)
            with (
                patch.object(scheduler, "max_num_seqs", 3),
                self.assertRaisesRegex(ValueError, "max_num_seqs >= 4"),
            ):
                service.check_and_update_gr_config(config)

    def test_admit_only_explicit_unconstrained_mode_without_catalog(self) -> None:
        from vllm_gr.platforms.errors import GRDeviceRequestError
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform()
        config = SimpleNamespace(
            use_v2_model_runner=True,
            model_config=SimpleNamespace(enforce_eager=True, dtype="torch.bfloat16"),
            cache_config=SimpleNamespace(cache_dtype="auto"),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=256),
        )
        gr = SimpleNamespace(
            beam_max_width=4,
            beam_candidate_width=None,
            attention_backend=platform.GRAttentionBackend.CUSTOM,
            deployment=SimpleNamespace(
                beam_batch_sizes=(1,),
                result_width=None,
                prefill_graph_enabled=False,
                mlu_paged_decode=False,
                mlu_streaming_head=False,
                head_slice=0,
            ),
            beam_max_decode_steps=3,
            beam_worker_decision=True,
            beam_graph_enabled=False,
            beam_sid_stage_vocab=None,
            constraint=SimpleNamespace(mode=platform.ConstraintMode.NONE, table=None),
        )
        params = SimpleNamespace(beam_width=4, max_tokens=1, temperature=0.0)
        request = SimpleNamespace(
            items=(SimpleNamespace(trie_id=0),),
            beam_params=params,
            output_options=SimpleNamespace(num_return_sequences=4),
        )
        with (
            patch.object(platform.GRConfig, "from_vllm_config", return_value=gr),
            patch("vllm_gr.v1.core.sched.mlu_scheduler.configure_gr_scheduler"),
        ):
            self.assertTrue(service.supports_unconstrained)
            self.assertTrue(service.supports_dynamic_width)
            for value in (1e-50, 1e40):
                with (
                    patch.object(params, "temperature", value),
                    self.assertRaisesRegex(GRDeviceRequestError, "finite and nonzero in float32"),
                ):
                    service.validate_gr_request(config, request)
            for budget in (1, 2, 3):
                with self.subTest(budget=budget), patch.object(gr, "beam_max_decode_steps", budget):
                    service.check_and_update_gr_config(config)
                    params.max_tokens = budget
                    service.validate_gr_request(config, request)
                    params.max_tokens = budget + 1
                    with self.assertRaisesRegex(
                        GRDeviceRequestError, "exceeds its Beam deployment"
                    ):
                        service.validate_gr_request(config, request)
            with (
                patch.object(gr, "constraint", None),
                self.assertRaisesRegex(ValueError, "requires an enabled canonical platform table"),
            ):
                service.check_and_update_gr_config(config)


@skipUnless(find_spec("vllm_mlu") is not None, "requires the Cambricon vLLM runtime")
class ModelRunnerTest(TestCase):
    def test_paged_workspace_reserves_only_automatic_kv_budget(self) -> None:
        from vllm_gr.v1.worker.mlu.worker import GRConfig, MLUGRWorker, MLUWorker

        worker = object.__new__(MLUGRWorker)
        worker.vllm_config = sentinel.config
        worker.model_config = SimpleNamespace(max_model_len=256)
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
        worker.available_kv_cache_memory_bytes = worker.block_memory = 10240
        worker.peak_memory = 2048
        worker.peak_activation_memory = 1024
        plans = {"layer": SimpleNamespace(block_size=16, page_size_bytes=128)}
        gr = SimpleNamespace(
            beam_max_width=4,
            deployment=SimpleNamespace(mlu_paged_decode=True, beam_batch_sizes=(1,)),
        )
        workspace = 32 * 128 + (5 + 16 + 8) * 4
        with (
            patch.object(GRConfig, "from_vllm_config", return_value=gr),
            patch.object(MLUWorker, "determine_available_memory", return_value=10240) as budget,
            patch.object(worker, "get_kv_cache_spec", return_value=plans) as spec,
        ):
            self.assertEqual(worker.determine_available_memory(), 10240 - workspace)
            self.assertEqual(worker.available_kv_cache_memory_bytes, 10240 - workspace)
            self.assertEqual(worker.block_memory, 10240 - workspace)
            self.assertEqual(worker.peak_memory, 2048 + workspace)
            self.assertEqual(worker.peak_activation_memory, 1024 + workspace)
            spec.assert_called_once()

            budget.return_value = workspace
            with self.assertRaisesRegex(ValueError, "within the KV memory budget"):
                worker.determine_available_memory()

            spec.reset_mock()
            worker.cache_config.kv_cache_memory_bytes = 2048
            budget.return_value = 2048
            self.assertEqual(worker.determine_available_memory(), 2048)
            worker.cache_config.kv_cache_memory_bytes = None
            gr.deployment.mlu_paged_decode = False
            self.assertEqual(worker.determine_available_memory(), 2048)
            spec.assert_not_called()

    def test_automatic_kv_budget_reserves_all_atomic_beam_slots(self) -> None:
        from vllm_gr.v1.worker.mlu.worker import GRConfig, MLUGRWorker, MLUWorker

        worker = object.__new__(MLUGRWorker)
        worker.vllm_config = sentinel.config
        worker.model_config = SimpleNamespace(
            max_model_len=32, get_num_attention_heads=lambda _: 16
        )
        worker.parallel_config = sentinel.parallel_config
        worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
        worker.available_kv_cache_memory_bytes = worker.block_memory = 10240
        worker.peak_memory = 2048
        worker.peak_activation_memory = 1024
        plans = {"layer": SimpleNamespace(block_size=16, page_size_bytes=128)}
        gr = SimpleNamespace(
            beam_max_width=4,
            deployment=SimpleNamespace(mlu_paged_decode=True, beam_batch_sizes=(1, 2, 4)),
        )
        # Two cold scratch pages, four packed prefixes, 16 packed rows,
        # an active mask, and one offsets vector each for queries and KV.
        workspace = 2 * 128 + (4 * 32 + 16 * 34) * (128 // 16) + 16 + 2 * (16 + 1) * 4
        with (
            patch.object(GRConfig, "from_vllm_config", return_value=gr),
            patch.object(MLUWorker, "determine_available_memory", return_value=10240),
            patch.object(worker, "get_kv_cache_spec", return_value=plans) as spec,
        ):
            self.assertEqual(worker.determine_available_memory(), 10240 - workspace)
            self.assertEqual(worker.available_kv_cache_memory_bytes, 10240 - workspace)
            self.assertEqual(worker.block_memory, 10240 - workspace)
            self.assertEqual(worker.peak_memory, 2048 + workspace)
            self.assertEqual(worker.peak_activation_memory, 1024 + workspace)
            spec.assert_called_once()

    def test_prefill_graph_restores_forward_after_an_exception(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu.prefill_graph import MLUBeamPrefillGraph

        graph = object.__new__(MLUBeamPrefillGraph)
        model = torch.nn.Identity()
        original = model.forward
        with (
            patch.object(graph, "_run", return_value=sentinel.hidden) as apply,
            self.assertRaisesRegex(RuntimeError, "simulated native failure"),
            graph.wrap(model),
        ):
            self.assertIs(model(input=sentinel.tokens), sentinel.hidden)
            apply.assert_called_once_with(original, {"input": sentinel.tokens})
            raise RuntimeError("simulated native failure")
        self.assertEqual(model.forward, original)

    def test_gr_prefill_stages_token_array_as_native_list(self) -> None:
        import numpy as np
        import torch

        from vllm_gr.v1.worker.mlu.model_runner import MLUGRModelRunner

        runner = object.__new__(MLUGRModelRunner)
        runner._gr_owner = SimpleNamespace(last_stage=SimpleNamespace(request_ids=("gr",)))
        runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden + 1)
        prefill = np.array([11, 27], dtype=np.int64)
        request = SimpleNamespace(prefill_token_ids=prefill)
        scheduled = SimpleNamespace(scheduled_new_reqs=[request])
        batch = SimpleNamespace(req_ids=["gr"], logits_indices=torch.tensor([1]))

        def native_prefill(worker, output):
            self.assertIs(worker, runner)
            self.assertIs(output, scheduled)
            ids = output.scheduled_new_reqs[0].prefill_token_ids
            self.assertTrue(ids)
            self.assertEqual(ids, [11, 27])
            self.assertTrue(all(type(token) is int for token in ids))
            worker.execute_model_state = SimpleNamespace(
                input_batch=batch, hidden_states=torch.tensor([[0, 1], [2, 3]])
            )

        with patch.object(runner, "postprocess_num_computed_tokens") as postprocess:
            torch.testing.assert_close(
                runner._prefill_logits(scheduled, native_prefill), torch.tensor([[3, 4]])
            )
            postprocess.assert_called_once_with(batch)
        self.assertIsNone(runner.execute_model_state)
        self.assertEqual(prefill.tolist(), [11, 27])

    def test_gr_prefill_projects_ragged_batch_in_caller_order(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu.model_runner import MLUGRModelRunner

        runner = object.__new__(MLUGRModelRunner)
        request_ids = ("first", "second", "third", "fourth")
        runner._gr_owner = SimpleNamespace(last_stage=SimpleNamespace(request_ids=request_ids))
        runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden + 1)
        scheduled = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id=request_id, prefill_token_ids=list(range(length)))
                for request_id, length in zip(request_ids, (2, 4, 1, 3), strict=True)
            ]
        )
        native = SimpleNamespace(
            req_ids=["second", "fourth", "first", "third"],
            logits_indices=torch.tensor([3, 6, 8, 9]),
        )
        hidden = torch.arange(20).view(10, 2)

        def native_prefill(worker, output):
            self.assertIs(worker, runner)
            self.assertIs(output, scheduled)
            worker.execute_model_state = SimpleNamespace(input_batch=native, hidden_states=hidden)

        with patch.object(runner, "postprocess_num_computed_tokens") as postprocess:
            torch.testing.assert_close(
                runner._prefill_logits(scheduled, native_prefill), hidden[[8, 3, 9, 6]] + 1
            )
            postprocess.assert_called_once_with(native)
        self.assertIsNone(runner.execute_model_state)

    def test_wide_decode_restores_native_kv_on_model_failure(self) -> None:
        from contextlib import nullcontext

        import torch

        from vllm_gr.v1.worker.mlu import native_decode

        native_cache = torch.full((4, 2, 16, 8), 5, dtype=torch.bfloat16)
        layer = SimpleNamespace(kv_cache=native_cache)
        replay = native_decode.MLUNativeBeamDecode({"attn": layer}, 16, 32)
        prompt = torch.arange(16, dtype=torch.int32)
        prefixes = torch.tensor([[23]], dtype=torch.int32)

        def fail_model(*, input_ids, positions):
            self.assertIsNot(layer.kv_cache, native_cache)
            layer.kv_cache.zero_()
            self.assertEqual(input_ids.tolist(), [*range(16), 23])
            self.assertEqual(positions.tolist(), list(range(17)))
            raise RuntimeError("test forward failure")

        runner = SimpleNamespace(
            attn_groups=sentinel.groups,
            kv_cache_config=sentinel.kv_cache_config,
            vllm_config=sentinel.vllm_config,
            device=torch.device("cpu"),
            vocab_size=32,
            dtype=torch.bfloat16,
            model=fail_model,
            _gr_decode_graph=None,
        )
        with (
            patch.object(native_decode, "build_attn_metadata") as build,
            patch.object(
                native_decode, "set_forward_context", side_effect=lambda *a, **k: nullcontext()
            ),
            patch.object(
                native_decode, "set_sp_forward_context", side_effect=lambda *a, **k: nullcontext()
            ),
            self.assertRaisesRegex(RuntimeError, "test forward failure"),
        ):
            replay.score(runner, prompt, prefixes, 32)

        self.assertIs(build.call_args.kwargs["infer_mode"], native_decode.MLUInferMode.PREFILL_ONLY)
        self.assertIs(layer.kv_cache, native_cache)
        torch.testing.assert_close(layer.kv_cache, torch.full_like(native_cache, 5))

    def test_wide_paged_scoring_replays_single_branches_and_long_spans(self) -> None:
        import torch

        from vllm_gr.v1.worker.mlu import native_decode

        replay = object.__new__(native_decode.MLUWidePagedBeamDecode)
        with patch.object(native_decode.MLUNativeBeamDecode, "score", autospec=True) as native:
            for heads, prompt_length, rows in ((16, 17, 1), (16, 510, 32), (32, 159, 32)):
                replay._packed_score_limit = native_decode._packed_score_limit(heads, 8, 128)
                prompt = torch.empty(prompt_length, dtype=torch.int32)
                prefixes = torch.empty((rows, 2), dtype=torch.int32)
                self.assertIs(
                    replay.score(sentinel.runner, prompt, prefixes, 32), native.return_value
                )
                native.assert_called_once_with(replay, sentinel.runner, prompt, prefixes, 32)
                native.reset_mock()

    def test_ordinary_execute_preserves_native_args_and_unready_frames_fail_closed(self) -> None:
        from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR
        from vllm_gr.v1.worker.mlu.model_runner import MLUGRModelRunner, MLUModelRunner

        runner = object.__new__(MLUGRModelRunner)
        with patch.object(MLUModelRunner, "execute_model", autospec=True) as execute:
            regular_frame = SimpleNamespace()
            self.assertIs(
                runner.execute_model(regular_frame, sentinel.intermediate_tensors, is_profile=True),
                execute.return_value,
            )
            execute.assert_called_once_with(
                runner, regular_frame, sentinel.intermediate_tensors, is_profile=True
            )
            execute.reset_mock()

            for attribute in (GR_STAGE_OUTPUT_ATTR, GR_RETIRE_OUTPUT_ATTR):
                frame = SimpleNamespace(**{attribute: sentinel.metadata})
                with self.assertRaisesRegex(
                    RuntimeError, "GR stage received before model initialization"
                ):
                    runner.execute_model(frame)
            execute.assert_not_called()

    def test_failed_native_model_load_fences_attention_cache(self) -> None:
        from vllm_gr.config.models import GRConfig
        from vllm_gr.v1.worker.mlu import model_runner

        runner = object.__new__(model_runner.MLUGRModelRunner)
        with (
            patch.object(
                GRConfig, "from_vllm_config", return_value=SimpleNamespace(beam_max_width=None)
            ),
            patch.object(
                model_runner.MLUModelRunner,
                "load_model",
                autospec=True,
                side_effect=RuntimeError("load"),
            ),
            patch.object(model_runner, "fence_attention_selection_cache") as fence,
        ):
            runner.vllm_config = sentinel.config
            with self.assertRaisesRegex(RuntimeError, "load"):
                runner.load_model()
            fence.assert_called_once_with()


if __name__ == "__main__":
    main()
