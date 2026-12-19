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

    def test_native_attention_delegates_and_gr_custom_resolves_to_beam(self) -> None:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from vllm_gr.platforms import interface
        from vllm_gr.platforms.mlu import platform

        service = platform.MLUGRPlatform
        geometry = SimpleNamespace(_asdict=lambda: {})
        with (
            patch.object(
                platform.MLUPlatform, "get_attn_backend_cls", return_value="native"
            ) as native,
            patch.object(interface, "_building_gr_attention_engine", return_value=False) as marker,
            patch.object(platform, "_building_gr_attention_engine", marker),
            patch.object(service, "get_device_capability", return_value=sentinel.capability),
            patch("vllm.utils.import_utils.resolve_obj_by_qualname") as resolve_backend,
        ):
            for selected in (None, AttentionBackendEnum.CUSTOM):
                self.assertEqual(service.get_attn_backend_cls(selected, geometry, 16), "native")
                native.assert_called_once_with(
                    selected, attn_selector_config=geometry, num_heads=16
                )
                native.reset_mock()

            marker.return_value = True
            backend = resolve_backend.return_value
            backend.validate_configuration.return_value = []
            self.assertEqual(
                service.get_attn_backend_cls(AttentionBackendEnum.CUSTOM, geometry, 16),
                "vllm_gr.v1.attention.backends.beam_attn_mlu.MLUBeamAttentionBackend",
            )
            native.assert_not_called()
            backend.validate_configuration.assert_called_once_with(
                device_capability=sentinel.capability
            )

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
                get_num_kv_heads=lambda parallel_config: 2,
                get_head_size=lambda: 64,
                hf_config=SimpleNamespace(model_type="qwen3"),
            ),
            parallel_config=sentinel.parallel_config,
            cache_config=SimpleNamespace(cache_dtype="auto"),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=256,
                get_scheduler_cls=lambda: sentinel.native_scheduler,
            ),
        )
        with (
            patch.object(platform.GRConfig, "from_vllm_config") as from_config,
            patch.object(platform, "runtime_constraint_table") as get_table,
            patch.object(service, "get_gr_scheduler_cls") as resolve_scheduler,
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
                        head_slice=0,
                    )
                    from_config.return_value = SimpleNamespace(
                        beam_max_width=width,
                        attention_backend=platform.GRAttentionBackend.CUSTOM,
                        deployment=deployment,
                        beam_max_decode_steps=3,
                        beam_worker_decision=True,
                        beam_graph_enabled=False,
                        beam_sid_stage_vocab=False,
                        npu_decode_execution=None,
                    )
                    get_table.return_value = SimpleNamespace(
                        enabled=True,
                        backend=platform.ConstraintBackendKind.PLATFORM,
                        format=platform.CONSTRAINT_TABLE_FORMAT,
                        max_top_k=width,
                    )
                    self.assertIsNone(service.check_and_update_gr_config(config))
                    limits = service.get_beam_limits(config)
                    self.assertEqual(limits.max_decode_rows, width)
                    self.assertTrue(limits.supports_static_result_width)
                    self.assertFalse(limits.supports_dynamic_width)
                    request = SimpleNamespace(
                        items=(
                            SimpleNamespace(
                                trie_id=0, request=SimpleNamespace(sampling_params=None)
                            ),
                        ),
                        beam_params=SimpleNamespace(
                            beam_width=width,
                            candidate_width=width,
                            dynamic_beam_widths=None,
                            per_parent_beam_widths=None,
                            max_tokens=3,
                        ),
                        output_options=SimpleNamespace(num_return_sequences=1),
                    )
                    self.assertIsNone(service.validate_gr_request(config, request))
                    request.beam_params.beam_width = width + 1
                    with self.assertRaises(GRDeviceRequestError):
                        service.validate_gr_request(config, request)
                    deployment.mlu_paged_decode = True
                    if width == 4:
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

            self.assertEqual(resolve_scheduler.call_count, 5)
            resolve_scheduler.assert_called_with(sentinel.native_scheduler)
            config.scheduler_config.max_num_batched_tokens = 127
            with self.assertRaisesRegex(ValueError, "128 physical Decode rows"):
                service.check_and_update_gr_config(config)
            get_table.return_value.max_top_k = 32
            with self.assertRaisesRegex(ValueError, "max_top_k=128"):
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
        gr = SimpleNamespace(beam_max_width=4, deployment=SimpleNamespace(mlu_paged_decode=True))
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

    def test_gr_prefill_preserves_native_token_array_and_projects_final_row(self) -> None:
        import numpy as np
        import torch

        from vllm_gr.v1.worker.mlu.model_runner import MLUGRModelRunner

        runner = object.__new__(MLUGRModelRunner)
        owner = SimpleNamespace(last_stage=SimpleNamespace(request_ids=("gr",)))
        runner.model = SimpleNamespace(compute_logits=lambda hidden: hidden + 1)
        prefill = np.array([11, 27], dtype=np.int64)
        request = SimpleNamespace(prefill_token_ids=prefill)
        scheduled = SimpleNamespace(scheduled_new_reqs=[request])
        batch = SimpleNamespace(req_ids=["gr"], logits_indices=torch.tensor([1]))

        def native_prefill(worker: MLUGRModelRunner, output: SimpleNamespace) -> None:
            self.assertIs(worker, runner)
            self.assertIs(output, scheduled)
            ids = output.scheduled_new_reqs[0].prefill_token_ids
            self.assertIs(ids, prefill)
            np.testing.assert_array_equal(ids, [11, 27])
            worker.execute_model_state = SimpleNamespace(
                input_batch=batch, hidden_states=torch.tensor([[0, 1], [2, 3]])
            )

        with patch.object(runner, "postprocess_num_computed_tokens") as postprocess:
            torch.testing.assert_close(
                runner._prefill_logits(owner, scheduled, native_prefill), torch.tensor([[3, 4]])
            )
            postprocess.assert_called_once_with(batch)
        self.assertIsNone(runner.execute_model_state)
        self.assertEqual(prefill.tolist(), [11, 27])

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
