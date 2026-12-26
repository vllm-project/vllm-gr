# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest

from vllm_gr.config import (
    GRConfig,
    gr_config_from_mapping,
    gr_config_to_mapping,
    load_gr_config,
)
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.platforms.npu.admission import validate_unconstrained_steps

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_cuda_sid_stage_ranges_round_trip() -> None:
    ranges = [[40, 48], [12, 20], [64, 80], [90, 102]]
    cfg = load_gr_config(
        overrides={
            "beam_width": [4, 4, 4, 4],
            "candidate_width": [4, 4, 4, 4],
            "max_decode_steps": 4,
            "sid_stage_vocab": True,
            "worker_decision": True,
            "sid_stage_ranges": ranges,
        }
    )
    assert cfg.deployment.sid_stage_ranges == ((40, 48), (12, 20), (64, 80), (90, 102))
    mapping = gr_config_to_mapping(cfg)
    assert isinstance(gr := mapping["gr"], dict)
    assert gr["sid_stage_ranges"] == ranges
    assert gr_config_from_mapping(mapping) == cfg
    assert GRConfig().deployment.sid_stage_ranges is None
    assert load_gr_config().deployment.sid_stage_ranges is None
    with pytest.raises(ValueError, match="Ascend.*max_decode_steps <= 3"):
        validate_unconstrained_steps(cfg)


@pytest.mark.parametrize(  # type: ignore[misc]
    "ranges",
    [[], [[1]], [[-1, 4]], [[2, 2]], [[True, 3]], [[1, 6], [5, 8]], [[0, 4]] * 5],
)
def test_cuda_sid_stage_ranges_reject_invalid_layouts(ranges: list[object]) -> None:
    with pytest.raises(ValueError, match="sid_stage_ranges"):
        DeploymentOptions.from_mapping({"sid_stage_ranges": ranges})


def test_cuda_sid_stage_ranges_reject_insufficient_stages() -> None:
    with pytest.raises(ValueError, match="sid_stage_ranges"):
        load_gr_config(
            overrides={
                "beam_width": [4, 4, 4],
                "candidate_width": [4, 4, 4],
                "sid_stage_vocab": True,
                "worker_decision": True,
                "sid_stage_ranges": [[4, 8]],
            }
        )


def test_sid_stage_ranges_requires_explicit_opt_in() -> None:
    with pytest.raises(ValueError, match="sid_stage_vocab"):
        load_gr_config(overrides={"sid_stage_ranges": [[4, 8], [8, 12], [12, 16]]})
