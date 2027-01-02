# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Offline IID options carried through native sampling_params.extra_args."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from vllm_gr.v1.beam.batch_contracts import BeamBatchRequest

IID_EXTRA_ARG = "gr_iid_sampling"
# CUDA can flush subnormal FP32 divisors to zero.
_MIN_TEMPERATURE = 2.0**-126


class IIDSamplingOptions(NamedTuple):
    num_samples: int
    temperature: float
    top_k: int
    top_p: float
    seed: int

    def to_wire(self) -> tuple[int, float, int, float, int]:
        """Keep the extra_args layout independent of Python field order."""
        return self.num_samples, self.temperature, self.top_k, self.top_p, self.seed

    @classmethod
    def parse(cls, raw: object, capacity: int) -> IIDSamplingOptions:
        # Untyped msgpack arrays arrive as lists in a separate worker process.
        if not isinstance(raw, (tuple, list)) or len(raw) != 5:
            raise ValueError("gr_iid_sampling requires five sampling options")
        n, temperature, k, p, seed = raw
        return cls(num_samples=n, temperature=temperature, top_k=k, top_p=p, seed=seed).validated(
            capacity
        )

    def validated(self, capacity: int) -> IIDSamplingOptions:
        if type(self.num_samples) is not int or not 1 <= self.num_samples <= capacity:
            raise ValueError(f"num_samples must be between 1 and the configured width ({capacity})")
        temperature = self.temperature
        if type(temperature) not in (int, float) or not _MIN_TEMPERATURE <= temperature <= 2:
            raise ValueError(f"temperature must be finite and in [{_MIN_TEMPERATURE}, 2]")
        if type(self.top_k) is not int or self.top_k < -1:
            raise ValueError("top_k must be an integer >= -1")
        if type(self.top_p) not in (int, float) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be finite and in (0, 1]")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        return self._replace(temperature=float(temperature), top_p=float(self.top_p))


def batch_iid_options(
    session_init: BeamBatchRequest | None, capacity: int
) -> IIDSamplingOptions | None:
    """Validate every member before claiming any worker resources."""
    options = None
    if session_init is not None:
        for index, item in enumerate(session_init.items):
            sampling = getattr(item.request, "sampling_params", None)
            extra = getattr(sampling, "extra_args", None)
            member = None
            if extra is not None and IID_EXTRA_ARG in extra:
                member = IIDSamplingOptions.parse(extra[IID_EXTRA_ARG], capacity)
            if index and member != options:
                raise ValueError("all batch members must have identical gr_iid_sampling options")
            options = member
    return options
