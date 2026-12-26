# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Lazy public Beam output fields shared by the V1 frontend."""

from dataclasses import dataclass
from types import MemberDescriptorType
from typing import TYPE_CHECKING, Any, SupportsIndex

from vllm.entrypoints.generate.beam_search.utils import BeamSearchSequence

_MATERIALIZING = object()


class _LazyBeamField:
    """Materialize on first public read or write, then use the upstream slot."""

    __slots__ = ("slot",)

    def __set_name__(self, owner: type, name: str) -> None:
        self.slot = getattr(BeamSearchSequence, name)

    @staticmethod
    def _materialize_if_pending(obj: Any) -> None:
        # copy.copy can restore slots on an uninitialized lazy instance.
        try:
            pending = BeamSearchSequence.text.__get__(obj)
        except AttributeError:
            return
        if pending is _MATERIALIZING:
            raise RuntimeError("recursive Beam output materialization")
        if isinstance(pending, tuple):
            materialize, suffix = pending
            # Keep the accepted tail and callback until materialization succeeds.
            BeamSearchSequence.text.__set__(obj, _MATERIALIZING)
            try:
                materialize(obj, suffix)
            except BaseException:
                BeamSearchSequence.text.__set__(obj, pending)
                raise

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        self._materialize_if_pending(obj)
        return self.slot.__get__(obj)

    def __set__(self, obj: Any, value: Any) -> None:
        self._materialize_if_pending(obj)
        self.slot.__set__(obj, value)


# The vendor 0.34 layout may be an ordinary dataclass. Its fields have no
# slot descriptors for _LazyBeamField.__set_name__ to bind to.
if TYPE_CHECKING or all(
    isinstance(getattr(BeamSearchSequence, name, None), MemberDescriptorType)
    for name in ("tokens", "logprobs", "text")
):

    @dataclass
    class _LazyMaterializedBeamSequence(BeamSearchSequence):  # type: ignore[misc]
        """Keep the exact layout of the slotted upstream sequence for promotion.

        Until first access, the text slot holds (materializer, suffix). A public
        text value can only be a string or None. No side table retains the beam.
        """

        __slots__ = ()

        tokens = _LazyBeamField()
        logprobs = _LazyBeamField()
        text = _LazyBeamField()

        def __reduce_ex__(self, protocol: SupportsIndex) -> Any:
            # Reading slots can promote this object. Pick the reconstruction class afterwards.
            _LazyBeamField._materialize_if_pending(self)
            return BeamSearchSequence.__reduce_ex__(self, protocol)
else:
    # Also preserve the old import path used by pickled outputs.
    _LazyMaterializedBeamSequence = BeamSearchSequence
