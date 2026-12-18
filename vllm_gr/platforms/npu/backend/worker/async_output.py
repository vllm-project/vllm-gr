# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Event-fenced native async output for a completed Ascend Beam session."""

from __future__ import annotations

from threading import Lock

from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

from vllm_gr.platforms.npu.gr.output import attach_stage_receipt, format_terminal


class AscendAsyncBeamOutput(AsyncModelRunnerOutput):
    """Only the native output consumer waits and publishes the final receipt."""

    def __init__(self, owner, output, metadata, request_ids, steps, source, payload, event):
        self.owner = owner
        self.metadata = metadata
        self.request_ids = request_ids
        self.steps = steps
        self._model_output = output
        self._source = source
        self._payload = payload
        self._event = event
        self._output = None
        self._error = None
        self._lock = Lock()

    def get_kv_connector_output(self) -> None:
        return None

    def get_output(self) -> ModelRunnerOutput:
        # The native consumer calls once. Explicit retirement/close can also
        # drain an in-flight output, so a subsequent consumer reuses this result.
        with self._lock:
            if self._output is not None:
                return self._output
            if self._error is not None:
                raise self._error
            try:
                self._event.synchronize()
            except BaseException as error:
                # No proof that device consumers have completed: leave the
                # source, slot and session owned, and surface the native failure.
                self.owner._failed = True
                self._error = error
                raise
            try:
                try:
                    terminal = format_terminal(
                        self._payload, self.metadata, self.request_ids, self.steps
                    )
                finally:
                    # The copy event fences serving-stream work and D2H. Even
                    # a host conversion failure can release the device owner.
                    self.owner._complete_terminal(self)
                self._output = attach_stage_receipt(
                    self._model_output, self.metadata, terminal, resources_released=True
                )
                return self._output
            except BaseException as error:
                self._error = error
                raise
            finally:
                self._source = self._payload = None
