# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Public Ascend GR ModelRunner entry point."""

from .v2.runner import AscendGRModelRunner

__all__ = ["AscendGRModelRunner"]
