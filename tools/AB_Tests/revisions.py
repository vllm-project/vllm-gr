# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Pinned revisions for external datasets consumed by vllm-gr tools and tests.

This module is the single source of truth for the OpenOneRec-RecIF dataset
revision shared by the A/B tools (``download_onerec_dataset.py``) and the
nightly NPU benchmark (``tests/e2e/test_npu_offline_benchmark_nightly.py``) so
the two stay in sync. ``tools/AB_Tests/README.md`` documents the same value;
bump it there together with this module.
"""

OPENONEREC_RECIF_REVISION = "8f7cf2ee0b949e955a87a708d02024687be232c8"
