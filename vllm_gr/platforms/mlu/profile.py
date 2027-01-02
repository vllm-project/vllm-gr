# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Fixed Beam profile for the initial Cambricon integration."""

MLU_BEAM_WIDTHS = (1, 4, 32, 128)
MLU_BEAM_STEPS = 3
MLU_GRAPH_WIDTH = 4
MLU_GRAPH_MAX_MODEL_LEN = 256
