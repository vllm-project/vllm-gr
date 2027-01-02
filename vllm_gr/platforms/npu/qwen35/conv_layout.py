# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Dense convolution geometry shared by graph planning and Ascend kernels."""

DENSE_PLANE_DIM = 2048
DENSE_CONV_CHANNELS = 3 * DENSE_PLANE_DIM
COMPACT_CONV_WIDTHS = (4, 20, 128)
