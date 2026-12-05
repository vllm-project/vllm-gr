#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -eo pipefail

# This revision provides the scale-aware XAttention ABI used by the plugin.
read -r source_revision < /opt/xllm-source/.vllm-gr-source-revision
test "$source_revision" = 6bda7623e4b07374e936d91a5b2dde9242c656f8
cp -a /opt/xllm-source /tmp/xllm-ops
cd /tmp/xllm-ops
git apply /opt/ascend-build/xllm-ops-info.patch

source "${ASCEND_TOOLKIT_HOME}/set_env.sh"
bash build.sh -c ascend910b -n 'cache_unshared_kv;x_attention;rec_constrained_top_k' \
    --no-build-transformer --no-build-flash

vendor="${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math"
test -d "$vendor/op_api/lib"
ln -s "$vendor" /opt/xllm-opp
printf '%s\n' /opt/xllm-opp/op_api/lib > /etc/ld.so.conf.d/xllm-ops.conf
ldconfig

# The upstream Python binding setup imports torch_npu, which requires the
# host HAL at import time. Compile the same sources with its installed headers
# and libraries instead; a build container has no host driver/device.
cd test/python_test
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 /opt/ascend-build/setup_xllm_binding.py bdist_wheel
# Preserve the wheel outside the checkout. Installing from this build directory
# would make pip mistake the local egg-info for an already-installed package.
cp dist/custom_ops-*.whl /opt/ascend-build/
cd /opt
rm -rf /tmp/xllm-ops
