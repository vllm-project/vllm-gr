// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <dlfcn.h>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "aclnn_vllm_gr_segment_aware_ragged_attention.h"

namespace {

using TensorDesc = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using GetWorkspaceSize =
    decltype(&aclnnVllmGrSegmentAwareRaggedAttentionGetWorkspaceSize);
using RunAttention = decltype(&aclnnVllmGrSegmentAwareRaggedAttention);

struct AttentionApi {
  explicit AttentionApi(const std::string& path) : path(path) {
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(handle != nullptr,
                "Cannot load segment attention ACLNN library ", path, ": ",
                dlerror());
    get_workspace = reinterpret_cast<GetWorkspaceSize>(dlsym(
        handle, "aclnnVllmGrSegmentAwareRaggedAttentionGetWorkspaceSize"));
    run = reinterpret_cast<RunAttention>(
        dlsym(handle, "aclnnVllmGrSegmentAwareRaggedAttention"));
    if (get_workspace == nullptr || run == nullptr) {
      dlclose(handle);
      TORCH_CHECK(false, "Missing vLLM-GR segment attention symbols in ", path);
    }
    // Keep the library loaded for the lifetime of the process.
  }

  std::string path;
  GetWorkspaceSize get_workspace;
  RunAttention run;
};

TensorDesc Describe(const at::Tensor& tensor, aclDataType dtype) {
  const auto sizes = tensor.sizes();
  auto* desc = aclCreateTensor(sizes.data(), sizes.size(), dtype,
                               tensor.strides().data(), 0, ACL_FORMAT_ND,
                               sizes.data(), sizes.size(), tensor.data_ptr());
  TORCH_CHECK(desc != nullptr, "aclCreateTensor failed for segment attention");
  return TensorDesc(desc, aclDestroyTensor);
}

void CheckAclnn(aclnnStatus status, const char* operation) {
  if (status != 0) {
    const char* message = aclGetRecentErrMsg();
    TORCH_CHECK(false, operation, " failed (", status,
                "): ", message ? message : "");
  }
}

at::Tensor SegmentAttention(const at::Tensor& query, const at::Tensor& key,
                            const at::Tensor& value, const at::Tensor& starts,
                            const at::Tensor& offsets, const at::Tensor& rules,
                            const at::Tensor& prefix,
                            const at::Tensor& key_cache,
                            const at::Tensor& value_cache,
                            const at::Tensor& page_table,
                            const at::Tensor& scale,
                            const std::string& library_path) {
  const std::array<const at::Tensor*, 11> inputs{
      &query,  &key,       &value,       &starts,     &offsets, &rules,
      &prefix, &key_cache, &value_cache, &page_table, &scale};
  constexpr std::array<at::ScalarType, 11> torch_types{
      at::kBFloat16, at::kBFloat16, at::kBFloat16, at::kInt,
      at::kInt,      at::kInt,      at::kInt,      at::kBFloat16,
      at::kBFloat16, at::kInt,      at::kFloat};
  constexpr std::array<aclDataType, 11> acl_types{
      ACL_BF16,  ACL_BF16, ACL_BF16, ACL_INT32, ACL_INT32, ACL_INT32,
      ACL_INT32, ACL_BF16, ACL_BF16, ACL_INT32, ACL_FLOAT};

  const c10::DeviceGuard guard(query.device());
  std::vector<TensorDesc> descriptors;
  descriptors.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& tensor = *inputs[i];
    TORCH_CHECK(
        tensor.device() == query.device() && tensor.is_contiguous() &&
            tensor.scalar_type() == torch_types[i],
        "Unexpected device, layout or dtype for segment attention input ", i);
    descriptors.push_back(Describe(tensor, acl_types[i]));
  }
  static const AttentionApi api(library_path);
  TORCH_CHECK(api.path == library_path,
              "Segment attention ACLNN library changed after initialization");

  auto output = at::empty_like(query);
  const auto out = Describe(output, ACL_BF16);
  uint64_t bytes = 0;
  aclOpExecutor* executor = nullptr;
  CheckAclnn(
      api.get_workspace(descriptors[0].get(), descriptors[1].get(),
                        descriptors[2].get(), descriptors[3].get(),
                        descriptors[4].get(), descriptors[5].get(),
                        descriptors[6].get(), descriptors[7].get(),
                        descriptors[8].get(), descriptors[9].get(),
                        descriptors[10].get(), out.get(), &bytes, &executor),
      "aclnnVllmGrSegmentAwareRaggedAttentionGetWorkspaceSize");
  TORCH_CHECK(
      bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
      "Segment attention workspace is too large");
  at::Tensor workspace;
  if (bytes != 0) {
    workspace = at::empty({static_cast<int64_t>(bytes)},
                          query.options().dtype(at::kByte));
  }
  auto stream = c10_npu::getCurrentNPUStream(query.device().index()).stream();
  CheckAclnn(api.run(workspace.defined() ? workspace.data_ptr() : nullptr,
                     bytes, executor, stream),
             "aclnnVllmGrSegmentAwareRaggedAttention");
  return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(vllm_gr, m) {
  m.def(
      "segment_aware_ragged_attention(Tensor query, Tensor key, Tensor value, "
      "Tensor starts, Tensor offsets, Tensor rules, Tensor prefix, Tensor "
      "key_cache, "
      "Tensor value_cache, Tensor page_table, Tensor scale, str library_path) "
      "-> Tensor");
}

TORCH_LIBRARY_IMPL(vllm_gr, PrivateUse1, m) {
  m.impl("segment_aware_ragged_attention", &SegmentAttention);
}
