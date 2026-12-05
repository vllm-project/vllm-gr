#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

: "${BUILDKITE_COMMIT:?Buildkite must provide the commit SHA}"

# Keep the default in sync with ci_mirror_hardwares.yml.
repository="${VLLM_GR_CI_IMAGE_REPOSITORY:-public.ecr.aws/q9t5s3a7/vllm-ci-test-repo}"
image="${repository}:vllm-gr-${BUILDKITE_COMMIT}"
dockerfile="docker/Dockerfile.ci"
builder="vllm-gr-builder"
npu_build_files=()
case "${1:-cuda}" in
  cuda) ;;
  npu)
    image="${repository}:vllm-gr-npu-${BUILDKITE_COMMIT}-a2"
    dockerfile="docker/Dockerfile.npu.ci"
    npu_build_files=(docker/npu-ci.hcl tools/npu/build_xllm_binding.py
      tools/packaging/apply_gr_cli_patch.py docs/cli/patches/vllm-0.34.0-gr-cli.patch)
    # Use a tag for setuptools-scm in the vendor's source build. Check its
    # immutable revision before building, and again inside the GR layer.
    ascend_ref=$(git ls-remote --exit-code https://github.com/vllm-project/vllm-ascend.git refs/tags/v0.34.0rc1)
    if [[ ${ascend_ref%%[[:space:]]*} != f76408ca5744871adfe43a15a31a458d973b45fd ]]; then
      echo "Unexpected commit for the vLLM-Ascend v0.34.0rc1 tag" >&2
      exit 1
    fi
    ;;
  *) echo "Usage: $0 [cuda|npu]" >&2; exit 2 ;;
esac

if [[ "$repository" == public.ecr.aws/* ]]; then
  aws ecr-public get-login-password --region us-east-1 \
    | docker login --username AWS --password-stdin public.ecr.aws
fi

cache_key="$(sha256sum "$dockerfile" "${dockerfile}.dockerignore" pyproject.toml setup.py \
  tools/packaging/git_version.py requirements/*.txt "${npu_build_files[@]}" | sha256sum | cut -c1-16)"
cache_ref="${repository}:vllm-gr-deps-cache-${cache_key}"
echo "Building ${image} with cache ${cache_ref}"

docker buildx inspect "$builder" >/dev/null 2>&1 \
  || docker buildx create --name "$builder" --driver docker-container
if [[ "${1:-cuda}" == npu ]]; then
  exec docker buildx bake --builder "$builder" --file docker/npu-ci.hcl --push \
    --progress=plain --set "npu.tags=$image" \
    --set "npu.cache-from=type=registry,ref=${cache_ref}" \
    --set "npu.cache-to=type=registry,ref=${cache_ref},mode=max,compression=zstd" npu
fi
docker buildx build --builder "$builder" --push --progress=plain \
  --cache-from "type=registry,ref=${cache_ref}" \
  --cache-to "type=registry,ref=${cache_ref},mode=max,compression=zstd" \
  --file "$dockerfile" \
  --tag "$image" \
  .
