#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

case "${1:-}" in
    cuda) target=cuda; arch=amd64 ;;
    npu) target=npu; arch=arm64 ;;
    *) echo "Usage: $0 {cuda|npu}" >&2; exit 2 ;;
esac

: "${VLLM_GR_RELEASE_IMAGE_REPOSITORY:?Set the Docker Hub repository}"
: "${VLLM_GR_DOCKERHUB_USERNAME:?Set the Docker Hub login name}"
: "${VLLM_GR_DOCKERHUB_TOKEN:?Configure the Docker Hub token in Buildkite Secrets}"
: "${BUILDKITE_COMMIT:?Buildkite must provide the source commit}"
commit=$(git rev-parse HEAD)
if [[ "$commit" != "$BUILDKITE_COMMIT" ]]; then
    echo "Checkout $commit does not match Buildkite commit $BUILDKITE_COMMIT." >&2
    exit 1
fi

wheel_dir="artifacts/$target"
buildkite-agent artifact download "$wheel_dir/*" . --step "build-wheel-$target"
(cd "$wheel_dir" && sha256sum --check SHA256SUMS)

variant="$target-$arch"
image="$VLLM_GR_RELEASE_IMAGE_REPOSITORY:$commit-$variant"
mkdir -p artifacts/images
echo "Building $image"
DOCKER_CONFIG=$(mktemp -d)
export DOCKER_CONFIG
trap 'rm -rf "$DOCKER_CONFIG"' EXIT
printf '%s\n' "$VLLM_GR_DOCKERHUB_TOKEN" |
    docker login docker.io --username "$VLLM_GR_DOCKERHUB_USERNAME" --password-stdin
unset VLLM_GR_DOCKERHUB_TOKEN
docker buildx build --push --progress plain --platform "linux/$arch" \
    --target "$target" --file docker/Dockerfile.release \
    --build-context "release_wheel=$wheel_dir" \
    --label "org.opencontainers.image.revision=$commit" \
    --metadata-file "artifacts/images/$variant.json" --tag "$image" .
