#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

set -euo pipefail

case "${1:-}" in
    cuda) target=cuda; arch=amd64 ;;
    npu) target=npu; arch=arm64 ;;
    *) echo "Usage: $0 {cuda|npu}" >&2; exit 2 ;;
esac

: "${VLLM_GR_RELEASE_IMAGE_REPOSITORY:?Set the production registry and repository}"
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
docker buildx build --push --progress plain --platform "linux/$arch" \
    --target "$target" --file docker/Dockerfile.release \
    --build-context "release_wheel=$wheel_dir" \
    --label "org.opencontainers.image.revision=$commit" \
    --metadata-file "artifacts/images/$variant.json" --tag "$image" .
