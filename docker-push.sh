#!/usr/bin/env bash

set -euxo pipefail

VERSION="${1:?Usage: $0 <version> [repo_name] [tag_base]}"
REPO_NAME="${2:-woranov/thesis}"
TAG_BASE="${3:-main}"
TAG_NAME="${REPO_NAME}:${TAG_BASE}-${VERSION}"

docker build --platform linux/amd64 -t ${TAG_NAME} .
docker push ${TAG_NAME}
