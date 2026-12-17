#!/usr/bin/env bash

set -euo pipefail

VERSION="${1:?Usage: $0 <version> <repo_name> [tag_base]}"
REPO_NAME="${2:?Specify the target Docker repository}"
TAG_BASE="${3:-main}"
TAG_NAME="${REPO_NAME}:${TAG_BASE}-${VERSION}"

docker build --platform linux/amd64 -t "${TAG_NAME}" .
docker push "${TAG_NAME}"
