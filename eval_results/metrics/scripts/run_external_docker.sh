#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="group2-vla-evaluator:latest"
docker build -f "$ROOT/Dockerfile.external" -t "$IMAGE" "$ROOT"
docker run --rm --ipc=host --network=host \
  -v "$ROOT/outputs:/evaluation/outputs" \
  "$IMAGE" "$@"
