#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="group2-vla-evaluator:latest"
docker build -f "$ROOT/Dockerfile.external" -t "$IMAGE" "$ROOT"
echo "MLflow UI: http://localhost:5000"
docker run --rm --network=host \
  -v "$ROOT/outputs:/evaluation/outputs" \
  --entrypoint mlflow "$IMAGE" server \
  --backend-store-uri file:///evaluation/outputs/mlruns \
  --host 0.0.0.0 --port 5000
