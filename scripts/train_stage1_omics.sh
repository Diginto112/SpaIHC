#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
CONFIG=${1:-"$ROOT/configs/stage1/encoder.yaml"}
DATA_ROOT=${HEST_DATA_ROOT:?Set HEST_DATA_ROOT to the prepared HEST directory}
OUTPUT_DIR=${STAGE1_OMICS_OUTPUT_DIR:-"$ROOT/outputs/stage1/omics"}

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "ERROR: output already exists: $OUTPUT_DIR" >&2
  exit 3
fi
mkdir -p "$(dirname -- "$OUTPUT_DIR")"
mkdir "$OUTPUT_DIR"

python -m spaihc.stage1.train_omics \
  --config "$CONFIG" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_DIR"
