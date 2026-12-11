#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
CONFIG=${1:-"$ROOT/configs/stage1/encoder.yaml"}
DATA_ROOT=${HEST_DATA_ROOT:?Set HEST_DATA_ROOT to the prepared HEST directory}
OMICS_CHECKPOINT=${OMICS_CHECKPOINT:?Set OMICS_CHECKPOINT to the selected Stage 1 omics checkpoint}
OUTPUT_DIR=${STAGE1_ALIGNMENT_OUTPUT_DIR:-"$ROOT/outputs/stage1/alignment"}

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "ERROR: output already exists: $OUTPUT_DIR" >&2
  exit 3
fi
mkdir -p "$(dirname -- "$OUTPUT_DIR")"
mkdir "$OUTPUT_DIR"

python -m spaihc.stage1.train_alignment \
  --config "$CONFIG" \
  --data-root "$DATA_ROOT" \
  --omics-checkpoint "$OMICS_CHECKPOINT" \
  --output-dir "$OUTPUT_DIR"
