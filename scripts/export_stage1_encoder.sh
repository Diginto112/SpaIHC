#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
ALIGNMENT_CHECKPOINT=${ALIGNMENT_CHECKPOINT:?Set ALIGNMENT_CHECKPOINT to the selected Stage 1 alignment checkpoint}
DATA_ROOT=${HEST_DATA_ROOT:?Set HEST_DATA_ROOT to the prepared HEST directory}
OUTPUT_DIR=${STAWARE_ENCODER_DIR:-"$ROOT/outputs/stage1/encoder"}

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "ERROR: output already exists: $OUTPUT_DIR" >&2
  exit 3
fi
mkdir -p "$(dirname -- "$OUTPUT_DIR")"
mkdir "$OUTPUT_DIR"

python -m spaihc.stage1.export_encoder \
  --alignment-checkpoint "$ALIGNMENT_CHECKPOINT" \
  --data-root "$DATA_ROOT" \
  --output-dir "$OUTPUT_DIR"
