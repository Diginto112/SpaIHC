#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
ENCODER_DIR=${STAWARE_ENCODER_DIR:?Set STAWARE_ENCODER_DIR to the Stage 1 encoder export}
IMAGE_DIR=${IMAGE_DIR:?Set IMAGE_DIR to the H&E tile directory}
OUTPUT_DIR=${EMBEDDING_DIR:?Set EMBEDDING_DIR to the output directory}

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "ERROR: output already exists: $OUTPUT_DIR" >&2
  exit 3
fi
mkdir -p "$(dirname -- "$OUTPUT_DIR")"
mkdir "$OUTPUT_DIR"

python -m spaihc.embeddings.extract_staware \
  --encoder-checkpoint "$ENCODER_DIR/st_aware_he_encoder.pt" \
  --config "$ENCODER_DIR/config.yaml" \
  --image-dir "$IMAGE_DIR" \
  --output-dir "$OUTPUT_DIR"
