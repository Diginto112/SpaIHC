#!/usr/bin/env bash
set -euo pipefail

METHOD="${1:-}"
SEED="${2:-}"
GPU_SET="${3:-}"

if [[ -z "$METHOD" || -z "$SEED" || -z "$GPU_SET" ]]; then
    echo "Usage:"
    echo "bash scripts/train_bci_formal.sh METHOD SEED GPU0,GPU1,GPU2,GPU3"
    exit 2
fi

case "$METHOD" in
    baseline|raw_conch|staware_ours|shuffled_staware) ;;
    *)
        echo "Invalid METHOD=$METHOD"
        exit 2
        ;;
esac

case "$SEED" in
    42|3407|2026) ;;
    *)
        echo "Invalid formal seed=$SEED"
        exit 2
        ;;
esac

IFS=',' read -r -a GPUS <<< "$GPU_SET"

if [[ "${#GPUS[@]}" -ne 4 ]]; then
    echo "Formal experiment requires exactly 4 GPUs."
    exit 2
fi

# Formal runs must never inherit smoke restrictions.
unset MAX_TRAIN_SAMPLES
unset MAX_TRAIN_STEPS

export EXPERIMENT_TAG=repro_v1_20261001
export CUDA_VISIBLE_DEVICES="$GPU_SET"
export NPROC=4
export TRAIN_BS=4
export EPOCHS=100
export NUM_SAMPLES_TO_USE=3396

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJ=${SPAIHC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}

exec bash \
    "$PROJ/scripts/train_bci.sh" \
    "$METHOD" "$SEED"
