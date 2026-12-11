#!/usr/bin/env bash
set -euo pipefail

METHOD="${1:-}"
SEED="${2:-}"

if [[ -z "$METHOD" || -z "$SEED" ]]; then
  echo "Usage:"
  echo "bash scripts/train_bci.sh {baseline|raw_conch|staware_ours|shuffled_staware} SEED"
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJ=${SPAIHC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}

# The trainer joins data_set_dir with the relative split directories.
DATA_ROOT=${DATA_ROOT:?Set DATA_ROOT to the BCI H&E/IHC training-pair directory}

TRAIN_HE_DIR=${TRAIN_HE_DIR:-$DATA_ROOT/trainA}

TRAIN_IHC_DIR=${TRAIN_IHC_DIR:-$DATA_ROOT/trainB}

EXPERIMENT_TAG=${EXPERIMENT_TAG:-repro_v1_20260930}

OUT_ROOT=${OUT_ROOT:-$PROJ/outputs/bci_her2_resize512_noaug_${EXPERIMENT_TAG}}
BASE_MODEL=${BASE_MODEL:?Set BASE_MODEL to a local Diffusers Stable Diffusion v1.5 model directory}
RAW_CONCH_EMBEDDINGS_TRAIN=${RAW_CONCH_EMBEDDINGS_TRAIN:-$DATA_ROOT/raw_conch_embeddings_train}
STAWARE_EMBEDDINGS_TRAIN=${STAWARE_EMBEDDINGS_TRAIN:-$DATA_ROOT/st_embeddings_train}

NPROC=${NPROC:-4}

EPOCHS=${EPOCHS:-100}

TRAIN_BS=${TRAIN_BS:-4}

NUM_SAMPLES_TO_USE=${NUM_SAMPLES_TO_USE:-3396}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

source "$PROJ/scripts/env.sh"

# Set cache directories after loading optional environment overrides.
export HF_HOME=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$HF_HOME/datasets}
export TMPDIR=${TMPDIR:-${TMPDIR_BASE:-/tmp}/spaihc}
unset TRANSFORMERS_CACHE

mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PROJ/src:${PYTHONPATH:-}"

EXTRA_ARGS=()

case "$METHOD" in

baseline)

    RUN_NAME="bci_her2_baseline_resize512_noaug_epsilon_512_bs16_ep${EPOCHS}_seed${SEED}"

    DESC="BCI-HER2 HE-only baseline"

    ;;

raw_conch)

    RUN_NAME="bci_her2_rawconch_resize512_noaug_epsilon_512_bs16_ep${EPOCHS}_seed${SEED}"

    DESC="BCI-HER2 Raw CONCH conditioned model"

    EXTRA_ARGS+=(
        --st_embedding_dir "$RAW_CONCH_EMBEDDINGS_TRAIN"
        --st_embedding_dim 512
        --st_condition_drop_prob 0.0
    )

    ;;

staware_ours)

    RUN_NAME="bci_her2_staware_resize512_noaug_epsilon_512_bs16_ep${EPOCHS}_seed${SEED}"

    DESC="BCI-HER2 ST-aware conditioned model"

    EXTRA_ARGS+=(
        --st_embedding_dir "$STAWARE_EMBEDDINGS_TRAIN"
        --st_embedding_dim 512
        --st_condition_drop_prob 0.0
    )

    ;;

shuffled_staware)

    RUN_NAME="bci_her2_shuffled_staware_resize512_noaug_epsilon_512_bs16_ep${EPOCHS}_seed${SEED}"

    DESC="BCI-HER2 shuffled ST-aware conditioned model"

    EXTRA_ARGS+=(
        --st_embedding_dir "$STAWARE_EMBEDDINGS_TRAIN"
        --st_embedding_dim 512
        --st_condition_drop_prob 0.0
        --shuffle_st_embedding
    )

    ;;

*)

    echo "Unknown METHOD: $METHOD"
    exit 2

    ;;

esac

# Optional limits for short smoke tests.
if [[ -n "${MAX_TRAIN_SAMPLES:-}" ]]; then
    EXTRA_ARGS+=(--max_train_samples "$MAX_TRAIN_SAMPLES")
fi

if [[ -n "${MAX_TRAIN_STEPS:-}" ]]; then
    EXTRA_ARGS+=(--max_train_steps "$MAX_TRAIN_STEPS")
fi

OUTPUT_DIR="$OUT_ROOT/$RUN_NAME"

if [[ -e "$OUTPUT_DIR" ]]; then

    echo "ERROR: output already exists:"
    echo "$OUTPUT_DIR"
    echo "Change EXPERIMENT_TAG before rerun."

    exit 3

fi

mkdir -p "$OUT_ROOT"

GLOBAL_BATCH=$((NPROC * TRAIN_BS))

echo "============================================================"
echo "METHOD: $METHOD"
echo "SEED: $SEED"
echo "RUN_NAME: $RUN_NAME"
echo "OUTPUT_DIR: $OUTPUT_DIR"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "NPROC: $NPROC"
echo "TRAIN_BS: $TRAIN_BS"
echo "GLOBAL_BATCH: $GLOBAL_BATCH"
echo "EPOCHS: $EPOCHS"
echo "MAX_TRAIN_SAMPLES: ${MAX_TRAIN_SAMPLES:-none}"
echo "MAX_TRAIN_STEPS: ${MAX_TRAIN_STEPS:-none}"
echo "============================================================"

accelerate launch \
    --num_processes="$NPROC" \
    --num_machines=1 \
    --mixed_precision=bf16 \
    --dynamo_backend=no \
    "$PROJ/src/spaihc/stage2/train.py" \
    --project="spaihc_bci_her2" \
    --name="$RUN_NAME" \
    --description="$DESC" \
    --pretrained_model_name_or_path="$BASE_MODEL" \
    --data_set_dir="$DATA_ROOT" \
    --train_he_dir="$TRAIN_HE_DIR" \
    --train_ihc_dir="$TRAIN_IHC_DIR" \
    --output_dir="$OUTPUT_DIR" \
    --seed="$SEED" \
    --resolution=512 \
    --train_batch_size="$TRAIN_BS" \
    --gradient_accumulation_steps=1 \
    --num_train_epochs="$EPOCHS" \
    --learning_rate=1e-4 \
    --lr_scheduler="cosine" \
    --lr_warmup_steps=1000 \
    --prediction_type="epsilon" \
    --mixed_precision="bf16" \
    --translation_only \
    --disable_phikon \
    --skip_validation \
    --checkpointing_steps=50000 \
    --checkpoints_total_limit=1 \
    --dataloader_num_workers=0 \
    --num_samples_to_use="$NUM_SAMPLES_TO_USE" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$OUT_ROOT/${RUN_NAME}.log"
