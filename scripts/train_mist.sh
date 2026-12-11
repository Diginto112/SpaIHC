#!/usr/bin/env bash
set -euo pipefail

METHOD="${1:-}"
SEED="${2:-}"

if [ -z "$METHOD" ] || [ -z "$SEED" ]; then
  echo "Usage: bash scripts/train_mist.sh {baseline|raw_conch|staware_ours|shuffled_staware} SEED"
  exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJ=${SPAIHC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
DATA_ROOT=${DATA_ROOT:?Set DATA_ROOT to the prepared MIST HER2 dataset directory}
OUT_ROOT=${OUT_ROOT:-$PROJ/outputs/mist_her2_resize512_noaug}

TRAIN_HE_DIR=${TRAIN_HE_DIR:-$DATA_ROOT/trainA}
TRAIN_IHC_DIR=${TRAIN_IHC_DIR:-$DATA_ROOT/trainB}
BASE_MODEL=${BASE_MODEL:?Set BASE_MODEL to a local Diffusers Stable Diffusion v1.5 model directory}
RAW_CONCH_EMBEDDINGS_TRAIN=${RAW_CONCH_EMBEDDINGS_TRAIN:-$DATA_ROOT/raw_conch_embeddings_train}
STAWARE_EMBEDDINGS_TRAIN=${STAWARE_EMBEDDINGS_TRAIN:-$DATA_ROOT/st_embeddings_train}

NPROC=${NPROC:-4}
EPOCHS=${EPOCHS:-100}
TRAIN_BS=${TRAIN_BS:-4}
NUM_SAMPLES_TO_USE=${NUM_SAMPLES_TO_USE:-4642}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

source "$PROJ/scripts/env.sh"

export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PROJ/src:${PYTHONPATH:-}"

EXTRA_ARGS=()

case "$METHOD" in
  baseline)
    RUN_NAME=mist_her2_baseline_resize512_noaug_epsilon_512_bs16_ep${EPOCHS}_seed${SEED}
    DESC="MIST-HER2 HE-only baseline, resize512 aligned inputs, no augmentation"
    ;;

  raw_conch)
    RUN_NAME=mist_her2_rawconch_resize512_noaug_epsilon_512_bs16_ep${EPOCHS}_seed${SEED}
    DESC="MIST-HER2 raw CONCH embedding, resize512 aligned inputs, no augmentation"
    EXTRA_ARGS+=(--st_embedding_dir "$RAW_CONCH_EMBEDDINGS_TRAIN" --st_embedding_dim 512 --st_condition_drop_prob 0.0)
    ;;

  staware_ours)
    RUN_NAME=mist_her2_staware_resize512_noaug_epsilon_512_bs16_ep${EPOCHS}_seed${SEED}
    DESC="MIST-HER2 self-trained ST-aware embedding, resize512 aligned inputs, no augmentation"
    EXTRA_ARGS+=(--st_embedding_dir "$STAWARE_EMBEDDINGS_TRAIN" --st_embedding_dim 512 --st_condition_drop_prob 0.0)
    ;;

  shuffled_staware)
    RUN_NAME=mist_her2_shuffled_staware_resize512_noaug_epsilon_512_bs16_ep${EPOCHS}_seed${SEED}
    DESC="MIST-HER2 shuffled ST-aware embedding, resize512 aligned inputs, no augmentation"
    EXTRA_ARGS+=(--st_embedding_dir "$STAWARE_EMBEDDINGS_TRAIN" --st_embedding_dim 512 --st_condition_drop_prob 0.0 --shuffle_st_embedding)
    ;;

  *)
    echo "Unknown METHOD: $METHOD"
    echo "Allowed: baseline, raw_conch, staware_ours, shuffled_staware"
    exit 1
    ;;
esac

if [ "${MAX_TRAIN_SAMPLES:-}" != "" ]; then
  if grep -q "max_train_samples" "$PROJ/src/spaihc/stage2/train.py"; then
    EXTRA_ARGS+=(--max_train_samples "$MAX_TRAIN_SAMPLES")
  else
    echo "Warning: MAX_TRAIN_SAMPLES is set, but train.py does not support --max_train_samples. Ignoring it."
  fi
fi

OUTPUT_DIR="$OUT_ROOT/$RUN_NAME"

if [[ -e "$OUTPUT_DIR" ]]; then
  echo "ERROR: output already exists: $OUTPUT_DIR" >&2
  echo "Choose a new OUT_ROOT or remove nothing until the existing run is archived." >&2
  exit 3
fi

echo "============================================================"
echo "METHOD: $METHOD"
echo "RUN_NAME: $RUN_NAME"
echo "OUTPUT_DIR: $OUTPUT_DIR"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "NPROC: $NPROC"
echo "EPOCHS: $EPOCHS"
echo "TRAIN_BS: $TRAIN_BS"
echo "NUM_SAMPLES_TO_USE: $NUM_SAMPLES_TO_USE"
echo "MAX_TRAIN_SAMPLES: ${MAX_TRAIN_SAMPLES:-none}"
echo "============================================================"

mkdir -p "$OUT_ROOT"

accelerate launch \
  --num_processes="$NPROC" \
  --num_machines=1 \
  --mixed_precision=bf16 \
  --dynamo_backend=no \
  "$PROJ/src/spaihc/stage2/train.py" \
  --project="spaihc_mist_her2" \
  --name="$RUN_NAME" \
  --seed="$SEED" \
  --description="$DESC" \
  --pretrained_model_name_or_path="$BASE_MODEL" \
  --data_set_dir="$DATA_ROOT" \
  --train_he_dir="$TRAIN_HE_DIR" \
  --train_ihc_dir="$TRAIN_IHC_DIR" \
  --output_dir="$OUTPUT_DIR" \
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
  "${EXTRA_ARGS[@]}"
