#!/usr/bin/env bash

# SpaIHC / SpaIHC downstream runtime environment.
# This script assumes that the correct conda environment has already been activated:
#   activate an environment with the required packages installed

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PROJ="${SPAIHC_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
export PYTHONPATH=$PROJ/src:${PYTHONPATH:-}

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}

# Optional cache locations. Keep them stable if the models are already cached.
export HF_HOME=${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$HF_HOME/transformers}
