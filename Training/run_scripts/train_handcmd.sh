#!/bin/bash
# train_handcmd.sh <dataset_dir_name> <exp_name> <max_steps> [base_model]
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
set -e
cd $GROOT_ROOT
source .venv/bin/activate
export CUDA_HOME=$CONDA_ENV  # DeepSpeed-Import braucht nvcc
NUM_GPUS=1 SAVE_STEPS=500 MAX_STEPS=$3 USE_WANDB=0 GLOBAL_BATCH_SIZE=8 bash examples/finetune.sh \
  --base-model-path ${4:-nvidia/GR00T-N1.7-3B} \
  --dataset-path $DATA_ROOT/$1 \
  --embodiment-tag new_embodiment \
  --modality-config-path examples/CubeStack/cubestack_config_abs.py \
  --output-dir $GROOT_OUTPUTS/$2 \
  --experiment-name $2 --save-only-model > $GROOT_OUTPUTS/finetune_$2.log 2>&1
echo "train $2 done"
