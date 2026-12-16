#!/bin/bash
# Kette: X1c (Weitertraining +60k, frischer Warmup) -> Evals je 10k -> Prune -> X1h40 (Chunk 40, 30k) -> Evals je 10k
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
S=$WORK_DIR
G=$GROOT_ROOT; O=$GROOT_OUTPUTS
DS=$DATA_ROOT
HP=/workspace/mp/eval_results/data_diff/hand_poses.json
H4="--policy_fps 30 --action_horizon 4 --temporal_ensemble_m 0.01 --hand_poses_json $HP --contact_sensors --hand_mode latest --hand_resample hold"
PB="--diag_cube_friction 1.0 --diag_finger_friction 1.0 --diag_cube_mass 0.1"
log(){ echo "[$(date +%F' '%T)] $*" | tee -a $S/chain_x1c_h40.log; }

# Watcher: konvertiert fertige Checkpoints (trainer_state.json vorhanden + 90 s) in-place nach bf16
watch_bf16(){ local DIR=$1; while true; do
  for c in $DIR/checkpoint-*; do [ -d "$c" ] || continue; [ -f $c/BF16_CONVERTED ] && continue
    [ -f $c/trainer_state.json ] || continue; sleep 90; $G/.venv/bin/python $MP_ROOT/Training/run_scripts/ckpt_to_bf16.py $c >> $S/chain_x1c_h40.log 2>&1; done
  [ -f $DIR/../TRAIN_DONE ] && break; sleep 60; done; }

train(){ # name base cfg steps
  local NAME=$1 BASE=$2 CFG=$3 STEPS=$4
  mkdir -p $O/$NAME; rm -f $O/$NAME/TRAIN_DONE
  watch_bf16 $O/$NAME/$NAME & local W=$!
  log "TRAIN $NAME start (base=$BASE cfg=$CFG steps=$STEPS)"
  ( cd $G; source .venv/bin/activate; export CUDA_HOME=$CONDA_ENV
    NUM_GPUS=1 SAVE_STEPS=10000 MAX_STEPS=$STEPS USE_WANDB=0 GLOBAL_BATCH_SIZE=8 bash examples/finetune.sh --base-model-path $BASE --dataset-path $DS/lerobot_cubestack_x1 --embodiment-tag new_embodiment --modality-config-path $CFG --output-dir $O/$NAME --experiment-name $NAME --save-only-model -- --save_total_limit 10 > $O/finetune_$NAME.log 2>&1 )
  log "TRAIN $NAME exit $?"
  touch $O/$NAME/TRAIN_DONE; wait $W
  # Endmodell im Run-Root ist identisch mit dem letzten Checkpoint -> entfernen (Platz)
  rm -f $O/$NAME/$NAME/model-0000*-of-00003.safetensors
  log "$(df -h /home | tail -1)"
}

evalck(){ # name ckdir cfg tag
  local NAME=$1 CK=$2 CFG=$3
  cd $G; nohup .venv/bin/python gr00t/eval/run_gr00t_server.py --model-path $CK --embodiment-tag new_embodiment --modality-config-path $CFG --port 5555 > $S/groot_server_$NAME.log 2>&1 &
  local P=$!; sleep 120
  log "EVAL $NAME start ($CK)"
  EPS=10 STEPS=1200 DR=wide $MP_ROOT/eval_results/run_scripts/eval_v6.sh groot $NAME $H4 $PB | tee -a $S/chain_x1c_h40.log
  kill $P; sleep 15
}

C16=examples/CubeStack/cubestack_config_abs.py; C40=examples/CubeStack/cubestack_config_abs_h40.py
train cubestack_x1c $O/cubestack_x1/cubestack_x1/checkpoint-30000 $C16 60000
for k in 10000 20000 30000 40000 50000 60000; do evalck X1c_${k}_wide_B $O/cubestack_x1c/cubestack_x1c/checkpoint-$k $C16; done
log "X1C_EVALS_DONE"
train cubestack_x1h40 nvidia/GR00T-N1.7-3B $C40 30000
for k in 10000 20000 30000; do evalck X1h40_${k}_wide_B $O/cubestack_x1h40/cubestack_x1h40/checkpoint-$k $C40; done
log "CHAIN_DONE"
