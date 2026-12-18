#!/bin/bash
# Compare all 6 Unifolm-VLA_mix checkpoints at a single fixed setting
# (d10_h4_v025_s10: arm damping 1.0, action horizon 4, joint velocity scale 0.25, no smoothing),
# closed-loop, JointSpaceV2 env, head camera only.
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
UNIFOLM_OUTPUTS=${UNIFOLM_OUTPUTS:-$HOME/Groot/outputs_unifolm_vla}
UNIFOLM_ROOT=${UNIFOLM_ROOT:-$HOME/unifolm-vla/unifolm-vla}
UNIFOLM_VLM=${UNIFOLM_VLM:-$HOME/UnifoLM-VLM-Base}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
set -e
source "$(dirname "$CONDA_ENV")/../etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

DEST=$MP_ROOT/eval_results/unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10
mkdir -p "$DEST"

DAMPING=1.0
HORIZON=4
VEL_SCALE=0.25
SMOOTH=1.0

run_one() {
    NAME=$1
    CKPT_PATH=$2
    UNNORM_KEY=$3

    echo "=== RUN: $NAME ==="
    pkill -f run_real_eval_server.py 2>/dev/null || true
    sleep 3

    cd $UNIFOLM_ROOT
    nohup python deployment/model_server/run_real_eval_server.py \
        --ckpt_path "$CKPT_PATH" \
        --vlm_pretrained_path $UNIFOLM_VLM \
        --unnorm_key "$UNNORM_KEY" \
        --host 0.0.0.0 --port 8777 \
        > $WORK_DIR/server_unifolm_mix_sweep_$NAME.log 2>&1 &
    disown

    echo "  waiting for server..."
    until grep -qE "Uvicorn running|Error|Traceback" $WORK_DIR/server_unifolm_mix_sweep_$NAME.log 2>/dev/null; do
        sleep 10
    done
    if ! grep -q "Uvicorn running" $WORK_DIR/server_unifolm_mix_sweep_$NAME.log; then
        echo "  SERVER FAILED for $NAME, skipping"
        return
    fi
    sleep 5

    docker exec -e GROOT_ARM_DAMPING="$DAMPING" -e GROOT_VEL_LIMIT_SCALE="$VEL_SCALE" isaac-lab-base bash -c "cd /workspace/isaaclab && rm -rf __pycache__ scripts/tools/__pycache__ && ./isaaclab.sh -p scripts/tools/eval_cubestack_unifolm_vla.py \
      --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2 \
      --device cuda --num_episodes 5 --max_steps 500 \
      --headless --enable_cameras --enable_pinocchio \
      --server_port 8777 \
      --action_horizon $HORIZON \
      --action_smoothing_alpha $SMOOTH \
      --save_video --video_dir /workspace/isaaclab/eval_videos_unifolm_mix_$NAME \
      --results_file /workspace/isaaclab/eval_results_unifolm_mix_$NAME.json \
      > /tmp/eval_unifolm_mix_$NAME.log 2>&1"

    mkdir -p "$DEST/$NAME"
    docker cp "isaac-lab-base:/workspace/isaaclab/eval_videos_unifolm_mix_$NAME/." "$DEST/$NAME/" 2>/dev/null || true
    docker cp "isaac-lab-base:/workspace/isaaclab/eval_results_unifolm_mix_$NAME.json" "$DEST/$NAME/results.json" 2>/dev/null || true

    cat > "$DEST/$NAME/README.md" << EOF
# Unifolm-VLA_mix Checkpoint-Vergleich: $NAME

## Settings
- Checkpoint: $CKPT_PATH
- unnorm_key: $UNNORM_KEY
- Arm-Actuator Damping: $DAMPING (Stiffness fix 100.0)
- action_horizon: $HORIZON
- GROOT_VEL_LIMIT_SCALE: $VEL_SCALE
- action_smoothing_alpha: $SMOOTH
- Env: Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2, nur cam_left_high, 5 Episoden, max 500 Steps

## Ergebnis
$(python3 -c "import json; d=json.load(open('$DEST/$NAME/results.json')); print(f'{d[\"num_success\"]}/{d[\"num_episodes\"]} Erfolge, Episodenlaengen: ' + str([e['num_steps'] for e in d['episodes']]))" 2>/dev/null || echo "Ergebnis-Datei fehlt")
EOF
    echo "=== DONE: $NAME ==="
}

run_one "final" "$UNIFOLM_OUTPUTS/unifolm_vla_mix/final_model/pytorch_model.pt" "g1_dex3_blockstacking_synth"
run_one "steps_2000" "$UNIFOLM_OUTPUTS/unifolm_vla_mix_checkpoints/steps_2000/checkpoints/steps_2000_pytorch_model.pt" "g1_dex3_blockstacking_synth"
run_one "steps_8000" "$UNIFOLM_OUTPUTS/unifolm_vla_mix_checkpoints/steps_8000/checkpoints/steps_8000_pytorch_model.pt" "g1_dex3_blockstacking_synth"
run_one "steps_14000" "$UNIFOLM_OUTPUTS/unifolm_vla_mix_checkpoints/steps_14000/checkpoints/steps_14000_pytorch_model.pt" "g1_dex3_blockstacking_synth"
run_one "steps_20000" "$UNIFOLM_OUTPUTS/unifolm_vla_mix_checkpoints/steps_20000/checkpoints/steps_20000_pytorch_model.pt" "g1_dex3_blockstacking_synth"
run_one "steps_26000" "$UNIFOLM_OUTPUTS/unifolm_vla_mix_checkpoints/steps_26000/checkpoints/steps_26000_pytorch_model.pt" "g1_dex3_blockstacking_synth"

echo "=== CHECKPOINT SWEEP COMPLETE ==="
