#!/bin/bash
# Stability sweep: action-horizon x joint-velocity-limit, megamix checkpoint, hand_action_multiplier=1.2
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
UNIFOLM_OUTPUTS=${UNIFOLM_OUTPUTS:-$HOME/Groot/outputs_unifolm_vla}
UNIFOLM_ROOT=${UNIFOLM_ROOT:-$HOME/unifolm-vla/unifolm-vla}
UNIFOLM_VLM=${UNIFOLM_VLM:-$HOME/UnifoLM-VLM-Base}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
set -e

DEST=$MP_ROOT/eval_results/groot_cubestack/validation_v3_stability_sweep
mkdir -p "$DEST"

run_one() {
    NAME=$1
    HORIZON=$2
    VEL_SCALE=$3

    echo "=== RUN: $NAME (horizon=$HORIZON, vel_scale=$VEL_SCALE) ==="
    docker exec -e GROOT_VEL_LIMIT_SCALE="$VEL_SCALE" isaac-lab-base bash -c "cd /workspace/isaaclab && rm -rf __pycache__ scripts/tools/__pycache__ && ./isaaclab.sh -p scripts/tools/eval_cubestack_groot.py \
      --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2 \
      --device cuda --num_episodes 5 --max_steps 500 \
      --headless --enable_cameras --enable_pinocchio \
      --hand_action_multiplier 1.2 \
      --action_horizon $HORIZON \
      --save_video --video_dir /workspace/isaaclab/eval_videos_sweep_$NAME \
      --results_file /workspace/isaaclab/eval_results_sweep_$NAME.json \
      > /tmp/eval_sweep_$NAME.log 2>&1"

    mkdir -p "$DEST/$NAME"
    docker cp "isaac-lab-base:/workspace/isaaclab/eval_videos_sweep_$NAME/." "$DEST/$NAME/" 2>/dev/null || true
    docker cp "isaac-lab-base:/workspace/isaaclab/eval_results_sweep_$NAME.json" "$DEST/$NAME/results.json" 2>/dev/null || true

    cat > "$DEST/$NAME/README.md" << EOF
# Stability-Sweep: $NAME

## Settings
- Modell: megamix checkpoint-324000
- hand_action_multiplier: 1.2
- action_horizon: $HORIZON
- GROOT_VEL_LIMIT_SCALE: $VEL_SCALE (Anteil von 100 rad/s Standard-velocity_limit fuer Arm+Hand-Actuators)
- Arm-Actuator Stiffness/Damping: 100.0 / 0.3 (unveraendert)
- Env: Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2, nur cam_left_high, 5 Episoden, max 500 Steps

## Ergebnis
$(python3 -c "import json; d=json.load(open('$DEST/$NAME/results.json')); print(f'{d[\"num_success\"]}/{d[\"num_episodes\"]} Erfolge, Episodenlaengen: ' + str([e['num_steps'] for e in d['episodes']]))" 2>/dev/null || echo "Ergebnis-Datei fehlt")
EOF
    echo "=== DONE: $NAME ==="
}

# Action-horizon sweep (vel_scale=1.0 baseline)
run_one "h16_v100" 16 1.0
run_one "h4_v100" 4 1.0
run_one "h8_v100" 8 1.0
run_one "h12_v100" 12 1.0

# Velocity sweep (horizon=16)
run_one "h16_v50" 16 0.5
run_one "h16_v25" 16 0.25
run_one "h16_v10" 16 0.1

echo "=== SWEEP COMPLETE ==="
