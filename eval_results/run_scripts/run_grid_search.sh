#!/bin/bash
# 2^4 grid search: arm damping x action_horizon x velocity_limit_scale x action_smoothing_alpha
# megamix checkpoint, NO hand_action_multiplier (confirmed to cause fist-clenching regardless
# of horizon/speed -- see validation_v3_stability_sweep).
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
UNIFOLM_OUTPUTS=${UNIFOLM_OUTPUTS:-$HOME/Groot/outputs_unifolm_vla}
UNIFOLM_ROOT=${UNIFOLM_ROOT:-$HOME/unifolm-vla/unifolm-vla}
UNIFOLM_VLM=${UNIFOLM_VLM:-$HOME/UnifoLM-VLM-Base}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
set -e

DEST=$MP_ROOT/eval_results/groot_cubestack/validation_v4_grid_search
mkdir -p "$DEST"

run_one() {
    NAME=$1
    DAMPING=$2
    HORIZON=$3
    VEL_SCALE=$4
    SMOOTH_ALPHA=$5

    echo "=== RUN: $NAME (damping=$DAMPING, horizon=$HORIZON, vel_scale=$VEL_SCALE, smooth=$SMOOTH_ALPHA) ==="
    docker exec -e GROOT_ARM_DAMPING="$DAMPING" -e GROOT_VEL_LIMIT_SCALE="$VEL_SCALE" isaac-lab-base bash -c "cd /workspace/isaaclab && rm -rf __pycache__ scripts/tools/__pycache__ && ./isaaclab.sh -p scripts/tools/eval_cubestack_groot.py \
      --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2 \
      --device cuda --num_episodes 5 --max_steps 500 \
      --headless --enable_cameras --enable_pinocchio \
      --action_horizon $HORIZON \
      --action_smoothing_alpha $SMOOTH_ALPHA \
      --save_video --video_dir /workspace/isaaclab/eval_videos_grid_$NAME \
      --results_file /workspace/isaaclab/eval_results_grid_$NAME.json \
      > /tmp/eval_grid_$NAME.log 2>&1"

    mkdir -p "$DEST/$NAME"
    docker cp "isaac-lab-base:/workspace/isaaclab/eval_videos_grid_$NAME/." "$DEST/$NAME/" 2>/dev/null || true
    docker cp "isaac-lab-base:/workspace/isaaclab/eval_results_grid_$NAME.json" "$DEST/$NAME/results.json" 2>/dev/null || true

    cat > "$DEST/$NAME/README.md" << EOF
# Gittersuche: $NAME

## Settings
- Modell: megamix checkpoint-324000 (absolut trainiert)
- hand_action_multiplier: 1.0 (NICHT verwendet -- fuehrte unabhaengig von Horizon/Speed zu
  komplett geschlossener Faust, siehe validation_v3_stability_sweep)
- Arm-Actuator Damping: $DAMPING (Stiffness fix 100.0)
- action_horizon: $HORIZON
- GROOT_VEL_LIMIT_SCALE: $VEL_SCALE (Anteil von 100 rad/s Standard-velocity_limit)
- action_smoothing_alpha: $SMOOTH_ALPHA (1.0 = keine Glaettung)
- Env: Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2, nur cam_left_high, 5 Episoden, max 500 Steps

## Ergebnis
$(python3 -c "import json; d=json.load(open('$DEST/$NAME/results.json')); print(f'{d[\"num_success\"]}/{d[\"num_episodes\"]} Erfolge, Episodenlaengen: ' + str([e['num_steps'] for e in d['episodes']]))" 2>/dev/null || echo "Ergebnis-Datei fehlt")
EOF
    echo "=== DONE: $NAME ==="
}

# 2^4 = 16 combinations: d(amping) h(orizon) v(elocity) s(moothing)
for DAMPING in 1.0 20.0; do
  for HORIZON in 4 16; do
    for VEL in 1.0 0.25; do
      for SMOOTH in 1.0 0.3; do
        DNAME=$(echo $DAMPING | tr -d '.')
        HNAME=$HORIZON
        VNAME=$(echo $VEL | tr -d '.')
        SNAME=$(echo $SMOOTH | tr -d '.')
        NAME="d${DNAME}_h${HNAME}_v${VNAME}_s${SNAME}"
        run_one "$NAME" "$DAMPING" "$HORIZON" "$VEL" "$SMOOTH"
      done
    done
  done
done

echo "=== GRID SEARCH COMPLETE ==="
