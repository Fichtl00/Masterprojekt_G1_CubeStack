#!/bin/bash
# eval_v6.sh (wie v5, plus DR=default|wide) <groot|unifolm> <name> <extra eval args...>
# Runs Masterprojekt eval script (synced to /workspace/mp) against an already running server.
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
KIND=$1; NAME=$2; shift 2
S=$WORK_DIR
P=/workspace/mp/source
if [ "$KIND" = groot ]; then SCRIPT=eval_cubestack_groot.py; else SCRIPT=eval_cubestack_unifolm_vla.py; fi
OUT=/workspace/mp/eval_v5/$NAME
docker exec isaac-lab-base mkdir -p $OUT
timeout 5400 docker exec -e CUBESTACK_ACTUATORS=${ACT:-teleop} -e CUBESTACK_CUBE_DR=${DR:-default} isaac-lab-base bash -c "cd /workspace/isaaclab && PYTHONPATH=$P/isaaclab:$P/isaaclab_assets:$P/isaaclab_tasks:$P/isaaclab_mimic:$P/isaaclab_rl:$P/isaaclab_contrib ./isaaclab.sh -p /workspace/mp/scripts/tools/$SCRIPT \
  --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2 --device cuda \
  --num_episodes ${EPS:-5} --max_steps ${STEPS:-1200} --headless --enable_cameras --enable_pinocchio \
  --save_video --video_dir $OUT --results_file $OUT/results.json $*" > $S/eval_v6_$NAME.log 2>&1
echo "$NAME exit $?"
docker exec isaac-lab-base /workspace/isaaclab/_isaac_sim/python.sh -c "import json;d=json.load(open('$OUT/results.json'));print('$NAME', d.get('num_success'),'/',d.get('num_episodes'), [ (e.get('num_steps'), round(e.get('reset_max_dev_rad',-1),3), round(e.get('arm_jerk_rms',-1),1)) for e in d['episodes']])" 2>&1 | tail -1
