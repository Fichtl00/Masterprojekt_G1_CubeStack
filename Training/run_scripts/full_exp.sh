#!/bin/bash
# full_exp.sh <ID> <extra args...> -> /workspace/mp/exp/<ID>/{grasp.json,logs/}
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
ID=$1; shift
S=$WORK_DIR
P=/workspace/mp/source
OUT=/workspace/mp/exp/$ID
docker exec isaac-lab-base mkdir -p $OUT
timeout 3600 docker exec -e CUBESTACK_ACTUATORS=teleop isaac-lab-base bash -c "cd /workspace/isaaclab && PYTHONPATH=$P/isaaclab:$P/isaaclab_assets:$P/isaaclab_tasks:$P/isaaclab_mimic:$P/isaaclab_rl:$P/isaaclab_contrib ./isaaclab.sh -p /workspace/mp/scripts/tools/cubestack_scripted_expert.py \
 --grasp_rel /workspace/mp/exp/grasp_rel.npy --urdf /workspace/mp/exp/g1_29dof_with_hand_only_kinematics.urdf \
 --results_file $OUT/expert.json --log_dir $OUT/logs --enable_pinocchio --headless $*" > $S/exp_$ID.log 2>&1
echo "$ID exit $?"; grep "SUMMARY" $S/exp_$ID.log
