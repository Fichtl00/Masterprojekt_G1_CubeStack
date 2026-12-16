#!/bin/bash
# replay.sh <name> <in.hdf5> <extra args>
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
S=$WORK_DIR
P=/workspace/mp/source
NAME=$1; IN=$2; shift 2
timeout 36000 docker exec -e CUBESTACK_ACTUATORS=teleop -e CUBESTACK_CUBE_DR=wide isaac-lab-base bash -c "cd /workspace/isaaclab && PYTHONPATH=$P/isaaclab:$P/isaaclab_assets:$P/isaaclab_tasks:$P/isaaclab_mimic:$P/isaaclab_rl:$P/isaaclab_contrib ./isaaclab.sh -p /workspace/mp/scripts/tools/replay_expert_hdf5.py --input_file $IN --results_file /workspace/mp/exp/E4_gate/replay_$NAME.json --enable_pinocchio --headless $*" > $S/rp_$NAME.log 2>&1
echo "replay $NAME exit $?"; grep -E "SUMMARY|Traceback|Error" $S/rp_$NAME.log | tail -3
