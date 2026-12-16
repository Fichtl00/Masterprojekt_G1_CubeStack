#!/bin/bash
# to_lerobot.sh <logname> <out_dir> <in.hdf5...>
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
S=$WORK_DIR
P=/workspace/mp/source
NAME=$1; OUT=$2; shift 2
timeout 86400 docker exec -e CUBESTACK_ACTUATORS=teleop isaac-lab-base bash -c "cd /workspace/isaaclab && PYTHONPATH=$P/isaaclab:$P/isaaclab_assets:$P/isaaclab_tasks:$P/isaaclab_mimic:$P/isaaclab_rl:$P/isaaclab_contrib ./isaaclab.sh -p /workspace/mp/scripts/tools/expert_hdf5_to_lerobot.py --input_files $* --output_dir $OUT --enable_pinocchio --enable_cameras --headless" > $S/tl_$NAME.log 2>&1
echo "to_lerobot $NAME exit $?"; grep -E "done:|Traceback|Error" $S/tl_$NAME.log | tail -3
