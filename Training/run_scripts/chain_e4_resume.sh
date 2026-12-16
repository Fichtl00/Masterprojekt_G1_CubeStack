#!/bin/bash
# Fortsetzung von chain_e4.sh nach Sitzungsende: wartet auf den laufenden Lauf E4_rec_A1 (im Container)
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
S=$WORK_DIR
while docker exec isaac-lab-base bash -c "ps -eo args | grep -q '[s]cripted_expert.*E4_rec_A1'"; do sleep 30; done
echo "E4_rec_A1 beendet"; grep SUMMARY $S/exp_E4_rec_A1.log
PB="--diag_cube_friction 1.0 --diag_finger_friction 1.0 --diag_cube_mass 0.1"
COMMON="--num_episodes 70 --speed_range 0.2 --dart_sigma 0.01"
FILES="/workspace/mp/exp/E4_rec_A1/expert.hdf5"
for i in 1 2 3 4; do
  [ $i -gt 1 ] && $MP_ROOT/Training/run_scripts/full_exp.sh E4_rec_A$i $COMMON --seed $((1000+i)) --hdf5_out /workspace/mp/exp/E4_rec_A$i/expert.hdf5
  $MP_ROOT/Training/run_scripts/full_exp.sh E4_rec_B$i $COMMON --seed $((2000+i)) $PB --hdf5_out /workspace/mp/exp/E4_rec_B$i/expert.hdf5
  [ $i -gt 1 ] && FILES="$FILES /workspace/mp/exp/E4_rec_A$i/expert.hdf5"
  FILES="$FILES /workspace/mp/exp/E4_rec_B$i/expert.hdf5"
done
$MP_ROOT/Training/run_scripts/to_lerobot.sh synth_expert_v1 /workspace/mp/exp/synth_expert_v1 $FILES
H=$MP_ROOT/Simulation/IsaacLab/scripts/tools
for f in replay_expert_hdf5.py cubestack_expert_lib.py; do docker cp $H/$f isaac-lab-base:/workspace/mp/scripts/tools/; done
docker exec isaac-lab-base mkdir -p /workspace/mp/exp/E4_gate
for i in 1 2 3 4; do
  $MP_ROOT/Training/run_scripts/replay.sh A$i /workspace/mp/exp/E4_rec_A$i/expert.hdf5 --max_episodes 25
  $MP_ROOT/Training/run_scripts/replay.sh B$i /workspace/mp/exp/E4_rec_B$i/expert.hdf5 --max_episodes 25 $PB
done
echo CHAIN_E4_RESUME_DONE
