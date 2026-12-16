#!/bin/bash
# Run 0c (Regel 7: Kommando <= 0,6 -> Synth x3), dessen Eval, danach TE-Tests (Schritt 9, Run 0)
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
S=$WORK_DIR
# (urspruenglich: Warten auf das Ende der vorherigen Kette)
$MP_ROOT/Training/run_scripts/train_run0b.sh lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold_synthx3 cubestack_cotrain_v2hold_synthx3_run0c 6000
CK=$GROOT_OUTPUTS/cubestack_cotrain_v2hold_synthx3_run0c/cubestack_cotrain_v2hold_synthx3_run0c/checkpoint-6000
ls $CK >/dev/null || { echo "NO_CKPT"; exit 1; }
cd $GROOT_ROOT
nohup .venv/bin/python gr00t/eval/run_gr00t_server.py --model-path $CK --embodiment-tag new_embodiment --modality-config-path examples/CubeStack/cubestack_config_abs.py --port 5555 > $S/groot_server_run0c.log 2>&1 &
echo $! > $S/groot_server_run0c.pid
sleep 90
HP=/workspace/mp/eval_results/data_diff/hand_poses.json
export EPS=10 STEPS=1200
E2CFG="--policy_fps 30 --action_horizon 8 --temporal_ensemble_m 0.01 --hand_poses_json $HP --contact_sensors --hand_mode latest --hand_resample hold"
$MP_ROOT/eval_results/run_scripts/eval_v5.sh groot E2_run0c $E2CFG
$MP_ROOT/eval_results/run_scripts/eval_v5.sh groot O3v2_run0c $E2CFG --oracle_grasp
kill $(cat $S/groot_server_run0c.pid) 2>/dev/null; sleep 10; echo SERVER_STOPPED
.venv/bin/python $MP_ROOT/Simulation/IsaacLab/scripts/tools/groot_open_loop_split.py   --model-path $CK --dataset-path $DATA_ROOT/lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold   --traj-ids 0 3 5 9 13 16 25 35 45 60 --out $MP_ROOT/eval_results/experiments/O5_run0c_openloop   --hand-poses $MP_ROOT/eval_results/data_diff/hand_poses.json > $S/openloop_run0c.log 2>&1; echo "OPENLOOP exit $?"
# Schritt 9: TE-Tests mit Run 0 (wie E2r), auch bei Inferenz > 66 ms (nur Sim)
nohup .venv/bin/python gr00t/eval/run_gr00t_server.py --model-path $GROOT_OUTPUTS/cubestack_cotrain_handcmd_30hz/cubestack_cotrain_handcmd_30hz/checkpoint-6000 --embodiment-tag new_embodiment --modality-config-path examples/CubeStack/cubestack_config_abs.py --port 5555 > $S/groot_server_run0d.log 2>&1 &
echo $! > $S/groot_server_run0.pid
sleep 90
BASE="--policy_fps 30 --hand_poses_json $HP --contact_sensors --hand_mode latest --hand_resample hold"
EPS=2 $MP_ROOT/eval_results/run_scripts/eval_v5.sh groot E2r_timing --action_horizon 4 --temporal_ensemble_m 0.01 $BASE
$MP_ROOT/eval_results/run_scripts/eval_v5.sh groot TE_h2_m001 --action_horizon 2 --temporal_ensemble_m 0.01 $BASE
$MP_ROOT/eval_results/run_scripts/eval_v5.sh groot TE_h2_m01 --action_horizon 2 --temporal_ensemble_m 0.1 $BASE
kill $(cat $S/groot_server_run0.pid) 2>/dev/null; echo SERVER_STOPPED
echo CHAIN11_DONE
