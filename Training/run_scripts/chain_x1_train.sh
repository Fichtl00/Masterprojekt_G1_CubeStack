#!/bin/bash
# Gate E4 pruefen -> Run X1 (vorab freigegeben) -> Evals a/b/c. Strikt sequentiell auf der GPU.
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
S=$WORK_DIR
R=$S/res/e4gate
H=$MP_ROOT
DS=$DATA_ROOT
TOOLS=$H/Simulation/IsaacLab/scripts/tools
PY=$CONDA_ENV/bin/python
echo "GATE_E4_PASSED (Nutzerentscheid 15.12.: Replay ausgefuehrte Aktionen A 96 %, B 99 %)"
df -h / | tail -1
$PY $TOOLS/merge_lerobot_datasets.py --out $DS/lerobot_cubestack_x1 --gr00t_dir $GROOT_ROOT --sources $DS/synth_expert_v1 "$DS/lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold:stack three block" > $S/merge_x1.log 2>&1 || { echo MERGE_FAILED; exit 1; }
tail -2 $S/merge_x1.log | grep -v Loading
FREE=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); echo "frei: ${FREE} GB"
[ $FREE -ge 80 ] || { echo "DISK_BELOW_80GB"; exit 1; }
STEPS=$($PY -c "import json;i=json.load(open('$DS/lerobot_cubestack_x1/meta/info.json'));print(min(30000,int(4*i['total_frames']/8)))")
echo "X1 Schritte: $STEPS"
cd $GROOT_ROOT; source .venv/bin/activate; export CUDA_HOME=$CONDA_ENV
NUM_GPUS=1 SAVE_STEPS=2500 MAX_STEPS=$STEPS USE_WANDB=0 GLOBAL_BATCH_SIZE=8 bash examples/finetune.sh   --base-model-path nvidia/GR00T-N1.7-3B --dataset-path $DS/lerobot_cubestack_x1 --embodiment-tag new_embodiment   --modality-config-path examples/CubeStack/cubestack_config_abs.py --output-dir $GROOT_OUTPUTS/cubestack_x1   --experiment-name cubestack_x1 --save-only-model -- --save_total_limit 2 > $GROOT_OUTPUTS/finetune_cubestack_x1.log 2>&1
echo "TRAIN_X1 exit $?"
deactivate
CK=$GROOT_OUTPUTS/cubestack_x1/cubestack_x1/checkpoint-$STEPS
ls $CK > /dev/null || { echo "NO_X1_CKPT"; exit 1; }
HP=/workspace/mp/eval_results/data_diff/hand_poses.json
H4="--policy_fps 30 --action_horizon 4 --temporal_ensemble_m 0.01 --hand_poses_json $HP --contact_sensors --hand_mode latest --hand_resample hold"
PB="--diag_cube_friction 1.0 --diag_finger_friction 1.0 --diag_cube_mass 0.1"
for f in eval_cubestack_groot.py cubestack_phase_metrics.py cubestack_chunk_executor.py; do docker cp $TOOLS/$f isaac-lab-base:/workspace/mp/scripts/tools/; done
serve() { cd $GROOT_ROOT; nohup .venv/bin/python gr00t/eval/run_gr00t_server.py --model-path $1 --embodiment-tag new_embodiment --modality-config-path examples/CubeStack/cubestack_config_abs.py --port 5555 > $S/groot_server_$2.log 2>&1 & echo $! > $S/groot_server_$2.pid; sleep 120; }
export EPS=10 STEPS=600
serve $CK x1
DR=wide $MP_ROOT/eval_results/run_scripts/eval_v6.sh groot X1_wide_A $H4
DR=wide $MP_ROOT/eval_results/run_scripts/eval_v6.sh groot X1_wide_B $H4 $PB
DR=default $MP_ROOT/eval_results/run_scripts/eval_v6.sh groot X1_old_A $H4
kill $(cat $S/groot_server_x1.pid); sleep 20
serve $GROOT_OUTPUTS/cubestack_cotrain_v2hold_run0b/cubestack_cotrain_v2hold_run0b/checkpoint-6000 run0b
DR=wide $MP_ROOT/eval_results/run_scripts/eval_v6.sh groot X1ref_run0b_wide_A $H4
kill $(cat $S/groot_server_run0b.pid); sleep 10
echo CHAIN_X1_DONE
