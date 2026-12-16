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
while ps -eo args | grep -q "[c]hain_e4_resume.sh"; do sleep 60; done
# Reserve: bis >= 500 erfolgreiche Episoden im Datensatz (A/B abwechselnd, je 70), an synth_expert_v1 anhaengen
PB0="--diag_cube_friction 1.0 --diag_finger_friction 1.0 --diag_cube_mass 0.1"
EXTRA=""
for i in 5 6 7 8; do
  N=$(docker exec isaac-lab-base /workspace/isaaclab/_isaac_sim/python.sh -c "import json;print(json.load(open('/workspace/mp/exp/synth_expert_v1/meta/info.json'))['total_episodes'])" 2>/dev/null | tail -1)
  echo "synth_expert_v1: $N Episoden"
  [ "${N:-0}" -ge 500 ] && break
  if [ $((i % 2)) -eq 1 ]; then P=A; X=""; else P=B; X="$PB0"; fi
  $MP_ROOT/Training/run_scripts/full_exp.sh E4_rec_$P$i --num_episodes 70 --speed_range 0.2 --dart_sigma 0.01 --seed $((3000+i)) $X --hdf5_out /workspace/mp/exp/E4_rec_$P$i/expert.hdf5
  $MP_ROOT/Training/run_scripts/to_lerobot.sh synth_expert_v1_add$i /workspace/mp/exp/synth_expert_v1 /workspace/mp/exp/E4_rec_$P$i/expert.hdf5
  EXTRA="$EXTRA $P$i"
done
mkdir -p $R
docker cp isaac-lab-base:/workspace/mp/exp/E4_gate/. $R/
for r in A1 A2 A3 A4 B1 B2 B3 B4 $EXTRA; do
  mkdir -p $R/runs/E4_rec_$r; docker cp isaac-lab-base:/workspace/mp/exp/E4_rec_$r/expert.json $R/runs/E4_rec_$r/; docker cp isaac-lab-base:/workspace/mp/exp/E4_rec_$r/logs $R/runs/E4_rec_$r/
done
$PY $TOOLS/e4_gate_closure.py --runs $R/runs/E4_rec_* --out $R/closure.json
[ -d $DS/synth_expert_v1 ] || docker cp isaac-lab-base:/workspace/mp/exp/synth_expert_v1 $DS/synth_expert_v1
cp $DS/synth_expert_v1/meta/info.json $R/synth_expert_v1_info.json
(cd $GROOT_ROOT && .venv/bin/python gr00t/data/stats.py --dataset-path $DS/synth_expert_v1 --embodiment-tag NEW_EMBODIMENT --modality-config-path examples/CubeStack/cubestack_config_rel.py > $S/stats_synth_expert_v1.log 2>&1)
$PY $TOOLS/cubestack_data_diff.py --dataset $DS/lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold --synth_dataset $DS/synth_expert_v1 --out $R/data_diff > $S/data_diff_e4.log 2>&1
if ! $PY $MP_ROOT/Training/run_scripts/x1_gate_check.py > $R/gate.json; then echo "GATE_E4_FAILED"; cat $R/gate.json; exit 1; fi
echo "GATE_E4_PASSED"; cat $R/gate.json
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
