#!/bin/bash
# Open-Loop aller GR00T-CubeStack-Checkpoints auf 3 Sets (je 5 Trajektorien):
#  expert      = lerobot_cubestack_x1 Ep. 0 100 200 300 400   (synth_expert_v1; Training fuer X1-Familie)
#  real_seen   = lerobot_cubestack_x1 Ep. 541 555 565 575 590 (= BlockStacking 0,14,24,34,49; in allen Cotrain-Runs + Megamix)
#  real_unseen = lerobot_groot_megamix Ep. 100 150 200 250 300 (= BlockStacking 84..284; nur Megamix hat sie gesehen)
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
S=$WORK_DIR
O=$GROOT_OUTPUTS; MP=$MP_ROOT; DS=$DATA_ROOT
OUT=$MP/eval_results/experiments/OL_all
while ps -eo args | grep -q "[b]ash .*chain_x1c_h40.sh"; do sleep 60; done
cd $GROOT_ROOT
ol(){ local NAME=$1 CK=$2 SET=$3 D=$4; shift 4
  [ -f $OUT/$NAME/$SET/open_loop.json ] && return
  echo "[$(date +%T)] OL $NAME $SET" >> $S/openloop_all.log
  .venv/bin/python $MP/Simulation/IsaacLab/scripts/tools/groot_open_loop_split.py --model-path $CK --dataset-path $D --traj-ids "$@" \
    --out $OUT/$NAME/$SET --hand-poses $MP/eval_results/data_diff/hand_poses.json --action-horizon 16 >> $S/openloop_all.log 2>&1
  echo "[$(date +%T)] OL $NAME $SET exit $?" >> $S/openloop_all.log; }
run(){ ol $1 $2 expert $DS/lerobot_cubestack_x1 0 100 200 300 400
       ol $1 $2 real_seen $DS/lerobot_cubestack_x1 541 555 565 575 590
       ol $1 $2 real_unseen $DS/lerobot_groot_megamix 100 150 200 250 300; }
run megamix_324000 $O/megamix_full/checkpoint-324000
run run0_6000  $O/cubestack_cotrain_handcmd_30hz/cubestack_cotrain_handcmd_30hz/checkpoint-6000
run run0b_6000 $O/cubestack_cotrain_v2hold_run0b/cubestack_cotrain_v2hold_run0b/checkpoint-6000
run run0c_6000 $O/cubestack_cotrain_v2hold_synthx3_run0c/cubestack_cotrain_v2hold_synthx3_run0c/checkpoint-6000
run x1_27500 $O/cubestack_x1/cubestack_x1/checkpoint-27500
run x1_30000 $O/cubestack_x1/cubestack_x1/checkpoint-30000
for k in 10000 20000 30000 40000 50000 60000; do run x1c_$k $O/cubestack_x1c/cubestack_x1c/checkpoint-$k; done
for k in 10000 20000 30000; do run x1h40_$k $O/cubestack_x1h40/cubestack_x1h40/checkpoint-$k; done
echo "OL_ALL_DONE" >> $S/openloop_all.log
