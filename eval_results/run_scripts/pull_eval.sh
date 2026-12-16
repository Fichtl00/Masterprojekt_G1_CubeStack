#!/bin/bash
# pull_eval.sh <NAME>: Eval-Ordner aus Container holen, Videos nach H.264, Erfolgsvideos markieren
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
S=$WORK_DIR; n=$1
D=$MP_ROOT/eval_results/experiments/$n; T=$S/tmp_$n; rm -rf $T
docker cp isaac-lab-base:/workspace/mp/eval_v5/$n $T || exit 1; mkdir -p $D/logs
for f in $T/episode_*_grid.mp4; do ffmpeg -loglevel error -y -i $f -c:v libx264 -pix_fmt yuv420p -movflags +faststart $D/$(basename $f); done
cp $T/results.json $D/; cp -r $T/episode_logs/* $D/logs/ 2>/dev/null; cp $S/eval_v6_$n.log $D/logs/ 2>/dev/null; rm -rf $T
python3 -c "
import json,shutil;d=json.load(open('$D/results.json'))
for e in d['episodes']:
    if e.get('success'): i=e['episode']; print('ERFOLG ep',i,e.get('num_steps'))
"
