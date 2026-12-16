#!/bin/bash
# Optional: LEAK_PATTERN (erweiterte Regex) fuer projektspezifische Begriffe, die nicht hochgeladen werden duerfen.
# HF-Upload der X1-Familie nach Fichtl00/GR00T-N1.7-CubeStack-X1 (Root = X1c2 ckpt-60000)
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
S=$WORK_DIR
O=$GROOT_OUTPUTS; ST=$O/_hf_stage_cubestack_x1; PY=$GROOT_ROOT/.venv/bin/python
REPO=Fichtl00/GR00T-N1.7-CubeStack-X1
log(){ echo "[$(date +%F' '%T)] $*" | tee -a $S/hf_push_x1.log; }
stage(){ # src dst
  local SRC=$1 DST=$2; rm -rf $DST; mkdir -p $DST/experiment_cfg
  for f in $SRC/*; do b=$(basename $f)
    case $b in training_args.bin|wandb_config.json|BF16_CONVERTED|experiment_cfg) continue;; esac
    case $b in *.safetensors) ln $f $DST/$b;; *) cp $f $DST/$b;; esac; done
  cp $SRC/experiment_cfg/* $DST/experiment_cfg/
  find $DST -name '*.json' -o -name '*.yaml' | xargs sed -i -e "s#$DATA_ROOT#<DATA_ROOT>#g" -e "s#$GROOT_OUTPUTS#<OUTPUT_ROOT>#g" -e "s#$HOME#<HOME>#g"
}
push(){ log "UPLOAD start"; $PY - <<PY 2>&1 | grep -v "it/s\]" | tail -5 | tee -a $S/hf_push_x1.log
from huggingface_hub import HfApi
a=HfApi(); a.create_repo("$REPO", repo_type="model", exist_ok=True)
a.upload_large_folder(repo_id="$REPO", folder_path="$ST", repo_type="model", num_workers=8)
PY
log "UPLOAD done"; }
check(){ if grep -rIlE "${LEAK_PATTERN:-/home/}" $ST --exclude-dir=.cache; then log "LEAK gefunden, Abbruch"; exit 1; fi; }

# X1 ckpt-30000 ist noch fp32 -> bf16 (CPU)
C=$O/cubestack_x1/cubestack_x1/checkpoint-30000; [ -f $C/BF16_CONVERTED ] || $PY $MP_ROOT/Training/run_scripts/ckpt_to_bf16.py $C >> $S/hf_push_x1.log 2>&1
mkdir -p $ST/modality_configs; cp $GROOT_ROOT/examples/CubeStack/cubestack_config_abs{,_h40}.py $ST/modality_configs/
# Root = bestes Modell
TMP=$ST/_root; stage $O/cubestack_x1c2/cubestack_x1c2/checkpoint-60000 $TMP
for f in $TMP/*; do rm -rf $ST/$(basename $f); mv $f $ST/; done; rmdir $TMP
for r in x1:X1 x1c:X1c x1c2:X1c2 x1h40:X1h40; do src=${r%%:*}; dst=${r##*:}
  for c in $O/cubestack_$src/cubestack_$src/checkpoint-*; do stage $c $ST/checkpoints/$dst/$(basename $c); done; done
check; log "$(du -shL $ST | cut -f1) gestaged"; push

# X1h40c: nach Kettenende nachladen
while ! grep -q CHAIN_DONE $S/chain_x1h40c.log 2>/dev/null; do sleep 300; done
for c in $O/cubestack_x1h40c/cubestack_x1h40c/checkpoint-*; do stage $c $ST/checkpoints/X1h40c/$(basename $c); done
check; push; log "ALL_DONE"
