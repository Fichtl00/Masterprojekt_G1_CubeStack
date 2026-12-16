#!/bin/bash
# Spiegelt das Masterprojekt-IsaacLab nach /workspace/mp im Container isaac-lab-base.
# --- Pfade (per Umgebungsvariable ueberschreibbar) ---
GROOT_ROOT=${GROOT_ROOT:-$HOME/Groot/Isaac-GR00T}
GROOT_OUTPUTS=${GROOT_OUTPUTS:-$HOME/Groot/outputs}
DATA_ROOT=${DATA_ROOT:-$HOME/IsaacLab/Datasets}
MP_ROOT=${MP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
CONDA_ENV=${CONDA_ENV:-$HOME/miniconda3/envs/unifolm-vla}
WORK_DIR=${WORK_DIR:-./work}; mkdir -p "$WORK_DIR"
set -e
MP=$MP_ROOT/Simulation/IsaacLab
docker exec isaac-lab-base bash -c "mkdir -p /workspace/mp/cam_calib && rm -rf /workspace/mp/scripts /workspace/mp/apps /workspace/mp/source/isaaclab_tasks"
if [ "$FULL" = 1 ] || ! docker exec isaac-lab-base test -d /workspace/mp/source/isaaclab_assets; then
  docker exec isaac-lab-base rm -rf /workspace/mp/source
  docker cp $MP/source isaac-lab-base:/workspace/mp/
else
  docker cp $MP/source/isaaclab_tasks isaac-lab-base:/workspace/mp/source/
fi
docker cp $MP/apps isaac-lab-base:/workspace/mp/
docker cp $MP/scripts isaac-lab-base:/workspace/mp/
[ -d "$1" ] && docker cp "$1/." isaac-lab-base:/workspace/mp/cam_calib/
echo synced
