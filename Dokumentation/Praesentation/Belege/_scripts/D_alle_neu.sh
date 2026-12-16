#!/bin/bash
# Erzeugt alle Belege in D_Evaluation neu (nur Auswertung, keine GPU). Reihenfolge: D20 vor D16 (Reset-Messung).
set -e
PY=${PY:-python}
cd "$(dirname "$0")"
for s in D14_erfolgskriterium D15_teilmetrik_trichter D17_x1c_verlauf D18_openloop_heatmap D19_gittersuche D20_reset_jerk D16_laeufe_tabelle; do
  $PY $s.py
done
