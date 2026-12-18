# Evaluation: Ausführungsskripte

Mit diesen Skripten liefen die Closed- und Open-Loop-Evals der GR00T-Modelle. Sie sind Kopien der tatsächlich
ausgeführten Fassungen; geändert sind nur die Pfade (Variablen statt lokaler Pfade, siehe
[`Training/run_scripts/README.md`](../../Training/run_scripts/README.md)).
Die Zuordnung Ergebnisordner → Modell (Klarname) → Checkpoint steht in [`../RUNS_MANIFEST.md`](../RUNS_MANIFEST.md).

## Ablauf einer Closed-Loop-Eval

1. Isaac-Lab-Baum in den Container spiegeln: `bash mp_sync.sh` (Container `isaac-lab-base`, Ziel `/workspace/mp`).
2. Policy-Server starten (im Isaac-GR00T-Checkout):
   `python gr00t/eval/run_gr00t_server.py --model-path <checkpoint> --embodiment-tag new_embodiment --modality-config-path <config> --port 5555`
3. Eval starten, z. B. für das Abgabemodell Expert-Mix 150k (X1c2 ckpt-60000), Physik B, 10 Episoden à 40 s:

   ```bash
   HP=/workspace/mp/eval_results/data_diff/hand_poses.json
   EPS=10 STEPS=1200 DR=wide bash eval_v6.sh groot X1c2_60000_wide_B \
     --policy_fps 30 --action_horizon 4 --temporal_ensemble_m 0.01 --hand_poses_json $HP \
     --contact_sensors --hand_mode latest --hand_resample hold \
     --diag_cube_friction 1.0 --diag_finger_friction 1.0 --diag_cube_mass 0.1
   ```
4. Ergebnis abholen: `bash pull_eval.sh X1c2_60000_wide_B` → `eval_results/experiments/X1c2_60000_wide_B/`
   (`results.json`, Episoden-Logs, Videos nach H.264).

## Skripte

| Skript | Genutzt für (Klarname, Lauf-ID) | Inhalt |
|---|---|---|
| [`eval_v6.sh`](eval_v6.sh) | alle Evals ab 14.12., u. a. Expert-Mix 40k … 150k (X1c, X1c2), Expert-Mix Chunk-40 (X1h40, X1h40c) | `eval_cubestack_groot.py` im Container gegen einen laufenden Server; `DR=default\|wide` (Würfel-Streuung), `ACT` (Aktuatoren), `EPS`, `STEPS` |
| [`eval_v5.sh`](eval_v5.sh) | Co-Training Hand-Kommandos / Hand-Hold / Hand-Hold Synth×3 (Run 0, 0b, 0c), TE-Tests | wie `eval_v6.sh`, ohne `DR` |
| [`pull_eval.sh`](pull_eval.sh) | alle Ordner unter `eval_results/experiments/` ab 15.12. | holt den Eval-Ordner aus dem Container, kodiert Videos nach H.264, kopiert `results.json` und Logs |
| [`mp_sync.sh`](mp_sync.sh) | alle Evals | spiegelt `Simulation/IsaacLab/{source,scripts,apps}` nach `/workspace/mp` im Container (`FULL=1`: auch Assets) |
| [`openloop_all.sh`](openloop_all.sh) | `OL_all`: 15 Checkpoints (Expert-Mix, Co-Training, Multitask-Megamix 324k) × 3 Sets | `groot_open_loop_split.py` auf Expert-Trainingsdaten, gesehenen und ungesehenen Realdaten |
| [`run_stability_sweep.sh`](run_stability_sweep.sh) | Multitask-Megamix 324k: [`validation_v3_stability_sweep`](../groot_cubestack/validation_v3_stability_sweep) | Action-Horizon × Gelenk-Geschwindigkeitsgrenze, `hand_action_multiplier` 1,2 (vor dem Reset-Fix) |
| [`run_grid_search.sh`](run_grid_search.sh) | Multitask-Megamix 324k: [`validation_v4_grid_search`](../groot_cubestack/validation_v4_grid_search) | 2⁴-Gitter: Arm-Dämpfung × Horizon × Geschwindigkeitsgrenze × Glättung (vor dem Reset-Fix) |
| [`run_unifolm_mix_checkpoint_sweep.sh`](run_unifolm_mix_checkpoint_sweep.sh) | UnifoLM-VLA mix: [`checkpoint_comparison_d10_h4_v025_s10`](../unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10) | 6 Checkpoints bei fester Einstellung; startet den UnifoLM-Server je Checkpoint |
| [`make_manifest.py`](make_manifest.py) | `RUNS_MANIFEST.csv/.md` | erzeugt das Manifest aus den Ergebnisordnern und der Lauf-Tabelle; nach neuen Evals erneut ausführen |

Policy-Evals vor dem Reset-Fix (15.12.2026) sind ab Episode 2 verfälscht; das Manifest markiert sie mit `pre EVALFIX`.
