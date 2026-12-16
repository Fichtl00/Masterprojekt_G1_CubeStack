# 24. Projekt in Zahlen

Stand: 16.12.2026, 00:15 (Expert-Mix 90k (X1c) nachgetragen, X1h40/X1c2 laufen bzw. geplant). Alle Werte erzeugt mit
`Belege/_scripts/F_24_zahlen.py`; Rohdaten in den CSV-Dateien dieses Ordners. `scratchpad/` =
`$WORK_LOGS/` (Sicherung der Arbeitslogs, nicht im Repo).
Läufe anderer Projekte sind nicht enthalten.

## Folientext (Vorschlag)

| Kennzahl | Wert | Quelle |
|---|---|---|
| Trainingsläufe | **15** (GR00T N1.7: 12, UnifoLM-VLA: 3); dazu geplant Expert-Mix Chunk-40 (X1h40), Expert-Mix bis 150k (X1c2) | `F24_trainingslaeufe.csv` |
| GPU-Stunden Training, 1× L40S | **56,6 h** (GR00T 54,5 h, davon Multitask-Megamix 38,2 h; UnifoLM 2,1 h) | `Groot/outputs/finetune_*.log` (`train_runtime`), TensorBoard |
| GPU-Stunden Training, 4× A100 (KISSKI) | **78,6 GPU-h** (2 Läufe à 9,8–9,9 h Wandzeit × 4 GPUs) | TensorBoard-Events der HF-Repos `Fichtl00/Unifolm-VLA_{real,mix}` |
| GPU-Stunden Eval | **≥ 12,2 h** reine Episodenlaufzeit (Closed Loop); ohne Start/Server, Replays, Experte, Open Loop | `F24_closed_loop_episoden.csv` |
| Trainingsdaten | 301 reale Episoden (281.196 Frames), 16 Teleop-Demos, 541 Experten-Episoden (285.329 Frames), Multitask-Megamix 3.168 Episoden (2.592.840 Frames) | `F24_datensaetze.csv` |
| Ausgewertete Closed-Loop-Episoden | **441** (222 bis Okt. + 219 ab 13.12.), davon **4 Erfolge** (Expert-Mix 60k, 40k, 50k, 60k je 1/10) | `F24_closed_loop_episoden.csv` |
| … davon mit korrektem Reset | 59 (X1_short2, X1_s20, Expert-Mix 40k–80k) | E21 |
| Replays und Experten-Tests (kein Modell) | 432 Teleop-Replays, 400 Experten-Replays, 346 Experten-Episoden Gesamtaufgabe, 712 Einzelgriff-Versuche; Aufnahme E4: 560 Episoden, 541 erfolgreich | `F24_replay_experte_episoden.csv`; `Dokumentation/Training/experiments.md` (E4_rec) |

## Trainingsläufe

| Lauf | Modell | Datum | Daten | Schritte | Hardware | Laufzeit | GPU-h | Checkpoint lokal |
|---|---|---|---|---|---|---|---|---|
| UnifoLM nur Action-Head | UnifoLM-VLA | 15.08. | 301 Real | 24.000 (Abbruch) | 1× L40S | 2,05 h | 2,05 | vorhanden |
| UnifoLM real | UnifoLM-VLA | 09.–10.09. | 301 Real | 30.000 | 4× A100 | 9,86 h | 39,43 | HF |
| synth-abs | GR00T N1.7 | 15.09. | 16 Synth | 3.000 | 1× L40S | 0,41 h | 0,41 | gelöscht |
| synth-rel | GR00T N1.7 | 15.09. | 16 Synth | 3.000 | 1× L40S | 0,41 h | 0,41 | gelöscht |
| cotrain-abs | GR00T N1.7 | 15.09. | 16 Synth + 50 Real | 6.000 | 1× L40S | 0,74 h | 0,74 | gelöscht |
| cotrain-rel | GR00T N1.7 | 15.09. | 16 Synth + 50 Real | 6.000 | 1× L40S | 0,74 h | 0,74 | gelöscht |
| UnifoLM mix | UnifoLM-VLA | 18.09. | 301 Real + 16 Synth | 30.000 | 4× A100 | 9,80 h | 39,19 | HF |
| megamix_val1h (Testlauf) | GR00T N1.7 | 09.10. | Multitask-Megamix | nicht dokumentiert | 1× L40S | 0,98 h | 0,98 | vorhanden |
| Multitask-Megamix | GR00T N1.7 | 09.–11.10. | Multitask-Megamix | 324.000 | 1× L40S | 38,22 h | 38,22 | vorhanden |
| Synth-abs Hand-Kommandos (S1) | GR00T N1.7 | 13.12. | 16 Synth, korrigiert | 3.000 | 1× L40S | 0,37 h | 0,37 | vorhanden |
| Co-Training Hand-Kommandos (Run 0) | GR00T N1.7 | 13.12. | 16 Synth + 50 Real | 6.000 | 1× L40S | 0,75 h | 0,75 | vorhanden |
| Co-Training Hand-Hold (Run 0b) | GR00T N1.7 | 14.12. | v2hold | 6.000 | 1× L40S | 0,75 h | 0,75 | vorhanden |
| Co-Training Hand-Hold Synth×3 (Run 0c) | GR00T N1.7 | 14.12. | v2hold, Synth ×3 | 6.000 | 1× L40S | 0,76 h | 0,76 | vorhanden |
| Expert-Mix 30k (X1) | GR00T N1.7 | 15.12. | 541 Experte + 50 Real | 30.000 | 1× L40S | 3,50 h | 3,50 | vorhanden |
| Expert-Mix bis 90k | GR00T N1.7 | 15.12. | wie Expert-Mix 30k | +60.000 | 1× L40S | 6,90 h | 6,90 | vorhanden |

Quellen je Zeile in `F24_trainingslaeufe.csv` (Spalte `quelle`). Anmerkungen:

- **Gelöscht** heißt: Ausgabeordner in `Groot/outputs/` nicht mehr vorhanden (Nutzerentscheid), Log und HF-Modell
  bestehen weiter (`Fichtl00/GR00T-N1.7-CubeStack-{synth,cotrain}-{abs,rel}`).
- `megamix_val1h` ist ein ~1-h-Testlauf vor dem vollen Multitask-Megamix (Log `Groot/outputs/finetune_megamix_val1h.log`);
  Zweck in der Doku: **nicht dokumentiert**. Ohne ihn: 14 Läufe.
- UnifoLM nur Action-Head: TensorBoard läuft bis Schritt 26.000, verwertbar sind Checkpoints bis 24.000
  (`Dokumentation/Training/unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md` §6). Ein früherer Startversuch
  (Absturz bei Schritt 0, ebenfalls 15.08.) ist nicht mitgezählt.
- KISSKI-Testläufe vor dem ersten vollen Lauf (Commit „Document current KISSKI test-run status“, 06.09.):
  Laufzeit **nicht dokumentiert**, nicht eingerechnet.
- „4 alte Groot-Runs gelöscht“ (`unifolm_vla_scratch_finetuning_…md`, Abschnitt Speicherplatz, Aug.) betrifft Läufe vor
  dem CubeStack-GR00T-Strang; Zuordnung **nicht dokumentiert**, nicht gezählt.

## GPU-Stunden

| Posten | Wert | Herleitung / Quelle |
|---|---|---|
| Training L40S, GR00T | 54,5 h | Summe `train_runtime` der 12 GR00T-Logs |
| Training L40S, UnifoLM | 2,1 h | TensorBoard-Spanne `g1_dex3_blockstacking_scratch` |
| Training A100 (KISSKI) | 78,6 GPU-h (19,7 h Wandzeit) | 4 × TensorBoard-Spanne `Unifolm-VLA_real` (9,86 h) und `_mix` (9,80 h) |
| Closed-Loop-Evals | ≥ 12,2 h | Summe `duration_s` (bzw. `mean_wall_seconds × episodes` aus `matrix.csv`) |
| Replays, Experten-Aufnahme, Open-Loop-Evals, Server-/Isaac-Start | **nicht dokumentiert** | keine Laufzeiten gespeichert |
| Noch geplant (16.12.) | ca. 3,5 h (Expert-Mix Chunk-40) + 7 h (Expert-Mix bis 150k) Training, ca. 7 h Evals und Open Loop | F26 |

## Trainingsdaten

| Datensatz | Verwendung | Episoden | Frames | fps |
|---|---|---|---|---|
| `G1_Dex3_BlockStacking_Dataset_v21` | Real (Unitree), Quelle aller 50 Real-Episoden | 301 | 281.196 | 30 |
| `lerobot_cubestack_groot_abs` | 16 Teleop-Demos (Sept.) | 16 | 5.325 | 50 |
| `lerobot_cubestack_groot_cotrain` | 16 Synth + 50 Real (Sept.) | 66 | 54.629 | 50 (gemischt, siehe E23 Nr. 14) |
| `lerobot_groot_megamix` | 13 Unitree-Datensätze + 16 Synth | 3.168 | 2.592.840 | 50 (gemischt) |
| `lerobot_cubestack_groot_abs_handcmd_30hz` | Synth-abs Hand-Kommandos | 16 | 3.195 | 30 |
| `lerobot_cubestack_groot_cotrain_handcmd_30hz` | Co-Training Hand-Kommandos | 66 | 52.499 | 30 |
| `…_v2hold` | Co-Training Hand-Hold | 66 | 52.499 | 30 |
| `…_v2hold_synthx3` | Co-Training Hand-Hold Synth×3 | 98 | 58.889 | 30 |
| `synth_expert_v1` | Skript-Experte (HF `Fichtl00/Cube_Stacking_synth_expert_v1`) | 541 | 285.329 | 30 |
| `lerobot_cubestack_x1` | Expert-Mix 30k, Expert-Mix bis 90k, Expert-Mix Chunk-40 | 591 | 334.633 | 30 |

Quelle: `IsaacLab/Datasets/<Name>/meta/info.json`. Eigene Daten insgesamt: 16 Teleop-Demos + 541 Experten-Episoden.

## Closed-Loop-Episoden (Modell-Evals)

| Gruppe | Läufe | Episoden | Erfolge | Reset korrekt | Quelle |
|---|---|---|---|---|---|
| Sept./Okt. 2026 (Bericht 0/222; GR00T 170, UnifoLM 52) | 45 | 222 | 0 | nein (wahrscheinlich) | `eval_results/metrics/results/report.md`, `matrix.csv` |
| 13.12. Multitask-Megamix `validation_v5_executor` | 5 | 25 | 0 | nein (wahrscheinlich) | `eval_results/groot_cubestack/validation_v5_executor/*/results.json` |
| 13.–15.12. experiments vor Reset-Fix (Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3), X1_short) | 14 | 125 | 0 | nein | `eval_results/experiments/*/results.json` |
| 15./16.12. experiments mit `hard_reset` (X1_short2, Expert-Mix 40k–90k) | 7 | 63 | 4 | ja | `eval_results/experiments/*/results.json` |
| 15.12. X1_s20 (abgebrochen, kein `results.json`) | 1 | 6 | 0 | ja | `scratchpad/eval_v6_X1_s20_wide_B.log` |
| **Summe** | **72** | **441** | **4** | | `F24_closed_loop_episoden.csv` |

Die 222 zählen identische Dateien einmal (46 Dateien, 45 verschiedene). Expert-Mix 90k ist enthalten; Expert-Mix Chunk-40 (30) und Expert-Mix bis 150k (60) kommen noch hinzu.

## Dateien

- `F24_trainingslaeufe.csv`, `F24_closed_loop_episoden.csv`, `F24_replay_experte_episoden.csv`, `F24_datensaetze.csv`
- Skript: `Belege/_scripts/F_24_zahlen.py`
