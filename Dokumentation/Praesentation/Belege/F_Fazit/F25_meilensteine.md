# 25. Meilensteine (August bis Dezember 2026)

Stand: 15.12.2026, 23:50. Erzeugt mit `Belege/_scripts/F_25_meilensteine.py`; Rohdaten `F25_meilensteine.csv`.
Uhrzeiten aus Log- bzw. Datei-Zeitstempeln, auf ca. 15 min gerundet; Tage ohne Uhrzeit aus git oder Doku.

![Meilensteine](F25_meilensteine.png)

| Datum | Phase | Meilenstein | Quelle |
|---|---|---|---|
| 14.08. | Daten | Real-Datensatz `G1_Dex3_BlockStacking` lokal (301 Episoden) | `IsaacLab/Datasets/G1_Dex3_BlockStacking_Dataset_v21` (Änderungsdatum) |
| 15.08. | Training | UnifoLM nur Action-Head, 1× L40S (~2 h) | TensorBoard `Groot/outputs_unifolm_vla/g1_dex3_blockstacking_scratch/` |
| 30.08.–06.09. | Infrastruktur | Git-Repo angelegt, KISSKI-Deployment (Container, SLURM) | git `200be24` … `5b94db1` |
| 09.–10.09. | Training | UnifoLM real, 4× A100 (9,9 h) | TensorBoard HF `Fichtl00/Unifolm-VLA_real` |
| 13.09. | Eval | Erster Closed-Loop-Lauf; Reset-Pose und Action-Offset behoben | git `8c12797`; `Dokumentation/Simulation/cube_stack_eval_env.md` |
| 15.09. | Training | GR00T N1.7 synth/cotrain × abs/rel (4 Läufe) | `Groot/outputs/finetune_cubestack_{abs,rel,cotrain_abs,cotrain_rel}.log` |
| 18.09. | Training | UnifoLM mix, 4× A100 (9,8 h) | TensorBoard HF `Fichtl00/Unifolm-VLA_mix` |
| 09.–11.10. | Training | GR00T Multitask-Megamix, 324.000 Schritte (38,2 h) | `Groot/outputs/finetune_megamix_full.log` |
| 12.10. | Eval | Multitask-Megamix Open Loop, Stability-Sweep und Gittersuche (0/5 überall) | `Groot/outputs/megamix_openloop_eval.png`, `server_megamix_sweep.log` |
| 16.10. | Doku | Doku und Modelle auf GitHub/Hugging Face | git `d259863`, `23e7144`; `Groot/outputs/hf_upload_megamix.log` |
| 04.12. (Merge 13.12.) | Eval | Eval-Framework mit Metriken und Bericht „0/222“ | git `a49c6b1`, `8a3956d` |
| 13.12. | Diagnose | Replay-Test 0/16 → 10/16, Daten korrigiert, Eval-Env an Aufnahme angeglichen | E22; `Dokumentation/Training/closed_loop_stabilitaet.md` |
| 13.–14.12. | Training | Synth-abs Hand-Kommandos (S1), Co-Training Hand-Kommandos (Run 0), Co-Training Hand-Hold (Run 0b), Co-Training Hand-Hold Synth×3 (Run 0c) (je 0/10 Closed Loop) | `Groot/outputs/finetune_*.log`; `experiments.md` |
| 14.–15.12. | Daten | Skript-Experte: Gates E1–E3, Aufnahme E4 (541 Episoden) | `status.md` (14.12.), `experiments.md` E1–E4 |
| 15.12. Morgen | Daten | Gate E4 per Nutzerentscheid, `synth_expert_v1` auf HF | `status.md` (15.12. Morgen) |
| 15.12. 08:45–12:15 | Training | Expert-Mix 30k (X1) (30.000 Schritte, 3,5 h) | `Groot/outputs/finetune_cubestack_x1.log` |
| 15.12. ~13:00 | Diagnose | Reset-Fehler entdeckt und behoben | E21 |
| 15.12. 13:46–20:41 | Training | Expert-Mix bis 90k (X1c) (+60.000 Schritte, 6,9 h) | `scratchpad/chain_x1c_h40.log` |
| 15.12. 22:26 | Eval | Erfolgskriterium erstmals erfüllt (Expert-Mix 60k, 1/10); 40k und 50k ebenfalls 1/10 | `eval_results/experiments/X1c_{30000,40000,50000}_wide_B/results.json` |
| 16.12. bis ca. 17:30 | geplant | Expert-Mix Chunk-40 (X1h40), Open Loop aller Checkpoints (OL_all), Expert-Mix bis 150k (X1c2) | F26 |

**Nicht dokumentiert:** Datum der Teleop-Aufnahmen (batch01/batch02, 16 Demos) und Beginn der Simulationsarbeiten
(Teleop-Env). Lokal liegen die HDF5-Dateien nicht mehr vor (`~/Documents/Masterprojekt/Datasets/1_cube_stack/`
ist leer); sie sind älter als der erste Commit (30.08.).

## Lesart für die Zeitplanung

- **Aug.–Okt.:** zwei Modellfamilien, 9 Trainingsläufe, 222 Eval-Episoden, 0 Erfolge.
- **Nov.:** keine Einträge in Doku, git oder Logs (**nicht dokumentiert**, ob Pause oder nicht erfasste Arbeit).
- **13.–15.12.:** Diagnose in drei Tagen: Labels, Env, Reset; neue Daten (Skript-Experte); erster Erfolg.
