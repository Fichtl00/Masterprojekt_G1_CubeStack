# F. Fazit, Ausblick, Global: Belege 24–27

Stand: 15.12.2026, 23:55. Nur Auswertung vorhandener Daten. Pfade relativ zu `Masterprojekt_G1_CubeStack/`;
`scratchpad/<Datei>` meint die Arbeitslogs; sie liegen nicht im Repo, sondern gesichert unter `$WORK_LOGS`
(Standard `~/Groot/run_scripts_backup_masterprojekt/logs`). Skripte der Ketten: `Training/run_scripts/` bzw. `eval_results/run_scripts/`. Läufe anderer Projekte nicht enthalten.
Skripte: `Belege/_scripts/F_24_zahlen.py`, `F_25_meilensteine.py`, `F_26_warteschlange.py`
(Python: `python (Conda-Env `unifolm-vla`)`). PNG 1500×780, Stil `belege_style`.

## 24. Projekt in Zahlen – fertig (Eval-GPU-Zeit nur als Untergrenze)

| Zahl | Wert | Pfad |
|---|---|---|
| Trainingsläufe | 15: GR00T 12 (davon 4 Checkpoints lokal gelöscht, 1 Testlauf `megamix_val1h`), UnifoLM 3 | `F24_trainingslaeufe.csv` |
| GPU-Stunden L40S (Training) | 56,6 h (GR00T 54,5, davon Multitask-Megamix 38,2; UnifoLM 2,1) | `<GROOT_OUTPUTS>/finetune_*.log` (`train_runtime`), TensorBoard |
| GPU-Stunden A100 (Training) | 78,6 GPU-h = 4 × (9,86 + 9,80) h | `$WORK_LOGS/hf_{real,mix}/tensorboard/` |
| Eval-GPU-Zeit | ≥ 12,2 h Episodenlaufzeit; Rest **nicht dokumentiert** | `F24_closed_loop_episoden.csv` |
| Trainingsdaten | Real 301 Ep./281.196 Frames; Teleop 16 Ep.; Experte 541 Ep./285.329 Frames; Expert-Mix 30k (X1)-Mix 591 Ep./334.633 Frames; Multitask-Megamix 3.168 Ep./2.592.840 Frames | `F24_datensaetze.csv` |
| Closed-Loop-Episoden | 431 = 222 (bis Okt.) + 25 (Multitask-Megamix v5, 13.12.) + 125 (vor Reset-Fix) + 59 (mit Fix); 3 Erfolge | `F24_closed_loop_episoden.csv` |
| Replays / Experte | 432 Teleop-Replays, 400 Experten-Replays, 346 + 712 Experten-Tests, Aufnahme 560 → 541 | `F24_replay_experte_episoden.csv`, `experiments.md` |

Dateien: `F24_projekt_in_zahlen.md`, `F24_trainingslaeufe.csv`, `F24_closed_loop_episoden.csv`,
`F24_replay_experte_episoden.csv`, `F24_datensaetze.csv`.

## 25. Meilensteine – fertig

20 Meilensteine vom 14.08. (Real-Datensatz) bis 16.12. (Plan), Phasen Daten/Training/Infrastruktur/Eval/Doku/Diagnose.
Lücken: Datum der Teleop-Aufnahmen und November 2026 **nicht dokumentiert**.

Dateien: `F25_meilensteine.md`, `F25_meilensteine.png/.csv`.

## 26. Warteschlange mit Zeitplan – fertig

Expert-Mix bis 90k (X1c)-Evals 10k–60k erledigt (0, 0, 1, 1, 1, 1 von 10; 60k fertig 16.12. 00:07), Expert-Mix Chunk-40 (X1h40)-Training läuft seit 00:07 → Expert-Mix Chunk-40 Training + 3 Evals (Ende ca.
05:30) → OL_all (15 Checkpoints × 3 Sets, Ende ca. 07:00) → Expert-Mix bis 150k (X1c2) Training + 6 Evals (Ende ca. 16.12. 17:30).
Multitask-Megamix-Weitertraining: nicht eingeplant, nur Ausblick. Quelle: `$WORK_LOGS/chain_x1c_h40.log`, `Training/run_scripts/chain_x1c_h40.sh`,
`openloop_all.sh`, `chain_x1c2.sh`, Orchestrator-Stand 23:40.

Dateien: `F26_warteschlange.md`, `F26_warteschlange.png/.csv`.

## 27. Offene Lücken – fertig (Antworten stehen aus: Team)

| Lücke | Doku-Stand | Pfad |
|---|---|---|
| Absolute Aktionen ab Multitask-Megamix | nicht dokumentiert (rel. war im Open Loop besser: 0,0066 gegen 0,0140) | `groot_n17_megamix_finetuning.md` §2, `gesamt_validierung.md` §1.1 |
| Batch Size 8 | nicht dokumentiert | `Projektdokumentation.md` §2.3, `trainingsmethodik_belege.md` §4 |
| Auswahl der 50 Real-Episoden | belegt: BlockStacking Ep. 0–49 (50/50 geprüft); Grund nicht dokumentiert | `IsaacLab/Datasets/…`, `trainingsmethodik_belege.md` §3 |
| Grund für Multitask-Megamix | teilweise: „Zusatztest, ob Multitask-Pretraining die Griff-Ausführung verbessert“ | `Projektdokumentation.md` §2.2 |

Je Lücke ein Formulierungsvorschlag für die Frage an das Team, dazu 7 weitere Lücken: `F27_offene_luecken.md`.
