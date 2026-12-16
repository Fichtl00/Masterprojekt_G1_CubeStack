# 26. Warteschlange mit Zeitplan

Stand: 15.12.2026, 23:40 (Angaben des Orchestrators, erledigte Schritte geprüft in
`scratchpad/chain_x1c_h40.log`). Erzeugt mit `Belege/_scripts/F_26_warteschlange.py`; Rohdaten `F26_warteschlange.csv`.
`scratchpad/` = `$WORK_LOGS/` (Sicherung der Arbeitslogs, nicht im Repo).
Alles läuft nacheinander auf **einer** L40S. Planzeiten sind Schätzungen (± 30 min).

![Warteschlange](F26_warteschlange.png)

| Aufgabe | Start | Ende | Status | Ergebnis / Inhalt | Quelle |
|---|---|---|---|---|---|
| Expert-Mix bis 90k (X1c) Training (+60k Schritte ab Expert-Mix 30k (X1)) | 15.12. 13:46 | 15.12. 20:41 | erledigt | exit 0, Checkpoints 10k–60k | `chain_x1c_h40.log` |
| Expert-Mix bis 90k Evals 10k / 20k / 30k / 40k / 50k (je 10 Ep., Physik B, `wide`, 40 s) | 15.12. 20:46 | 15.12. 23:34 | erledigt | 0/10, 0/10, 1/10, 1/10, 1/10 | `chain_x1c_h40.log`; `eval_results/experiments/X1c_*_wide_B/results.json` |
| Expert-Mix bis 90k Eval 60k | 15.12. 23:34 | 16.12. 00:07 | erledigt | 1/10 | `chain_x1c_h40.log` |
| Expert-Mix Chunk-40 (X1h40) Training (Action-Chunk 40, 30k Schritte, neu ab Basis N1.7) | 16.12. 00:07 | ca. 03:40 | läuft | ~3,5 h | `chain_x1c_h40.sh` |
| Expert-Mix Chunk-40 Evals 10k / 20k / 30k (je ~33 min) | ca. 03:50 | ca. 05:30 | geplant | – | `chain_x1c_h40.sh` |
| OL_all: Open Loop, 15 Checkpoints × 3 Sets (Expert, Real gesehen, Real ungesehen; je 5 Trajektorien) | ca. 05:30 | ca. 07:00 | geplant | – | `openloop_all.sh` (wartet auf das Ende von `chain_x1c_h40.sh`) |
| Expert-Mix bis 150k (X1c2) Training (ab Expert-Mix 90k, +60k Schritte) | ca. 07:00 | ca. 14:00 | geplant | ~7 h | `chain_x1c2.sh` (wartet auf das Ende von `openloop_all.sh`) |
| Expert-Mix bis 150k Evals 10k–60k (6 × ~35 min) | ca. 14:00 | ca. 17:30 | geplant | – | `chain_x1c2.sh` |
| Multitask-Megamix-Weitertraining auf Expert-Mix-Daten | – | – | **nicht eingeplant** | nur Ausblick (Nutzerentscheid) | Orchestrator |

Die 15 Open-Loop-Checkpoints laut `openloop_all.sh`: Multitask-Megamix 324k, Co-Training Hand-Kommandos (Run 0), Co-Training Hand-Hold (Run 0b), Co-Training Hand-Hold Synth×3 (Run 0c), Expert-Mix 27,5k und 30k,
Expert-Mix 40k–90k (6), Expert-Mix Chunk-40 10k–30k (3).

## Was vor dem Vortrag fertig sein kann

- Expert-Mix 90k: ca. 00:15 am 16.12.
- Expert-Mix Chunk-40 (Chunk 40) mit drei Evals: ca. 05:30.
- Open-Loop-Heatmap (Beleg D18): ca. 07:00.
- Expert-Mix bis 150k: ca. 17:30. Wenn der Vortrag früher ist, nur als „läuft“ zeigen.

## Ausblick-Folie (Vorschlag)

- Weitertraining Expert-Mix bis 150k (insgesamt 150k Schritte auf den Experten-Daten), Ergebnis ab 16.12. abends.
- Multitask-Megamix auf den Experten-Daten weitertrainieren: nicht eingeplant, offene Idee.
- Asynchrone Inferenz (vorgemerkt in `Dokumentation/Training/status.md`, 14.12. Mittag), erst wenn die Baseline robust läuft.
