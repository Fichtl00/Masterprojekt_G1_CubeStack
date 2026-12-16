# E. Lessons Learned (Andi): Belege 21–23

Stand: 15.12.2026, 23:55. Nur Auswertung vorhandener Daten, keine neuen Läufe. Pfade relativ zu
`Masterprojekt_G1_CubeStack/`; `scratchpad/<Datei>` meint die Arbeitslogs; sie liegen nicht im Repo, sondern gesichert unter `$WORK_LOGS`
(Standard `~/Groot/run_scripts_backup_masterprojekt/logs`). Skripte der Ketten: `Training/run_scripts/` bzw. `eval_results/run_scripts/`.
Skripte: `Belege/_scripts/E_21_reset.py`, `E_22_replay.py`, `E_23_fehler.py`, Zeitleisten-Helfer `E_F_timeline.py`
(Aufruf mit `python (Conda-Env `unifolm-vla`)`). Alle PNG 1500×780, Stil `belege_style`.

## 21. Zeitleiste „Reset-Fehler“ – fertig

**Antwort:** Zwischen Eval-Episoden kam der Reset nicht in der Physik an: Ab Episode 2 lief der Arm im ersten Schritt
zurück Richtung Endpose der Vorepisode. Die Prüfung `reset_max_dev_rad` maß vor dem ersten Physikschritt und zeigte
immer 0,0753 rad. Entdeckt am 15.12. durch einen Nutzerhinweis nach X1_short; Fix `hard_reset()` noch am selben
Mittag, verifiziert mit 0,008 rad.

| Zahl | Wert | Pfad |
|---|---|---|
| Abweichung 1. Schritt, Episoden 2 ff., Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3) (13 Läufe) | 0,15–0,48 rad (Episode 1: 0,11–0,24) | `E21_reset_messwerte.csv` |
| Abweichung X1_short, Episode 2/3 | 0,89 / 1,07 rad (max. Schritt 1–10: 1,35 / 1,47) | `E21_reset_messwerte_episoden.csv` |
| Bisherige Angabe „0,16–0,59 rad, X1_short 1,37 rad“ | **nicht nachrechenbar**, ersetzt | `Dokumentation/Praesentation/trainingsmethodik_belege.md` §1 |
| Nach Fix | 11 Halteschritte, 0,008 rad, 64/64 Resets | `$WORK_LOGS/eval_v6_*.log` |
| Betroffen, nachgemessen | 14 Läufe, 125 Episoden, davon 111 ab Episode 2 | `E21_reset_betroffene_laeufe.csv` |
| Wahrscheinlich betroffen, ohne Gelenklogs | 222 Episoden Sept./Okt. (177 ab Ep. 2) + 25 Multitask-Megamix v5 (20) | `E21_reset_betroffene_laeufe.csv` |
| Sauber | X1_short2, X1_s20, Expert-Mix 40k–80k (X1c) (59 Episoden) | `E21_reset_messwerte.csv` |
| Seit wann | Reset-Aufruf seit 30.08. (UnifoLM) / 16.10. (GR00T) unverändert; Beginn des Fehlers **nicht dokumentiert** | git `200be24`, `d259863` |
| Offen | `eval_cubestack_unifolm_vla.py` ohne `hard_reset` | `Simulation/IsaacLab/scripts/tools/eval_cubestack_unifolm_vla.py` |

Dateien: `E21_reset_fehler.md`, `E21_reset_zeitleiste.png/.csv`, `E21_reset_messwerte.png/.csv`,
`E21_reset_messwerte_episoden.csv`, `E21_reset_betroffene_laeufe.csv`.

## 22. Zeitleiste „Replay-Test“ – fertig

**Antwort:** Die eigenen Synth-Labels (Hand = erreichter Zustand `q[t+1]`) lösen die Aufgabe selbst als perfekte
Policy nie (0/16); mit kommandierten Handzielen 10/16, auf 30 Hz mit Hold-Abtastung 11/16. Fix: Hand-Labels
umgelabelt (13.12.), Hold-Abtastung (14.12., Datensatz v2hold). Starke Griffe auf den alten Bahnen: 0/16.

| Zahl | Wert | Pfad |
|---|---|---|
| R1 `q[t+1]` | 0/16 | `eval_results/replay_upper_bound/replay_hand_next_state.json` |
| R2 Gain 1,2 / 1,5 / 2,0 | je 0/16 | `eval_results/replay_upper_bound/replay_hand_next_state_gain_*.json` |
| R3 kommandiert, 50 Hz | 10/16 | `eval_results/replay_upper_bound/replay_hand_recorded_action.json` |
| R4 30 Hz linear | 6/16 | `eval_results/replay_upper_bound/replay_hand_recorded_action_30hz.json` |
| R5a Hold (Sieger, Wiederholung bitgleich) | 11/16 | `eval_results/experiments/R5a_hold_A{,_rep}/summary.json` |
| D4 v2hold aus den Datensatz-Dateien | 11/16 | `eval_results/experiments/V2hold_replay_A/summary.json` |
| Starke Griffe (R6t, R6i) | 0/16 | `eval_results/experiments/R6t_*`, `R6i_*` |
| Experte E4: Labels / ausgeführte Aktionen | A 86, B 95 / A 96, B 99 (je von 100) | `eval_results/experiments/E4_gate/` |

Dateien: `E22_replay_test.md`, `E22_replay_zeitleiste.png/.csv`, `E22_replay_ergebnisse.png/.csv`.

## 23. Weitere Fehler in der Pipeline – fertig (eine Zeile mit Datum „nicht dokumentiert“)

**Antwort:** 26 Fehler mit Datum, Entdeckung, Folgen, Fix und Quelle, u. a. doppelter Action-Offset und falsche
Reset-Pose (13.09.), State-Dimension 57→28 und Hand-Reihenfolge (13.09.), `velocity_limit` ignoriert (Okt.), veraltete
`stats.json` im Cotrain-Datensatz, gemischte 30/50 Hz, Env-Physik ≠ Aufnahme, Dex1- statt Dex3-Referenzbilder,
Stereo-Achse (alle 13.12.), URDF-Versatz 4,4 cm (14.12.), Replay-Teleport der Würfel 20 % → 10/10 (15.12.),
`episode_length_s` = 20 s (15.12., ohne verfälschten Lauf), mp4v-Videos (Datum nicht dokumentiert),
UnifoLM-Eval ohne `hard_reset` (offen).

Dateien: `E23_pipeline_fehler.md`, `E23_pipeline_fehler.csv` (Tabelle; keine Abbildung verlangt).

## Offene Lücken (nur das Team)

- Beginn des Reset-Fehlers und Mechanismus (warum der Arm zur alten Pose zieht): nicht dokumentiert.
- Methode hinter „0,16–0,59 rad / 1,37 rad“: nicht dokumentiert.
- Ob der UnifoLM-mix-Synth-Anteil ebenfalls `q[t+1]`-Hände hatte: nicht dokumentiert.
- mp4v-Videos: Datum und Folgen nicht dokumentiert.
