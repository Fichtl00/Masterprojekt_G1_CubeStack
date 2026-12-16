# Belege für den Abschlussvortrag AR_Projekt

Stand: **16.12.2026, 00:09 Uhr**, Nachträge bis 17:50. **Bestes Modell: Expert-Mix 150k (X1c2) (5/10), Folien-Updates in [`UPDATE_bestes_Modell_X1c2.md`](UPDATE_bestes_Modell_X1c2.md).** Lokales Archiv `../belege.tgz` (gesamter Ordner; lokal, nicht im Repo).

Grundlage sind nur bestehende Daten und die Dokumentation; für diese Belege liefen keine neuen Evals und keine GPU-Läufe.
Jede Zahl ist mit Dateipfad belegt. Wo es keine Quelle gibt, steht „nicht dokumentiert“, bei Team-Angaben „Antwort Team“.
Jede Abbildung ist ein PNG mit 1500×780 Pixeln, deutsch beschriftet, im Stil der Loss-Plots. Daneben liegt eine CSV mit gleichem Namen und den Rohdaten, damit die Diagramme in PowerPoint bearbeitbar bleiben.
Alle Skripte liegen in `_scripts/` (gemeinsamer Stil: `belege_style.py`). Details und Belege stehen in der README des jeweiligen Abschnittsordners.


**Pfade und Platzhalter:** Pfade ohne Präfix sind relativ zur Repo-Wurzel `Masterprojekt_G1_CubeStack/`. Externe Quellen liegen nicht im Repo und stehen als Platzhalter:
`<GROOT_OUTPUTS>` (Trainings-Outputs und `finetune_*.log`, Standard `~/Groot/outputs`), `<UNIFOLM_OUTPUTS>` (`~/Groot/outputs_unifolm_vla`),
`<DATA_ROOT>` (LeRobot-/HDF5-Datensätze, `~/IsaacLab/Datasets`), `<ISAAC_GROOT>` (Isaac-GR00T-Checkout, Commit `3df8b38`) und `$WORK_LOGS`
(gesicherte Arbeitslogs der Ketten, `~/Groot/run_scripts_backup_masterprojekt/logs`). Die Skripte in `_scripts/` lesen dieselben Orte über die
gleichnamigen Umgebungsvariablen (`GROOT_OUTPUTS`, `UNIFOLM_OUTPUTS`, `DATA_ROOT`, `WORK_LOGS`). Ketten- und Eval-Skripte: `Training/run_scripts/`, `eval_results/run_scripts/`.

## Status je Punkt

| Nr. | Punkt | Status | Dateien |
|---|---|---|---|
| 1 | Modellvergleich GR00T N1.5/1.6/1.7, UnifoLM-VLA | teilweise: Grund der Auswahl und Hardware für N1.5/1.6 nicht dokumentiert | `A_Recherche/A1_modellvergleich.csv`, `_A1_tabelle.md` |
| 2 | 13 Unitree-G1-Dex3-Datensätze | fertig. GraspSquare ist ein Duplikat von BlockStacking | `A_Recherche/A2_*` |
| 3 | Links, Erreichbarkeit, Lizenzen | fertig. Lizenzen der eigenen HF-Modelle am 16.12. korrigiert | `A_Recherche/A3_links.csv` |
| 4 | Aufwand Teleoperation | teilweise: Erfolgsquote ca. 3/4 (Antwort Team), Aufnahmezeit je Demo nicht dokumentiert | `B_Simulation/B4_teleop_demos.csv`, README |
| 5 | Expert-Pipeline (Schema + 4 Standbilder) | fertig | `B_Simulation/B5_*`, `einzelbilder/` |
| 6 | Würfel-Randomisierung, Episodenlänge Experte gegen Real | fertig. 17,5 s gegen 32,5 s sind Mediane | `B_Simulation/B6_*` |
| 7 | Physik A/B und Replay-Validierung | fertig | `B_Simulation/B7_*` |
| 8 | Szene mit vier Kameras | fertig | `B_Simulation/B8_*` |
| 9 | Run-Zeitstrahl Aug.–Dez. | fertig | `C_Training/C09_*` |
| 10 | Datenmix Real/Synth je Lauf | fertig | `C_Training/C10_*` |
| 11 | Loss Expert-Mix 30k (X1) + Expert-Mix bis 90k (X1c) mit Lernrate | fertig | `C_Training/C11_*` |
| 11b | Loss Expert-Mix 30k → 90k → 150k mit Closed-Loop-Erfolg | fertig (16.12. 17:45) | `C_Training/C11b_*` |
| 12 | Einheitliche Loss-Endwerte (EMA) | fertig | `C_Training/C12_*` |
| 13 | Eingefroren / trainiert | fertig. 51,5 % trainierbar = Action-Head | `C_Training/C13_*` |
| 13b | Hand und Greifen (Backup „Finetuning“) | fertig. Expert-Labels = Kommandos, keine Kraftsensoren, `grip_closed` strukturell 0 | `C_Training/C14_hand_und_greifen.md` |
| 14 | Skizze Erfolgskriterium | fertig | `D_Evaluation/D14_*` |
| 15 | Teilmetrik-Trichter | fertig (inkl. Expert-Mix 90k) | `D_Evaluation/D15_*` |
| 16 | Tabelle aller Läufe | fertig | `D_Evaluation/D16_*` |
| 17 | Verlauf Expert-Mix 40k–90k (X1c) | fertig | `D_Evaluation/D17_*` |
| 17b | Vergleich Expert-Mix (Chunk 16) und Expert-Mix Chunk-40 (X1h40) über Gesamtschritte | fertig (inkl. Expert-Mix 140k/150k) | `D_Evaluation/D17b_*` |
| 18 | Open-Loop-Heatmap 15 × 3 | fertig (45/45 Zellen, 16.12. 06:08); Multitask-Megamix-Spalte „ungesehen“ markiert (hat alle 301 gesehen) | `D_Evaluation/D18_*` |
| 19 | Gittersuche (80 Ep.) | fertig. 0/80, nur Erfolg und Schrittzahl gespeichert | `D_Evaluation/D19_*` |
| 20 | Verfälscht der Reset den Jerk? | fertig. Nein (r = 0,02, n = 124), er verfälscht aber die Startpose | `D_Evaluation/D20_*` |
| 21 | Zeitleiste Reset-Fehler | fertig. Doku-Werte korrigiert: 0,15–0,48 rad, Expert-Mix 30k (Eval `X1_short`) 1,07 rad | `E_LessonsLearned/E21_*` |
| 22 | Zeitleiste Replay-Test | fertig | `E_LessonsLearned/E22_*` |
| 23 | Weitere Pipeline-Fehler | fertig (26 Einträge; mp4v ohne Datum) | `E_LessonsLearned/E23_*` |
| 24 | Projekt in Zahlen | fertig. Eval-GPU-Zeit nur als Untergrenze | `F_Fazit/F24_*` |
| 25 | Meilensteine | fertig | `F_Fazit/F25_*` |
| 26 | Warteschlange mit Zeitplan | fertig, Stand 00:09 | `F_Fazit/F26_*` |
| 27 | Offene Lücken | teilweise: absolut, Batch Size, Realdaten und November beantwortet (Antwort Team 16.12.); offen: warum genau die ersten 50 Episoden, Grund für den Megamix-Lauf (nur teilweise dokumentiert) | `F_Fazit/F27_offene_luecken.md` |

Weiteres Material (vorhandene Loss- und Open-Loop-Plots, ein Videoclip je Iteration, H.264): `Material/`.

## Kernzahlen (Stand 16.12., 00:09)

- **Expert-Mix bis 90k** (Weitertraining +60k): Erfolg 0, 0, 1, 1, 1, 1 von 10 bei 40k–90k Gesamtschritten. Lift 0 → 7/10, Gelb auf Rot 0 → 3/10, Arm-Jerk 1009 → 511.
- **Closed Loop gesamt:** 441 Episoden, davon 4 Erfolge (alle Expert-Mix bis 90k).
- **Erfolgsvideos:** `eval_results/experiments/X1c_{30000,40000,50000,60000}_wide_B/episode_*_grid.mp4` (Erfolgs-Episoden laut `results.json`).

## Noch ausstehend

- Punkt 18 (OL_all): ca. 07:00.
- Expert-Mix Chunk-40 (Action-Chunk 40): Training seit 00:07, Evals bis ca. 05:30. Noch nicht in C09, D16 und F24.
- Expert-Mix bis 150k: fertig (16:15), siehe Nachtrag.

## Nachtrag 16.12.2026, 16:00

- **Expert-Mix Chunk-40** (Action-Chunk 40, 30k Schritte): 0/10, 0/10, **3/10** bei Chunk-40 10k/20k/30k. Bestes Ergebnis pro Trainingsschritt. Erfolgsvideos: `eval_results/experiments/X1h40_30000_wide_B/episode_{003,005,008}_grid.mp4`.
- **Expert-Mix bis 150k** (weitere 60k ab Expert-Mix 90k): 100k–150k 0, 0, 0, 1, 1, **5/10**. Neues bestes Modell = **Expert-Mix 150k** (Abgabemodell). Erfolgsvideos: `eval_results/experiments/X1c2_60000_wide_B/episode_{003,004,005,008,010}_grid.mp4`.
- **Kernaussage für die Folie (D17b):** Beide Hebel wirken. Längeres Training erreicht 5/10 nach 150k Schritten, der längere Action-Chunk 3/10 schon nach 30k. Bei n = 10 statistisch unsicher. (Korrektur 17:00: Die frühere Aussage „Expert-Mix bis 150k kein Fortschritt“ beruhte nur auf 100k–130k.)
- Neu bzw. aktualisiert: D15 (inkl. Expert-Mix Chunk-40, Expert-Mix bis 150k), D16, D17b (neu), D18. Doku: `Dokumentation/Training/experiments.md` und `status.md` nachgetragen.
