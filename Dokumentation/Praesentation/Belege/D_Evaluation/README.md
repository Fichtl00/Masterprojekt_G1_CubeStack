# D – Evaluation und Ergebnisse (Belege zu den Punkten 14–20)

Stand: 16.12.2026, 00:15 Uhr (Expert-Mix 90k (X1c) nachgetragen). OL_all und Expert-Mix Chunk-40 (X1h40) stehen aus.

Hier wurden nur vorhandene Dateien ausgewertet. Es gab keine Evals und keine GPU-Läufe.

Pfade sind relativ zu das Repo `Masterprojekt_G1_CubeStack/`. Zu jeder Abbildung gibt es eine CSV mit demselben Namen. Die Skripte liegen in `Dokumentation/Praesentation/Belege/_scripts/` und beginnen mit `D`.

**Alles neu erzeugen:**

```
Dokumentation/Praesentation/Belege/_scripts/D_alle_neu.sh
```

Das Skript nutzt `python (Conda-Env `unifolm-vla`)`. D20 läuft vor D16, weil D16 die Reset-Messung aus D20 übernimmt.

**Kürzel:**
- **Physik A** ist der Env-Default: Würfel-Reibung 3,0/2,5 und 0,05 kg. Beleg: `fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.py:167-169`.
- **Physik B** heißt Würfel- und Fingerreibung 1,0 und 0,1 kg. Beleg: Kopf `physics` in `results.json`.
- **Sauber** heißt: Lauf nach dem Reset-Fix vom 15.12. (`hard_reset`, `Simulation/IsaacLab/scripts/tools/eval_cubestack_groot.py:289-296`).

---

## 14. Erfolgskriterium

**Dateien:** `D14_erfolgskriterium.png` und `.csv` (Parameter, Bedeutung, Datei:Zeile, Codezeile). Skript: `D14_erfolgskriterium.py`. Das Skript sucht die Zeilennummern bei jedem Lauf neu im Code.

Quelle ist `Simulation/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.py`.

**Was geprüft wird:**
- **Funktion:** `cubes_stacked_trihand`, Z. 356–378.
- **Reihenfolge:** Rot unten, Gelb in der Mitte, Grün oben.
- **Seitlich:** Für beide Paare (Rot–Gelb und Gelb–Grün) gilt: Abstand der Mittelpunkte in x-y < 0,03 m (Z. 361, 376).
- **Höhe:** Höhenversatz der Mittelpunkte |Δz − 0,04 m| < 0,01 m, also 3 bis 5 cm (Z. 362–363). `CUBE_SIZE` ist 0,04 m (Z. 163).
- **Beide Paare:** Beide müssen gleichzeitig erfüllt sein (UND, Z. 378).

**Was nicht geprüft wird:**
- **Greifer offen:** wird nicht geprüft (Docstring Z. 366). Grund laut der Pink-IK-Variante (`..._CubeStack.py:219-221`): Die Trihand hat keinen einfachen „open_val“ wie ein Parallelgreifer.
- **Haltedauer:** keine. Die Termination `success` (Z. 756) beendet die Episode im ersten Schritt, in dem das Kriterium gilt.
- **Lage des Stapels:** Ob der Stapel auf dem Stapel-Band steht, wird nicht geprüft. Die Funktion nutzt nur Relativpositionen.

**Weiterer Abbruch:** Fällt Rot unter 0,5 m Höhe, endet die Episode ohne Erfolg (Z. 753).

**Folge für den Vortrag:** In Expert-Mix 60k, Episode 4, war Grün beim Auslösen noch in der Hand. Beleg: `Dokumentation/Praesentation/trainingsmethodik_belege.md:15`.

## 15. Teilmetrik-Trichter

**Dateien:** `D15_teilmetrik_trichter.png` und `.csv`. Skript: `D15_teilmetrik_trichter.py`. Sobald Expert-Mix 90k ein `results.json` hat, das Skript erneut ausführen. Es findet die Checkpoints selbst.

Die Werte stammen aus `eval_results/experiments/<Lauf>/results.json` (Felder `phase_*`, `success`).

| Lauf | n | reach | contact | grip_closed | lift | place_2 | place_3 | Erfolg |
|---|---|---|---|---|---|---|---|---|
| X1_short2_wide_A (A) | 3 | 3 | 3 | 0 | 3 | 0 | 0 | 0 |
| X1_s20_wide_B (B) | 6 | 6 | 6 | 0 | 5 | 1 | 0 | 0 |
| Expert-Mix 40k (B) | 10 | 10 | 8 | 0 | 0 | 0 | 0 | 0 |
| Expert-Mix 50k (B) | 10 | 9 | 9 | 0 | 2 | 0 | 0 | 0 |
| Expert-Mix 60k (B) | 10 | 9 | 9 | 0 | 3 | 1 | 1 | 1 |
| Expert-Mix 70k (B) | 10 | 10 | 10 | 0 | 7 | 1 | 1 | 1 |
| Expert-Mix 80k (B) | 10 | 10 | 10 | 0 | 5 | 2 | 1 | 1 |
| Expert-Mix 90k (B) | 10 | 10 | 10 | 0 | 7 | 3 | 1 | 1 |

**X1_s20 hat kein `results.json`.** Der Lauf brach nach 6 von 20 Episoden ab.
- Die Phasen stammen aus `phase_first` in `eval_results/experiments/X1_s20_wide_B/logs/episode_00{1..6}.npz`.
- Den Erfolg (0/6) liefern die Zeilen „Episode k: nicht erfolgreich“ in `logs/eval_v6_X1_s20_wide_B.log`.

**Lesehinweise:**
- **`grip_closed` ist überall 0.** Die Metrik verlangt Kommando-Schließgrad ≥ 0,7 und Kontakt für 0,3 s (`cubestack_phase_metrics.py:107-120`). Sie misst die Greifform, nicht ob der Würfel gehalten wird. Auch die Experten-Daten erreichen das kaum (`experiments.md:54`).
- **Im Erfolgsschritt** werden alle Phasen außer `grip_closed` als erreicht gesetzt (`mark_success`, `cubestack_phase_metrics.py:147-152`).
- **Erfolgs-Episoden:**

  | Checkpoint | Episode | Schritte | Zeit |
  |---|---|---|---|
  | Expert-Mix 60k | 4 | 651 | 21,7 s |
  | Expert-Mix 70k | 7 | 1161 | 38,7 s |
  | Expert-Mix 80k | 2 | 560 | 18,7 s |

  Quelle: `success_step` in den jeweiligen `results.json`.

## 16. Tabelle aller Closed-Loop-Läufe

**Dateien:** `D16_laeufe_tabelle.md` (Tabelle) und `.csv` (zusätzlich Max. Schritte, Takt und Quellen je Zeile). Skript: `D16_laeufe_tabelle.py`.

**Zählung:**
- **Gesamt:** 71 Läufe mit 431 Episoden und 3 Erfolgen. Ein Duplikat ist herausgenommen: UnifoLM mix `final` und der Default-Test sind identisch.
- **Bis Oktober:** 45 Läufe mit **222 Episoden** und 0 Erfolgen. Das bestätigt die 222 aus `trainingsmethodik_belege.md:21`.
- **Ab 13.12.:** 26 Läufe, 209 Episoden, 3 Erfolge. Davon nach dem Reset-Fix: 7 Läufe, 59 Episoden, 3 Erfolge.

**Spalten:**
- **Datum:** älteste Dateizeit im Ergebnisordner (Dateisystem).
- **Modell:** Zuordnung über den Pfad, Beleg in der CSV-Spalte „Quelle Modell“. Meist ist das `experiments.md` mit Zeile.
- **Physik:**
  - Läufe vom 13. und 14.12. haben im `results.json` kein Physik-Feld. Sie liefen mit dem Env-Default, also Physik A (`closed_loop_stabilitaet.md:74`).
  - Für die Oktober-Läufe steht „alte Env“ (`gesamt_validierung.md:24-26`).
- **Takt:** aus `env_fps` bzw. `executor.env_fps` oder den Episoden-Logs. Für die Läufe bis Oktober ist er **nicht dokumentiert**, Länge in Sekunden deshalb ebenfalls.
- **Würfel-Streuung:** Für die Läufe bis Oktober **nicht dokumentiert**. Vom 13. und 14.12. „default“, weil `wide` erst seit dem 14.12. mittags existiert (`status.md`).

**Reset-Status:**
- **Vor dem Fix (bis X1_short):** betroffen ab Episode 2. Wo Episoden-Logs existieren, ist die Startabweichung nachgemessen (Methode siehe Punkt 20).
- **Oktober-Läufe:** Es gibt keine Logs. Laut `trainingsmethodik_belege.md:19` nutzen sie denselben Reset-Aufruf und sind wahrscheinlich ebenfalls betroffen.

## 17. Expert-Mix bis 90k-Verlauf je Checkpoint

**Dateien:** `D17_x1c_verlauf.png` und `.csv`. Skript: `D17_x1c_verlauf.py`. Nach dem Ende von Expert-Mix 90k erneut ausführen.

**Quellenwahl je Checkpoint:**
1. `results.json`, falls vorhanden.
2. Sonst Erfolg und Jerk aus dem Kette-Log. Die Teilmetriken stehen dann auf „ausstehend“.
3. Sonst ganz „ausstehend“.

Das Kette-Log liegt als Kopie in `belege_kette_x1c_h40_log.txt`. Original: `$WORK_LOGS/chain_x1c_h40.log`.

| Checkpoint (gesamt) | Lift | Gelb auf Rot | Erfolg | Arm-Jerk Mittel (Spanne) |
|---|---|---|---|---|
| 10k (40k) | 0/10 | 0/10 | 0/10 | 1009 (976–1059) |
| 20k (50k) | 2/10 | 0/10 | 0/10 | 815 (743–911) |
| 30k (60k) | 3/10 | 1/10 | 1/10 | 690 (613–879) |
| 40k (70k) | 7/10 | 1/10 | 1/10 | 590 (501–753) |
| 50k (80k) | 5/10 | 2/10 | 1/10 | 534 (420–836) |
| 60k (90k) | 7/10 | 3/10 | 1/10 | 511 (324–899) |

- **Werte für 40k und 50k:** stammen aus den `results.json` auf dem Host. Sie stimmen mit dem Kette-Log überein (je 1/10, gleiche Jerk-Werte).
- **Demo-Jerk ≈ 490:** steht in `Dokumentation/Training/closed_loop_stabilitaet.md:77` und `experiments.md:33`.
  - Gemessen wurde er an den 16 Teleop-Demos im Sim-Replay (50 Hz). J1 nennt dafür einen Zustands-Jerk von 376 und einen Kommando-Jerk von 463 (`experiments.md:59`).
  - **Das ist keine Messung an den Experten-Daten, auf denen Expert-Mix bis 90k trainiert ist.** Im Datensatz selbst hat der Experte Jerk 20 und die Real-Daten 51 (`eval_results/experiments/E4_gate/data_diff/data_diff_report.md:25-28`). Diese Werte sind aus Datensatz-Frames berechnet, nicht aus der Sim, und deshalb nicht direkt vergleichbar.
- **Episodenzahl:** Bei 10 Episoden reicht das 95-%-Intervall für 1/10 von 0,3 % bis 45 % (`trainingsmethodik_belege.md:56`).

## 18. Open-Loop-Heatmap (OL_all)

**Dateien:** `D18_openloop_heatmap.png` und `.csv`. Skript: `D18_openloop_heatmap.py`. Jetzt sind alle 45 Zellen grau („ausstehend“), weil `eval_results/experiments/OL_all/` noch nicht existiert.

Nach dem Ende von OL_all einfach erneut ausführen:

```
python (Conda-Env `unifolm-vla`) Dokumentation/Praesentation/Belege/_scripts/D18_openloop_heatmap.py
```

**Eingabe:**
- Gelesen wird `OL_all/<run>/<set>/open_loop.json`, Schlüssel `per_traj` mit `mse_arm` und `mse_hand`. Das Format ist dasselbe wie in `O4_run0b_openloop/open_loop.json`.
- 15 Checkpoints × 3 Sets (`expert`, `real_seen`, `real_unseen`).
- Zelle = Mittel über die Trajektorien des Sets. Links der Arm, rechts die Hand, mit gemeinsamer Farbskala.

**Darstellung:** Mit zwei Beispieldateien im Scratchpad getestet. Werte, Farben und Graustufen werden korrekt gezeigt.

## 19. Gittersuche

**Dateien:** `D19_gittersuche.png` und `.csv`. Skript: `D19_gittersuche.py`.

**Quelle:** `eval_results/groot_cubestack/validation_v4_grid_search/<zelle>/results.json`. Damping und Geschwindigkeit stehen jeweils in der zugehörigen `README.md`.

**Aufbau:**
- Modell: Multitask-Megamix ckpt-324000.
- Arm-Damping {1, 20} bei Stiffness 100.
- Horizon {4, 16}.
- `GROOT_VEL_LIMIT_SCALE` {1,0; 0,25}.
- Glättung α {1,0; 0,3}.
- Je 5 Episoden.

**Ergebnis:** **0/80 Erfolge.** Alle Episoden liefen bis zum Zeitlimit: 500 Schritte bei h4, 512 bei h16.

**Fehlende Kennzahlen:** Weitere Kennzahlen (Jerk, Phasen) gibt es für diese Läufe nicht. Die `results.json` vom 13.10. enthalten nur Erfolg, Schrittzahl und Wandzeit. Die Lücke ist auch dokumentiert: „beide unterscheiden die 16 Gittersuche-Configs praktisch nicht“ (`groot_n17_megamix_finetuning.md:146-150`).

**Einschränkung:** Die Läufe nutzten die alte Eval-Env mit fehlerhaftem Reset.

## 20. Verfälscht der Reset-Fehler den Arm-Jerk?

**Antwort: Nein, nicht messbar.** Der Reset-Fehler verfälscht die Startpose und damit die Teilmetriken ab Episode 2, aber kaum den Arm-Jerk.

**Dateien:** `D20_reset_jerk.png`, `D20_reset_jerk_episoden.csv` (je Episode), `D20_reset_jerk_laeufe.csv` (je Lauf) und `D20_reset_jerk_korrelation.json`. Skript: `D20_reset_jerk.py`.

**Methode:**
- **Datenbasis:** 14 Läufe vor dem Fix mit Episoden-Logs (124 Episoden) und 7 saubere Läufe (59 Episoden).
- **Startabweichung:** max |q_Arme nach dem 1. Schritt − Unitree-Startpose|. Die Startpose steht in `g1_dex3_cfg_1_cube_stack.py:88-93`, bei `start_pose zero` ist sie 0.
  - `reset_max_dev_rad` in den `results.json` zeigt den Fehler nicht. Es wurde vor dem ersten Physikschritt gemessen und steht deshalb überall auf 0,0753 (`eval_cubestack_groot.py:343` und Docstring Z. 292-294).
- **Jerk:** berechnet wie im Eval-Skript (`cubestack_chunk_executor.py:214-222`). Die Neuberechnung ist mit `arm_jerk_rms` identisch.
- **Ausgeschlossen:** eine abgebrochene Episode mit 20 Schritten (O3v2_run0b, Ep. 10).

**Ergebnisse:**

1. **Der Fehler ist sichtbar.**
   - Vor dem Fix: Startabweichung in Episode 2+ bei 0,15–0,48 rad, bei X1_short 0,89–1,07 rad. Episode 1 lag bei 0,08–0,24 rad.
   - Nach dem Fix: 0,03–0,17 rad.
   - Auch ein korrekter Start weicht nach dem ersten Schritt ab, weil dieser Schritt schon Bewegung enthält.
   - Die Doku nennt 0,16–0,59 rad und 1,37 rad (`trainingsmethodik_belege.md:18`). Wie diese Werte gemessen wurden, ist **nicht dokumentiert**. Abweichungen zu unseren Werten liegen vermutlich an der Methode.
2. **Keine Korrelation.** Startabweichung gegen Jerk relativ zum Median des Laufs: r = 0,02 (n = 124).
3. **Episode 1 gegen Episode 2+.** Im Median über 14 Läufe ist der Jerk in Episode 2+ das 1,02-Fache von Episode 1, Spanne 0,85–1,18.
4. **Die erste Sekunde trägt nicht überproportional bei.**
   - Vor dem Fix entfallen im Mittel 5,4 % der Jerk-Energie (Summe der Quadrate) auf die erste Sekunde, bei 5,0 % der Episodendauer (50 Hz, 20 s).
   - Ohne die erste Sekunde ändert sich der Jerk je Episode um −2,7 % bis +1,6 %, im Mittel −0,2 %.
5. **X1_short (Bug) gegen X1_short2 (Fix):**

   | | Episode 1 | Episode 2+ |
   |---|---|---|
   | X1_short | 849 | 835 |
   | X1_short2, nur die ersten 600 Schritte | 441 | 505 |

   - Der Unterschied besteht schon in **Episode 1**, die der Fehler nicht betrifft. Er kommt also nicht vom Reset.
   - Die Ursache dafür ist **nicht dokumentiert**. Zwischen den Läufen änderte sich neben dem Reset auch die Eval-Länge (20 s → 40 s).

**Fazit:** Die Jerk-Vergleiche (Multitask-Megamix 5000 → 1900, Co-Training Hand-Kommandos (Run 0) ≈ 3000, TE h2 ≈ 1800, Expert-Mix 31,009k → 534) sind trotz des Reset-Fehlers verwendbar. Das gilt nicht für Erfolgs- und Phasenraten ab Episode 2.

---

## Offene Lücken

| Punkt | Lücke |
|---|---|
| 15, 17 | erledigt: Expert-Mix 90k am 16.12. 00:15 nachgetragen. |
| 18 | OL_all fehlt komplett, Platzhalter. |
| 16 | Für die Oktober-Läufe sind Takt, Länge in Sekunden und Würfel-Streuung nicht dokumentiert. Die Daten sind nur Dateizeiten. |
| 17 | Demo-Jerk 490 stammt von den Teleop-Demos (50 Hz), nicht von den Experten-Daten. Eine Sim-Referenz für den Experten bei 30 Hz gibt es nicht. |
| 19 | Für die Gittersuche gibt es nur den Erfolg, keine Teilmetriken und keinen Jerk. |
| 20 | Unklar, wie die Doku-Werte 0,16–0,59 bzw. 1,37 rad gemessen wurden. Ursache für Jerk 849 (X1_short) gegen 471 (X1_short2) in Episode 1 nicht dokumentiert. |
