# Experiment-Log CubeStack (SFT-Plan v3)

Laufendes Protokoll aller validierten Schritte. Regeln:
- Pro Experiment ändert sich **eine** Variable.
- Jede Datensatzversion bekommt frische `stats.json`.
- Closed-Loop-Ergebnisse werden mit Phasenmetriken berichtet, nicht nur als Erfolgsrate
  ([`cubestack_phase_metrics.py`](../../Simulation/IsaacLab/scripts/tools/cubestack_phase_metrics.py)).
- Auf der einen L40S laufen Training und Eval strikt nacheinander.
- Jede Eval prüft den Roboter-Reset: `reset_max_dev_rad` muss bei ≈ 0,075 liegen.

Ergebnisse, Logs und Plots pro Experiment liegen unter
[`eval_results/experiments/<ID>/`](../../eval_results/experiments/). Kurzstatus nach jedem Schritt:
[`status.md`](status.md).

Hintergrund und Diagnose stehen in [`closed_loop_stabilitaet.md`](closed_loop_stabilitaet.md).
Die ältere Gesamtübersicht (0/222 Episoden) steht in [`gesamt_validierung.md`](gesamt_validierung.md).

> **Hinweis zur Gültigkeit:** Closed-Loop-Evals einer Policy (`eval_cubestack_groot.py`, `eval_cubestack_unifolm_vla.py`) vor dem Reset-Fix `EVALFIX_reset` (15.12.2026) sind ab Episode 2 verfälscht,
> weil der Roboter zwischen den Episoden nicht vollständig zurückgesetzt wurde. Gültig sind nur Policy-Evals ab `X1_short2_wide_A`; Replays und Skript-Experten-Läufe sind nicht betroffen.
> Zuordnung Lauf → Skript → Config → Datensatz → Checkpoint → Ergebnisordner: [`eval_results/RUNS_MANIFEST.md`](../../eval_results/RUNS_MANIFEST.md).
> Ketten- und Trainingsskripte: [`Training/run_scripts/`](../../Training/run_scripts/), Eval-Skripte: [`eval_results/run_scripts/`](../../eval_results/run_scripts/).

### Klarnamen der Modelle

Die Zeilen-IDs unten bleiben als Log-Kennung erhalten. In README, Präsentation und Manifest heißen die Modelle so:

| Klarname | Lauf-ID | Checkpoints | Schritte gesamt |
|---|---|---|---|
| Expert-Mix 30k | X1 | ckpt-30000 | 30k |
| Expert-Mix 40k … 90k | X1c | ckpt-10000 … 60000 | 40k … 90k |
| Expert-Mix 100k … 150k, **Abgabemodell: Expert-Mix 150k** | X1c2 | ckpt-10000 … 60000 | 100k … 150k |
| Expert-Mix Chunk-40 10k … 30k | X1h40 | ckpt-10000 … 30000 | 10k … 30k |
| Expert-Mix Chunk-40 40k … 90k | X1h40c | ckpt-10000 … 60000 | 40k … 90k |
| Co-Training Hand-Kommandos | T0 (Run 0) | ckpt-6000 | 6k |
| Co-Training Hand-Hold | T1 (Run 0b) | ckpt-6000 | 6k |
| Co-Training Hand-Hold Synth×3 | T2 (Run 0c) | ckpt-6000 | 6k |
| Synth-only Hand-Kommandos | S1 | ckpt-3000 | 3k |
| Multitask-Megamix 324k | Megamix | ckpt-324000 | 324k |

Expert-Mix = Datensatz `lerobot_cubestack_x1` (541 synthetische Expert-Demos + 50 reale BlockStacking-Demos).
Die Schrittzahl im Klarnamen zählt die Trainingsschritte über alle Weitertrainings hinweg.

## Ebenen und Gates

| Ebene | Frage | Gate | Status |
|---|---|---|---|
| 1 | Messung: Sehen wir, was schiefgeht? | Phasenmetrik, Hand-Logs, Datenvergleich vorhanden | ✅ (R3b, D2, X1) |
| 2 | Ist die Eval-Env mit den Demo-Labels lösbar (50 Hz)? | Replay ≥ 10/16 | ✅ 10/16 |
| 3 | Ist sie auch mit 30-Hz-Labels lösbar (wie das Modell sie sieht)? | Replay ≈ 50-Hz-Wert | ✅ 11/16 mit Hold-Abtastung (R5a); linear mit Hold 9/16 |
| 4 | Executor: Glättung, Hand-Hold, Schwellwert | Hand-Kommando-Log passt zur Vorhersage | ✅ E2: Kommando = Vorhersage (Engpass ist die Vorhersage) |
| 5 | Modell: Phasenmetriken im Closed Loop | Greifen und Heben > 0 | ❌ nur zufälliges Anheben, `grip_closed` 0 % (E1–E3z) |

## Experimente

Kurzformen:
- **TE** = Temporal Ensembling.
- **h8/h16** = ausgeführte Schritte pro Chunk.
- Arm-Jerk ist der RMS-Wert in rad/s³. Zum Vergleich haben die Demos ≈ 490.

| ID | Datum | Ebene | Geänderte Variable | Daten | Checkpoint | Executor | Ergebnis | Schluss |
|---|---|---|---|---|---|---|---|---|
| R1 | 2026-12-13 | 2 | Hand-Ziel = `q[t+1]` | 16 Synth-Demos (HDF5) | – (Replay) | 50 Hz direkt | **0/16**; Arm-MAE 0,0033 rad, Hand-MAE 0,0112 rad | Die alten Synth-Labels enthalten keine Greifkraft |
| R2 | 2026-12-13 | 2 | R1 mit Hand-Gain 1,2 / 1,5 / 2,0 | wie R1 | – | 50 Hz | 0/16 bei jedem Gain | Ein globaler Multiplier ersetzt die Greifkraft nicht |
| R3 | 2026-12-13 | 2 | Hand-Ziel = kommandiertes Pink-IK-Ziel | wie R1 | – | 50 Hz | **10/16**; Hand-MAE 0,0043 rad | Gate erfüllt. Relabel nötig |
| R4 | 2026-12-13 | 3 | R3, Labels auf 30 Hz (Phase `dataset`) | wie R1 | – | 30 → 50 Hz linear | **6/16**; meist liegt der grüne Würfel ≈ 10 cm daneben | Gate nicht erfüllt. Resampling-Methode der Hand ist zu prüfen (Schritt 3) |
| D1 | 2026-12-13 | 1 | Neue Datensätze: Synth-Hände relabelt und auf 30 Hz gebracht | `*_handcmd_30hz` (abs, cotrain, megamix) | – | – | Cotrain: 66 Episoden, 52.499 Frames, Stats neu erzeugt | Datenbasis für Run 0 |
| D2 | 2026-12-13 | 1 | Vergleich Synth vs. Real | `lerobot_cubestack_groot_cotrain_handcmd_30hz` | – | – | Siehe [Befunde D2](#befunde-d2-synth-vs-real) | Synth greift seltener, kürzer und schwächer, mit anderer Startpose |
| M-A | 2026-12-13 | 5 | Megamix, h16, ohne Resampling | Megamix (alt) | Megamix | h16, 50 Hz | 0/5; Arm-v 0,76 rad/s, Jerk ≈ 5000 | Zu ruckelig |
| M-B | 2026-12-13 | 4 | M-A mit Policy-Rate 30 Hz | wie M-A | wie M-A | h16, 30 Hz | 0/5; Arm-v 0,53, Jerk ≈ 2335 | 30 Hz passt zur Bewegungsgeschwindigkeit der Demos |
| M-C | 2026-12-13 | 4 | M-B mit h8 | wie M-A | wie M-A | h8, 30 Hz | 0/5; Arm-v 0,59, Jerk ≈ 2691 | Kein Gewinn |
| M-D | 2026-12-13 | 4 | M-C mit TE 0,01 | wie M-A | wie M-A | h8, 30 Hz, TE | 0/5; Arm-v 0,43, Jerk ≈ 1917 | Glatter, aber die Hände bleiben offen |
| M-E | 2026-12-13 | 5 | M-B mit Real-Prompt `stack three block` | wie M-A | wie M-A | h16, 30 Hz | 0/5; Arm-v 0,45, Jerk ≈ 1959 | Prompt ändert das Fehlerbild nicht |
| S1 | 2026-12-13 | 5 | Synth-only, abs, Handlabels relabelt, 30 Hz | `lerobot_cubestack_groot_abs_handcmd_30hz` | `cubestack_abs_handcmd_30hz` ckpt-3000, Loss 0,32 | h8, 30 Hz, TE | 0/5 (nur Log, kein Ergebnisordner); Jerk 15–18k, Arm-v 3,4–4,6 rad/s; Würfel werden vom Tisch geschleudert | 16 Episoden reichen nicht. Instabil |
| O1 | 2026-12-13 | 5 | Open Loop von S1 auf Trainingsdaten (Traj. 0, 5) | wie S1 | wie S1 | Horizon 16 | (nur Log, kein Ergebnisordner) MSE 0,024, MAE 0,107 (alter Synth-abs: MSE 0,014); Streuung ±0,3 rad pro Schritt | Auch auf Trainingsdaten verrauscht. Die Hand schließt im Mittel |
| X1 | 2026-12-13 | 4 | Executor-Optionen `hand_mode latest`, `hand_resample hold`, Hysterese-Schwellwert, Squeeze-Offset | – | – | offline | Alle Offline-Tests bestanden (siehe unten) | In `eval_cubestack_groot.py` eingebunden (`build_executor`), mit Hand-Logs (npz + PNG je Episode) und Phasenmetrik |
| R3b | 2026-12-13 | 1 | R3 erneut, jetzt mit Phasenmetrik und Logs (Kalibrierung) | wie R1 | – | 50 Hz | **10/16** (reproduziert). Abstand Handglied–Würfel beim Anheben p5/p50/p95 = 4,0/4,9/6,1 cm; Zustands-Schließgrad beim Anheben 0,36/0,39/0,48, freie Hand 0,17–0,47 | Schwellen gesetzt: `contact_d` 6,5 cm, `reach_d` 8 cm, `closed_th` 0,36. In Synth trennt der Schließgrad kaum zwischen Greifen und Nicht-Greifen; Leitmetrik ist `lift`. Fehler gefunden: Env setzt sich im Erfolgsschritt zurück, `place_3` wurde nie gezählt → `mark_success()` |
| O2 | 2026-12-13 | 5 | Open Loop von Run 0, getrennt Real/Synth und Arm/Hand | Cotrain-30-Hz, Traj. 0, 3, 5, 9, 13 (synth) und 16, 25, 35, 45, 60 (real) | T0 ckpt-6000 | Horizon 16 | MSE Arm/Hand: real 0,0060/0,0094, synth 0,0114/0,0062. Zusätzliches Hand-Zittern gegenüber dem Label nur 0,01–0,02 rad pro Schritt. Greif-Timing: 4 von 8 Griffen innerhalb ±0,3 s, Rest 0,5–0,8 s daneben | Viel ruhiger als S1 (±0,3 rad). Die Vorhersage folgt dem Real-Griff (Schließgrad ≈ 0,9–1,0). Synth-Labels zeigen nur kurze Spitzen. Plots: `eval_results/experiments/O2_run0_openloop/` |
| T0 | 2026-12-13 | 5 | Run 0: Cotrain ab Basis, 6000 Schritte | `lerobot_cubestack_groot_cotrain_handcmd_30hz` | `cubestack_cotrain_handcmd_30hz` ckpt-6000, Loss 0,0771 (alter Cotrain: 0,0856) | – | Training abgeschlossen; Closed Loop: siehe E1–E3z | – |
| R3c | 2026-12-13 | 1 | R3b mit Kontaktsensoren (Fingerglieder ↔ Würfel) | wie R1 | – | 50 Hz | **10/16**, Arm-/Hand-MAE identisch zu R3b (0,003543/0,004333), Erfolg je Episode gleich. Pinch (Daumen + Finger) 0,9–1,3 s je Griff; Kommando-Schließgrad meist < 0,7 | Sensoren physikneutral. Neue Metrik `grip_closed` (Kontakt + Kommando ≥ 0,7, 0,3 s) ist auch in den Demos selten erfüllt, weil die Synth-Griffe schwach sind |
| E1 | 2026-12-13 | 5 | Basis-Eval von Run 0 (10 Ep., Unitree-Start, synth. Prompt) | – | T0 ckpt-6000 | 30 Hz, h8, TE 0,01 | 0/10; `lift` 30 % (Ep. 1, 8, 10: 5,1/8,3/3,1 cm, 0,4–1,2 s), `grip_closed` 0 %, Jerk 3074; max. Schließgrad L/R 0,40/0,46 | Die Anhebungen sind zufällig (Würfel zwischen gekrümmten Fingern), kein echter Griff. Reach/Contact trivial erfüllt → Metrik verschärft (nur nach Handbewegung > 3 cm). Keine Kontaktlogs |
| E2 | 2026-12-13 | 4 | Hände ohne TE, mit Hold | – | T0 | E1 + `--hand_mode latest --hand_resample hold` | 0/10; `lift` 20 %, `grip_closed` 0 %, Jerk 2975 | Kommando = Vorhersage (Gate Ebene 4 erfüllt). Die Vorhersage selbst schließt nur bis 0,4–0,5. Keine Kontaktlogs |
| E3 | 2026-12-13 | 4 | E2 + Hand-Schwellwert (0,6/0,4) | – | T0 | E2 + `--hand_threshold_json` | 0/10; `lift` 0 %, Jerk 4592 | Vorhersage ≤ 0,44 erreicht die 0,6-Schwelle nie → Hände bleiben ganz offen. Schwellwert hilft erst bei stärkeren Labels |
| E3z | 2026-12-13 | 5 | E2 aus der Nullpose | – | T0 | E2 + `--start_pose zero`, Kontaktsensoren | 0/10; `lift` 10 %, `grip_closed` 0 %, Jerk 3025; Kommando ≤ 0,54, Pinch in 5/10 Ep. bis 0,54 s; Reset-Abw. 0,005 rad | Die Startpose ist nicht der Engpass |
| J1 | 2026-12-13 | 4 | Diagnose Arm-Zittern: Kommando- vs. Zustands-Jerk, Sprünge an Chunk-Grenzen | E1, E2, R3b | T0 | – | Kommando-Jerk 4337/4182 (E1/E2) vs. Demo 463; Zustands-Jerk 2821/2728 vs. 376. Sprung an Chunk-Grenzen 0,092/0,084 rad, innerhalb 0,019/0,018; Tracking-Fehler 0,0075 rad | Das Zittern kommt von uneinigen aufeinanderfolgenden Chunks der Policy, nicht von einem unterdämpften Arm → Dämpfungs-Replay (2d) nicht nötig. Plots: `eval_results/experiments/J1_arm_jitter/` |
| L1 | 2026-12-13 | 1 | Startlayout Sim vs. Real | Cotrain-30-Hz, E1 | – | – | Hand–Würfel-Abstand beim Start 10–13 cm wie real; Modell fährt in 0,5 s an. Real: Würfel zufällig und näher am Band; Sim: feste Reihe, Kamera höher/weiter | Layout erklärt das Scheitern nicht allein; Kamera-/Layout-Lücke bleibt als Risiko. Bild: `eval_results/experiments/L1_start_layout/` |
| O3 | 2026-12-13 | 4 | Orakel-Griff v1: Modell steuert Arme, Hände per Regel (schließt auf `sim_grasp` bei Würfel < 5 cm, öffnet über dem Ziel) | – | T0 | E2 + `--oracle_grasp` | 0/10; `lift` 0 %, Pinch 0; in 8/10 Ep. schließt die rechte Hand schon in Schritt 2–4 und bleibt bis zum Timeout zu | **Ungültig**: In den ersten Schritten sind die Körperpositionen veraltet, die Regel schloss sofort und öffnete nie. Fix in v2: kein Schließen vor Schritt 25, 5 Schritte in Folge nah, Wiederöffnen nach Fehlgriff → O3v2 |
| E2r | 2026-12-13 | 4 | E2 mit Horizon 4 (Nachplanen alle 7 statt 13 Env-Schritte) | – | T0 | E2 + `--action_horizon 4` | 0/10; `lift` 20 % (Haltedauer-Median 0 s, zufällig), `grip_closed` 0 %; Sprung an Chunk-Grenzen 0,030 rad (E2: 0,084), Kommando-Jerk 3378 (4182), Zustands-Jerk 2189 (2728); Hand max. 0,48 | Häufigeres Nachplanen halbiert die Grenzsprünge und senkt den Jerk um ≈ 20 %, löst aber nicht das Greifproblem. Für künftige Evals h4 verwenden |
| R3_50hz_B | 2026-12-13 | 3 | R3 (kommandierte Hand-Labels, 50 Hz) mit Physik B (Würfel-Reibung 1,0, Finger 1,0, 0,1 kg) | wie R1 | – | 50 Hz | **9/16** (A: 10/16); `lift` 100 %, Haltedauer-Median 0,80 s | Die Synth-Labels brechen bei Reibung 1,0 nicht ein (Erwartung des Reviews widerlegt) |
| R5c_linear_A | 2026-12-13 | 3 | Hand-Labels 30 Hz, linear abgetastet, Ausführung mit Hold | wie R1 | – | 30 → 50 Hz, Hand-Hold | **9/16**; `lift` 100 % | Hold-Ausführung hebt R4 (6/16) deutlich |
| R5a_hold_A | 2026-12-13 | 3 | Hand-Labels 30 Hz, Hold-Abtastung, Ausführung mit Hold | wie R1 | – | 30 → 50 Hz, Hand-Hold | **11/16**; `place_3` 69 %, Haltedauer 0,87 s | Bestes 30-Hz-Ergebnis, sogar über 50 Hz (10/16). Gate Ebene 3 erfüllt |
| R5b_maxclose_A | 2026-12-13 | 3 | Hand-Labels 30 Hz, Max-Schließ-Abtastung | wie R1 | – | 30 → 50 Hz, Hand-Hold | **7/16** | Schlechter als hold |
| R6t_template_hold_A | 2026-12-13 | 3 | Real-Greifvorlage in den Halte-Intervallen (Start = Anheben − 0,3 s), sonst wie R5a | wie R1 | – | 30 → 50 Hz, Hand-Hold | **0/16**; Schließgrad 0,91, `grip_closed` 100 %, aber nur 13/48 Würfel angehoben (R5a: 44/48) | Die Real-Griffform (Daumen2 und Fingerspitzen ≈ 1,4 rad) passt nicht zu den Synth-Armbahnen: Die Hand steht 5,5–6,5 cm vom Würfel, die einrollenden Fingerspitzen schieben ihn weg (Bsp. demo_1: 3 cm seitlich), statt ihn zu umschließen |
| R6_squeeze0.1/0.2/0.3_hold_A | 2026-12-13 | 3 | Squeeze δ 0,1 / 0,2 / 0,3 (Modus `closure`, Schwelle 0,5) auf R5a | wie R1 | – | 30 → 50 Hz, Hand-Hold | je **7/16**; Kommando-Schließgrad 0,43/0,50 bei allen δ | **Ungültig.** Das Gewicht `(Schließgrad − 0,5)/0,2` ist bei Synth-Griffen (0,4–0,5) fast immer 0. Bei δ > 0 wurden aber alle Frames auf die Isaac-Lab-**Soft**-Grenzen (Faktor 0,9) geclippt; das krümmt die offenen Fingerspitzen um ≈ 5° vor und erklärt den Rückgang gegenüber R5a (11/16), siehe L2. Die alten Squeeze-Läufe unter Physik B wurden übersprungen. Fix: Modus `interval` (δ in den Halte-Intervallen, nur dort begrenzt) → R6i |
| R5c_linear_B | 2026-12-14 | 3 | R5c mit Physik B | wie R1 | – | 30 → 50 Hz, Hand-Hold | **11/16** (A: 9/16) | Linear bricht unter B nicht ein; die Abweichung A/B deutet auf Replay-Rauschen (→ R5a_hold_A_rep) |
| L2 | 2026-12-14 | 1 | Gelenkgrenzen Sim vs. Unitree-Dex3-URDF; Frames außerhalb | Cotrain-30-Hz | – | – | Harte Sim-Grenzen = URDF, außer thumb_1 (+0,127 rad Schließseite). Synth-Daten innerhalb (Offenpose 0 rad genau auf der Grenze). Real: index_0/middle_0 in 51–62 % der Frames bis 0,19 rad überstreckt (Kalibrier-Offset), Fingerspitzen ≈ 1 % bis 0,35 rad. Greifpose, Vorlage und `sim_grasp` innerhalb | Kein Clipping der Offen-Phase für v2, keine Änderung der Env. Die „0,088 rad außerhalb“ aus R6 waren Soft-Grenzen. `eval_results/experiments/L2_joint_limits/` |
| R5a_hold_A_rep | 2026-12-14 | 3 | R5a identisch wiederholt (Determinismus) | wie R1 | – | wie R5a | **11/16**, Erfolg je Demo und Gelenkverlauf bitgleich (Δq = 0) | Replay deterministisch, Wiederholungsrauschen 0. Aber empfindlich auf kleine Störungen (5° Fingeroffset: 11 → 7/16), daher 1/16-Unterschiede vorsichtig lesen |
| R5a_hold_B | 2026-12-14 | 3 | R5a mit Physik B | wie R1 | – | wie R5a | **8/16** (A: 11/16) | Schwacher Synth-Griff verliert bei Reibung 1,0 drei Erfolge, bricht aber nicht ein |
| R6t_template_hold_B | 2026-12-14 | 3 | R6t mit Physik B | wie R1 | – | wie R6t | **0/16**; `lift` 69 %, Haltedauer 1,06 s | Wie unter A gescheitert |
| R6i_squeeze0.5_A | 2026-12-14 | 3 | Intervall-Squeeze δ 0,5 (Release `rest`) | wie R1 | – | 30 → 50 Hz, Hand-Hold | **0/16**; Kommando-Schließgrad 0,66/0,71, `lift` 100 %, `place_2` 69 %, `place_3` 0 % | Stärkerer Griff hebt jeden Würfel, aber beim Loslassen zieht die Hand den abgelegten Würfel wieder vom Turm (demo_1: gelb 8 mm angehoben und 4 cm seitlich, dann abgerutscht). Ursache: Das Intervall endet erst ≈ 15 Schritte nach dem Loslass-Beginn der Quelle, und das Synth-Loslassen öffnet nur bis Schließgrad ≈ 0,33. Fix: Release `early_open` → R6t_eo, R6i_sq*_eo |
| R6i_squeeze0.5_B | 2026-12-14 | 3 | R6i δ 0,5 (Release `rest`) mit Physik B | wie R1 | – | wie R6i | **3/16** | – |
| R6t_eo_A | 2026-12-14 | 3 | Vorlage mit Release `early_open` (Intervall endet beim Loslass-Beginn der Quelle, danach 0,3 s Offenpose) | wie R1 | – | 30 → 50 Hz, Hand-Hold | **0/16**; `lift` 62 %, `place_2` 6 % | Der Release-Fix hilft der Vorlage nicht: Sie scheitert schon am Greifen (Würfel wird weggeschoben) |
| R6i_sq0.5_eo_A / R6i_sq0.8_eo_A | 2026-12-14 | 3 | Intervall-Squeeze δ 0,5 / 0,8 mit Release `early_open` | wie R1 | – | 30 → 50 Hz, Hand-Hold | je **0/16**; Kommando-Schließgrad 0,64/0,70 bzw. 0,79/0,84, `lift` 100 %, `place_2` 81 % / 31 %, `place_3` 0 % | Der Würfel bleibt nach dem Loslassen jetzt auf dem Turm, liegt aber verkippt (8 mm zu hoch) und fällt später um. Der stärkere Druck mit der Synth-Griffform (nur Grundgelenke) verdreht ihn in der Hand. Je stärker, desto schlechter die Ablage |
| R6t_pre0_eo_A | 2026-12-14 | 3 | Vorlage erst ab dem Anheben (`pre_s` 0) + `early_open` | wie R1 | – | 30 → 50 Hz, Hand-Hold | **0/16**; `lift` 100 %, Schließgrad 0,87/0,91, `place_2` 38 % | Greift und hebt jetzt sicher, legt aber nicht ab |
| S3 (Sieger) | 2026-12-14 | 3 | Auswahl nach Plan: bester 30-Hz-Replay unter A, kein Einbruch unter B | – | – | – | **hold**: A 11/16, B 8/16. Linear 9/11, maxclose 7/–. Alle starken Varianten (Vorlage ×4, Squeeze ×3) unter A 0/16 | Die Synth-Armbahnen passen nur zum schwachen Synth-Griff. Ein starker Griff lässt sich nicht nachträglich auf die Hand-Labels setzen: Die Vorlage schiebt den Würfel weg, der Squeeze verdreht ihn. Starke Griffe brauchen eigene Armbahnen (Skript-Experte, Schritt 8) |
| D4 | 2026-12-14 | 1 | `cotrain_handcmd_30hz_v2hold`: Synth-Hände mit Hold-Abtastung (Sieger S3), 50 Real-Episoden (alle validity = 1), kein Megamix, Stats neu | `lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold` | – | – | 66 Episoden, 52.499 Frames. Replay direkt aus den Datensatz-Dateien (`--label_npz_dir`): **11/16** (= Sieger). Schließgrad beim Halten 0,41/0,48 | Validierung „Replay ≥ Sieger“ erfüllt, „Schließgrad beim Halten ≥ 0,8“ **nicht erfüllt**, weil keine starke Variante den Replay besteht. Kein Clipping der Offen-Phase (L2) |
| T1 | 2026-12-14 | 5 | Run 0b: wie Run 0 (ab Basis N1.7, 6000 Schritte, Batch 8, LR 1e-4), Daten D4, `save_total_limit` 2 | D4 | `cubestack_cotrain_v2hold_run0b` ckpt-6000, Loss 0,078 (Run 0: 0,0771) | – | trainiert (45 min) | Einzige Änderung gegenüber Run 0: Hand-Labels der Synth-Episoden hold statt linear abgetastet |
| E2_run0b | 2026-12-14 | 5 | Closed Loop von Run 0b, E2-Konfiguration | – | T1 ckpt-6000 | 30 Hz, h8, TE 0,01 Arme, Hände latest + hold | 0/10; `lift` 50 % (Run 0: 20 %), aber Haltedauer-Median 0,12 s, Hubhöhe 2,1 cm; `grip_closed` 0 %. Kommando-Schließgrad am Greifversuch Median 0,37 (Run 0: 0,42), Abstand Hand–Würfel am Versuch 6,5–7,5 cm (Demo-Replay beim Anheben: 4,9 cm). Kommando-Jerk 4554, Grenzsprung 0,083 rad. Inferenz 154 ms (p95 199 ms), TE-Überlappung 2 Chunks à 26 Env-Schritte | Hold-Labels ändern das Greifen kaum. Regel 7: Kommando ≤ 0,6 → Run 0c (Synth ×3). Die Hand steht beim Versuch 2 cm weiter weg als in den Demos |
| D5 | 2026-12-14 | 1 | v2hold mit Synth-Episoden ×3 (`oversample_lerobot_episodes.py`) | `lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold_synthx3` | – | – | 98 Episoden (48 Synth), 58.889 Frames, Synth-Anteil 6 % → 16 %, Stats neu | Daten für Run 0c |
| T2 (Run 0c) | 2026-12-14 | 5 | Training wie Run 0b, Daten D5 (Synth ×3) | D5 | `cubestack_cotrain_v2hold_synthx3_run0c` ckpt-6000 | basis N1.7, 6k Schritte, `save_total_limit 2` | Training sauber beendet (ckpt-5500/6000) | Zweiter und letzter Trainingslauf der Nacht |
| E2_run0c | 2026-12-14 | 5 | Closed Loop von Run 0c, E2-Konfiguration | – | T2 ckpt-6000 | wie E2_run0b | 0/10; `lift` 20 % (Run 0b: 50 %), Haltedauer- und Hubhöhen-Median 0; `grip_closed` 0 %. Kommando-Schließgrad am Greifversuch Median 0,41 (Run 0b: 0,37), Streuung ≤ 0,006; Abstand Hand–Würfel am Versuch 6,6–7,5 cm. Kommando-Jerk 4205, Grenzsprung 0,083 rad. Inferenz 150 ms (p95 194 ms). Reset 0,075 rad | Synth ×3 hebt den Schließgrad nicht. Regel 7 ergäbe erneut „Kommando ≤ 0,6“, aber das Maximum von 2 Trainingsläufen ist erreicht → kein weiteres Training. Run 6 (1-D-Griff) entfällt: Kommando ist niedrig, nicht gestreut |
| O3v2_run0c | 2026-12-14 | 4 | Orakel-Griff v2 mit Run 0c | – | T2 | E2 + `--oracle_grasp` | 0/10; `lift` 0 % (Run 0b: 20 %), `reach`/`contact` 100 %. Reset 0,075 rad | Auch Run 0c bringt die Hand nicht präzise genug an den Würfel |
| O5_run0c_openloop | 2026-12-14 | 5 | Open Loop von Run 0c (Traj. wie O4) | v2hold | T2 | Horizon 16 | MSE Arm/Hand: real 0,0052/0,0091, synth 0,0068/0,0051 (Run 0b: 0,0051/0,0080, 0,0113/0,0064). Greif-Timing ±0,3 s: real 6/9, synth 2/2 | Synth ×3 verbessert den Synth-Fit offline (Arm-MSE −40 %), ohne Wirkung im Closed Loop |
| X2_smoke | 2026-12-14 | 6b | Skript-Experte Einzelgriff, 3 Versuche, Physik A, rechte Hand, roter Würfel | – | – | Vorgriff 1,5 s, Absenken 0,6 s, Schließen 0,5 s (Template), Heben 10 cm/1 s, Halten 2 s | 0/3 nach Kriterium (≥ 8 cm), aber Würfel in allen 3 Versuchen stabil gehalten: Δz 5,7–6,5 cm über die ganzen 2 s Halten, Schließgrad 0,89–0,90. Ursache (FK aus Logs): Handgelenk beim Schließen 1,9 cm über dem Ziel (blockiert), Griff sitzt zu hoch; Würfel rutscht beim Heben ~2,5 cm in der Hand. Arm-Tracking sonst < 0,01 rad | Greifen funktioniert grundsätzlich. Debug-Varianten X2d (Griff −2 cm, Hub 14 cm) |
| X2_expert_A | 2026-12-14 | 6b | Skript-Experte wie X2_smoke, 50 zufällige Würfelposen (±3 cm), Physik A | – | – | wie X2_smoke | **7/50 (14 %)** ≥ 8 cm. Δz am Ende Median 6,5 cm; 40/50 halten ≥ 5 cm über 2 s, 10/50 rutschen sofort heraus (Δz max ~6 mm). Schließgrad 0,86–0,91. Erfolge fallen mit IK-Restfehler 2–6 cm zusammen (Ziel nicht ganz erreichbar → andere Armstellung). Wiederholung derselben Pose (Versuch 0) nicht identisch zu X2_smoke (5,9 cm → 0) | Gate (≥ 90 %) verfehlt. Griff hält meist, sitzt aber zu hoch und rutscht |
| X2_expert_B | 2026-12-14 | 6b | wie X2_expert_A, Physik B (Reibung Würfel/Finger 1,0, Masse 0,1 kg) | – | – | wie X2_smoke | **0/50**; Würfel hebt nie > 6 mm ab, Schließgrad 0,91 | Template-Griff hält nur unter Physik A. Gate klar verfehlt |
| E2r_timing | 2026-12-14 | 9 | Timing-Probe Run 0, h4, TE 0,01 Arme, 2 Episoden | – | T0 | E2r-Konfiguration | Inferenz Median 148–149 ms, p95 183–190 ms; 143 Abfragen/Ep.; Chunk 26 Env-Schritte, Nachplanen alle 7; TE-Überlappung Mittel 3,7 Chunks (min 1, max 4). 0/2. Reset 0,075 rad | Inferenz > 66 ms → h2 nicht echtzeitfähig |
| TE_h2_m001 | 2026-12-14 | 9 | **Nur Sim, nicht echtzeitfähig**: Run 0, h2 (Nachplanen alle 3 Env-Schritte), TE m = 0,01 nur Arme | – | T0 | wie E2r, `--action_horizon 2` | 0/10, `lift` 0 %; Kommando-Jerk 2068 (E2: 4182, E2r: 3378), Zustands-Jerk 1349; Sprung an Chunk-Grenzen 0,014 rad ≈ innerhalb 0,013; Überlappung 8,6 Chunks; Kommando-Schließgrad am Versuch 0,49; Inferenz 150/193 ms, 334 Abfragen/Ep. | Glatteste Armkommandos (Jerk −50 % ggü. E2), kein Effekt auf das Greifen |
| TE_h2_m01 | 2026-12-14 | 9 | **Nur Sim, nicht echtzeitfähig**: wie TE_h2_m001, m = 0,1 | – | T0 | wie TE_h2_m001 | 0/10, `lift` 0 %; Kommando-Jerk 2365, Zustands-Jerk 1541; Grenzsprung 0,012 rad (innerhalb 0,015); Kommando-Schließgrad 0,43; Inferenz 149/193 ms. Reset 0,075 rad | m = 0,1 (stärker auf älteste Chunks gewichtet) etwas weniger glatt als 0,01; beides ohne Lift |
| X2d_off2 | 2026-12-14 | 6b | Experten-Debug: Greifpose 2 cm tiefer (`--grasp_offset 0 0 -0.02`), 20 Versuche | – | – | sonst wie X2_expert_A, Physik A | 5/20 (25 %); Hubhöhe Median 4,5 cm, 3/20 rutschen heraus | Tiefer greifen hält schlechter |
| X2d_lift14 | 2026-12-14 | 6b | Experten-Debug: Heben 14 cm statt 10 cm, 20 Versuche | – | – | Physik A | **16/20 (80 %)**; alle gehaltenen Würfel ≈ 10,5 cm hoch, 4/20 rutschen sofort heraus | Bester Debug-Lauf. Bestätigung mit 50 Versuchen A und 20 Versuchen B |
| X2d_off2_lift14 | 2026-12-14 | 6b | Experten-Debug: beide Änderungen, 20 Versuche | – | – | Physik A | 8/20 (40 %); 10/20 rutschen sofort heraus | Kombination schlechter als nur Heben 14 cm |
| X2d_lift14_A50 | 2026-12-14 | 6b | Bestätigung X2d_lift14: 50 Versuche (gleiche Würfelposen wie X2_expert_A) | – | – | Heben 14 cm, Physik A | **47/50 (94 %)**, Hubhöhe Median 10,5 cm, 3/50 rutschen sofort heraus, Schließgrad 0,89 | **Gate Physik A erfüllt** |
| X2d_lift14_B | 2026-12-14 | 6b | wie X2d_lift14_A50, Physik B, 20 Versuche | – | – | Heben 14 cm, Physik B | **0/20**; Würfel hebt nie > 6 mm ab, Schließgrad 0,91 | Gate Physik B verfehlt: Real-Greifvorlage hält bei Reibung 1,0 / 0,1 kg nicht |
| X2v_lift14_A_video | 2026-12-14 | 6b | Präsentationsvideo Skript-Experte (`--video_dir`, `--enable_cameras`, neu im Skript) | – | – | Heben 14 cm, Physik A, Versuch 0 | Gehoben, Δz 10,5 cm, Schließgrad 0,89. Video: `eval_results/experiments/X2v_lift14_A_video/expert_griff_lift14_physikA.mp4` (2×2 Kopf-/Handgelenkkameras, 50 fps, 5,6 s) | Nur für die Präsentation |
| E1d_contact | 2026-12-14 | E1.1 | Kontaktdiagnose Skript-Experte (`--contact_diag`: Kraft, Reibung, Kontaktpunkt je Handglied gegen Würfel und Tisch), je 1 Versuch A und B | – | – | wie X2_smoke | Wirksame Reibung Finger–Würfel A 3,0/2,5, B 1,0/1,0 (`max`). **Mittelfinger stößt beim Absenken auf den Tisch** (bis 62 N, blockiert das Handgelenk). **Daumen drückt von oben auf die Oberkante** (100–125 N, Normale z-Anteil 0,63–0,98). Zeigefinger ohne Kontakt. A: Würfel hängt diagonal zwischen Daumen oben und Mittelfinger unten an +x, braucht Reibung/Normal bis 2,6. B: Daumen kippt den Würfel weg, Mittelfinger gleitet (0,98–1,00), danach kein Kontakt. Real-Vorlage = Daumen–Mittelfinger-Griff (Spalt 4,7 cm), Zeigefinger fast gestreckt | Geometrie falsch, nicht Kraft. Details `eval_results/experiments/E1d_contact/README.md` |
| E1a/E1b/E1c (ungültig) | 2026-12-14 | E1.2 | IK-Punkt Daumen–Zeige/Mittel/beide Finger (`--tcp`), Vorform `--open_extra 0,5`, Seitengriff-Drehungen `--grasp_rot`, Daumen weiter offen, seitliches Absenken | – | – | Physik B, je 10 | **Ungültig:** Das URDF-Modell liegt gegenüber der Sim 4,4 cm höher; die IK-Punkt-Ziele lagen deshalb 4,4 cm zu tief (≈ 2,4 cm unter der Tischplatte). Der Daumen schlug beim Absenken auf den Tisch (Nutzerbeobachtung im Video, `thumb_0` ohne Kommando −0,85 → −1,05 rad). Die scheinbaren Halte-Ergebnisse unter B (bis 10/10 bei ~6 cm) sind nicht verwertbar | Behoben: Laufzeit-Kalibrierung Modell → Sim aus der Handgelenkpose (Versatz (0,38; 0; 80,6) cm, Rotation 0,1°). Neue Prüfwerte je Versuch: IK-Punkt vs. Würfelmitte, tiefste Fingerspitze über dem Tisch |
| E1e_calib_smoke_A | 2026-12-14 | E1.2 | Kalibrierter IK-Punkt Daumen–Zeigefinger, Drehung (−60, −15, 0), 2 Versuche | – | – | Physik A | 0/2. IK-Punkt 0,3 cm an der Würfelmitte, tiefste Spitze 1,2 cm über dem Tisch (kein Tischkontakt mehr). Hand schließt ohne Würfelkontakt (Hub 0,3 cm) | Real-Vorlage schließt den Zeigefinger kaum (Spalt Daumen–Zeige 8,1 cm). IK-Punkt Daumen–Zeige passt nicht zur Vorlage, Vorlage ist ein Daumen–Mittelfinger-Griff (4,8 cm) |
| E1f_tm_A / E1f_tm_B | 2026-12-14 | E1.2 | Kalibrierter IK-Punkt Daumen–Mittelfinger, Drehung (−30, −15, −15), je 10 Versuche | – | – | A / B | A 10/10, B 10/10 | Erster robuster Griff unter B. Daumen–alle-Finger (`thumb_fingers`) 0/10 (kein Kontakt) |
| E1_gate_A / E1_gate_B | 2026-12-14 | Gate E1 | Griff E1f, 50 Versuche, ±3 cm, Gier ±20° | – | – | A / B | A 48/50 Hub, 47/50 gate-konform (94 %), Schlupf Median 0,11 cm. B 45/50 Hub, 44/50 gate-konform (88 %, **Gate verfehlt**): 4 Würfel rutschen ~4 mm heraus, 1 × 2,7 cm | Fehlversuche ohne geometrischen Unterschied → Schließkraft zu knapp |
| E1h_sq02_B / E1h_sq02_A | 2026-12-14 | Gate E1 (2. Versuch) | wie E1_gate + `--close_squeeze 0.2` (Schließziel 20 % über die Schließpose hinaus) | – | – | B / A | **B 50/50 gate-konform**, Schlupf Median 0,35 cm, max 0,46 cm, Schließgrad ≥ 0,985. **A 48/50 (96 %)**, Schlupf Median 0,24 cm; Fehlversuche #17 (Schlupf 2,2 cm), #30 (kein Hub) | Gate E1 für den Seitengriff erfüllt (A und B ≥ 90 %). Nutzer-Feedback: Daumen greift seitlich statt mit dem Pad → Pad-Pinch (E1i) |
| E1i_pad_r1_B / r2_B / r3_B | 2026-12-14 | E1.2 | Pad-Pinch Daumen–Mittelfinger (Schließpose −0,349 −0,26 0 0,307 0,208 1,571 0, Pads 8°/15°, Spalt 3,9 cm), Vorform `flex` (thumb_0 fest), Drehung r1 (−30, −15, 30) / r3 (0, −30, −75), je 20 Versuche, Gier ±20° | – | – | B | r1 20/20, Schlupf Median 0,06 cm, max 0,81 cm, Spitzen ≥ 3,4 cm über Tisch. r3 20/20, Schlupf max 0,71 cm, Spitzen ≥ 1,3 cm | r1 = Standard für `pad_middle` (Hand stärker nach vorn/unten geneigt, Nutzerwunsch). r2 (−30, −15, 15), Wiederholung nach Isaac-Absturz: 20/20, Schlupf Median 0,02 cm, max 0,05 cm, Schließgrad (zur Schließpose) ≥ 0,87, Spitzen ≥ 3,4 cm → bester Halt. Video `E1v_pad_r1_A_video` |
| E1j_index_search | 2026-12-14 | E1.2 | Dreifinger-Griff Daumen + Zeige + Mittel (nur Kinematik) | – | – | – | Nicht machbar: Zeige- und Mittelspitze mind. 5,8 cm auseinander (> 4 cm Würfelfläche), Mittelpad dann ~40° verdreht | Stattdessen zweiter Pad-Pinch Daumen–Zeigefinger (`pad_index`, Pose −0,947 −0,654 0 0,873 0,776 0 0, Pads 24°/14°, Spalt 4,0 cm, Mittelfinger gestreckt), Drehung (−60, −15, 15). `--strategy random` wählt je Versuch zufällig |
| E1j_padidx_B / E1j_random_B | 2026-12-14 | E1.2 | Pad-Pinch Daumen–Zeigefinger (`--strategy pad_index`) bzw. Zufallswahl je Versuch (`random`), je 20 Versuche, Gier ±20° | – | – | B | pad_index 20/20, Schlupf max 0,06 cm, Schließgrad ≥ 0,94, Spitzen ≥ 2,9 cm. random 20/20 (10 × pad_middle, Schlupf max 0,07 cm; 10 × pad_index, 0,05 cm) | Video `E1v_padidx_A_video` |
| E3s_smoke_A | 2026-12-14 | E3 (Smoke) | Gesamtaufgabe Rot → Gelb → Grün, `cubestack_scripted_expert.py`, erste breite Randomisierung (x bis 0,46), 5 Episoden | – | – | A | 2/5. Alle Fehlschläge: Würfel bei x 0,40–0,46 außer Reichweite (IK-Fehler 14–72 mm) | Randomisierung auf erreichbaren Bereich begrenzt (Kinematik-Prüfung `reach_check2.py`) |
| E3s_smoke2_A / E3s_smoke2_B | 2026-12-14 | E3 (Smoke) | wie E3s_smoke, Randomisierung `wide` (x 0,28–0,36, \|y\| 0,08–0,22, Gier ±20°), 10 Episoden | – | – | A / B | **A 10/10, B 10/10**, ~16 s je Episode, Absetzfehler Rot/Gelb ≤ 0,38 cm, beide Arme und Griffe genutzt | Platzier-Metrik für den letzten Würfel nach Env-Abbruch korrigiert. Video `E3v_A_video_s0` (1/1) |
| E1_gate2_A / E1_gate2_B | 2026-12-14 | **Gate E1** | Pad-Pinch, Zufallswahl je Versuch, nur Default-Werte (`--strategy random`, `--lift_dz 0.10`), 50 Versuche, ±3 cm, Gier ±20° | – | – | A / B | **A 50/50, B 50/50 gate-konform** (Hub, Schlupf < 1 cm, Schließgrad ≥ 0,8). A: Schlupf Median 0,07 cm, max 0,13 cm, Schließgrad ≥ 0,90. B: 28 × pad_middle, 22 × pad_index, Schlupf Median 0,03 cm, max 0,06 cm, Schließgrad ≥ 0,87. Hub Median 9,9 cm | **Gate E1 bestanden.** Schließgrad gegen die eigene Schließpose (`closure_vs_close_pose_hold`), weil die alte Kennzahl gegen die Real-Vorlage misst |
| E2_gate_A / E2_gate_B | 2026-12-14 | **Gate E2** | Pick-and-Place ein Arm: nur Rot aufs Stapel-Band (`--num_cubes 1`), Randomisierung `wide`, Griff zufällig, 50 Episoden, Seed 100 | – | – | A / B | **A 50/50, B 50/50** | **Gate E2 bestanden** (≥ 85 %) |
| E3_gate_A / E3_gate_B | 2026-12-14 | **Gate E3** | Gesamtaufgabe Rot → Gelb → Grün, beide Arme (Wahl nach Tischseite/IK), Griff zufällig, Randomisierung `wide` (x 0,28–0,36), 100 Episoden, Seed 200, 50 Hz | – | – | A / B | **A 97/100, B 99/100** | **Gate E3 bestanden** (≥ 70 %). Alle Fehlschläge: Rot bei x ≈ 0,28 nicht gehoben (Reichweitengrenze nahe der Tischmitte), Folgefehler bei Gelb/Grün. Untergrenze für E4 auf x 0,30 angehoben |
| E3h30_smoke_A / E3h30_smoke_B | 2026-12-14 | E3 (30 Hz) | Gesamtaufgabe mit Regeltakt 30 Hz (dt 1/210, Dezimierung 7), 10 Episoden | – | – | A / B | **A 10/10, B 10/10** | Haupt-Eval danach auf 30 Hz umgestellt (Nutzerentscheid), Check `E3h30_envdefault_A` 3/3 |
| X1_short_wide_A | 2026-12-15 | 4 (Test) | Run X1 (`synth_expert_v1` + 50 reale Ep., 30k Schritte, Loss 0,070), kurze Test-Eval h4, 30 Hz, Würfel `wide`, 3 Episoden à 20 s | `lerobot_cubestack_x1` | X1 ckpt-30000 | h4 | **0/3.** Ep. 1: Rot gegriffen und aufs Band gesetzt, Gelb gegriffen, aber neben Rot abgesetzt, Grün aus Zeitgründen nicht mehr. Ep. 2/3: Arm schwebt ~7 cm vor Rot und bleibt stehen. Inferenz 150 ms | Erstmals Greifen + Ablegen im Closed Loop. 20 s zu kurz (Experte 15–24 s) → Eval-Dauer auf 40 s erhöht (Nutzerentscheid) |
| E4_rec_A1–A4 / B1–B4 | 2026-12-14 | E4 | Produktion `synth_expert_v1`: 8 × 70 Episoden, 30 Hz, Tempo ±20 %, DART 0,01 glatt, Würfel `wide`, Physik A/B im Wechsel | → `synth_expert_v1` | – | A / B | **A 265/280 (95 %), B 276/280 (99 %) → 541 Episoden, 285 329 Frames**, 4,4 GB; HDF5 233 MB | Nur erfolgreiche Episoden im Datensatz; Videos (mpeg4) mit torchcodec lesbar, Frame-Zahlen Video = Parquet (Stichprobe 15) |
| E4_replayfix | 2026-12-15 | E4 (Werkzeug) | Replay-Reset: Würfel erst parken, ein Physikschritt, dann Zielpose (wie Aufnahme: `env.reset()` + 25 Halteschritte) | E4_rec_A1, 10 Ep. | – | A | vorher 20 %, danach **10/10** (Labels und ausgeführte Aktionen); Startfehler Würfel 0, Roboter 0,001 rad | Ursache: überlappte die Zielpose eines Würfels die alte Pose eines anderen, schob PhysX ihn im ersten Schritt 7–18 cm weg. Kein Datenfehler |
| E4_gate | 2026-12-15 | Gate E4 | Replay der **Labels** (ohne DART-Rauschen, offen), je Batch 25 | `synth_expert_v1` | – | A / B | **A 86/100 (86 %) ✗, B 95/100 (95 %) ✓**; Schließgrad im Griff ≥ 0,855 (alle 1623 Griffe ≥ 0,8) ✓; 541 Ep. ✓ → **GATE_E4_FAILED** | Fehler fast nur beim Absetzen (Gelb ~5 cm neben Rot bzw. Grün neben Gelb); Labels wurden so nie ausgeführt, der Griffversatz-Ausgleich stammt aus der verrauschten Ausführung. Kein Training |
| E4_gate_exec | 2026-12-15 | E4 (Diagnose) | Replay der **ausgeführten Aktionen** (`actions_executed`), je Batch 25 | `synth_expert_v1` | – | A / B | **A 96/100 (96 %), B 99/100 (99 %)** | Aufnahme ist reproduzierbar. Ob das als Replay-Kriterium gilt, entscheidet der Nutzer |
| EVALFIX_reset | 2026-12-15 | Werkzeug | `eval_cubestack_groot.py`: `hard_reset` (Startpose halten bis Arm-Abweichung < 0,02 rad, dann Würfel-Reset), `episode_length_s` an `--max_steps` gekoppelt, Default 40 s | – | – | – | Startabweichung ab Episode 2 vorher 0,15–0,48 rad (Run 0/0b/0c), X1_short 1,07 rad; nachher 0,008 rad in allen Resets | Alle Closed-Loop-Evals vor dem Fix sind ab Episode 2 verfälscht (Nutzerbefund). Jerk ist davon nicht messbar betroffen (r = 0,02, Belege D20) |
| X1_short2_wide_A | 2026-12-15 | 4 (Test) | X1 ckpt-30000 mit korrigiertem Reset, 40 s, Physik A, `wide`, 3 Episoden, h4 | `lerobot_cubestack_x1` | X1 ckpt-30000 | h4 | **0/3**; reach/contact/lift 3/3, Gelb auf Rot 0/3, max. Hub 8,7–10,2 cm, Arm-Jerk 471–497 (Demo-Niveau) | Greifen und Heben stabil, Absetzen nicht. Erstmals glatte Bewegung |
| X1_s20_wide_B | 2026-12-15 | 4 | 20er-Serie Physik B (Nutzerwunsch), nach 6 Episoden abgebrochen (Nutzer: GPU für X1c) | `lerobot_cubestack_x1` | X1 ckpt-30000 | h4 | **0/6**; lift 5/6, Gelb auf Rot 1/6 (aus Episoden-Logs rekonstruiert, kein `results.json`) | Offset-Serie `--hand_close_offset 0.15` vorbereitet, nicht gelaufen |
| X1c | 2026-12-15 | 4 | Weitertraining ab X1 ckpt-30000 um 60k Schritte, frischer Warmup (5 %), LR 1e-4, Batch 8; Checkpoints alle 10k, nach bf16 konvertiert (Inferenz identisch) | `lerobot_cubestack_x1` | X1c ckpt-10k…60k | – | Laufzeit 6,9 h, `train_loss` 0,027, EMA-Ende 0,0136 | Warmup hebt den Loss kurz auf ~0,05 |
| X1c_{10..60}k_wide_B | 2026-12-15/16 | 4 | Closed Loop je X1c-Checkpoint, Physik B, `wide`, 40 s, 10 Ep., h4 | – | X1c 10k–60k | h4 | Erfolg **0, 0, 1, 1, 1, 1 /10**; lift 0/2/3/7/5/7; Gelb auf Rot 0/0/1/1/2/3; Arm-Jerk 1009 → 511 | X1 war untertrainiert: mehr Training verbessert Teilmetriken und Glätte, Erfolg bleibt bei 1/10. Erste Erfolge des Projekts (30k Ep. 4, 651 Schritte) |
| X1h40 | 2026-12-16 | 4 | Action-Chunk 40 statt 16 (`cubestack_config_abs_h40.py`), neu ab Basis N1.7, 30k Schritte, sonst wie X1 | `lerobot_cubestack_x1` | X1h40 ckpt-10k/20k/30k | – | Laufzeit 3,5 h, `train_loss` 0,063, letzter Loss 0,018 | – |
| X1h40_{10,20,30}k_wide_B | 2026-12-16 | 4 | Closed Loop wie X1c (h4-Ausführung, 4 von 40 Schritten je Anfrage) | – | X1h40 10k–30k | h4 | Erfolg **0, 0, 3 /10**; lift 0/4/4; Gelb auf Rot 0/2/3; Grün auf Gelb 0/0/3; Arm-Jerk 709/465/527. Erfolge nach ~500 Schritten (≈17 s, Experten-Tempo) | **Bestes Modell bisher.** Längere Chunks bringen bei 30k Schritten mehr als X1c mit 90k |
| OL_all | 2026-12-16 | 5 | Open Loop 15 Checkpoints × 3 Sets (Expert-Training Ep. 0/100/200/300/400; Real gesehen = BlockStacking 0/14/24/34/49; Real ungesehen = BlockStacking 84–284 aus `lerobot_groot_megamix`), Horizon 16 | `lerobot_cubestack_x1`, `lerobot_groot_megamix` | Megamix, Run 0/0b/0c, X1, X1c, X1h40 | Horizon 16 | Arm-MSE Expert: X1-Familie 0,0016–0,0072, Run 0–0c/Megamix 0,031–0,075. Real ungesehen: Run 0–0c 0,014–0,016, X1-Familie 0,018–0,049 (Megamix 0,003, hat alle 301 gesehen) | Open Loop sagt den Closed-Loop-Erfolg nicht voraus (X1h40 30k nicht besser als X1c 60k). Expert-Anteil 85 % verschlechtert die Real-Vorhersage. Heatmap: Belege D18 |
| X1c2 | 2026-12-16 | 4 | Weitertraining ab X1c ckpt-60000 um weitere 60k (gesamt 150k), frischer Warmup, sonst wie X1c | `lerobot_cubestack_x1` | X1c2 ckpt-10k…60k | h4 | `train_loss` 0,019; Closed Loop (Physik B, 10 Ep.) 10k–60k: Erfolg 0, 0, 0, 1, 1, **5** /10; lift 0/5/7/5/7/9; Gelb auf Rot bei 60k 5/10; Arm-Jerk 717 → 553 (40k), 528 (50k), 650 (60k) | Erneuter Warmup kostet wieder Leistung, danach Erholung. Bei 60k (150k gesamt) bestes Modell mit 5/10. Sprung 1 → 5 bei n = 10 statistisch unsicher |
| X1h40c | 2026-12-16 | 4 | Weitertraining ab X1h40 ckpt-30000 um +60k (gesamt 90k), frischer Warmup, Action-Chunk 40 (`cubestack_config_abs_h40.py`), sonst wie X1c | `lerobot_cubestack_x1` | X1h40c ckpt-10k…60k | h4 | Training fertig (17.12. ~00:30), bf16, auf HF `checkpoints/X1h40c/` | Frage: Bringt längeres Training mit Chunk 40 mehr als X1c2 (5/10 bei 150k)? |
| X1h40c_{10..60}k_wide_B | 2026-12-17 | 4 | Closed Loop wie X1h40 (Physik B, `wide`, 40 s, 10 Ep., h4) | – | X1h40c 10k–60k (= Expert-Mix Chunk-40 40k–90k) | h4 | Erfolg **0, 0, 0, 1, 1, 2 /10**; Lift 6/3/0/5/7/7; Gelb auf Rot 1/0/0/2/3/4; Grün auf Gelb 0/0/0/1/1/2; Arm-Jerk (Median) 619/498/492/364/403/343. Erfolge: 40k Ep. 9 (Schritt 485), 50k Ep. 7 (469), 60k Ep. 4 (512) und Ep. 7 (489) | Neuer Warmup kostet erneut Leistung (Einbruch auf 0/10 bei 40k–60k gesamt), danach Erholung auf 2/10 bei 90k. Bleibt unter Chunk-40 30k (3/10) und unter Expert-Mix 150k (5/10). **Abgabemodell bleibt Expert-Mix 150k.** Ruhigere Bewegung (Jerk 343 statt 650) |
| E4r_smoke_A / E4r_dart2_A | 2026-12-14 | E4 (Smoke) | Aufnahme `--hdf5_out`, Tempo ±20 %, DART 0,01 (Schritt-Rauschen) bzw. 0,02 (glatt), direkte Konvertierung `expert_hdf5_to_lerobot.py` | – | – | A | 4/4 bzw. 2/3. Labels glatt (Jerk 9–24, real 51), Schritt-Rauschen machte den Zustand ruckig (Jerk 268) → glattes DART (Stützwerte alle 0,5 s, Min-Jerk): Jerk 19–21. Startpose = Unitree-Pose (Arme ≤ 0,008 rad, Hände ≤ 0,075 rad). GR00T-`stats.py` läuft | Datensatz in GR00T-Reihenfolge (Hände umsortiert wie die Real-Daten). Direkte MP4-Konvertierung: ~25 s und 10 MB je Episode (Re-Render-HDF5 wäre 600 MB je Episode) |
| E1f_tf_A / E1f_tf_B | 2026-12-14 | E1.2 | Griff Daumen–alle-Finger (`thumb_fingers`), Gegenstück zu E1f_tm, je 10 Versuche | – | – | A / B | `lift` 0/10 (A und B), kein Kontakt | Nachgetragen beim Repo-Cleanup (16.12.); Ergebnis war nur in der Zeile E1f_tm erwähnt. Ordner `E1f_tf_{A,B}` |
| V2hold_replay_A | 2026-12-14 | 3 | Replay der v2hold-Hand-Labels (Ordner `V2hold_labels`, 16 npz-Demos), Physik A | wie R1 | – | 30 → 50 Hz, Hand-Hold | **11/16**; `place_3` 69 %, Haltedauer 0,9 s | Nicht eindeutig zugeordnet, archiviert (Cleanup 16.12.). Ergebnis deckungsgleich mit R5a_hold_A, vermutlich dessen Label-Export für Datensatz D4 |
| E4r_smoke_A_video | 2026-12-14 | E4 (Smoke) | Einzelvideo `expert_episode_3_grid.mp4` aus E4r_smoke_A | – | – | A | – | Nicht eindeutig zugeordnet, archiviert (Cleanup 16.12.). Gehört zur Zeile E4r_smoke_A |
| O3v2_run0b | 2026-12-14 | 4 | Orakel-Griff v2 mit Run 0b (kein Schließen vor Schritt 25, 5 Schritte in Folge < 5 cm, Wiederöffnen nach Fehlgriff) | – | T1 | E2 + `--oracle_grasp` | 0/10; `lift` 20 % (Ep. 1: 8,1 cm, Ep. 4: 6,7 cm); in 3/10 Ep. kommt die Hand nie < 5 cm an einen Würfel; 13 von 15 Schließvorgängen enden als Fehlgriff | Auch mit regelbasiertem Griff kaum Anheben: Die Armführung des Modells bringt die Hand nicht präzise genug an den Würfel. Engpass ist das Anfahren, nicht nur die Hand |
| O4 | 2026-12-14 | 5 | Open Loop von Run 0b (Traj. wie O2) | v2hold | T1 | Horizon 16 | MSE Arm/Hand: real 0,0051/0,0080, synth 0,0113/0,0064. Greif-Timing ±0,3 s: real 5/9, synth 1/2 | Praktisch wie Run 0 (O2). Plots: `eval_results/experiments/O4_run0b_openloop/` |
| X2 (Versuch 1) | 2026-12-14 | 6b | Skript-Experte Einzelgriff, erster Lauf | – | – | – | Abbruch vor dem Start: Argument `--enable_pinocchio` fehlte | Behoben, Lauf nach Run 0c. IK offline geprüft: rechte Hand 0–0,14 cm Fehler, linke Hand an manchen Posen 1,7–5 cm (Gelenkgrenzen); der Gate-Test nutzt den roten Würfel mit der rechten Hand |
| D3 | 2026-12-13 | 1 | Kommando-Konvention der Megamix-Plate-Tasks (`G1_Dex3_*`) | Megamix (roh) | – | – | Gleiche Gelenknamen; Arm-Lag 4–5 Frames (CubeStack 2), Arm-MAE 0,013–0,031 (0,006); Daumen0-Zustand eingefroren in PickBottle/Charger/Snack (R) und PickDoll (L); Hand-Lücke > 0,1 rad in 84–100 % der Frames | Andere Konvention → ausschließen oder maskieren. `eval_results/experiments/D3_megamix_cmd_gap/` |

Alle Megamix-Läufe (M-A bis M-E) zeigen im Video dasselbe Fehlerbild: Die Arme erreichen den
richtigen Würfel. Die Hände bleiben offen, der Würfel wird geschoben oder kippt, nichts wird
angehoben. Ergebnisse und Videos liegen in
[`eval_results/groot_cubestack/validation_v5_executor/`](../../eval_results/groot_cubestack/validation_v5_executor/README.md).
Der Reset war bei allen Läufen in Ordnung (`reset_max_dev_rad` = 0,075).

### Befunde D2: Synth vs. Real

Bericht: [`eval_results/data_diff/data_diff_report.md`](../../eval_results/data_diff/data_diff_report.md)

| Größe | Real | Synth |
|---|---|---|
| Greif-Ereignisse pro Episode (links / rechts) | 1,7 / 2,4 | 0,0 / 0,5 |
| Schließgrad des Commands im Griff | 0,96 | 0,58 (rechts) |
| Command-Zustand-Lücke im Griff | 0,22–0,25 rad | Lücke nur in 1–10 % der Frames |
| Dauer bis zum Schließen | 4–5 s | 1,2 s |
| Episodenlänge | 32,5 s | 6,5 s |
| mittlere Arm-Geschwindigkeit | 0,095 rad/s | 0,315 rad/s |
| Arm-Jerk | 51 | 224 |
| Startpose | Unitree-Pose | Nullpose (max. Armabweichung 0,53 rad) |
| PCA, cos(PC1) Real vs. Synth | 0,43 / 0,49 | |

Größte Verteilungsunterschiede (W1 normiert auf die Real-Standardabweichung):

| Gelenk | W1/std | Synth außerhalb des Real-Bereichs |
|---|---|---|
| R_thumb0 (state) | 3,07 | 70 % |
| R_sh_pitch (action) | 2,49 | 81 % |
| L_thumb1 (action) | 2,25 | 15 % |
| R_index0 (action) | 1,72 | 30 % |

Im Real-Datensatz steigt der Schließgrad des Commands beim Griff auf ≈ 0,9 und bleibt dort. Die
eine Synth-Episode mit erkanntem Griff (rechts) zeigt eine kurze Spitze und fällt nach ≈ 1 s auf
≈ 0,3 zurück.

Ergänzungen (Ereignis-Segmentierung, Normierung, Bilder):
- Real: Griff in 96 % der Episoden, Ankunft → Griff ≈ 0,6 s, Haltedauer ≈ 5 s. Synth: links nie,
  rechts in 38 %, Haltedauer 0,15 s (gegen die Real-Greifpose gemessen).
- Synth-Hände öffnen bis exakt 0 rad. Real bleibt bei 0,02 rad und mehr. Dadurch liegen die
  Daumen-2- und Finger-1-Gelenke zu 64–85 % der Synth-Frames außerhalb des Real-Wertebereichs.
- Die Real-„Offen“-Pose (index0/middle0 bei ±0,19 rad) liegt teilweise außerhalb der Sim-Gelenkgrenzen
  und wird dort auf 0 begrenzt (sichtbar in den Eval-Hand-Plots).
- Bilder: Die Real-Kamera sitzt näher und blickt steiler auf den Tisch; Hände und Würfel erscheinen
  größer. Die Real-Videos sind AV1 und werden jetzt mit PyAV dekodiert.
- Prompts: Synth „Pick up the cubes and stack them.“, real „stack three block“. `validity` ist überall 1.

Die Hand-Posen für Schließgrad und Schwellwert (`hand_poses.json`) wurden aus den Real-Commands
abgeleitet:
- offen: Median der ersten 0,3 s
- Griff: Median der 15 % der Frames, die am weitesten von „offen“ entfernt sind
- Vorlage (`template`, für Schritt 3): Mittel der Real-Commands mit Schließgrad 0,85–0,95

### Offline-Test X1 (Executor)

| Test | Erwartet | Ergebnis |
|---|---|---|
| Default `linear`, ohne TE | Arm und Hand 0,6 | ✅ |
| `hand_resample hold` | Arm `[0; 0,6; 1,2; 1,8; 2,4]`, Hand `[0; 0; 1; 1; 2]` | ✅ |
| TE auf Arme, `hand_mode latest` | Arm 0,5, Hand 1,0 | ✅ |
| Hysterese 0,6 / 0,4 | `[0, 1, 1, 1, 0, 0]` | ✅ |
| `raw_action(step)` | neuester Chunk-Wert | ✅ |

## Datensätze und Checkpoints

Alle Datensätze liegen lokal unter `IsaacLab/Datasets/`, alle Modelle unter `Groot/outputs/`.

| Version | Inhalt | Frames | Stats |
|---|---|---|---|
| `lerobot_cubestack_groot_abs_handcmd_30hz` | 16 Synth-Episoden | 3195 | neu |
| `lerobot_cubestack_groot_cotrain_handcmd_30hz` | 16 Synth- + 50 Real-Episoden | 52.499 | neu (die alten Stats waren veraltet) |
| `lerobot_groot_megamix_handcmd_30hz` | 3168 Episoden | 2.590.710 | neu |

| Checkpoint | Basis | Schritte | Loss |
|---|---|---|---|
| `cubestack_abs_handcmd_30hz` ckpt-3000 | GR00T-Basis | 3000 | 0,32 |
| `cubestack_cotrain_handcmd_30hz` ckpt-5500 / ckpt-6000 | GR00T-Basis | 6000 | 0,0771 |

Für künftige Läufe gilt `save_total_limit=2` mit Speichern alle 2000 Schritte.

## Geplant (nächste Zeilen)

| ID | Ebene | Variable | Checkpoint / Daten | Executor | Erwartung |
|---|---|---|---|---|---|
| E1 | 5 | Basis-Eval von Run 0 (10 Ep., Unitree-Start, synth. Prompt) | T0 ckpt-6000 | 30 Hz, h8, TE 0,01 auf alle Dims | Reach/Contact ja, `lift` selten |
| E2 | 4 | Hände ohne TE, mit Hold | T0 | E1 + `--hand_mode latest --hand_resample hold` | höherer max. Schließgrad, `grip_closed` ↑ |
| E3 | 4 | E2 + Hand-Schwellwert (0,6/0,4) | T0 | E2 + `--hand_threshold_json` | konsistentes Schließen; `lift` ↑, falls die Arme präzise genug sind |
| E3z | 5 | Bester Executor aus der Nullpose | T0 | bester aus E1–E3 + `--start_pose zero` | zeigt, wie viel die Startpose kostet |
| R5a/b/c | 3 | 30-Hz-Hand-Labels: hold / maxclose / linear, jeweils mit Hold-Ausführung | Replay | – | hold oder maxclose ≥ 10/16 |
| R6 | 3 | Squeeze δ ∈ {0,1; 0,2; 0,3} auf der besten R5-Variante | Replay | – | δ hebt den Erfolg |
| R6t | 3 | Real-Greifvorlage in den Halte-Intervallen statt δ | Replay | – | ≥ beste δ-Variante |
| R7 | 3 | Beste Variante mit Reibung 1,0 und Würfelmasse 0,1 kg (nur Diagnose) | Replay | – | Wenn der Erfolg einbricht, hängt er an der hohen Reibung |

Jeder Eval-Lauf umfasst mindestens 10 Episoden. Gespeichert werden die Phasenmetriken und die
Hand-Logs (Command und Zustand).
