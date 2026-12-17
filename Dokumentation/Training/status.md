# Status SFT-Plan v3 (neueste Einträge oben)

Details und Zahlen pro Experiment: [`experiments.md`](experiments.md).

## 2026-12-17: Expert-Mix Chunk-40 40k–90k (X1h40c) fertig: höchstens 2/10, Abgabemodell bleibt Expert-Mix 150k

- **Ergebnisse** (Closed Loop: Physik B, `wide`, 40 s, je 10 Episoden, h4):

  | Modell (Lauf-ID) | Schritte gesamt | Erfolg | Lift | Gelb auf Rot |
  |---|---|---|---|---|
  | Expert-Mix Chunk-40 40k–90k (X1h40c) | 40k–90k | 0, 0, 0, 1, 1, 2 /10 | 6, 3, 0, 5, 7, 7 /10 | 1, 0, 0, 2, 3, 4 /10 |

- **Folgerung:** Wie bei X1c bricht die Leistung nach dem neuen Warmup zunächst ein (0/10 bei 40k–60k gesamt) und erholt sich bis 90k auf 2/10. Das ist schlechter als Chunk-40 30k (3/10) und als Expert-Mix 150k (5/10). Bei n = 10 ist der Unterschied zu 3/10 nicht signifikant. Die Bewegungen sind glatter (Arm-Jerk-Median 343 bei 90k).
- **Abgabemodell bleibt Expert-Mix 150k (X1c2 ckpt-60000).**
- Checkpoints 10k–60k (bf16) auf HF unter `Fichtl00/GR00T-N1.7-CubeStack-X1`, `checkpoints/X1h40c/`. Model Card, README und `RUNS_MANIFEST` sind aktualisiert.

## 2026-12-16 (Nachmittag): Expert-Mix 150k (X1c2 ckpt-60000) bestes Modell (5/10), Expert-Mix Chunk-40 30k (X1h40) 3/10

- **Ergebnisse** (Closed Loop: Physik B, `wide`, 40 s, je 10 Episoden, h4, Reset korrigiert). Werte je Checkpoint aus
  `eval_results/experiments/<Lauf>_<Schritt>_wide_B/results.json`. „Gelb auf Rot“ = `phase_place_2`;
  Erfolg = voller Turm = `phase_place_3`.

  | Modell (Lauf-ID) | Schritte gesamt | Erfolg | Lift | Gelb auf Rot |
  |---|---|---|---|---|
  | Expert-Mix 40k–90k (X1c) | 40k–90k | 0, 0, 1, 1, 1, 1 /10 | 0, 2, 3, 7, 5, 7 /10 | 0, 0, 1, 1, 2, 3 /10 |
  | **Expert-Mix Chunk-40 10k–30k** (X1h40) | 10k–30k | 0, 0, **3** /10 | 0, 4, 4 /10 | 0, 2, 3 /10 |
  | **Expert-Mix 100k–150k** (X1c2) | 100k–150k | 0, 0, 0, 1, 1, **5** /10 | 0, 5, 7, 5, 7, 9 /10 | 0, 1, 1, 1, 6, 5 /10 |

  Korrektur (17:00): Die frühere Aussage „X1c2 bringt keinen Fortschritt“ beruhte auf 10k–40k und ist überholt.
  Korrektur (Cleanup 16.12.): Die Spalte „Gelb auf Rot“ zeigte vorher nur Spannen (z. B. „0 → 5/10“); jetzt alle Werte aus `phase_place_2`.
  Zuordnung Klarname ↔ Lauf-ID: [`experiments.md`](experiments.md) (Tabelle oben) und [`RUNS_MANIFEST.md`](../../eval_results/RUNS_MANIFEST.md).
- **Folgerung:** Expert-Mix 30k (X1) war deutlich untertrainiert: Expert-Mix 150k (X1c2 ckpt-60000) erreicht 5/10. Der längere Action-Chunk (40 statt 16) ist pro Schritt effizienter (Expert-Mix Chunk-40 30k: 3/10). Jeder neue Warmup kostet zunächst Leistung. Bei n = 10 sind die Unterschiede statistisch unsicher.
- **Open Loop:** OL_all (15 Checkpoints × 3 Sets, u. a. Expert-Mix, Co-Training, Multitask-Megamix 324k) ist fertig, Heatmap in den Belegen (D18). Sie sagt den Closed-Loop-Erfolg nicht voraus. Der Expert-Anteil von 85 % verschlechtert die Vorhersage auf echten Daten.
- **Lizenzen auf HF korrigiert** (Nutzerauftrag, nur Masterprojekt):
  - `GR00T-N1.7-CubeStack-*` (5 Repos) → NVIDIA Open Model License;
  - `Unifolm-VLA_mix` und `Unifolm-VLA_real` → CC BY-NC-SA 4.0.
- **Belege** für den Abschlussvortrag: `Dokumentation/Praesentation/Belege/`.
- **Gelöscht** (Nutzerfreigabe): alte Outputs `cubestack_abs`, `cubestack_rel`, `cubestack_cotrain_abs`, `cubestack_cotrain_rel` (je 71 GB; Modelle liegen auf HF).
- **Läuft:** Beide Hebel kombiniert: Expert-Mix Chunk-40 40k–90k (X1h40c), Weitertraining ab X1h40 ckpt-30000 um +60k, Start 17:33, Skript [`chain_x1h40c.sh`](../../Training/run_scripts/chain_x1h40c.sh). Ausblick: Multitask-Megamix 324k auf den Expert-Daten weitertrainieren (Nutzer: nur Ausblick).

## 2026-12-15 (Abend): Reset-Fehler behoben, X1c gestartet

- Nutzerbefund: In der Eval gab es keinen echten Szenen-Reset zwischen den Episoden. Fix `hard_reset` in `eval_cubestack_groot.py`; alle früheren Evals sind ab Episode 2 verfälscht (`experiments.md`, EVALFIX_reset).
- X1_short2 (A, 3 Ep.): 0/3, Lift 3/3, Jerk auf Demo-Niveau.
- X1_s20 (B): nach 6 Episoden abgebrochen, 0/6.
- Danach X1c und X1h40 nach Nutzervorgabe (Checkpoint-Wahl nach Erfolgsrate, nicht nach Loss).

## 2026-12-15 (Morgen): Nutzerentscheid → Gate E4 bestanden, Run X1 gestartet

Nutzer: Training starten. Damit gilt der Replay der ausgeführten Aktionen (A 96 %, B 99 %) als
Replay-Kriterium, Gate E4 ist bestanden. Kette [`chain_x1_train.sh`](../../Training/run_scripts/chain_x1_train.sh): Merge `lerobot_cubestack_x1`
(`synth_expert_v1` + 50 reale Episoden) → Training X1 (30k Schritte, Batch 8) → zunächst nur eine
kurze Test-Eval (3 Episoden, `wide`, Physik A; Nutzerwunsch), die Evals a/b/c erst danach.

`synth_expert_v1` ist auf Hugging Face veröffentlicht (öffentlich, mit Dataset-Card):
[`Fichtl00/Cube_Stacking_synth_expert_v1`](https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth_expert_v1).
Vorher geprüft: nur Masterprojekt-Daten, keine Bezüge auf andere Projekte oder lokale Pfade.

## 2026-12-15 (Nacht): Gate E4 nicht bestanden (Replay Physik A), kein Training

**Aufnahme `synth_expert_v1`:** 541 erfolgreiche Episoden (A 265/280, B 276/280), 285 329 Frames,
30 Hz, 4,4 GB. Konvertiert im GR00T-LeRobot-Format, Videos mit torchcodec lesbar.

**Replay-Fehler im Werkzeug behoben:** Der erste Replay-Lauf kam auf 20 %. Ursache war das Zurücksetzen
im Replay, nicht die Daten: Überlappte die Startpose eines Würfels die alte Pose eines anderen, schob
PhysX ihn im ersten Schritt 7–18 cm weg. Jetzt werden die Würfel erst geparkt und dann gesetzt,
danach 25 Halteschritte wie bei der Aufnahme (`replay_expert_hdf5.py`). Test: 10/10.

**Gate-Tabelle E4:**

| Kriterium | Ergebnis | Status |
|---|---|---|
| Replay Labels (Gate-Kriterium), Physik A | 86/100 (86 %) | ✗ |
| Replay Labels, Physik B | 95/100 (95 %) | ✓ (knapp) |
| Replay ausgeführte Aktionen (Diagnose), A / B | 96/100 / 99/100 | ✓ / ✓ |
| Schließgrad im Griff (Command, Median je Griff) | min 0,855, alle 1623 Griffe ≥ 0,8 | ✓ |
| Episoden | 541 (≥ 500) | ✓ |
| Erfolgreiche Episoden je Physik | A 265, B 276 | – |
| Startpose = Unitree-Startpose | Arme ≤ 0,008 rad, Hände ≤ 0,075 rad; Replay-Start 0,001 rad | ✓ |
| Hand-Gelenkreihenfolge gegen Real-Daten geprüft | ja (GR00T-Reihenfolge, z-Score-Abgleich) | ✓ |
| Kamera-Keys der GR00T-Config = Real-Daten | ja (`cam_left_high`) | ✓ |
| Tempo | Episode 17,5 s vs. real 32,5 s, Armgeschw. 0,186 vs. 0,095 rad/s | bekannte Lücke, kein Blocker |
| Glätte | Arm-Jerk RMS 20 vs. real 51 (Synth glatter) | bekannte Lücke, kein Blocker |

Gate-Regel ([`x1_gate_check.py`](../../Training/run_scripts/x1_gate_check.py)): Replay ≥ 95 % **je Physik** mit den Labels. Physik A verfehlt das
→ Kette abgebrochen, **kein Training X1**. Das ist der erste Gate-Fehlschlag.

**Einordnung:** Die Labels sind die sauberen Experten-Ziele. Ausgeführt wurden sie bei der Aufnahme
immer mit DART-Rauschen, und der Griffversatz-Ausgleich nach dem Anheben wurde an der verrauschten
Ausführung gemessen. Offen abgespielt fehlt dieser Zusammenhang. Die Fehler liegen fast nur beim
Absetzen (Gelb ~5 cm neben Rot, sonst Grün neben Gelb). Die ausgeführten Aktionen reproduzieren die
Aufnahme (A 96 %, B 99 %).

**Offene Entscheidung (Nutzer):** Gilt der Replay der ausgeführten Aktionen als Replay-Kriterium
(dann ist Gate E4 bestanden und X1 kann starten), oder bleibt es beim Label-Replay (dann neue
Datengenerierung mit robusterem Absetzen nötig)? HDF5-Aufnahmen (233 MB) bleiben bis dahin erhalten.

## 2026-12-14 (Nachmittag): Vorgaben für Run X1, automatische Kette E4 → Gate → X1 → Eval

Nutzer-Vorgaben (Review E1–E4):
- **Run X1** (vorab freigegeben, nur nach Gate E4): `synth_expert_v1` + 50 reale BlockStacking-Episoden
  (validity-gefiltert, alle 50 gültig), keine alten Synth-Demos. Konfiguration wie Run 0b (Basis N1.7,
  Batch 8, LR 1e-4, abs-Config, nur `cam_left_high`), `save_total_limit 2`. Schritte für 3–5 Epochen,
  höchstens 30k: bei ~330k Frames und Batch 8 ergäben 4 Epochen ~165k → **30k Schritte ≈ 0,7 Epochen**.
- **Eval X1** (h4, 30 Hz, je 10 Episoden): a) neue Würfel-Streuung `wide`, Physik A und B (Hauptmetrik);
  b) alte ±3-cm-Streuung, Physik A (Vergleichbarkeit); c) Referenz Run 0b auf a) mit Physik A.
  Die Eval kann jetzt Physik B setzen (`--diag_*`) und schreibt Streuung, Takt und Physik ins Ergebnis.
- **Prüfung b):** Die alte Streuung liegt **nicht** im Bereich der Experten-Daten. Rot und Gelb reichen
  bis x 0,37 (Experte bis 0,36), Grün liegt bei y ±0,03 direkt am Stapel-Band (Mindestabstand 1 cm,
  Experte ≥ 9 cm). b) ist deshalb **out-of-distribution** und nur als Vergleich zu lesen.
- **Nächste Datengenerierung (nicht jetzt):** Grundtempo des Experten auf das Real-Tempo (~32 s je
  Episode) verlangsamen, ±20 % Streuung darum.
- Kette: [`chain_e4_resume.sh`](../../Training/run_scripts/chain_e4_resume.sh) (Rest-Aufnahme, Konvertierung, Replay) → [`chain_x1.sh`](../../Training/run_scripts/chain_x1.sh) (Gate-Prüfung
  [`x1_gate_check.py`](../../Training/run_scripts/x1_gate_check.py): Replay ≥ 95 % je Physik, Schließgrad ≥ 0,8 je Griff, ≥ 500 Episoden; bei
  Nichtbestehen Abbruch ohne Training) → Merge `lerobot_cubestack_x1` → Training → Evals a/b/c.
  Neue Werkzeuge: `merge_lerobot_datasets.py`, `replay_expert_hdf5.py`, `e4_gate_closure.py`.

## 2026-12-14 (Mittag): Pad-Pinch-Griffe, Gesamtaufgabe im Skript-Experten, breitere Würfel-Randomisierung

- **Kalibrierfehler behoben:** Das URDF-Modell liegt 4,4 cm über der Sim. Weltziele werden jetzt über
  eine Laufzeit-Kalibrierung umgerechnet. Die Läufe E1a–E1c davor sind ungültig.
- **Seitengriff Daumen–Mittelfinger** mit `--close_squeeze 0,2`: A 48/50 (96 %), B 50/50 →
  Gate E1 formal erfüllt. Nutzer-Feedback: Daumen greift mit der Seite statt mit dem Pad.
- **Zwei Pad-Pinch-Griffe** (Pads gegenüber, Spalt 4 cm, Hand nach vorn/unten geneigt, thumb_0 beim
  Öffnen fest): Daumen–Mittelfinger und Daumen–Zeigefinger. Unter B je 20/20, Schlupf max 0,05 bzw.
  0,06 cm; Zufallswahl je Griff 20/20. Dreifingergriff kinematisch nicht machbar (Spitzen ≥ 5,8 cm).
  Default im Skript jetzt `--strategy random`.
- **Linke Seite:** exakte Spiegelung der rechten (Gelenkvorzeichen/-reihenfolge, Restfehler 0).
- **Gesamtaufgabe** (`cubestack_scripted_expert.py`, Bausteine in `cubestack_expert_lib.py`): Rot aufs
  Band, Gelb auf Rot, Grün auf Gelb; Arm nach Tischseite bzw. IK-Erreichbarkeit, Griff je Würfel
  zufällig, Griffversatz nach dem Anheben gemessen und ausgeglichen. Smoke: A 10/10, B 10/10,
  ~16 s je Episode, Absetzfehler ≤ 0,38 cm. Video `E3v_A_video_s0`.
- **Würfel-Randomisierung `wide`** (Nutzerwunsch, Grün lag auf dem Stapel-Band): per
  `CUBESTACK_CUBE_DR=wide`, Haupt-Eval bleibt `default`. Bereich auf den erreichbaren Arbeitsraum
  begrenzt (x 0,28–0,36, |y| 0,08–0,22, Gier ±20°, ≥ 9 cm zum Band, ≥ 7,5 cm untereinander):
  Mit fester Hüfte und geneigter Hand ist x ≥ 0,40 für keinen Arm erreichbar.
- **Gates bestanden:** E1 A 50/50, B 50/50; E2 A 50/50, B 50/50; E3 A 97/100, B 99/100 (Fehlschläge: Rot an der Reichweitengrenze x ≈ 0,28 → Untergrenze 0,30).
- **Haupt-Eval auf 30 Hz umgestellt** (Nutzerentscheid): Physik 210 Hz, Dezimierung 7, ein Render je
  Schritt; `CUBESTACK_CONTROL_HZ=50` = alter Takt. Eval-Episodenlänge jetzt in Sekunden
  (`--max_seconds`, Default 10 s), Schrittschwellen der Phasenmetrik auf Sekunden umgerechnet.
  Gates E1–E3 liefen noch mit 50 Hz.
- **E4 läuft:** 2 × 4 × 70 Episoden (A/B), 30 Hz, Tempo ±20 %, glattes DART σ 0,01 rad, nur Erfolge →
  `synth_expert_v1` (GR00T-Reihenfolge, Labels = Experten-Kommando inkl. Hände). Danach Gate-Tabelle:
  Replay (`replay_expert_hdf5.py`, 2 × 100), Schließgrad (`e4_gate_closure.py`), Jerk und Datenvergleich
  (`cubestack_data_diff.py --synth_dataset`), Startpose. Bekannte Abweichung zur Real-Verteilung:
  Episoden ~18 s statt ~32 s, Arm-Geschwindigkeit ~2,5× höher.
- **Vorgemerkt (Nutzerwunsch, erst wenn die SFT-Baseline robust läuft):** asynchrone Policy-Inferenz testen. Der Chunk-Executor
  arbeitet bisher synchron (Sim wartet auf die Antwort). Geplant: Latenz in Sim-Schritten emulieren
  (Chunk erst `d` Schritte nach der Beobachtung aktiv, alter Chunk läuft weiter, erste `d` Schritte
  des neuen Chunks verworfen), optional mit Überblendung im Überlappungsbereich (RTC-artig).

## 2026-12-14: Expertenphase E1 (robuster Einzelgriff unter Physik B) begonnen

Plan: Expertenphase E1–E5 (Physik B ist verbindliches Gate, Gates bindend, Run X1 erst nach Gate E4).

- **E1.1 Kontaktdiagnose:** Der bisherige Griff ist geometrisch falsch. Der Mittelfinger stößt auf
  den Tisch, der Daumen drückt auf die Oberkante, der Zeigefinger bleibt ungenutzt. Unter A hält
  nur die hohe Reibung (μ 3,0) den Würfel. Kontaktparameter unverändert.
- **E1.2 begonnen (Nutzerwunsch):** IK-Punkt zwischen Daumen- und Zeigefingerspitze auf die
  Würfelmitte (`--tcp`), Hand bei der Anfahrt weiter geöffnet (`--open_extra 0,5`). Spitzenpunkte
  aus den Sim-Kontakten bestimmt.

## 2026-12-14 (Nacht, Ende): Run 0b/0c ohne Griffgewinn, Skript-Experte besteht Gate unter Physik A

Zusammenfassung: [`sft_v3_zusammenfassung.md`](sft_v3_zusammenfassung.md), Abschnitte 6–9.

- **Run 0b** (v2hold): 0/10, echter Lift 50 % (kurz, 2 cm), Kommando-Schließgrad am Versuch 0,37.
  Regel 7 → **Run 0c** (Synth ×3): 0/10, Lift 20 %, Schließgrad 0,41. Hand am Versuch 6,6–7,5 cm vom
  Würfel (Demos 4,9 cm). Orakel O3v2 mit 0b/0c: 0/10. Maximum von 2 Trainingsläufen erreicht, kein
  weiteres Training. Run 6 entfällt (Kommando niedrig, nicht gestreut).
- **Skript-Experte** (`cubestack_scripted_grasp.py`, rechte Hand, Real-Greifvorlage): mit 10 cm Hub
  14 % (A) / 0 % (B). Der Griff sitzt ≈ 2 cm zu hoch, der Würfel rutscht ≈ 3,5 cm durch. Mit
  **14 cm Hub 47/50 (94 %) unter Physik A → Gate A erfüllt**; unter Physik B 0/20 (Würfel hebt nie ab).
  Tiefer greifen verschlechtert den Halt (25–40 %).
- **TE-Tests (nur Sim, nicht echtzeitfähig):** Inferenz 150 ms (p95 193 ms). h2 halbiert den
  Kommando-Jerk (2068 bei m 0,01, 2365 bei m 0,1; E2: 4182), Grenzsprünge verschwinden. Lift 0 %.
- **Nächster Schritt:** Experten-Griff für Physik B robust machen, dann Pick-and-Place und neue
  Synth-Episoden aus dem Experten. Kein weiteres Training auf den alten Synth-Daten.

## 2026-12-14 (Nacht): Schritt 3 abgeschlossen, Run 0b trainiert

- **Replays deterministisch** (R5a_hold_A_rep bitgleich), aber empfindlich auf kleine Störungen.
- **Gelenkgrenzen (L2):** Die harten Sim-Grenzen entsprechen dem Unitree-URDF (Ausnahme thumb_1,
  +0,127 rad). Die Synth-Daten liegen innerhalb. Die früher gemeldeten Überschreitungen bezogen sich
  auf die Isaac-Lab-Soft-Grenzen. Keine Änderung der Env, kein Clipping für v2.
- **Sieger Schritt 3: hold** (A 11/16, B 8/16). Alle starken Varianten scheitern unter A mit 0/16:
  Greifvorlage ×4 (auch mit Release-Fix und Start erst ab dem Anheben) und Intervall-Squeeze δ 0,5/0,8.
  Sie heben die Würfel, legen sie aber nicht ab. Die Vorlage schiebt, der Squeeze verdreht den Würfel
  in der Hand.
  Schluss: Ein starker Griff braucht eigene Armbahnen; er lässt sich nicht auf die Synth-Bahnen setzen.
- **v2 = `cotrain_handcmd_30hz_v2hold`** (D4): Replay aus den Datensatz-Dateien 11/16. Das Kriterium
  „Schließgrad beim Halten ≥ 0,8“ ist **nicht erfüllt**.
- **Run 0b (T1)** trainiert wie Run 0, nur mit Hold-Labels. Danach automatisch: E2-Eval, O3v2, Open
  Loop, Experten-Greiftest (Skript-Experte `cubestack_scripted_grasp.py`, Physik A/B, je 50 Posen).

## 2026-12-13: Schritt 2 (Closed Loop Run 0) abgeschlossen, Schritt 3/4 laufen

- **Metriken verschärft (Review nach E1):** `reach`/`contact` zählen erst, wenn sich die Hand > 3 cm
  bewegt hat. `grip_closed` = Daumen + Finger in Kontakt (Sim-Kontaktsensoren, physikneutral laut
  R3c) und Kommando-Schließgrad ≥ 0,7 für 0,3 s. `lift` braucht Hand nah, Schließgrad ≥ 0,36 und
  Fingerspalt.
- **E1–E3z:** jeweils 0/10, `grip_closed` 0 %, `lift` nur zufällig (30/20/0/10 %).
- **Kernfrage beantwortet:** Schon das Kommando erreicht nur 0,40–0,54 Schließgrad (Real-Griff ≈ 0,96),
  der Zustand folgt ihm. Kein Tracking-Problem, sondern zu schwache Vorhersage → Hand-Labels.
- **Arm-Zittern (J1):** Sprünge an Chunk-Grenzen (0,09 rad) treiben den Kommando-Jerk (≈ 4300 vs.
  463 in den Demos). Der Arm ist nicht unterdämpft, 2d entfällt.
- **Startlayout (L1)** und **Megamix (D3)** geprüft, siehe `experiments.md`.
- **O3 (Orakel v1) ungültig:** schloss in den ersten Schritten wegen veralteter Positionen. v2 ist
  vorbereitet und läuft nach den Replays.
- **Laufend:** E2r (Horizon 4), dann Schritt-3-Replays (alle Varianten bei Physik A und B), dann O3v2.

## 2026-12-13: Schritt 0 und 1 abgeschlossen, Schritt 2 läuft

- **Schritt 0 (Datenvergleich):** [`data_diff_report.md`](../../eval_results/data_diff/data_diff_report.md)
  ist um Ereignis-Segmentierung, Normierungsbereiche und lesbare Real-Bilder (AV1 über PyAV)
  ergänzt.
  - Kernbefund: Synth greift kaum. Links nie, rechts in 38 % der Episoden, Haltedauer 0,15 s. Real
    hält ≈ 5 s mit Schließgrad ≈ 0,9.
  - Die Real-Greifvorlage für Schritt 3 steht in `hand_poses.json`.
  - Open-Loop von Run 0 (O2): ruhig (Zittern +0,01–0,02 rad pro Schritt), der Griff in Real-Episoden
    wird nachgebildet.
- **Schritt 1 (Executor + Logging):** `eval_cubestack_groot.py` nutzt jetzt `build_executor` mit
  Hand-Hold, Hand-ohne-TE, Thresholding und Squeeze. Pro Episode werden npz und Plot (Hand-Kommando
  vs. Zustand) gespeichert. Die Phasenmetrik ist kalibriert (R3b, Replay 10/16 reproduziert).
  - Behobene Fehler: `place_3` wurde wegen des Auto-Resets im Erfolgsschritt nie gezählt; die
    Startabstände machten `reach` trivial.
- **Gate Ebene 1:** erfüllt.
- **Nächster Schritt:** E1 → E2 → E3 mit Run 0 laufen nacheinander auf der GPU (je 10 Episoden à
  20 s). Parallel auf der CPU vorbereitet: Hand-Label-Varianten für Schritt 3
  (`cubestack_hand_labels.py`, `make_hand_label_variant_hdf5.py`, `resample_lerobot_synth_fps.py
  --hand_variant`).
