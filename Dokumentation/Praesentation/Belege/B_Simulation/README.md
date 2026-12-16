# B – Simulation und Datengenerierung (Andi): Belege

Stand: 15.12.2026, ca. 23:55 Uhr. Ausgewertet wurden nur bestehende Daten. Es gab keine Sim-, GPU- oder Docker-Läufe.
Skripte: `../_scripts/B_simulation_belege.py` (Abb. 5, 6, 8) und `../_scripts/B_tabellen_teleop_physik.py` (Tabellen 4, 7).
Pfade ohne führenden `/` beziehen sich auf das Repo `Masterprojekt_G1_CubeStack/`. „Env-Cfg v2“ steht für
`Simulation/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.py`.
Die Skripte liegen unter `Simulation/IsaacLab/scripts/tools/`.

## 4. Aufwand Teleoperation

| Größe | Wert | Beleg |
|---|---|---|
| Anzahl genutzter Demos | **16** (batch01: demo_1, 3, 4, 6; batch02: demo_0–11) | `Dokumentation/Training/closed_loop_stabilitaet.md` Z. 30; `eval_results/replay_upper_bound/README.md` Z. 5; HDF5 `<DATA_ROOT>/cubestack_synth_handcmd_src/batch0{1,2}_*_actions_states.hdf5` |
| Dauer je Demo (Simulationszeit) | 5,6–8,4 s, Mittel 6,7 s (279–422 Schritte bei 50 Hz, zusammen 5.325 Schritte) | `B4_teleop_demos.csv`; Takt 50 Hz = `sim.dt` 1/200 × Dezimierung 4 in `fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.py` Z. 544–546; Median 6,5 s in `eval_results/data_diff/data_diff_report.md` Z. 27 |
| Aufnahmezeit je Demo (Wanduhr, mit Setup) | **nicht dokumentiert** | – |
| Erfolgsquote bei der Aufnahme | **ca. 3/4 nach etwas Übung** (mündliche Angabe des Teams, 16.12.2026; nicht in Logs dokumentiert) | Team-Auskunft |
| Indiz zur Erfolgsquote | Die batch01-Datei heißt `…_successful_…` und enthält nur demo_1, 3, 4, 6. Daraus folgt, dass mindestens demo_0, 2, 5 nicht übernommen wurden (≥ 3 Ausfälle in batch01). batch02: 12/12 mit `success=True`. Das ist eine Ableitung aus den Dateinamen, keine dokumentierte Quote. | HDF5-Attribute `success`, `source` (in `B4_teleop_demos.csv`) |
| Reproduzierbarkeit | Ein Neusimulieren (Action-Replay) von batch01/02 ergab nur noch **11 von 16** erfolgreichen Demos (Kontaktphysik nicht deterministisch). | `Dokumentation/Simulation/1_cube_stack_teleop_env.md` Z. 121 |
| Geschwindigkeit gegenüber real | Teleop-Synth im Median 6,5 s, real 32,5 s; Armgeschwindigkeit 0,315 gegenüber 0,095 rad/s | `eval_results/data_diff/data_diff_report.md` Z. 25–28 |

**Begründung für den Wechsel zum Skript-Experten** (alles dokumentiert):
1. **Labels ohne Greifkraft:** Spielt man die Demos mit den bisherigen Hand-Labels (`q[t+1]`) ab, gelingen **0/16**. Mit den kommandierten Teleop-Handzielen gelingen **10/16** (`closed_loop_stabilitaet.md` Z. 37–39).
2. **Schwacher Griff schon in den Demos:** Die Synth-Demos greifen kaum. Die linke Hand greift nie, die rechte in 38 % der Episoden, mit 0,15 s Haltedauer. Real wird ≈ 5 s gehalten, bei einem Schließgrad von ≈ 0,96 (`status.md` Z. 174; `data_diff_report.md` Z. 9–13, 32–37). Im Closed Loop kommandiert das Modell nur 0,40–0,54 (`status.md` Z. 160).
3. **Relabeln scheitert:** Jede starke Hand-Variante auf den alten Armbahnen erreicht im Replay 0/16 (`sft_v3_zusammenfassung.md` Z. 189, `experiments.md` Z. 79). Daraus folgt: „Starke Griffe brauchen eigene Armbahnen“.
4. **Neue Teleop-Demos:** wurden nicht getestet. Bewertung: „Hoher Aufwand; Risiko derselben schwachen Hand-Kalibrierung“ (`sft_v3_zusammenfassung.md` Z. 191).
5. **Datenmenge:** 16 Episoden liegen weit unter der Empfehlung von mindestens 100 Episoden je Aufgabe (`trainingsmethodik_belege.md` Z. 146). Der Experte lieferte 541 Episoden (`status.md` Z. 18).

Datei: `B4_teleop_demos.csv` (Schritte und Simulationsdauer je Demo, Quelldatei).

## 5. Expert-Pipeline als Ablaufbild

- `B5_expert_pipeline_schema.png` zeigt das Schema mit drei Zeilen: Setup und Planung je Würfel, acht Bewegungsphasen, Querschnittsfunktionen. Die Rohdaten stehen in `B5_expert_pipeline_schema.csv` (Schritt, Default-Dauer, Beschreibung, Zeilen in `cubestack_scripted_expert.py`).
- Belege im Code (`Simulation/IsaacLab/scripts/tools/`):
  - **Reset und Tempo:** `cubestack_scripted_expert.py` Z. 181–187 (Tempofaktor Z. 182, 25 Halteschritte Z. 185).
  - **Würfelreihenfolge Rot → Gelb → Grün:** Z. 249. Ablageziel ist das Band bzw. der oberste Würfel, Z. 258–262.
  - **Arm wählen:** Z. 291–299. Bevorzugt wird die Tischseite (y < 0 → rechts). Liegt der IK-Fehler über 5 mm, wird der andere Arm geprüft und genommen, wenn er besser ist.
  - **Griff wählen:** Z. 256, zufällig `pad_middle` oder `pad_index`. Die Griffformen stehen in `cubestack_expert_lib.py` Z. 26–31.
  - **IK-Plan:** `plan()` Z. 264–290. Die Pinocchio-IK steht in `cubestack_expert_lib.py` Z. 64–118, Min-Jerk in Z. 55.
  - **Phasen** pre / descend / close / lift / carry / place / release / retreat: Z. 327–347. Die Default-Dauern (1,2 / 0,6 / 0,5 / 0,6 / 1,2 / 0,7 / 0,4 / 0,5 s) stehen in Z. 53–60, die Höhen (8 / 7 / 0,4 / 8 cm) in Z. 49–52.
  - **Griffversatz-Ausgleich:** Z. 334–343.
  - **DART:** Argumente Z. 74–78, Umsetzung Z. 216–222. Glattes Rauschen (σ in rad je Gelenk, Stützwerte alle 0,5 s, Min-Jerk dazwischen) wirkt nur auf die ausgeführten Armziele. Das Label bleibt das saubere Ziel.
  - **Produktion E4:** `--speed_range 0.2 --dart_sigma 0.01 --cube_dr wide`, Seeds 1001–1004 (A) und 2001–2004 (B). Beleg: `args` in `rohdaten/E4_rec_expert_json/*.json`.
- **Standbilder:** `B5_phasen_standbilder.png` ist eine 2×2-Collage: 1 Anfahren, 2 Greifen, 3 Heben/Tragen, 4 Ablegen Gelb auf Rot. Jedes Bild zeigt links die Kopfkamera und rechts das Handgelenk des aktiven Arms. Die Einzelbilder liegen in `einzelbilder/B5_standbild_*_kopf_hand.png`, das volle 2×2-Kameraraster in `*_raster.png`. Rohdaten (Zeitpunkt, Frame, Phase): `B5_phasen_standbilder.csv`.
  - Quelle ist `eval_results/experiments/E3v_A_video_s0/videos/episode_000_ok.mp4` (50 Hz, 16,0 s, Tempo 1,0, Physik A). Die Zeitpunkte wurden aus den Default-Phasendauern berechnet: 5,7 s je Würfel, Start bei t = 0, weil die Halteschritte nicht aufgezeichnet werden.
  - Die Phasen wurden visuell geprüft. Das Video bricht bei 16,0 s ab, weil die Env-Erfolgsbedingung auslöst, während Grün noch abgelegt wird (`expert.json`: `env_done_reason: success`). Ein Bild des fertigen Dreierstapels ohne verdeckende Hand gibt es in diesem Video deshalb nicht.

## 6. Würfel-Randomisierung und Episodenlänge

**Scatter** `B6_wuerfel_startpositionen.png`, Rohdaten `B6_wuerfel_startpositionen.csv` (560 Episoden mit Startlage x/y je Würfel, Erfolg, Physik, Arm, Griff, Gier, Index in `synth_expert_v1`).
- **Quelle:** Es sind die gemessenen Startlagen nach dem Reset, keine aus der DR-Definition gezogenen Stichproben. Sie stammen aus `expert.json` der 8 Aufnahmeläufe `E4_rec_A1–A4, B1–B4`. Kopie in `rohdaten/E4_rec_expert_json/`, Original im Scratchpad `$WORK_LOGS/res/e4gate/runs/E4_rec_*/expert.json`. Der Scratchpad wird gelöscht, die Kopie hier ist die dauerhafte Fassung. Ursprünglicher Containerpfad: `/workspace/mp/exp/E4_rec_*/`.
- **Zuordnung zu `synth_expert_v1`:** über `meta/expert_source.json` (`source_file`, `source_demo`). Alle 541 Episodenlängen stimmen mit den Schritten in `expert.json` überein (0 Abweichungen).
- **Gemessene Bereiche** (541 Erfolge):
  - Rot: x 0,300–0,360, y −0,220…−0,083.
  - Gelb: x 0,300–0,360, y +0,081…+0,220.
  - Grün auf beiden Seiten (48 % rechts).
  - Mindestabstand zum Band 9,0 cm, zwischen den Würfeln 7,5 cm, |Gier| ≤ 20°.
  - Das entspricht `CUBE_DR_WIDE` in Env-Cfg v2 Z. 287–293 (Sampling Z. 296–331, Band bei (0,35 | 0) Z. 190).
- **Arm-Nutzung:** Rot immer rechts (541/541), Gelb immer links (541/541), Grün 259 rechts / 282 links. Griffe etwa 50:50.
- **Erfolg der Aufnahme:** Physik A 265/280 (94,6 %), Physik B 276/280 (98,6 %). Die 19 Fehlschläge sind im Plot als × markiert und nicht im Datensatz. Beleg: `expert.json`; `Dokumentation/Training/experiments.md` Z. 116.

**Histogramm** `B6_episodenlaenge_experte_vs_real.png`, Rohdaten `B6_episodenlaenge_experte_vs_real.csv` (591 Episoden von `lerobot_cubestack_x1`), Kennzahlen `B6_episodenlaenge_kennzahlen.json`.

| | n | Mittelwert | Median | Min–Max |
|---|---|---|---|---|
| Experte (`synth_expert_v1`, Ep. 0–540) | 541 | 17,58 s | **17,50 s** | 14,2–21,2 s |
| Real (BlockStacking, Ep. 541–590) | 50 | 32,87 s | **32,55 s** | 27,0–41,8 s |

- **Korrektur:** Die Werte „17,5 s gegen 32,5 s“ aus `status.md` Z. 39 und der Dataset-Card (`synth_expert_v1/README.md`, „median“) sind **Mediane**, keine Mittelwerte. Die Mittelwerte liegen bei 17,6 s bzw. 32,9 s.
- **Herkunft der Real-Episoden:** Sie stammen aus `lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold`, Quell-Episoden 16–65 (`lerobot_cubestack_x1/meta/merge_info.json`). Länge = Frames / 30 fps (`info.json`).

## 7. Physik A und B, Replay-Validierung

`B7_physik_A_B.csv` (mit Belegspalten):

| Parameter | Physik A (Env-Default) | Physik B | Beleg A | Beleg B (Flag) |
|---|---|---|---|---|
| Würfelreibung statisch / dynamisch | 3,0 / 2,5 | 1,0 / 1,0 | Env-Cfg v2 Z. 168–169 | `--diag_cube_friction 1.0` |
| Fingerreibung statisch / dynamisch | 1,5 / 1,2 | 1,0 / 1,0 | Env-Cfg v2 Z. 679–687 (`increase_gripper_friction`) | `--diag_finger_friction 1.0` |
| Kombination | `max` → wirksam Finger–Würfel 3,0 / 2,5 | `max` → 1,0 / 1,0 | Env-Cfg v2 Z. 434/455/476; `eval_results/experiments/E1d_contact/README.md` Z. 15 | – |
| Würfelmasse | 0,05 kg | 0,1 kg | Env-Cfg v2 Z. 167 | `--diag_cube_mass 0.1` |
| Würfelkante | 4 cm | 4 cm | Env-Cfg v2 Z. 163 | – |

- **Die Flags** sind definiert in `eval_cubestack_groot.py` Z. 56–59, `cubestack_scripted_expert.py` Z. 64–66 und `replay_expert_hdf5.py` Z. 33–35. Dass B genau diese Werte nutzt, zeigt das Feld `physics` in den Replay-JSONs: `{"diag_cube_friction": 1.0, "diag_finger_friction": 1.0, "diag_cube_mass": 0.1}`.
- **Herkunft von A:** Bis 13.12. stand die Eval-Env auf 0,1 kg und Reibung 1,0/0,8. Danach wurde sie auf die Aufnahme-Env angeglichen (Env-Cfg v2 Z. 164–166).

**Replay-Validierung** (`B7_replay_validierung.csv`, je Physik 4 Batches à 25 Episoden):

| Replay | Physik A | Physik B | Ergebnisdateien |
|---|---|---|---|
| Labels (`actions`, ohne DART) | **86/100** (Batches 22, 21, 20, 23) | **95/100** (25, 23, 25, 22) | `eval_results/experiments/E4_gate/replay_labels/replay_{A,B}{1..4}.json` |
| ausgeführte Aktionen (`actions_executed`) | **96/100** (24, 24, 23, 25) | **99/100** (25, 25, 25, 24) | `eval_results/experiments/E4_gate/replay_executed/replay_exec_{A,B}{1..4}.json` |

- **Zusammenfassung:** `eval_results/experiments/E4_gate/gate.json` (`"replay": {"A": [86, 100], "B": [95, 100]}`); `experiments.md` Z. 118–119; `status.md` Z. 30–32.
- **Entscheid:** Das Gate E4 (≥ 95 % je Physik mit Labels) scheiterte an A. Der Nutzer entschied am 15.12. morgens, dass der Replay der ausgeführten Aktionen als Kriterium gilt (`status.md` Z. 5–8).

## 8. Szenenbild mit vier Kameras

- **Abbildung:** `B8_szene_vier_kameras.png` ist eine 2×2-Collage: Kopfkamera links/rechts, Handgelenk links/rechts. Die Einzelbilder liegen in `einzelbilder/B8_cam_*_ep000_t2_0s.png` (je 640×480). Rohdaten: `B8_szene_vier_kameras.csv`.
- **Quelle:** `<DATA_ROOT>/synth_expert_v1/videos/chunk-000/observation.images.{cam_left_high,cam_right_high,cam_left_wrist,cam_right_wrist}/episode_000000.mp4`, gleicher Zeitpunkt t = 2,0 s (Frame 60 bei 30 fps). Zu sehen ist, wie die rechte Hand den roten Würfel anfährt.
- **Kamerakonfiguration:** `g1_dex3_cubestack_visuals.py`, kalibriert gegen reale Dex3-Frames (`Dokumentation/Simulation/1_cube_stack_teleop_env.md` Z. 13, `Dokumentation/Simulation/camera_calibration.md`).

## Dateien

| Datei | Punkt |
|---|---|
| `B4_teleop_demos.csv` | 4 |
| `B5_expert_pipeline_schema.png` / `.csv` | 5 |
| `B5_phasen_standbilder.png` / `.csv`, `einzelbilder/B5_standbild_*` | 5 |
| `B6_wuerfel_startpositionen.png` / `.csv` | 6 |
| `B6_episodenlaenge_experte_vs_real.png` / `.csv`, `B6_episodenlaenge_kennzahlen.json` | 6 |
| `B7_physik_A_B.csv`, `B7_replay_validierung.csv` | 7 |
| `B8_szene_vier_kameras.png` / `.csv`, `einzelbilder/B8_cam_*` | 8 |
| `rohdaten/E4_rec_expert_json/E4_rec_*_expert.json` | Rohdaten zu 5 und 6 (Kopie aus dem Scratchpad) |
