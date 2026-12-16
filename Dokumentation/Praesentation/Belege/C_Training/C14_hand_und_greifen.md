# Hand und Greifen: Backup-Notizen für die Folie „Finetuning“

Stand 16.12.2026. Abkürzungen:
- `T/` = `Simulation/IsaacLab/scripts/tools/`
- `DS/` = `<DATA_ROOT>/`
- `GO/` = `<GROOT_OUTPUTS>/`

## 1. Wie steuert das Expert-Skript die Hand?

Das Skript gibt feste Gelenkziele vor. Zwischen ihnen wird pro Phase interpoliert; die Hand wird nicht nach Kraft geregelt.

**Griffformen**
- Es gibt zwei Pad-Pinch-Griffe: Daumen–Mittelfinger (`pad_middle`) und Daumen–Zeigefinger (`pad_index`), jeweils mit Schließpose `close` und Vorform `pre` (`T/cubestack_expert_lib.py` Z. 21–30).
- Je Griff wird zufällig einer gewählt (`--strategy random`, `T/cubestack_scripted_expert.py` Z. 46 und 256).
- Die linke Hand ist die Spiegelung der rechten (`cubestack_expert_lib.py` Z. 33–36 und 47–52).

**Schließziel**
- `h_cmd = close + close_squeeze·(close − pre)` (`cubestack_scripted_expert.py` Z. 265–269).
- Bei der Aufnahme E4 war `close_squeeze` = 0 (Default Z. 63; Aufrufparameter `--num_episodes 70 --speed_range 0.2 --dart_sigma 0.01`). Die Schließpose ist also genau `close`.
- `close` legt die Pads gegenüber mit etwa 4 cm Spalt, also auf die Würfelbreite. Die Finger werden dadurch auf Würfelbreite kommandiert und nicht „durch den Würfel hindurch“.

**Phasen und Hand-Verlauf** (`cubestack_scripted_expert.py` Z. 327–347; Phasenverlauf s = Min-Jerk, Z. 317)

| Phase | Hand-Verlauf | Dauer | Schritte bei 30 Hz |
|---|---|---|---|
| `pre` | Start → Vorform, linear in s | 1,2 s | 36 |
| `descend` | Vorform halten | 0,6 s | 18 |
| `close` | Vorform → Schließpose | 0,5 s | 15 |
| `lift` / `carry` / `place` | Schließpose halten | 0,6 / 1,2 / 0,7 s | 18 / 36 / 21 |
| `release` | Schließpose → Vorform | 0,4 s | 12 |
| `retreat` | Vorform halten | 0,5 s | 15 |

- Die Dauern stehen in Z. 53–61. Sie werden pro Episode mit einem Tempofaktor aus U(0,8; 1,2) gestreut (`--speed_range 0.2`, Z. 72 und 182).
- **DART:** Rauschen wirkt nur auf die ausgeführten Armziele, nicht auf die Hand. Das Label bleibt das Expertenziel (Z. 74–77 und 217–226).

## 2. Schließgrad der Demos

**Definition:** Projektion der Handgelenke auf die Achse von Offen- nach Greifpose der **realen** Kommandos. 0 = offen, 1 = realer Griff (`T/cubestack_hand_labels.py` Z. 37–40; Posen in `eval_results/data_diff/hand_poses.json`).

| Quelle | Schließgrad im Griff (Kommando) | Erreicht (State) | Beleg |
|---|---|---|---|
| Real (Unitree, 50 Ep.) | 0,96 ± 0,05 (links) / 0,96 ± 0,07 (rechts) | 0,86 ± 0,05 | neu gerechnet aus `DS/lerobot_cubestack_x1` Ep. 541–590; `data_diff_report.md` Z. 11/13: 0,96/0,97 |
| Teleop-Synth (16 Demos) | 0,41–0,5 (Halten; Teamangabe), 0,58 rechts | – | `eval_results/data_diff/data_diff_report.md` Z. 14 |
| **Expert (541 Ep.)** | **0,53 ± 0,03 (links) / 0,36 ± 0,09 (rechts)** | 0,44 ± 0,11 | neu gerechnet: jede 3. Expert-Episode (n = 181), Median der Frames über 50 % des Maximums |

**Wichtig für die Interpretation:** Der Expert greift mit einem Pad-Pinch und nicht mit der Ganzhand-Greifform der realen Demos. Auf der Real-Achse wirkt sein Griff deshalb „halb geschlossen“, obwohl er den Würfel sicher hält: Expert-Erfolg 95 % (A) bzw. 99 % (B), Schlupf ≤ 0,06 cm (`status.md` Z. 80–84). Rechts streut der Wert stärker, weil die beiden Griffformen unterschiedlich auf die Achse projizieren.

## 3. Was steht in den Hand-Labels der Expert-Episoden?

Dort stehen **kommandierte Ziele**, keine erreichten Stellungen.
- `action` = `actions`, also das Experten-Kommando, auch für die Hände; `observation.state` = `obs/robot_joint_pos` (`T/expert_hdf5_to_lerobot.py` Z. 12–13, 144 und 171).
- Die tatsächlich ausgeführten Aktionen mit DART stehen getrennt in `actions_executed` der HDF5. Sie werden nicht trainiert, sondern nur für den Replay-Diagnosetest genutzt.
- Bei geschlossener Hand bleibt deshalb eine Lücke zwischen Kommando und State: Der Würfel blockiert die Finger. Im Griff sind es 0,44 erreicht gegen ~0,45 kommandiert, im Mittel über beide Hände.

## 4. Greif-Multiplikator (Retargeting)

| Quelle | Wert | Datei |
|---|---|---|
| Teleop (Vision Pro → Dex3) | DexPilot `scaling_factor: 1.15` (Skalierung Menschen- auf Roboterhand, kein Schließ-Multiplikator) | `Simulation/IsaacLab/source/isaaclab/isaaclab/devices/openxr/retargeters/humanoid/unitree/trihand/data/configs/dex-retargeting/g1_hand_{left,right}_dexpilot.yml` Z. 7 |
| Expert-Demos | keiner, direkte Gelenkziele | `cubestack_scripted_expert.py` Z. 265–269 |
| Evaluation | `--hand_action_multiplier`, Default **1,0**; in allen Läufen ab 13.12. auf 1,0, einschließlich X1/X1c (`results.json` → `hand_action_multiplier: 1.0`) | `T/eval_cubestack_groot.py` Z. 85–92 und 361–362 |
| Evaluation alt | 1,2 getestet, 0/5 je Config, „Faust“-Effekt | `Dokumentation/Training/gesamt_validierung.md` Z. 39 und 65; Replay mit 1,2/1,5/2,0 → 0/16 (`experiments.md` Z. 38) |

Die drei Pfade wirken also **nicht gleich**:
- Teleop skaliert die Handgeometrie (1,15).
- Der Expert hat keinen Faktor.
- Die Eval hat aktuell Faktor 1. Der Faktor skaliert relativ zu 0 und nicht zur Offenpose (`closed_loop_stabilitaet.md` Z. 58).

## 5. Modelleingaben je Modell

| Modell | Kameras | State | Beleg |
|---|---|---|---|
| GR00T Cotrain (Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3)) | nur `cam_left_high` | 28-D: `left_arm`, `right_arm`, `left_hand`, `right_hand` (Gelenkwinkel); `state_dropout_prob` 0,2 | `GO/cubestack_cotrain_v2hold_run0b/.../experiment_cfg/conf.yaml` |
| GR00T Expert-Mix (X1/X1c/X1h40) | nur `cam_left_high` | wie oben, 28-D, `state_dropout_prob` 0,2 | `GO/cubestack_x1/cubestack_x1/experiment_cfg/conf.yaml` Z. 67 und 85 |
| GR00T Multitask-Megamix | nur `cam_left_high` | wie oben | `GO/megamix_full/experiment_cfg/config.yaml` (Video-Keys) |
| UnifoLM-VLA (real/mix) | **3 Kameras:** `cam_left_high` (primär) + `cam_left_wrist` + `cam_right_wrist`; `cam_right_high` verworfen | 28-D `state` (14 Arm + 14 Dex3), `use_proprio: true`, `use_wrist_image: true` | `Training/UnifoLM-VLA/src/unifolm_vla/rlds_dataloader/datasets/rlds/oxe/configs.py` Z. 69–76; `prepare_data/hdf5_to_rlds/rlds_dataset_g1_dex3/rlds_dataset_g1_dex3.py` Z. 22 und 37–39; `<UNIFOLM_OUTPUTS>/unifolm_vla_mix/config.yaml` Z. 92–93 |

Alle Datensätze enthalten 4 Kameras. GR00T nutzt davon nur die Kopfkamera links, UnifoLM nutzt drei.

## 6. Tast- und Kraftsensoren

**Widerlegt: Kein Datensatz enthält Kontakt- oder Kraftwerte.**
- **Real (Unitree):** `G1_Dex3_BlockStacking_Dataset_v21/meta/info.json` hat nur `observation.state`, `action`, 4 Kamerabilder sowie Index- und Zeitfelder. Die Roh-HDF5 (`DS/g1_dex3_blockstacking_hdf5/`) enthält `action`, `language_raw`, `observations/qpos` und Bilder.
- **Multitask-Megamix, synth_expert_v1, lerobot_cubestack_x1:** dieselben Felder, keine Kraftwerte.
- **Expert-HDF5** (`/workspace/mp/exp/E4_rec_*/expert.hdf5`): `actions`, `actions_executed`, `initial_state`, `obs/robot_joint_pos`, `states`, also nur Posen und Geschwindigkeiten.
- **Nur in der Eval-Messung** gibt es Isaac-Lab-ContactSensoren an den Handgliedern (`--contact_sensors`, `T/eval_cubestack_groot.py` Z. 110 und 451–452; `T/cubestack_contacts.py`). Sie messen nur und fließen weder ins Training noch in die Policy-Eingabe.

## 7. Warum ist `grip_closed` überall 0?

**Definition** (`T/cubestack_phase_metrics.py` Z. 14–20 und 109–123; Schwellen Z. 47–48)
- Das **Kommando** an die Hand hat Schließgrad ≥ **0,7** auf der Real-Achse,
- **und** Daumen plus Zeige- oder Mittelfinger derselben Hand berühren laut Kontaktsensor denselben Würfel,
- **und** das gilt durchgehend **0,3 s**.

**`lift` ist anders definiert** (Z. 23–27 und 47)
- Würfel > 2 cm über der Ruhehöhe, Hand im Kontaktabstand,
- **erreichter** Schließgrad ≥ **0,36**, Finger vom Würfel blockiert, 0,2 s lang.

**Grund für 0 trotz Lift**
- Die Modelle lernen vom Expert den Pad-Pinch. Dessen Kommando-Schließgrad liegt bei 0,36–0,53 (Punkt 2), die Schwelle 0,7 ist an der realen Ganzhand-Greifform kalibriert.
- Expert-Mix bis 90k kommandiert maximal 0,58–0,63, zum Beispiel Expert-Mix 90k (X1c) Ep. 1–4: 0,58 / 0,57 / 0,62 / 0,62 (`eval_results/experiments/X1c_60000_wide_B/results.json`, `max_cmd_closure`).
- Daumen-Finger-Kontakt („Pinch“) besteht dabei bis zu 12 s (`max_pinch_s`).
- Die Metrik misst also „greift wie die realen Demos“, nicht „hält den Würfel“. Für Expert-trainierte Modelle ist sie strukturell 0.
- **Vorschlag:** Für die Folie `max_pinch_s` bzw. `lift` als Greifnachweis nehmen, oder die Schwelle für Pad-Pinch neu kalibrieren. Das wäre eine Metrikänderung und damit eine Teamentscheidung.
