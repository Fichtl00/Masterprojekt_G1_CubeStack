# Simulation: Index der eigenen Dateien

`Simulation/IsaacLab/` ist ein vollständiger Isaac-Lab-Checkout (v0.54.3), in dem die Projektdateien
**an ihrem lauffähigen Ort** liegen. Sie bleiben dort, damit Gym-Registrierung, relative USD-Pfade und der
Container-Sync (`eval_results/run_scripts/mp_sync.sh` → `/workspace/mp`) funktionieren. Diese Datei listet
alle eigenen bzw. angepassten Dateien. Pfade sind relativ zu `Simulation/IsaacLab/`.

Workstreams: **Sim** = Simulation (Umgebungen, Assets, Teleop), **Daten** = Datengenerierung
(Skript-Experte, Konvertierung), **Eval** = Evaluation und Metriken.

Dokumentation: [`Dokumentation/Simulation/`](../Dokumentation/Simulation/) (Teleop-Env, Eval-Env,
Kamerakalibrierung), Läufe und Ergebnisse: [`Dokumentation/Training/experiments.md`](../Dokumentation/Training/experiments.md).

## 1. Umgebungen (Gym-Registrierung)

Ordner: `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/`

| Datei | Gym-ID `Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-…` | Zweck | Workstream |
|---|---|---|---|
| `__init__.py` | – | Registriert die fünf Umgebungen unten | Sim |
| `fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.py` | `…-1_cube_stack` | Teleop-Umgebung (Pink-IK, CloudXR-Handtracking) für die Datenaufnahme | Sim |
| `g1_dex3_cfg_1_cube_stack.py`, `camera_geometry_1_cube_stack.py` | – | G1-Dex3-Roboterkonfiguration, Gelenkreihenfolgen, Kamerageometrie | Sim |
| `fixed_base_upper_body_ik_g1_env_cfg_CubeStack.py` | `…-CubeStack` | Eval-Umgebung mit Pink-IK-Pose-Actions (erste GR00T-Versuche) | Sim |
| `fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace.py` | `…-CubeStack-JointSpace` | Joint-Space-Actions, UnifoLM-VLA-Eval | Sim |
| `fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.py` | `…-CubeStack-JointSpaceV2` | **Haupt-Eval-Umgebung** aller GR00T-Closed-Loop-Evals und des Skript-Experten; Physik A/B, Würfel-Streuung über `CUBESTACK_CUBE_DR` | Sim |
| `fixed_base_upper_body_ik_g1_env_cfg_CubeStack_ParallelGripper.py` | `…-CubeStack-ParallelGripper` | Variante mit Dex1-Parallelgreifer (in keinem Experiment genutzt) | Sim |
| `g1_dex3_cubestack_visuals.py` | – | Kameras, Licht, Materialien, schwarze Hände (kalibriert gegen reale Frames) | Sim |

Assets: `source/isaaclab_assets/custom_assets/G1_Dex3_BlackHands_usd/` (G1 mit schwarzen Dex3-Händen),
`G1_Dex1_ParallelGripper_usd/` (Parallelgreifer-Variante). HDF5-Handler-Anpassung für die Aufnahme:
`source/isaaclab/isaaclab/utils/datasets/`.

## 2. Teleoperation, Aufnahme und Kalibrierung (`scripts/tools/`)

| Datei | Zweck | Workstream |
|---|---|---|
| `record_demos.py` | Teleop-Aufnahme (angepasst für `1_cube_stack`) | Sim |
| `replay_render_hdf5.py`, `rerender_cameras_hdf5.py` | Aufnahmen mit Kameras neu rendern (Action- bzw. State-Replay) | Sim |
| `remap_state_28dim.py`, `shift_state_to_action.py` | Gelenkreihenfolge auf 28-D umsortieren, Joint-Space-Actions erzeugen | Sim |
| `mirror_and_recolor_g1.py` | G1-Asset-Ordner vom Nucleus lokal spiegeln und die Hände umfärben (Basis für `G1_Dex3_BlackHands_usd`) | Sim |
| `calibrate_cameras_to_real.py`, `extract_calibration_frames.py` | Kamerakalibrierung gegen reale Frames des Unitree-Datensatzes | Sim |
| `convert_hdf5_to_Lerobot.py` | Teleop-HDF5 → GR00T-LeRobot v2 | Daten |

## 3. Skript-Experte und Datensatz-Erzeugung (`scripts/tools/`)

| Datei | Zweck | Workstream |
|---|---|---|
| `cubestack_scripted_expert.py`, `cubestack_expert_lib.py` | Skript-Experte für die Gesamtaufgabe (erzeugt `synth_expert_v1`, `--hdf5_out`) | Daten |
| `cubestack_scripted_grasp.py`, `cubestack_grasp_geometry.py`, `cubestack_oracle_grasp.py` | Einzelgriff-Experte, Greifgeometrie aus Demos, Oracle-Greifen (Diagnose) | Daten |
| `replay_expert_hdf5.py`, `e4_gate_closure.py` | Gate E4: Label-Replay und Schließgrad beim Halten | Daten |
| `replay_demos_in_eval_env.py` | Teleop-Demos in der Eval-Umgebung abspielen (Obergrenzen-Test R1–R6) | Daten |
| `expert_hdf5_to_lerobot.py` | Experten-HDF5 → GR00T-LeRobot v2 | Daten |
| `merge_lerobot_datasets.py` | Datensätze zusammenführen (`lerobot_cubestack_x1` der Expert-Mix-Modelle) | Daten |
| `resample_lerobot_synth_fps.py`, `oversample_lerobot_episodes.py` | Synth-Episoden auf 30 Hz bringen bzw. vervielfachen | Daten |
| `relabel_lerobot_hand_actions.py`, `make_hand_label_variant_hdf5.py`, `cubestack_hand_labels.py`, `export_lerobot_synth_labels.py` | Varianten der Synth-Hand-Labels | Daten |

## 4. Evaluation und Metriken (`scripts/tools/`)

| Datei | Zweck | Workstream |
|---|---|---|
| `eval_cubestack_groot.py` | **Closed-Loop-Eval GR00T N1.7** (ZMQ-Server, Abgabemodell Expert-Mix 150k) | Eval |
| `eval_cubestack_unifolm_vla.py` | Closed-Loop-Eval UnifoLM-VLA (HTTP-Server) | Eval |
| `cubestack_jointspace_unifolm_vla_bridge.py` | Frühere SHM-Brücke zu `vla_dds_client.py` (ersetzt durch `eval_cubestack_unifolm_vla.py`) | Eval |
| `cubestack_chunk_executor.py` | Action-Chunk-Ausführung (Horizont, Temporal Ensembling, Hand-Modi) | Eval |
| `cubestack_phase_metrics.py`, `cubestack_contacts.py` | Phasenmetrik (Reach, Grip, Lift, Place) und Finger-Kontakte | Eval |
| `cubestack_eval_logging.py`, `cubestack_summarize_runs.py` | Episoden-Logs (npz, PNG) und Lauf-Tabellen | Eval |
| `cubestack_arm_jitter.py`, `cubestack_hand_cmd_report.py`, `cubestack_grasp_attempts.py` | Diagnosen: Arm-Zittern, Schließgrad, Greifversuche | Eval |
| `groot_open_loop_split.py`, `cubestack_data_diff.py` | Open-Loop-Check (Real/Synth, Arm/Hand), Daten-Vergleich Real vs. Synth | Eval |

Die Offline-Auswertung aller Läufe (Paket `group2_eval`) liegt in [`eval_results/metrics/`](../eval_results/metrics/).

## Ausführung

Die Evals liefen im Container `isaac-lab-base` (Isaac Sim + Isaac Lab). Ablauf:

1. `eval_results/run_scripts/mp_sync.sh` kopiert `source/`, `scripts/` und `apps/` nach `/workspace/mp` im Container.
2. GR00T-Policy-Server auf dem Host starten (`gr00t/eval/run_gr00t_server.py`, siehe Docstring von `eval_cubestack_groot.py`).
3. `eval_results/run_scripts/eval_v6.sh groot <NAME> <Eval-Flags>` startet `eval_cubestack_groot.py` im Container.
