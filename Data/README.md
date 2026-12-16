# Data

Rohdaten/Datensätze liegen wegen ihrer Größe **nicht** in diesem Git-Repo, sondern auf Hugging Face bzw. lokal auf der Trainingsmaschine. Diese Datei listet, was wo liegt.

## Quell-Datensatz (Basis für das Finetuning)

- [`unitreerobotics/G1_Dex3_BlockStacking_Dataset`](https://huggingface.co/datasets/unitreerobotics/G1_Dex3_BlockStacking_Dataset) -- echte Roboter-Demonstrationen, Basis für das UnifoLM-VLA-Scratch-Finetuning.

## Eigene Teleop-Aufnahmen (Isaac Lab, `1_cube_stack`)

- [`Fichtl00/Cube_Stacking_synth`](https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth) -- per CloudXR/OpenXR-Handtracking teleoperierte Cube-Stacking-Demonstrationen (LeRobot-Format, gerenderte Kamerabilder). Aufnahme-/Konvertierungs-Workflow siehe [`../Dokumentation/Simulation/1_cube_stack_teleop_env.md`](../Dokumentation/Simulation/1_cube_stack_teleop_env.md). Seit 2026-12-13 enthält `main` per State-Replay neu gerenderte Kamerabilder: kalibrierte Kameras, schwarze Hände, realitätsnähere Szene, siehe [`../Dokumentation/Simulation/camera_calibration.md`](../Dokumentation/Simulation/camera_calibration.md). Trajektorien, States und Actions sind unverändert. Die Bilder aus der Aufnahme bleiben über den Tag `original-cameras` abrufbar; die bisherigen GR00T- und UnifoLM-Trainings basieren auf diesem Stand. Quelle sind die lokalen HDF5-Dateien `batch01/…_successful_28dim_v2_rerender.hdf5` und `batch02/…_28dim_v2_rerender.hdf5`. Die abgeleiteten Varianten (`groot_abs`/`groot_rel`/`jointspace_action`) haben noch die alten Bilder.

## Eigene synthetische Expert-Demonstrationen (Hauptlinie)

- [`Fichtl00/Cube_Stacking_synth_expert_v1`](https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth_expert_v1) -- 541 erfolgreiche Episoden (285.329 Frames, 30 Hz) eines skriptbasierten IK-Experten in Isaac Lab (Physik A/B im Wechsel, Würfel-Streuung `wide`, Tempo ±20 %, DART-Rauschen 0,01). Erzeugt mit `Simulation/IsaacLab/scripts/tools/cubestack_scripted_expert.py` (`--hdf5_out`) und `expert_hdf5_to_lerobot.py`. Details: `Dokumentation/Training/experiments.md` (Zeilen E4_rec, E4_gate).

## Übersicht aller Trainingsdatensätze

Lokal unter `<DATA_ROOT>/` (nicht im Repo). Zahlen aus `meta/info.json`.

| Datensatz | Inhalt | Episoden | Frames | fps | Erzeugt mit | Genutzt von |
|---|---|---|---|---|---|---|
| `lerobot_cubestack_x1` | `synth_expert_v1` (541) + 50 echte BlockStacking-Episoden (0–49) | 591 | 334.633 | 30 | `scripts/tools/merge_lerobot_datasets.py` (`Training/run_scripts/chain_x1_train.sh`) | **Expert-Mix 30k–150k (X1, X1c, X1c2; Abgabemodell Expert-Mix 150k), Expert-Mix Chunk-40 (X1h40, X1h40c)** |
| `synth_expert_v1` | Skript-Experte (siehe oben) | 541 | 285.329 | 30 | `cubestack_scripted_expert.py`, `expert_hdf5_to_lerobot.py` | Quelle für `lerobot_cubestack_x1` |
| `lerobot_cubestack_groot_cotrain_handcmd_30hz(_v2hold)` | 50 echte + 16 Teleop-Episoden, Synth-Hände relabelt (Kommandos), 30 Hz (`v2hold`: Hand-Labels mit Hold-Abtastung; `_synthx3`: 98 Ep., Synth ×3) | 66 | 52.499 | 30 | `resample_lerobot_synth_fps.py`, `relabel_lerobot_hand_actions.py`, `merge_lerobot_datasets.py` | Co-Training Hand-Kommandos (Run 0), Co-Training Hand-Hold (Run 0b), Co-Training Hand-Hold Synth×3 (Run 0c, `oversample_lerobot_episodes.py`) |
| `lerobot_cubestack_groot_abs_handcmd_30hz` | 16 Teleop-Episoden, Hand-Labels neu, 30 Hz | 16 | 3.195 | 30 | wie oben | S1 |
| `lerobot_cubestack_groot_cotrain` | 50 echte + 16 Teleop-Episoden | 66 | 54.629 | 50 | `Training/GR00T_Data/convert_real_and_merge_v2.py` | cotrain-abs, cotrain-rel |
| `lerobot_cubestack_groot_abs` (= HF `Cube_Stacking_synth_groot_abs`/`_rel`) | 16 Teleop-Episoden, Joint-Space-Actions | 16 | 5.325 | 50 | `scripts/tools/convert_hdf5_to_Lerobot.py` | synth-abs, synth-rel |
| `lerobot_groot_megamix` | 13 Unitree-G1-Dex3-Datensätze + 16 Teleop-Episoden, nur `cam_left_high` | 3.168 | 2.592.840 | 50 | `Training/GR00T_Data/convert_megamix.py` | Multitask-Megamix 324k |
| `g1_dex3_blockstacking_rlds` (HF `Fichtl00/g1_dex3_blockstacking_rlds_prebuilt`) | 301 echte BlockStacking-Episoden, RLDS | 301 | – | – | `Training/UnifoLM-VLA/prepare_data/hdf5_to_rlds/` | UnifoLM-VLA |

Eval-Videos älterer Läufe: [`Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos`](https://huggingface.co/datasets/Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos).

## Lokale Verzeichnisstruktur (auf der Trainingsmaschine, nicht Teil dieses Repos)

```
<ISAACLAB_ROOT>/datasets/1_cube_stack/
├── batch01/dataset_g1_1_cube_stack.hdf5              # Rohaufnahme (ohne Kameras)
├── batch01/dataset_g1_1_cube_stack_annotated.hdf5     # nach replay_render_hdf5.py (mit Kameras)
├── batch02/dataset_g1_1_cube_stack.hdf5               # Rohaufnahme (mit Kameras, live gerendert)
└── lerobot_all/                                       # LeRobot-Export, Basis für Data/-Push nach HF
```
