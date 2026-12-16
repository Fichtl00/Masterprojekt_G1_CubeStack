# Teleoperations-Umgebung `1_cube_stack` (G1 + Dex3, fixed base, Pink-IK)

Task-Gruppe innerhalb von `Simulation/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/`, gebaut zur Aufnahme neuer Demonstrationsdaten für das Cube-Stacking-Task per CloudXR/OpenXR-Handtracking.

## Herkunft

Portiert aus einer externen Referenz-Simulation (Gruppe-1-Repo, `g1_dex3_sim`), aber **nur** die Szenen-Objekte + Reset-Logik:

- Tisch als einfache Box statt Nucleus-`packing_table.usd` (seit 2026-12-13 wie real: 1.1 × 1.4 m, nahe Kante bei x=0.20).
- 3 Würfel (rot/gelb/grün), randomisierter Reset mit disjunkten y-Bändern pro Würfel (verhindert Überlappung).
- Schwarzes Stapel-Band als Platzier-Landmarke (rein visuell, kein Kollisionskörper).

Kameras (4: `cam_left_high`, `cam_right_high`, `cam_left_wrist`, `cam_right_wrist`), Licht, Materialien und Boden kommen aus `g1_dex3_cubestack_visuals.py`, gemeinsam mit den Eval-Envs. Die Handgelenkskameras sind gegen reale Dex3-Frames kalibriert, der Stereo-Versatz der Kopfkamera ist korrigiert, und die Hände sind schwarz wie am realen Roboter. Herleitung: [`camera_calibration.md`](camera_calibration.md). Bis 2026-12-13 stammten die Kameras unverändert aus `fixed_base_upper_body_ik_g1_env_cfg_CubeStack.py`; mit diesem Stand wurden batch01/batch02 aufgenommen.

Roboter-Config `g1_dex3_cfg_1_cube_stack.py`: Dataset-Startpose (Frame 0 aus `unitreerobotics/G1_Dex3_BlockStacking_Dataset`) + eigene Aktuator-Gains.

## Stacking-Reihenfolge

Erfolgs-Check und Aufgabenbeschreibung: **rot unten → gelb Mitte → grün oben**.

## Iterativ angepasste Parameter (Nutzer-Feedback während Teleop-Tests)

| Parameter | Ausgangswert | Finaler Wert | Grund |
|---|---|---|---|
| XR-Anker (`anchor_pos.z`) | -0.35 | -0.25 | Robotpelvis 10 cm höher als Referenz-Robot → Spawnpunkt musste nachjustiert werden |
| Arm-Stiffness | 100 | 750 | Ursprungswert 30x schwächer als Referenz-Config → Roboter folgte IK-Ziel zu träge |
| Arm-Velocity-Limit | 20 | 25 | siehe oben |
| Tisch-/Würfelhöhe | Basis | +5 cm ggü. Zwischenstand | Ergonomie/Erreichbarkeit beim Teleoperieren |
| Würfelgröße | 5 cm | 4 cm | Griffigkeit für Dex3-Hand |
| Stapel-Band-Marker | 1 Balken, unrotiert | 1 Balken, 90° gedreht, halbe Größe | Bessere Sichtbarkeit/Platzierung |
| Würfel-Spawn vs. Ablagebereich | ungebremst | Rejection-Sampling-Sperrzone um Marker | Würfel sollen nicht im Ablagebereich spawnen |

## Aufnahme-Workflow

1. **Ohne Kameras aufnehmen** (schneller, kein Rendering-Overhead während Teleop):
   ```bash
   ./isaaclab.sh -p scripts/tools/record_demos.py \
     --device cuda \
     --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-1_cube_stack \
     --teleop_device handtracking \
     --dataset_file ./datasets/1_cube_stack/batch01/dataset_g1_1_cube_stack.hdf5 \
     --num_demos 15 \
     --enable_pinocchio \
     --headless
   ```
2. **Nachträglich rendern** (Kein Mimic nötig -- reines Action-Replay via `reset_to` + `env.step()`, siehe `scripts/tools/replay_render_hdf5.py`):
   ```bash
   ./isaaclab.sh -p scripts/tools/replay_render_hdf5.py \
     --device cpu \
     --headless \
     --enable_cameras \
     --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-1_cube_stack \
     --input_file ./datasets/1_cube_stack/batch01/dataset_g1_1_cube_stack.hdf5 \
     --output_file ./datasets/1_cube_stack/batch01/dataset_g1_1_cube_stack_annotated.hdf5 \
     --enable_pinocchio
   ```
   **Oder direkt mit Kameras aufnehmen** (einfach `--enable_cameras` zum Record-Befehl hinzufügen -- läuft während der Teleoperation spürbar schwerer, spart aber den Replay-Schritt).
3. **Konvertieren nach LeRobot + Push nach Hugging Face**:
   ```bash
   ./isaaclab.sh -p scripts/tools/convert_hdf5_to_Lerobot.py \
     --input_files ./datasets/1_cube_stack/batch01/dataset_g1_1_cube_stack_annotated.hdf5 \
     --output_dir ./datasets/1_cube_stack/lerobot_out \
     --language_instruction "Stack the cubes: red on the bottom, yellow in the middle, green on top." \
     --fps 50

   ./isaaclab.sh -p -m huggingface_hub.cli.hf upload <namespace>/<dataset-repo> ./datasets/1_cube_stack/lerobot_out . --repo-type dataset
   ```

## State-Dim-Fix (`observation.state` 57 → 28)

Ein Kollege stellte beim Training fest, dass `observation.state` im exportierten
LeRobot-Datensatz 57-dim statt 28-dim war (muss exakt der Action-Reihenfolge
entsprechen: left_arm(7)+right_arm(7)+left_hand(7)+right_hand(7) = 28, keine
Beine/Hüfte/EE-Pose). Ursache: der `robot_joint_pos`-ObsTerm filterte nicht nach
Gelenknamen (`SceneEntityCfg("robot")` ohne `joint_names`) und lieferte deshalb
alle 43 DOF in unsortierter interner USD-Artikulationsreihenfolge; zusätzlich
gingen 4 EE-Pose-Felder (`left_eef_pos/quat`, `right_eef_pos/quat`) mit in den
State-Export ein (43 + 14 = 57).

Fix in zwei Stellen:

1. **Env-Config** (`fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.py`,
   `ObservationsCfg.PolicyCfg.robot_joint_pos`): explizite, benannte
   Gelenkauswahl mit `joint_names=STATE_JOINTS_ORDERED, preserve_order=True` statt
   ungefiltertem `SceneEntityCfg("robot")` — betrifft alle **neu** aufgezeichneten
   Episoden.
2. **`convert_hdf5_to_Lerobot.py`**: `state_keys` auf `["robot_joint_pos"]`
   reduziert (EE-Pose-Felder raus), `state_ranges` an die Action-Semantik
   (left_arm/right_arm/left_hand/right_hand) angeglichen statt generisch aus
   `state_keys` abgeleitet.

**Nachtrag (zweite Korrekturrunde):** die erste Fassung dieses Fixes verwendete
`ALL_JOINTS_ORDERED` (Realdatensatz-Konvention, Hand-Gelenke nach Seite gruppiert:
erst alle linken, dann alle rechten Finger) als Referenz-Reihenfolge für den State.
Ein Kollege wies darauf hin, dass diese Konvention nicht zwingend mit der Reihenfolge
unseres EIGENEN Action-Terms übereinstimmt — sein Verifikations-Check zeigte danach
13 von 14 Hand-Dimensionen falsch ausgerichtet. Ursache, empirisch verifiziert direkt
am Action-Term (`PinkInverseKinematicsAction._hand_joint_names`, siehe
`pink_task_space_actions.py::_initialize_joint_info`): `find_joints(hand_joint_names)`
wird dort OHNE `preserve_order=True` aufgerufen, das Ergebnis liegt deshalb in roher
USD-Artikulationsreihenfolge (pro Fingertyp über beide Hände interleaved:
`index_0/middle_0/thumb_0` L+R, dann die `_1`-Gelenke, dann die beiden `thumb_2`) --
nicht nach Seite gruppiert wie `ALL_JOINTS_ORDERED`/`DEX3_ARM_HAND_JOINT_NAMES_ORDERED`
(beide Realdatensatz-Konvention, siehe `Simulation/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace.py`). Fix: neue
Konstante `STATE_JOINTS_ORDERED` in `g1_dex3_cfg_1_cube_stack.py` (Arme unverändert,
Hand-Reihenfolge jetzt exakt wie `_hand_joint_names`) -- `ALL_JOINTS_ORDERED` bleibt
unverändert bestehen (wird weiterhin für `DATASET_INIT_STATE` gebraucht).
Die Arm-Actions sind ohnehin ein Cartesian-Pose-Ziel (Position+Quaternion je
Handgelenk, kein Gelenkwinkel) -- dort ist keine 1:1 State/Action-Übereinstimmung
möglich/nötig, nur die Hand-Dimensionen sind beide Male echter Gelenkwinkel-Raum und
daher direkt vergleichbar.

Für **bereits aufgezeichnete** Datensätze (Kameras schon live mitgerendert, echte
Teleop-Erfolgs-Flags schon vorhanden) ist keine Neusimulation nötig: die 28
benötigten Gelenke sind in den alten 43 bereits vollständig enthalten, nur in
falscher Reihenfolge/mit Überschuss. `scripts/tools/remap_state_28dim.py`
ermittelt einmalig die echten 43 Gelenknamen (kurze Env-Instanz, `env.reset()`)
und remappt `robot_joint_pos` per Index-Selektion — deutlich schneller als
`replay_render_hdf5.py`, und ohne das Risiko, durch Kontaktphysik-
Nichtdeterminismus beim Replay abweichende Erfolgsergebnisse zu bekommen (das ist
uns beim Neusimulieren von batch01/batch02 tatsächlich passiert: 16→11
erfolgreiche Demos, siehe Commit-Historie). Für Rohaufnahmen **ohne** Kameras
(z.B. `batch01/dataset_g1_1_cube_stack.hdf5`) bleibt `replay_render_hdf5.py`
trotzdem nötig, da dort noch gar keine Kamerabilder existieren.

```bash
./isaaclab.sh -p scripts/tools/remap_state_28dim.py \
  --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-1_cube_stack \
  --input_file ./datasets/1_cube_stack/batch02/dataset_g1_1_cube_stack.hdf5 \
  --output_file ./datasets/1_cube_stack/batch02/dataset_g1_1_cube_stack_28dim.hdf5 \
  --enable_pinocchio --enable_cameras --headless
```

## Kamerabilder mit neuer Konfiguration neu rendern

Wenn sich Kameras oder Szene ändern, werden bestehende Demos per **State-Replay** neu gerendert:
[`scripts/tools/rerender_cameras_hdf5.py`](../../Simulation/IsaacLab/scripts/tools/rerender_cameras_hdf5.py).
Pro Frame setzt das Skript den aufgezeichneten Szenenzustand (`scene.reset_to`) und rendert nur,
es läuft keine Physik. Actions, States, Erfolgs-Flags und alle anderen Observations bleiben
dadurch bitgleich, nur `obs/cam_*` werden ersetzt. Action-Replay (`replay_render_hdf5.py`) ist
dafür ungeeignet, weil die Kontaktphysik nicht deterministisch ist (16 → 11 erfolgreiche Demos,
siehe oben).

- Zuordnung: `obs[t]` = `initial_state` für t=0, sonst `states[t-1]`.
- Tisch und Stapel-Band (`--static_assets`) behalten ihre Pose aus der aktuellen Env-Config.
  Dadurch wirken Szenenänderungen wie die neue Tischposition.
- Pro Episode werden alle States einmal gelesen und alle Bilder im Speicher gepuffert
  (uint8). Danach wird jede Kamera in einem Zug geschrieben, als float32 [0,1], CHW, gzip, ein
  Chunk je Frame. Bilder einzeln in die Original-Chunks zu schreiben (27 Frames × 30×40 Pixel)
  war um Größenordnungen langsamer.
- Validierung an batch01/`demo_1` mit der Original-Env-Config: Der mittlere Fehler gegenüber den
  Originalbildern beträgt bei der Kopfkamera 1–2 Graustufen, bei den Handgelenkskameras 6–10
  (schnelle Kamerabewegung, anderer Render-Zeitpunkt innerhalb der Physik-Substeps). Der beste
  Versatz liegt bei 0 Frames. Einzige Ausnahme ist t=1: Das Original zeigt dort noch die Würfel
  vor dem Reset.

```bash
./isaaclab.sh -p scripts/tools/rerender_cameras_hdf5.py \
  --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-1_cube_stack \
  --input_file ./datasets/1_cube_stack/batch02/dataset_g1_1_cube_stack_28dim_v2.hdf5 \
  --output_file ./datasets/1_cube_stack/batch02/dataset_g1_1_cube_stack_28dim_v2_rerender.hdf5 \
  --enable_pinocchio --enable_cameras --headless
```

## CloudXR/OpenXR-Setup

Docker-Container-Start (aus `IsaacLab/docker/`):
```bash
./docker/container.py start --files docker-compose.cloudxr-runtime.patch.yaml --env-file .env.cloudxr-runtime
```
Bei Problemen: die Container existieren i.d.R. schon (nach dem ersten Build) -- einfacher direkter Neustart reicht:
```bash
docker start isaac-lab-base
docker start docker-cloudxr-runtime-1
```
`container.py start` ruft `docker compose ... up --build` auf und **rebuildet das Image jedes Mal**, auch wenn nichts geändert wurde -- das kann je nach Build-Cache-Zustand über eine Stunde dauern.
