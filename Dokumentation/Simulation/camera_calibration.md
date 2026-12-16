# Kamera- und Szenen-Kalibrierung der Dex3-CubeStack-Envs gegen den Realaufbau

Ziel: Die vier Policy-Kameras (`cam_left_high`, `cam_right_high`, `cam_left_wrist`,
`cam_right_wrist`) und die Szene so einstellen, dass die Sim-Bilder dem realen Datensatz
`unitreerobotics/G1_Dex3_BlockStacking_Dataset` möglichst nahekommen. Das verkleinert die
visuelle Domänenlücke zwischen realen Trainingsdaten und Sim-Eval bzw. Sim-Teleop-Daten.

Alle Werte liegen zentral in
[`g1_dex3_cubestack_visuals.py`](../../Simulation/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/g1_dex3_cubestack_visuals.py).
Die Datei wird von allen Dex3-CubeStack-Envs genutzt:

| Env (Task-ID `Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-…`) | Kameras/Licht | Tisch | Hände |
|---|---|---|---|
| `1_cube_stack` (Teleop, HDF5-Re-Render) | visuals | Box, nahe Kante x=0.20 | schwarz |
| `CubeStack-JointSpaceV2` (Eval UnifoLM-VLA) | visuals | Box, nahe Kante x=0.20 | schwarz |
| `CubeStack-JointSpace` (v1) | visuals | Nucleus-Packing-Table (unverändert) | schwarz |
| `CubeStack` (Pink-IK, GR00T) | visuals | Nucleus-Packing-Table (unverändert) | schwarz |
| `CubeStack-ParallelGripper` (Dex1) | eigene, unverändert | – | – |

Die Dex1-Variante bleibt unverändert, weil sie eine andere Hand mit anderen Montagepunkten hat.

## Referenzdaten

Die Wrist-Bilder in `frames_comparison/train_ep0_*.jpg` (UnifoLM-VLA-Eval) zeigen den
**Dex1-Parallelgreifer** und taugen daher nicht als Referenz. Verwendet werden 6 Frames aus dem
Dex3-Datensatz (LeRobot v2.1, 30 fps): `0:240 0:600 3:300 10:450 25:200 50:700`
(Episode:Frame).

```bash
# Host: Bilder + Gelenkstellungen (Isaac-Gelenknamen) extrahieren
python3 Simulation/IsaacLab/scripts/tools/extract_calibration_frames.py \
  --dataset_root <pfad>/G1_Dex3_BlockStacking_Dataset_v21 \
  --frames 0:240 0:600 3:300 10:450 25:200 50:700 \
  --out_dir cam_calib/in --path_prefix /workspace/mp/cam_calib
```

`observation.state` (28-dim, `kLeftShoulderPitch` …) wird auf die Isaac-Gelenknamen
(`left_shoulder_pitch_joint`, `left_hand_thumb_0_joint` …) abgebildet.

## Verfahren (`scripts/tools/calibrate_cameras_to_real.py`)

1. Der Roboter wird in die reale Gelenkstellung gesetzt, dann werden alle Kameras gerendert.
2. Kamera-Posen werden als lokale USD-Pose relativ zum Montage-Link gesetzt
   (`_view.set_local_poses`, ROS→OpenGL-Konvertierung, identisch zu `CameraCfg.OffsetCfg`).
   Die Brennweite wird über `focalLength` am Kamera-Prim gesetzt. So lassen sich viele Varianten
   in einem einzigen Isaac-Sim-Start testen. (`set_world_poses` lieferte falsche Ansichten.)
3. Zielfunktion: IoU zwischen der Sim-Robotermaske und der realen Silhouette der schwarzen Hand
   (`max(RGB) < --dark_threshold`), ×4 heruntergetastet, gemittelt über alle Frames. Davon wird
   eine Strafe für Roboterpixel näher als `--min_depth` abgezogen; sie greift, wenn die Kamera in
   der Geometrie steckt.
4. Modi:
   - `--candidates_json`: feste Varianten rendern (PNG und Overlay).
   - `--grid_json`: Rastersuche.
   - `--optimize`: Koordinatensuche über x, y, z, roll, pitch, yaw und optional die Brennweite.

Wichtige Optionen:
- `--sim_mask dark`: Sim-Maske = dunkle Roboterpixel mit derselben Schwelle wie real.
- `--blur`: Soft-IoU mit geglätteten Masken, damit die Zielfunktion bei großen Abweichungen glatt
  bleibt.
- `--ignore_bottom`: untere Bildzeilen ignorieren.

## Handgelenkskameras

**Befund.** Unitrees Referenz-Offset (`camera_configs.py`, `pos=(-0.04012, ∓0.07441, 0.15711)`)
bezieht sich auf `{side}_hand_camera_base_link`. Diesen Link gibt es im Isaac-G1-USD nicht. Am
`{side}_wrist_yaw_link` montiert lag die Kamera damit rund 16 cm über und hinter der Hand.
Zusätzlich schnitt der Near-Clip von 0.1 m das nur wenige cm entfernte Handgehäuse komplett weg.

| Variante | IoU links / rechts |
|---|---|
| Original-Env-Config (f=12, Near-Clip 0.1) | 0.32 / 0.33 |
| Optimierung ohne Tiefenschranke | 0.66 / 0.68, degeneriert (Kamera klebt am Gehäuse) |
| Optimierung `--min_depth 0.03`, Start bei z=6 cm/y=5 cm, Brennweite frei | 0.81 / 0.77 |
| **übernommen:** links/rechts spiegelsymmetrisch gemittelt, f=17.25 | **0.77 / 0.79** |

Die beiden Seiten konvergierten unabhängig voneinander nahezu spiegelsymmetrisch (f=15.75 bzw.
18.75). Der Mittelwert ist robuster als die Einzelwerte. Eine Sichtprüfung über alle 6 Frames
zeigt dieselbe Bildstruktur wie real: Daumen und Finger an derselben Stelle, kein Unterarm-Link
im Bild.

```python
WRIST_CAM_FOCAL_LENGTH = 17.25          # ~63 Grad horizontales Sichtfeld
WRIST_CAM_HORIZONTAL_APERTURE = 20.955
WRIST_CAM_CLIPPING_RANGE = (0.01, 1.0e5)
WRIST_CAM_OFFSETS = {  # am {side}_wrist_yaw_link, ROS-Konvention
    "left":  ((0.0024, -0.035, 0.0788), (-0.08252, 0.8414, -0.11874, 0.52071)),
    "right": ((0.0024,  0.035, 0.0788), ( 0.08252, 0.8414,  0.11874, 0.52071)),
}
```

## Kopfkameras

**Befund 1: Stereo-Versatz auf der falschen Achse.** Im `d435_link` zeigt x nach vorn, y nach
links und z nach oben. Der bisherige Versatz `(∓0.03, 0, 0)` setzte die linke Kamera 3 cm
**hinter** die rechte statt 3 cm links daneben. Korrigiert auf `(0, ±0.03, 0)`.

**Befund 2: Brennweite 12 mm passt.** Getestet wurden Brennweite 14–18 mm, Kamera 3–5 cm tiefer,
3 cm weiter vorn und 5° stärker geneigt. Jede dieser Varianten verschlechtert die Deckung der
Hand-Silhouetten, z. B. 18 mm und 3 cm tiefer: Soft-IoU 0.17/0.14 statt 0.39/0.41. Die
automatische Optimierung lieferte für links und rechts widersprüchliche Ergebnisse. Vermutlich
weichen Arm-Kinematik und Gelenk-Offsets zwischen Real und Sim ab; die Taille ist im Datensatz
nicht enthalten. Sie wurde deshalb nicht übernommen.

**Befund 3: Der Eindruck „Kamera zu hoch / zu weitwinklig“ kam vom Tisch.** Im realen Kopfbild
ist die nahe Tischkante direkt unter den Händen sichtbar, davor der dunkle Boden. In der Sim lag
die Kante bei x=0.10 m, sodass der Tisch den ganzen unteren Bildrand füllte. Mit der Kante bei
**x=0.20 m** liegt sie wie real bei etwa 87 % der Bildhöhe. In allen Teleop-Demos liegen die
Würfel bei x=0.29–0.46 m, also weiterhin auf dem Tisch.

## Szene: Licht, Materialien, Boden

Referenz ist die Bildstatistik der realen Kopfkamera (Grauwert 8-bit sRGB, Mittel über 6 Frames):

| | Median | 95. Perzentil (helle Tischfläche) | 2. Perzentil (Schwarz) |
|---|---|---|---|
| real | 141 | 187 | 4 |
| Sim vorher (Dome 3000, weiße Hände, Grid-Boden) | 218 | 242 | 40 |
| Sim jetzt | 167 | 183 | 2 |

Der verbleibende Median-Unterschied kommt vor allem von dunklen Fremdobjekten im Realbild
(Kabel, Boden vor dem Tisch, Regal).

- **Licht:** DomeLight (0.95, 0.94, 0.92), Intensität 300, für diffuses Raumlicht. Dazu eine
  DiskLight als Deckenleuchte 2.6 m über der Tischmitte, warmweiß (1.0, 0.96, 0.90), Intensität
  3500, Radius 0.4 m, für weiche Schatten.
- **Tisch:** 1.1 × 1.4 m, Oberfläche bei z=0.82, Kanten bei x=0.20 und x=1.30, leicht warmes
  Hellgrau (0.70, 0.69, 0.66), matt.
- **Rückwand:** hellgrau, direkt hinter der fernen Tischkante.
- **Boden:** visuelle, matte graue Platte (0.30, 0.29, 0.28) über der Isaac-Grid-Plane. Sie
  verdeckt das Simulationsraster. Die Physik nutzt weiter die `GroundPlaneCfg`. Ein `color` auf
  der GroundPlane selbst wurde blau gerendert.
- **Würfel:** gedeckteres Rot/Gelb/Grün statt RGB-Reinfarben, Roughness 0.65.
- **Hände:** `G1_Dex3_BlackHands_usd`, erzeugt mit `scripts/tools/mirror_and_recolor_g1.py`
  (Diffuse 0.02). Die Kinematik ist identisch zum Nucleus-`g1.usd`.

Noch nicht nachgebildet sind die leichte Schrägstellung des realen Tischs zum Roboter, Kabel und
Gebrauchsspuren auf der Tischfläche sowie Linsenverzeichnung.

## Bestehende HDF5-Demos neu rendern

[`scripts/tools/rerender_cameras_hdf5.py`](../../Simulation/IsaacLab/scripts/tools/rerender_cameras_hdf5.py)
rendert die Kamerabilder per **State-Replay**, siehe
[`1_cube_stack_teleop_env.md`](1_cube_stack_teleop_env.md#kamerabilder-mit-neuer-konfiguration-neu-rendern).

## Ausführung im Container

Der Container `isaac-lab-base` bindet nur den separaten IsaacLab-Checkout ein. Um Masterprojekt-Code
auszuführen, werden `Simulation/IsaacLab/{source,apps,scripts}` nach `/workspace/mp` kopiert.
Dann wird mit gesetztem `PYTHONPATH` auf alle `/workspace/mp/source/<pkg>` gestartet. `AppLauncher`
leitet den `apps`-Pfad aus dem Ort des `isaaclab`-Pakets ab, deshalb lädt Kit dann auch die
Extensions aus `/workspace/mp/source`. Bei Pink-IK-Tasks ist `--enable_pinocchio` Pflicht.
Ohne das Flag scheitert der Import des Pakets `pick_place`, und es wird **keine** der Tasks
registriert (`NameNotFound`).

```bash
./isaaclab.sh -p scripts/tools/calibrate_cameras_to_real.py \
  --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2 \
  --cam_group wrist --frames_json cam_calib/frames.json --out_dir cam_calib/out \
  --optimize --optimize_focal --min_depth 0.03 --near_clip 0.01 \
  --enable_pinocchio --enable_cameras --headless
```
