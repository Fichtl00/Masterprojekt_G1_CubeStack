# Replay-Obergrenze: Teleop-Demos in der Eval-Env abgespielt

Frage: Kann die Eval-Env `Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2`
überhaupt gelöst werden, wenn ein Modell die Trainings-Labels **perfekt** vorhersagt? Dafür werden
die 16 erfolgreichen Teleop-Demos (`batch01/…_successful_28dim_v2.hdf5`, `batch02/…_28dim_v2.hdf5`)
mit ihrem aufgezeichneten Startzustand in der Eval-Env abgespielt.

- Arme: Gelenkziel = aufgezeichneter Folgezustand `q[t+1]`, wie in allen Trainingsdaten.
- Hände: zwei Varianten (`--hand_source`), siehe unten.

Skript: [`Simulation/IsaacLab/scripts/tools/replay_demos_in_eval_env.py`](../../Simulation/IsaacLab/scripts/tools/replay_demos_in_eval_env.py).
Env-Stand: Teleop-Aktuatoren (`CUBESTACK_ACTUATORS=teleop`), Würfel 0,05 kg mit Reibung 3,0/2,5,
neue Kameras (2026-12-13).

## Ergebnis

| Hand-Ziel | Erfolg | Arm-Tracking MAE | Hand-Tracking MAE¹ |
|---|---|---|---|
| `next_state`: erreichter Folgezustand `q[t+1]` (= bisheriges Joint-Space-Trainingslabel) | **0/16** | 0,0033 rad | 0,0112 rad |
| `recorded_action`: kommandiertes Pink-IK-Handziel `actions[:, 14:28]` | **10/16** | 0,0035 rad | 0,0043 rad |

¹ Abweichung des Sim-Zustands vom aufgezeichneten Zustand.

In der Original-Aufnahme waren alle 16 Demos erfolgreich (Stapel-Versatz < 2,2 cm). Bei den
6 übrigen Fehlschlägen mit `recorded_action` liegen die Würfel 1–5 cm neben dem Ziel. Die
Erfolgsbedingung ist streng (xy < 3 cm, Höhe ±1 cm), und kleine Abweichungen beim Startzustand
summieren sich über die Episode auf.

Rohdaten: [`replay_hand_next_state.json`](replay_hand_next_state.json),
[`replay_hand_recorded_action.json`](replay_hand_recorded_action.json). In diesen Dateien ist
`cube_final_pos_err_m` bei erfolgreichen Episoden nicht aussagekräftig, weil die Env nach der
Erfolgs-Termination schon zurückgesetzt ist.

## Videos

[`videos/`](videos/) enthält Kopf links | Handgelenk links | Handgelenk rechts, 50 fps.
`*_vergleich.mp4` zeigt beide Varianten übereinander (oben `q[t+1]`, unten kommandiert).

| Demo | `next_state` | `recorded_action` |
|---|---|---|
| batch01 demo_1 | fail | success |
| batch01 demo_3 | fail | success |
| batch02 demo_10 | fail | fail (knapp) |

![batch01 demo_1](batch01_demo_1_vergleich_frames.png)

Oben mit `q[t+1]`: Der gelbe Würfel rutscht aus der linken Hand, der rote wird nur geschoben.
Unten bei identischer Armbewegung mit kommandierten Handzielen: Der Stapel steht.

## Erklärung

Beim Greifen blockiert der Würfel die Finger. Der erreichte Zustand `q[t+1]` bleibt an der
Würfeloberfläche stehen, während das Teleop-Kommando weiter schließt (bis 1,3 rad, meist
0,05–0,1 rad). Die Greifkraft des PD-Antriebs ist `Kp · (Ziel − q)`. Ist das Ziel der erreichte
Zustand, ist diese Differenz ≈ 0, und es entsteht keine Greifkraft. Ein Modell, das auf
`q[t+1]`-Labels trainiert wurde, kann daher selbst bei perfekter Vorhersage nicht stapeln.
Betroffen sind GR00T synth-abs/-rel, cotrain-abs/-rel (Synth-Anteil) und megamix (Synth-Anteil).
Geprüft: Im LeRobot-Datensatz `lerobot_cubestack_groot_abs` gilt `action[t] = state[t+1]` exakt.
Einordnung und Gegenmaßnahmen: [`Dokumentation/Training/closed_loop_stabilitaet.md`](../../Dokumentation/Training/closed_loop_stabilitaet.md).

## Reproduzieren

```bash
# im Container (Masterprojekt-Code unter /workspace/mp, siehe camera_calibration.md "Container-Workflow")
CUBESTACK_ACTUATORS=teleop ./isaaclab.sh -p /workspace/mp/scripts/tools/replay_demos_in_eval_env.py \
    --hand_source recorded_action \
    --input_file datasets/1_cube_stack/batch01/dataset_g1_1_cube_stack_successful_28dim_v2.hdf5 \
                 datasets/1_cube_stack/batch02/dataset_g1_1_cube_stack_28dim_v2.hdf5 \
    --results_file replay.json --enable_pinocchio --headless
# Videos: zusätzlich --video_dir <dir> --enable_cameras (und --episodes demo_1 ...)
```
