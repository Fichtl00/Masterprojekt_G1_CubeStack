# GR00T-Datensatz-Konvertierung

Skripte, mit denen die LeRobot-Datensätze für das GR00T-N1.7-Training erzeugt wurden (Kopien der lokal
ausgeführten Versionen, Pfade über `DATA_ROOT`). Laufen in der `unifolm-vla`-Conda-Umgebung (`lerobot` ≥ 0.3).

| Skript | Erzeugt | Genutzt von |
|---|---|---|
| `convert_real_and_merge_v2.py` | `lerobot_cubestack_groot_cotrain` (echte BlockStacking-Episoden + Synth, Hand-Remap) | cotrain-abs, cotrain-rel |
| `convert_megamix.py` | `lerobot_groot_megamix` (13 Unitree-G1-Dex3-Datensätze + Synth, nur `cam_left_high`) | Multitask-Megamix 324k |

Der Datensatz der Hauptlinie (Expert-Mix) `lerobot_cubestack_x1` (541 Expert- + 50 Real-Episoden) entsteht dagegen mit
`Simulation/IsaacLab/scripts/tools/expert_hdf5_to_lerobot.py` und `merge_lerobot_datasets.py`, siehe
[`Data/README.md`](../../Data/README.md).
