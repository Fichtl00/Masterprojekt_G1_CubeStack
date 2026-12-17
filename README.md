# Masterprojekt G1 Cube Stacking

Feinabstimmung von Vision-Language-Action-Modellen (VLA) für einen Unitree G1 mit Dex3-Händen, der in Isaac Lab drei Würfel
stapelt (Rot unten, Gelb Mitte, Grün oben). Die Pipeline reicht von Teleoperation und einem skriptgesteuerten Experten über
LeRobot-Datensätze und das Finetuning von GR00T N1.7 und UnifoLM-VLA bis zur Open- und Closed-Loop-Evaluation in der Simulation.

**Abgabemodell:** **GR00T N1.7 Expert-Mix 150k**: Expert- und Real-Daten, 150.000 Trainingsschritte insgesamt.
Es schafft **5 von 10** Episoden im Closed Loop (Isaac Lab, Physik B, Würfel-Streuung `wide`, 40 s je Episode).

Gewichte: [Fichtl00/GR00T-N1.7-CubeStack-X1](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-X1) 
(Bestes Modell bisher).

<a href="eval_results/experiments/X1c2_60000_wide_B/episode_010_grid.mp4"><img src="Dokumentation/media/readme/eval_expertmix_150k.gif" width="420"></a>

*Expert-Mix 150k, erfolgreiche Episode (17 s, hier 3-fach beschleunigt). Klick öffnet das volle Video.*

## Architektur

```
Simulation (Isaac Lab)            Daten (LeRobot v2)               Training (GR00T N1.7)            Evaluation
───────────────────────           ──────────────────               ─────────────────────            ──────────
Teleop-Env 1_cube_stack  ─┐                                       
  record_demos.py         ├─► HDF5 ─► LeRobot ─┐                  Isaac-GR00T finetune.sh          GR00T-Server (ZMQ)
Skript-Experte            │                     ├─► lerobot_cubestack_x1 ─► Action-Head + Projektor ─►   ▲
  cubestack_scripted_     ┘   expert_hdf5_to_   │   (541 Expert + 50 Real)   (Basis eingefroren)       │ Aktionen
  expert.py                   lerobot.py        │                                                       ▼
Unitree BlockStacking (real) ───────────────────┘                                          Eval-Env JointSpaceV2 (Isaac Lab)
                                                                                           eval_cubestack_groot.py
                                                                                           → results.json, Videos, Phasenmetrik
```

## Arbeitspakete

| Arbeitspaket | Verantwortlich | Inhalt | Einstieg |
|---|---|---|---|
| Simulation und Datengenerierung | Andreas | Teleop- und Eval-Umgebungen, Kamera-Kalibrierung, Skript-Experte, HDF5→LeRobot | [`Simulation/README.md`](Simulation/README.md), [`Data/README.md`](Data/README.md) |
| Training | Fabian | GR00T-N1.7-Configs und -Läufe, UnifoLM-VLA, KISSKI-HPC | [`Training/GR00T_Configs/`](Training/GR00T_Configs/), [`Training/run_scripts/`](Training/run_scripts/) |
| Evaluation und Metriken | Saeed | Closed-/Open-Loop-Eval, Phasenmetriken, Auswerte-Framework | [`eval_results/README.md`](eval_results/README.md), [`eval_results/metrics/`](eval_results/metrics/) |

## Setup

Es gibt drei getrennte Umgebungen:

| Umgebung | Version | Zweck |
|---|---|---|
| Isaac Lab im Docker-Container `isaac-lab-base` | Isaac Lab 0.54.3 (Checkout unter `Simulation/IsaacLab/`) | Teleop, Skript-Experte, Replays, Closed-Loop-Eval |
| Isaac-GR00T (`uv`-venv, Python 3.10) | Upstream-Commit `3df8b38` plus kleiner Patch, siehe [`Training/GR00T_Configs/UPSTREAM.md`](Training/GR00T_Configs/UPSTREAM.md) | Finetuning, Inferenz-Server, Open Loop |
| Analyse (CPU) | [`requirements-analysis.txt`](requirements-analysis.txt) | Datensatz-Werkzeuge, Belege, Manifest |

Hardware: eine NVIDIA L40S (48 GB). GR00T-Training mit Batch 8 belegt ca. 39 GB.
Externe Pfade werden über Umgebungsvariablen gesetzt: `GROOT_ROOT` (Isaac-GR00T-Checkout), `GROOT_OUTPUTS` (Checkpoints),
`DATA_ROOT` (LeRobot-Datensätze). In der Doku stehen sie als `<GROOT_ROOT>`, `<GROOT_OUTPUTS>`, `<DATA_ROOT>`.

```bash
pip install -r requirements-analysis.txt                              # Analyse-Umgebung
git clone https://github.com/NVIDIA/Isaac-GR00T $GROOT_ROOT && cd $GROOT_ROOT \
  && git checkout 3df8b38 && git apply <repo>/Training/GR00T_Configs/*.patch && uv sync
cp <repo>/Training/GR00T_Configs/cubestack_config_abs*.py $GROOT_ROOT/examples/CubeStack/
```

## Reproduktion

**1. Daten (Simulation).** Skript-Experte in der Eval-Umgebung aufnehmen, nach LeRobot konvertieren und mit 50 echten
Unitree-Episoden zusammenführen. Parameter und Gates: [`Dokumentation/Training/experiments.md`](Dokumentation/Training/experiments.md) (E4),
Werkzeuge: [`Simulation/README.md`](Simulation/README.md). Fertiger Datensatz auf HF:
[Fichtl00/Cube_Stacking_synth_expert_v1](https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth_expert_v1).

```bash
# im Container, Isaac Lab
./isaaclab.sh -p scripts/tools/cubestack_scripted_expert.py --cube_dr wide --hdf5_out <out>.hdf5 ...
python scripts/tools/expert_hdf5_to_lerobot.py ...          # HDF5 -> LeRobot v2 (GR00T-Format)
python scripts/tools/merge_lerobot_datasets.py ...          # + G1_Dex3_BlockStacking ep. 0-49 -> lerobot_cubestack_x1
```

**2. Training.** Ablauf und genaue Aufrufe stehen in den Ketten-Skripten unter [`Training/run_scripts/`](Training/run_scripts/).
Kern ist `examples/finetune.sh` von Isaac-GR00T:

```bash
cd $GROOT_ROOT && NUM_GPUS=1 MAX_STEPS=60000 SAVE_STEPS=10000 GLOBAL_BATCH_SIZE=8 \
bash examples/finetune.sh --base-model-path <basis oder checkpoint> \
  --dataset-path $DATA_ROOT/lerobot_cubestack_x1 --embodiment-tag new_embodiment \
  --modality-config-path examples/CubeStack/cubestack_config_abs.py \
  --output-dir $GROOT_OUTPUTS/<run> --experiment-name <run> --save-only-model
```

Expert-Mix 150k entsteht in drei Stufen: 30k ab Basis → +60k (Expert-Mix 90k) → +60k (Expert-Mix 150k).
Jede Stufe beginnt mit neuem Warmup. Danach werden die Checkpoints nach bf16 konvertiert (`ckpt_to_bf16.py`).

**3. Evaluation.** Repo in den Container spiegeln, GR00T-Server starten, Eval ausführen. Skripte: [`eval_results/run_scripts/`](eval_results/run_scripts/).

```bash
eval_results/run_scripts/mp_sync.sh                                   # Simulation/IsaacLab -> Container /workspace/mp
python $GROOT_ROOT/gr00t/eval/run_gr00t_server.py --model-path Fichtl00/GR00T-N1.7-CubeStack-X1 \
  --embodiment-tag new_embodiment --modality-config-path examples/CubeStack/cubestack_config_abs.py --port 5555
EPS=10 STEPS=1200 DR=wide eval_results/run_scripts/eval_v6.sh groot <NAME> \
  --policy_fps 30 --action_horizon 4 --temporal_ensemble_m 0.01 --contact_sensors --hand_mode latest --hand_resample hold \
  --diag_cube_friction 1.0 --diag_finger_friction 1.0 --diag_cube_mass 0.1  # Physik B
```

Jede Eval schreibt `results.json` (Erfolg, Phasen, Jerk, Reset-Abweichung je Episode) und Videos nach `eval_results/experiments/<NAME>/`.
Welcher Lauf mit welchem Skript, welcher Config und welchem Datensatz entstand, steht in
[`eval_results/RUNS_MANIFEST.md`](eval_results/RUNS_MANIFEST.md) (maschinenlesbar: `RUNS_MANIFEST.csv`).

**Erfolgskriterium:** alle drei Würfel gestapelt, je Paar seitlicher Versatz < 3 cm und Höhenversatz 4 ± 1 cm
(`cubes_stacked_trihand` in `fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.py`).

## Trainingsdaten

Drei Datenquellen, jeweils Kopfkamera (`cam_left_high`, Modell-Eingang) und beide Handgelenkskameras. Klick öffnet den Datensatz.

| Real (Unitree, Teleoperation) | Synth Teleop (eigene Aufnahme, Isaac Lab) | Synth Experte (Skript-Experte, Isaac Lab) |
|---|---|---|
| <a href="https://huggingface.co/datasets/unitreerobotics/G1_Dex3_BlockStacking_Dataset"><img src="Dokumentation/media/readme/data_real.gif" width="300"></a> | <a href="https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth"><img src="Dokumentation/media/readme/data_teleop_synth.gif" width="300"></a> | <a href="https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth_expert_v1"><img src="Dokumentation/media/readme/data_expert.gif" width="300"></a> |
| `G1_Dex3_BlockStacking_Dataset`, 301 Ep.; in Expert-Mix die Episoden 0–49 | 16 Episoden (Teleop per Handtracking), Iteration 1–3 | 541 Episoden (`synth_expert_v1`), Iteration 4 |

Vorschauen 1,5- bis 3-fach beschleunigt. Erzeugt mit [`tools/make_readme_gifs.sh`](tools/make_readme_gifs.sh).

## Modell-Trainingsversuche

Je trainiertem und evaluiertem Checkpoint liegt genau **ein** Video im Repo (Raster aus Kopf-, Handgelenk- und Szenenkamera).
Gewählt wurde die erste erfolgreiche Episode, sonst die Episode mit dem weitesten Fortschritt
(Phasen: anheben → Gelb auf Rot → Grün auf Gelb). Alle übrigen Videos liegen im HF-Datensatz
[Masterprojekt_G1_CubeStack_Eval_Videos](https://huggingface.co/datasets/Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos) bzw. lokal.

### Ein Eval-Video je Modell

In chronologischer Reihenfolge, je Modell der beste bzw. letzte Checkpoint. Klick öffnet das volle Video (Raster aus vier Kameras), Vorschau 3- bis 4-fach beschleunigt.

| | | |
|---|---|---|
| <a href="eval_results/unifolm_vla_action_head_only/eval_videos_unifolm_vla_action_head_only/episode_001_action_head_only_grid.mp4"><img src="Dokumentation/media/readme/eval_unifolm_action_head.gif" width="260"></a><br>UnifoLM-VLA nur Action-Head · 0/2 | <a href="eval_results/unifolm_vla_real_kisski_v4_softarms/eval_videos_unifolm_vla_real_v5_softarms/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_unifolm_real.gif" width="260"></a><br>UnifoLM-VLA real · 0/5 | <a href="eval_results/unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10/final/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_unifolm_mix.gif" width="260"></a><br>UnifoLM-VLA mix (final) · 0/5 |
| <a href="eval_results/groot_cubestack/eval_videos_groot_abs/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_synth_abs.gif" width="260"></a><br>GR00T synth-abs · 0/5 | <a href="eval_results/groot_cubestack/eval_videos_groot_rel/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_synth_rel.gif" width="260"></a><br>GR00T synth-rel · 0/5 | <a href="eval_results/groot_cubestack/eval_videos_groot_cotrain_abs/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_cotrain_abs.gif" width="260"></a><br>GR00T cotrain-abs · 0/5 |
| <a href="eval_results/groot_cubestack/eval_videos_groot_cotrain_rel/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_cotrain_rel.gif" width="260"></a><br>GR00T cotrain-rel · 0/5 | <a href="eval_results/groot_cubestack/eval_videos_megamix/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_megamix.gif" width="260"></a><br>Multitask-Megamix 324k · 0/5 | <a href="eval_results/experiments/E1_run0/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_cotrain_handcmd.gif" width="260"></a><br>Co-Training Hand-Kommandos · 0/10 |
| <a href="eval_results/experiments/E2_run0b/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_cotrain_hold.gif" width="260"></a><br>Co-Training Hand-Hold · 0/10 | <a href="eval_results/experiments/E2_run0c/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_cotrain_hold_x3.gif" width="260"></a><br>Co-Training Hand-Hold Synth×3 · 0/10 | <a href="eval_results/experiments/X1_short2_wide_A/episode_001_grid.mp4"><img src="Dokumentation/media/readme/eval_expertmix_30k.gif" width="260"></a><br>Expert-Mix 30k · 0/3 |
| <a href="eval_results/experiments/X1c_60000_wide_B/episode_003_grid.mp4"><img src="Dokumentation/media/readme/eval_expertmix_90k.gif" width="260"></a><br>Expert-Mix 90k · 1/10 (Erfolg) | <a href="eval_results/experiments/X1h40_30000_wide_B/episode_003_grid.mp4"><img src="Dokumentation/media/readme/eval_expertmix_ch40_30k.gif" width="260"></a><br>Expert-Mix Chunk-40 30k · 3/10 (Erfolg) | <a href="eval_results/experiments/X1c2_60000_wide_B/episode_010_grid.mp4"><img src="Dokumentation/media/readme/eval_expertmix_150k.gif" width="260"></a><br><b>Expert-Mix 150k (Abgabe) · 5/10 (Erfolg)</b> |
| <a href="eval_results/experiments/X1h40c_60000_wide_B/episode_004_grid.mp4"><img src="Dokumentation/media/readme/eval_expertmix_ch40_90k.gif" width="260"></a><br>Expert-Mix Chunk-40 90k · 2/10 (Erfolg) | | |

Die Tabellen unten listen jeden evaluierten Checkpoint mit eigenem Video.

### Iteration 1–2: UnifoLM-VLA und erste GR00T-Modelle

| Modell / Checkpoint | Daten | Erfolg | Video | Beobachtung |
|---|---|---|---|---|
| UnifoLM-VLA, nur Action-Head | real BlockStacking | 0/2 | [Video](eval_results/unifolm_vla_action_head_only/eval_videos_unifolm_vla_action_head_only/episode_001_action_head_only_grid.mp4) | Arme bewegen sich in Richtung Würfel, kein Griff |
| [Unifolm-VLA_real](https://huggingface.co/Fichtl00/Unifolm-VLA_real) (KISSKI, volles Finetuning) | real BlockStacking | 0/5 | [Video](eval_results/unifolm_vla_real_kisski_v4_softarms/eval_videos_unifolm_vla_real_v5_softarms/episode_001_grid.mp4) | letzte von 4 Szenen-Iterationen (weiche Arme) |
| [Unifolm-VLA_mix](https://huggingface.co/Fichtl00/Unifolm-VLA_mix) steps 2000 | 75 % real / 25 % synth | 0/5 | [Video](eval_results/unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10/steps_2000/) | Checkpoint-Vergleich, gleiche Eval-Einstellung |
| Unifolm-VLA_mix steps 8000 | 75 % real / 25 % synth | 0/5 | [Video](eval_results/unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10/steps_8000/) | |
| Unifolm-VLA_mix steps 14000 | 75 % real / 25 % synth | 0/5 | [Video](eval_results/unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10/steps_14000/) | |
| Unifolm-VLA_mix steps 20000 | 75 % real / 25 % synth | 0/5 | [Video](eval_results/unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10/steps_20000/) | |
| Unifolm-VLA_mix steps 26000 | 75 % real / 25 % synth | 0/5 | [Video](eval_results/unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10/steps_26000/) | |
| Unifolm-VLA_mix final | 75 % real / 25 % synth | 0/5 | [Video](eval_results/unifolm_vla_mix/checkpoint_comparison_d10_h4_v025_s10/final/) | |
| [GR00T-N1.7-CubeStack-synth-abs](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-abs) | 16 Teleop-Synth | 0/5 | [Video](eval_results/groot_cubestack/eval_videos_groot_abs/episode_001_grid.mp4) | absolute Gelenkziele |
| [GR00T-N1.7-CubeStack-synth-rel](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-rel) | 16 Teleop-Synth | 0/5 | [Video](eval_results/groot_cubestack/eval_videos_groot_rel/episode_001_grid.mp4) | Arme relativ; driftet bei OOD in Extremposen |
| [GR00T-N1.7-CubeStack-cotrain-abs](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-cotrain-abs) | 16 Synth + 50 real | 0/5 | [Video](eval_results/groot_cubestack/eval_videos_groot_cotrain_abs/episode_001_grid.mp4) | |
| [GR00T-N1.7-CubeStack-cotrain-rel](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-cotrain-rel) | 16 Synth + 50 real | 0/5 | [Video](eval_results/groot_cubestack/eval_videos_groot_cotrain_rel/episode_001_grid.mp4) | |

### Iteration 3: Multitask-Megamix und Executor

| Modell / Checkpoint | Daten | Erfolg | Video | Beobachtung |
|---|---|---|---|---|
| [Multitask-Megamix 324k](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-megamix) | 16 Synth + 13 Unitree-Datensätze (3.168 Ep.) | 0/5 | [Video](eval_results/groot_cubestack/eval_videos_megamix/episode_001_grid.mp4) | 23 Eval-Konfigurationen getestet, keine erfolgreich |
| Co-Training Hand-Kommandos 6k | Synth 30 Hz + real (Hand-Kommandos) | 0/10 | [Video](eval_results/experiments/E1_run0/episode_001_grid.mp4) | neue Hand-Labels, Chunk-Executor |
| Co-Training Hand-Hold 6k | wie Run 0, Hand-Labels „hold“ | 0/10 | [Video](eval_results/experiments/E2_run0b/episode_001_grid.mp4) | |
| Co-Training Hand-Hold Synth×3 6k | wie Run 0b, Synth ×3 | 0/10 | [Video](eval_results/experiments/E2_run0c/episode_001_grid.mp4) | |

### Iteration 4: Skript-Experte und „Expert-Mix“-Modelle (Physik B, `wide`, 40 s)

Alle Läufe: `lerobot_cubestack_x1` (541 Expert + 50 Real, 334.633 Frames), absolute Ziele, nur Kopfkamera, Batch 8, LR 1e-4.
Checkpoints: [Fichtl00/GR00T-N1.7-CubeStack-X1](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-X1) unter `checkpoints/<Lauf>/`.

| Modell | Schritte gesamt | Erfolg | Video | Beobachtung |
|---|---|---|---|---|
| Expert-Mix 30k | 30k | 0/3 | [Video](eval_results/experiments/X1_short2_wide_A/episode_001_grid.mp4) | Kurztest (Physik A, 3 Ep.); hebt an, stapelt nicht |
| Expert-Mix 40k | 40k | 0/10 | [Video](eval_results/experiments/X1c_10000_wide_B/episode_001_grid.mp4) | nach neuem Warmup schwächer |
| Expert-Mix 50k | 50k | 0/10 | [Video](eval_results/experiments/X1c_20000_wide_B/episode_001_grid.mp4) | |
| Expert-Mix 60k | 60k | 1/10 | [Video](eval_results/experiments/X1c_30000_wide_B/episode_004_grid.mp4) | erster Erfolg |
| Expert-Mix 70k | 70k | 1/10 | [Video](eval_results/experiments/X1c_40000_wide_B/episode_007_grid.mp4) | Erfolg |
| Expert-Mix 80k | 80k | 1/10 | [Video](eval_results/experiments/X1c_50000_wide_B/episode_002_grid.mp4) | Erfolg |
| Expert-Mix 90k | 90k | 1/10 | [Video](eval_results/experiments/X1c_60000_wide_B/episode_003_grid.mp4) | Erfolg; Arm-Jerk halbiert |
| Expert-Mix 100k | 100k | 0/10 | [Video](eval_results/experiments/X1c2_10000_wide_B/episode_001_grid.mp4) | erneuter Warmup kostet Leistung |
| Expert-Mix 110k | 110k | 0/10 | [Video](eval_results/experiments/X1c2_20000_wide_B/episode_005_grid.mp4) | Gelb auf Rot, Grün fällt |
| Expert-Mix 120k | 120k | 0/10 | [Video](eval_results/experiments/X1c2_30000_wide_B/episode_010_grid.mp4) | Gelb auf Rot |
| Expert-Mix 130k | 130k | 1/10 | [Video](eval_results/experiments/X1c2_40000_wide_B/episode_005_grid.mp4) | Erfolg |
| Expert-Mix 140k | 140k | 1/10 | [Video](eval_results/experiments/X1c2_50000_wide_B/episode_001_grid.mp4) | Erfolg |
| **Expert-Mix 150k (Abgabe)** | 150k | **5/10** | [Video](eval_results/experiments/X1c2_60000_wide_B/episode_010_grid.mp4) | schnellster Erfolg nach 518 Schritten (17 s) |
| Expert-Mix Chunk-40 10k | 10k | 0/10 | [Video](eval_results/experiments/X1h40_10000_wide_B/episode_001_grid.mp4) | Action-Chunk 40 statt 16 |
| Expert-Mix Chunk-40 20k | 20k | 0/10 | [Video](eval_results/experiments/X1h40_20000_wide_B/episode_009_grid.mp4) | Gelb auf Rot |
| Expert-Mix Chunk-40 30k | 30k | 3/10 | [Video](eval_results/experiments/X1h40_30000_wide_B/episode_003_grid.mp4) | bestes Ergebnis pro Trainingsschritt |
| Expert-Mix Chunk-40 40k | 40k | 0/10 | [Video](eval_results/experiments/X1h40c_10000_wide_B/episode_002_grid.mp4) | weitertrainiert ab Chunk-40 30k, neuer Warmup kostet Leistung |
| Expert-Mix Chunk-40 50k | 50k | 0/10 | [Video](eval_results/experiments/X1h40c_20000_wide_B/episode_001_grid.mp4) |  |
| Expert-Mix Chunk-40 60k | 60k | 0/10 | [Video](eval_results/experiments/X1h40c_30000_wide_B/episode_001_grid.mp4) | kein Anheben |
| Expert-Mix Chunk-40 70k | 70k | 1/10 | [Video](eval_results/experiments/X1h40c_40000_wide_B/episode_009_grid.mp4) | Erfolg |
| Expert-Mix Chunk-40 80k | 80k | 1/10 | [Video](eval_results/experiments/X1h40c_50000_wide_B/episode_007_grid.mp4) | Erfolg |
| Expert-Mix Chunk-40 90k | 90k | 2/10 | [Video](eval_results/experiments/X1h40c_60000_wide_B/episode_004_grid.mp4) | Erfolg; ruhigste Bewegung, bleibt unter 150k (5/10) |

**Namensschema.** Die Modelle heißen nach Trainingsdaten und Gesamtschritten. Ordner, Logs und `experiments.md` nutzen noch die
internen Lauf-IDs; die Zuordnung:

| Klarname | Interne ID (Ordner, Logs) | HF-Pfad in `GR00T-N1.7-CubeStack-X1` |
|---|---|---|
| Expert-Mix 30k | X1 ckpt-30000 | `checkpoints/X1/checkpoint-30000` |
| Expert-Mix 40k–90k | X1c ckpt-10000…60000 | `checkpoints/X1c/checkpoint-*` |
| Expert-Mix 100k–150k | X1c2 ckpt-10000…60000 | `checkpoints/X1c2/checkpoint-*` (150k = Root) |
| Expert-Mix Chunk-40 10k–30k | X1h40 ckpt-10000…30000 | `checkpoints/X1h40/checkpoint-*` |
| Expert-Mix Chunk-40 40k–90k | X1h40c ckpt-10000…60000 | `checkpoints/X1h40c/checkpoint-*` |
| Co-Training Hand-Kommandos / Hand-Hold / Hand-Hold Synth×3 | Run 0 / 0b / 0c (T0–T2) | nur lokal |
| Multitask-Megamix 324k | megamix_full | eigenes Repo `GR00T-N1.7-CubeStack-megamix` |

Mit 10 Episoden je Checkpoint sind die Unterschiede statistisch unsicher. Details und weitere Läufe:
[`Dokumentation/Training/experiments.md`](Dokumentation/Training/experiments.md), Zusammenfassung:
[`Dokumentation/Training/status.md`](Dokumentation/Training/status.md).

## Dokumentation

| Thema | Datei |
|---|---|
| Experiment-Log (eine Zeile je Experiment) | [`Dokumentation/Training/experiments.md`](Dokumentation/Training/experiments.md) |
| Status und Entscheidungen (neueste oben) | [`Dokumentation/Training/status.md`](Dokumentation/Training/status.md) |
| Lauf-Manifest (Run → Skript, Config, Datensatz, Checkpoint, Ergebnis) | [`eval_results/RUNS_MANIFEST.md`](eval_results/RUNS_MANIFEST.md) |
| Projektdokumentation | [`Dokumentation/Projektdokumentation.md`](Dokumentation/Projektdokumentation.md) |
| Belege für den Abschlussvortrag | [`Dokumentation/Praesentation/Belege/README.md`](Dokumentation/Praesentation/Belege/README.md) |
| Teleop-Umgebung `1_cube_stack` | [`Dokumentation/Simulation/1_cube_stack_teleop_env.md`](Dokumentation/Simulation/1_cube_stack_teleop_env.md) |
| Eval-Umgebung (Beobachtungs- und Aktionsformat) | [`Dokumentation/Simulation/cube_stack_eval_env.md`](Dokumentation/Simulation/cube_stack_eval_env.md) |
| Kamera- und Szenen-Kalibrierung | [`Dokumentation/Simulation/camera_calibration.md`](Dokumentation/Simulation/camera_calibration.md) |
| GR00T N1.7 Megamix und Closed-Loop-Stabilität | [`Dokumentation/Training/groot_n17_megamix_finetuning.md`](Dokumentation/Training/groot_n17_megamix_finetuning.md) |
| GR00T vs. UnifoLM-VLA | [`Dokumentation/Training/groot_vs_unifolm_vla_vergleich.md`](Dokumentation/Training/groot_vs_unifolm_vla_vergleich.md) |
| UnifoLM-VLA Finetuning und lokaler Trainingsbefehl | [`Dokumentation/Training/unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md`](Dokumentation/Training/unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md), [`unifolm_vla_local_training.md`](Dokumentation/Training/unifolm_vla_local_training.md) |
| KISSKI-HPC | [`Dokumentation/Training/kisski_hpc_ausweichen.md`](Dokumentation/Training/kisski_hpc_ausweichen.md) |
| Datensätze | [`Data/README.md`](Data/README.md) |

## Struktur

```
Masterprojekt_G1_CubeStack/
├── Simulation/
│   ├── README.md                 # Index der eigenen Dateien im Isaac-Lab-Baum
│   └── IsaacLab/                 # lauffähiger Isaac-Lab-Checkout (Envs, Werkzeuge, Assets)
├── Training/
│   ├── GR00T_Configs/            # Modality-Configs (Chunk 16 / 40), Upstream-Stand + Patch
│   ├── GR00T_Data/               # Konvertierung Megamix-Datensatz
│   ├── run_scripts/              # Trainings-Ketten (X1 … X1h40c), bf16-Konvertierung, HF-Upload
│   ├── UnifoLM-VLA/              # UnifoLM-VLA (Training, Eval, Sim-Bridge)
│   └── Kisski_Submit/            # SLURM/Apptainer-Deployment für KISSKI
├── eval_results/
│   ├── experiments/<NAME>/       # results.json, Logs, Phasen-Plots, 1 Video je Checkpoint
│   ├── run_scripts/              # Eval-, Sync-, Open-Loop- und Manifest-Skripte
│   ├── metrics/                  # Auswerte-Framework (group2_eval)
│   ├── RUNS_MANIFEST.{csv,md}    # Lauf-Manifest
│   └── groot_cubestack/, unifolm_*/, replay_upper_bound/, data_diff/   # frühere Läufe
├── Data/README.md                # Datensätze, Quellen, Erzeugung
├── Dokumentation/                # Simulation, Training, Präsentation (Belege)
├── tools/check_leaks.sh          # Prüfung auf lokale Pfade vor einem Commit
└── requirements-analysis.txt
```

## Ressourcen

- Isaac Lab: https://github.com/isaac-sim/IsaacLab
- Isaac-GR00T: https://github.com/NVIDIA/Isaac-GR00T (Basis `nvidia/GR00T-N1.7-3B`, NVIDIA Open Model License)
- UnifoLM-VLA: https://github.com/unitreerobotics/unifolm-vla
- Real-Datensatz: https://huggingface.co/datasets/unitreerobotics/G1_Dex3_BlockStacking_Dataset
- Eigene Datensätze: [Cube_Stacking_synth](https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth),
  [Cube_Stacking_synth_expert_v1](https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth_expert_v1)
