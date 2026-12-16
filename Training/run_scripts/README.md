# Training: Ketten- und Hilfsskripte

Diese Skripte haben die GR00T-N1.7-Trainingsläufe des Projekts gestartet: Datengenerierung → Training → Closed-Loop-Evals.
Sie sind Kopien der tatsächlich ausgeführten Fassungen. Geändert sind nur die Pfade: Statt lokaler Pfade stehen Variablen.
Welcher Lauf welchen Checkpoint, welche Config und welchen Datensatz nutzt, steht in
[`eval_results/RUNS_MANIFEST.md`](../../eval_results/RUNS_MANIFEST.md).

## Pfade (Umgebungsvariablen)

| Variable | Standard | Bedeutung |
|---|---|---|
| `GROOT_ROOT` | `$HOME/Groot/Isaac-GR00T` | Checkout von Isaac-GR00T, mit `.venv`; Versionsstand siehe `Training/GR00T_Configs/` |
| `GROOT_OUTPUTS` | `$HOME/Groot/outputs` | Ausgabe der Trainingsläufe (Checkpoints, `finetune_<run>.log`) |
| `DATA_ROOT` | `$HOME/IsaacLab/Datasets` | LeRobot-Datensätze, z. B. `lerobot_cubestack_x1` |
| `MP_ROOT` | Repo-Root (aus dem Skriptpfad) | dieses Repo |
| `CONDA_ENV` | `$HOME/miniconda3/envs/unifolm-vla` | Python mit `nvcc` (für DeepSpeed-Import `CUDA_HOME`) und für die Werkzeuge |
| `WORK_DIR` | `./work` | Logs, PID-Dateien und Zwischenstände der Ketten |

Die Evals laufen im Docker-Container `isaac-lab-base` gegen `/workspace/mp`. Vorher spiegelt
[`eval_results/run_scripts/mp_sync.sh`](../../eval_results/run_scripts/mp_sync.sh) den Isaac-Lab-Baum dorthin.
Auf der einen L40S laufen Training und Eval strikt nacheinander.

## Skripte

| Skript | Erzeugt (Klarname, Lauf-ID) | Inhalt | Aufruf |
|---|---|---|---|
| [`chain_x1h40c.sh`](chain_x1h40c.sh) | Expert-Mix Chunk-40 40k … 90k (X1h40c) | Weitertraining ab Expert-Mix Chunk-40 30k (X1h40 ckpt-30000) um +60k, frischer Warmup; Evals je 10k mit Abholen der Ergebnisse | `bash chain_x1h40c.sh` |
| [`chain_x1c2.sh`](chain_x1c2.sh) | **Expert-Mix 100k … 150k (X1c2), Abgabemodell Expert-Mix 150k** | Weitertraining ab Expert-Mix 90k (X1c ckpt-60000) um +60k, frischer Warmup; Evals je 10k | `bash chain_x1c2.sh` |
| [`chain_x1c_h40.sh`](chain_x1c_h40.sh) | Expert-Mix 40k … 90k (X1c) und Expert-Mix Chunk-40 10k … 30k (X1h40) | X1c: Weitertraining ab Expert-Mix 30k um +60k; danach X1h40: Action-Chunk 40, 30k ab Basis N1.7; Evals je 10k | `bash chain_x1c_h40.sh` |
| [`chain_x1_train.sh`](chain_x1_train.sh) | Expert-Mix 30k (X1) | Merge `lerobot_cubestack_x1` (`synth_expert_v1` + 50 reale Episoden) → Training 30k → erste Evals | `bash chain_x1_train.sh` |
| [`chain_x1.sh`](chain_x1.sh) | Datensatz `synth_expert_v1`, Gate E4, dann Expert-Mix 30k (X1) | Restaufnahme bis ≥ 500 Episoden, Gate-Prüfung mit `x1_gate_check.py`, bei Erfolg wie `chain_x1_train.sh`. Lief bis zum Gate-Fehlschlag; das Training startete danach über `chain_x1_train.sh` | `bash chain_x1.sh` |
| [`chain_e4_resume.sh`](chain_e4_resume.sh) | Datensatz `synth_expert_v1` (Aufnahme E4_rec_A1–B4) | Aufnahme 8 × 70 Expert-Episoden (Physik A/B), Konvertierung nach LeRobot, Replay-Gate | `bash chain_e4_resume.sh` |
| [`chain_run0c.sh`](chain_run0c.sh) | Co-Training Hand-Hold Synth×3 (Run 0c, T2) | Training 6k, Evals E2_run0c, O3v2_run0c, Open Loop O5; danach TE-Tests mit Co-Training Hand-Kommandos (Run 0) | `bash chain_run0c.sh` |
| [`train_handcmd.sh`](train_handcmd.sh) | Co-Training Hand-Kommandos (Run 0, T0), Synth-only Hand-Kommandos (S1) | Einzeltraining: `<datensatz> <experiment> <max_steps> [basis]` | `bash train_handcmd.sh lerobot_cubestack_groot_cotrain_handcmd_30hz cubestack_cotrain_handcmd_30hz 6000` |
| [`train_run0b.sh`](train_run0b.sh) | Co-Training Hand-Hold (Run 0b, T1) | wie `train_handcmd.sh`, nur `save_total_limit 2` | `bash train_run0b.sh lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold cubestack_cotrain_v2hold_run0b 6000` |
| [`full_exp.sh`](full_exp.sh) | Expert-Episoden (Gates E2–E4, Aufnahme) | Skript-Experte `cubestack_scripted_expert.py` im Container | `bash full_exp.sh <ID> [Argumente]` |
| [`to_lerobot.sh`](to_lerobot.sh) | LeRobot-Datensatz aus Expert-HDF5 | `expert_hdf5_to_lerobot.py` im Container | `bash to_lerobot.sh <name> <out_dir> <in.hdf5 ...>` |
| [`replay.sh`](replay.sh) | Replay-Gate E4 | `replay_expert_hdf5.py` im Container | `bash replay.sh <name> <in.hdf5> [Argumente]` |
| [`x1_gate_check.py`](x1_gate_check.py) | Gate E4 (Entscheidung) | Replay ≥ 95 % je Physik, Schließgrad ≥ 0,8, ≥ 500 Episoden; Exit 0 = bestanden | `python x1_gate_check.py` (liest `$WORK_DIR/res/e4gate`) |
| [`ckpt_to_bf16.py`](ckpt_to_bf16.py) | bf16-Checkpoints (alle Expert-Mix-Läufe) | Wandelt die Safetensors eines Checkpoints in-place nach bf16 (Inferenz läuft ohnehin in bf16); halbiert den Platzbedarf | `python ckpt_to_bf16.py <checkpoint-dir>` |
| [`hf_push_x1.sh`](hf_push_x1.sh) | HF-Repo `Fichtl00/GR00T-N1.7-CubeStack-X1` | Staging aller Expert-Mix-Checkpoints (Root = Expert-Mix 150k), Platzhalter statt lokaler Pfade, Leak-Prüfung (`LEAK_PATTERN`), Upload | `bash hf_push_x1.sh` |

## Gemeinsame Trainingsparameter

`examples/finetune.sh` von Isaac-GR00T mit `NUM_GPUS=1`, `GLOBAL_BATCH_SIZE=8`, LR 1e-4, Warmup 5 %, `--save-only-model`.
Basis `nvidia/GR00T-N1.7-3B`. Config `Training/GR00T_Configs/cubestack_config_abs.py`; Chunk-40-Läufe nutzen
`cubestack_config_abs_h40.py`. Ein Weitertraining startet über `--base-model-path <checkpoint>` mit neuem Output-Ordner und
damit frischem LR-Schedule.
