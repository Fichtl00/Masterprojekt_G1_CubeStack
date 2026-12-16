# Eval-Ergebnisse

Dieser Ordner enthält pro Konfiguration das `results.json` (Erfolg, Phasen und Episodenlänge je Episode), Logs und,
wo vorhanden, ein `README.md` mit den exakten Einstellungen.

**Videos:** Im Repo liegt genau **ein Video je trainiertem und evaluiertem Checkpoint**. Auswahl und Beschreibung stehen in der
Root-[README](../README.md), Abschnitt „Modell-Trainingsversuche“. Alle übrigen Videos liegen auf Hugging Face bzw. lokal:
https://huggingface.co/datasets/Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos

**Rückverfolgbarkeit:** [`RUNS_MANIFEST.md`](RUNS_MANIFEST.md) (bzw. `RUNS_MANIFEST.csv`) ordnet jedem Ergebnisordner Modell (Klarname),
Trainings-Skript, Config, Datensatz, Checkpoint und Eval-Aufruf zu. Die Skripte liegen in [`run_scripts/`](run_scripts/)
und [`../Training/run_scripts/`](../Training/run_scripts/).

> **Vorbehalt Reset-Fix:** Closed-Loop-Evals vor dem 15.12.2026 (EVALFIX) haben die Szene zwischen den Episoden nicht vollständig
> zurückgesetzt. Ab Episode 2 sind diese Ergebnisse verfälscht, Episode 1 ist gültig. Betroffen sind `groot_cubestack/`, `unifolm_*/`
> sowie in `experiments/` die Läufe E1–E3, O*, TE_*, J1 und L1. Gültig sind alle Läufe ab EVALFIX, insbesondere die Expert-Mix-Modelle
> (`experiments/X1*_wide_B`).

## Struktur

- `experiments/<NAME>/` -- alle Läufe ab dem SFT-Plan v3 (13.12.2026): Closed Loop, Open Loop (`OL_all`), Replays, Gates des Skript-Experten.
  Namen und Bedeutung: [`../Dokumentation/Training/experiments.md`](../Dokumentation/Training/experiments.md). Die Expert-Mix-Modelle
  liegen unter ihren internen IDs (`X1c_<ckpt>_wide_B` = Expert-Mix 40k–90k, `X1c2_<ckpt>_wide_B` = Expert-Mix 100k–150k,
  `X1h40_<ckpt>_wide_B` = Expert-Mix Chunk-40 10k–30k).
- `run_scripts/` -- Eval-, Sync-, Open-Loop- und Manifest-Skripte.
- `data_diff/` -- Vergleich Synth- gegen Real-Daten (D2).

Frühere Läufe (vor dem Reset-Fix):

- `groot_cubestack/eval_videos_groot_{abs,rel,cotrain_abs,cotrain_rel}/` -- 4 CubeStack-only GR00T-Checkpoints
- `groot_cubestack/validation_comparison/` -- 2x2-Vergleichsvideo dieser 4 Checkpoints
- `groot_cubestack/validation_v2_hand_mult_1.2/` -- dieselben Checkpoints mit Hand-Action-Multiplier 1.2
- `groot_cubestack/eval_videos_megamix/` -- Multitask-Megamix-Checkpoint, Default-Settings
- `groot_cubestack/validation_v3_stability_sweep/` -- Action-Horizon x Joint-Velocity-Sweep
- `groot_cubestack/validation_v4_grid_search/` -- Damping x Horizon x Velocity x Smoothing Gittersuche
- `groot_cubestack/validation_v5_executor/` -- Megamix in der korrigierten Eval-Env (Teleop-Aktuatoren, Würfelphysik der Aufnahme, neue Kameras): Resampling 30 Hz, Chunk-Länge, Temporal Ensembling, Prompt (2026-12-13)
- `replay_upper_bound/` -- Teleop-Demos als perfekte Policy in der Eval-Env: `state[t+1]`- vs. kommandierte Handziele, inkl. Vergleichsvideos (2026-12-13)
- `unifolm_vla_action_head_only/` -- UnifoLM-VLA, lokales Action-Head-only-Finetuning (inkl. `frames_comparison/`)
- `unifolm_vla_real_kisski_v1_baseline/` -- UnifoLM-VLA_real, volles KISSKI-Finetuning, Ausgangs-Szene
- `unifolm_vla_real_kisski_v{2,3,4}_*/` -- UnifoLM-VLA_real, Szenen-/Arm-Iterationen (Unterordner tragen die Eval-Nummer v3–v5, die Elternordner die Iterationsnummer v2–v4)
- `unifolm_vla_mix/` -- UnifoLM-VLA_mix (Real + Synth), Checkpoint-Vergleich

## Metriken und Gesamtergebnis

Die [Vergleichsmatrix](metrics/results/matrix.csv) enthält eine Zeile pro gespeicherter Ergebnisdatei.
Der [Bericht](metrics/results/report.md) fasst Episoden und Erfolge nach Abzug identischer Dateien zusammen.
Die [Anleitung](metrics/README.md) beschreibt Berechnung, Tests und Grenzen.
