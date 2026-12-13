# Eval-Ergebnisse

Dieser Ordner enthält pro Konfiguration das `results.json` (Erfolg/Episodenlänge je Episode) und,
wo vorhanden, ein `README.md` mit den exakten Einstellungen. **Videos:** aus Repo-Größengründen
liegt hier nur eine kuratierte Auswahl (je 1 Beispiel-Episode für die wichtigsten
Konfigurationen, keine Duplikate/Redundanzen). Der **vollständige** Satz (alle 5 Episoden pro
Konfiguration, alle ~27 getesteten Settings) liegt auf Hugging Face:

https://huggingface.co/datasets/Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos

Siehe [`Dokumentation/Training/groot_n17_megamix_finetuning.md`](../Dokumentation/Training/groot_n17_megamix_finetuning.md)
für die vollständige Auswertung, Tabellen und Einordnung.

## Struktur

- `groot_cubestack/eval_videos_groot_{abs,rel,cotrain_abs,cotrain_rel}/` -- 4 CubeStack-only GR00T-Checkpoints
- `groot_cubestack/validation_comparison/` -- 2x2-Vergleichsvideo dieser 4 Checkpoints
- `groot_cubestack/validation_v2_hand_mult_1.2/` -- dieselben Checkpoints mit Hand-Action-Multiplier 1.2
- `groot_cubestack/eval_videos_megamix/` -- Multitask-Megamix-Checkpoint, Default-Settings
- `groot_cubestack/validation_v3_stability_sweep/` -- Action-Horizon x Joint-Velocity-Sweep
- `groot_cubestack/validation_v4_grid_search/` -- Damping x Horizon x Velocity x Smoothing Gittersuche
- `unifolm_vla_real_kisski_*/` -- UnifoLM-VLA Closed-Loop-Eval (Szenen-/Arm-Iterationen)

## Metriken und Gesamtergebnis

Die [Vergleichsmatrix](metrics/results/matrix.csv) enthält eine Zeile pro gespeicherter Ergebnisdatei.
Der [Bericht](metrics/results/report.md) fasst Episoden und Erfolge nach Abzug identischer Dateien zusammen.
Die [Anleitung](metrics/README.md) beschreibt Berechnung, Tests und Grenzen.
