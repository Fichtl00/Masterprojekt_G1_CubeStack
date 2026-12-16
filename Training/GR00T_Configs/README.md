# GR00T N1.7 Modality-Configs

Kopien der Configs aus `examples/CubeStack/` im [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)-Checkout
(Version und lokaler Patch: [`UPSTREAM.md`](UPSTREAM.md)). Alle registrieren den `new_embodiment`-Tag.
Gemeinsam: nur `cam_left_high` als Video-Key, 4 State-/Action-Gruppen (`left_arm`, `right_arm`,
`left_hand`, `right_hand`), 28-D State.

| Datei | Action-Repräsentation | Action-Chunk | Genutzt von |
|---|---|---|---|
| `cubestack_config_abs.py` | alle 4 Gruppen `ABSOLUTE` | 16 (`delta_indices` 0–15) | synth-abs, cotrain-abs, Multitask-Megamix 324k, S1, Co-Training Hand-Kommandos / Hand-Hold / Hand-Hold Synth×3 (Run 0/0b/0c), **Expert-Mix 30k–150k (X1, X1c, X1c2; Abgabemodell Expert-Mix 150k)** |
| `cubestack_config_rel.py` | Arme `RELATIVE`, Hände `ABSOLUTE` | 16 | synth-rel, cotrain-rel |
| `cubestack_config_abs_h40.py` | wie `abs` | **40** (`delta_indices` 0–39) | Expert-Mix Chunk-40 10k–90k (X1h40, X1h40c) |

Verwendung (im Isaac-GR00T-Checkout, Configs dorthin nach `examples/CubeStack/` kopieren):

```bash
NUM_GPUS=1 MAX_STEPS=30000 SAVE_STEPS=10000 GLOBAL_BATCH_SIZE=8 bash examples/finetune.sh \
  --base-model-path nvidia/GR00T-N1.7-3B --dataset-path <DATA_ROOT>/lerobot_cubestack_x1 \
  --embodiment-tag new_embodiment --modality-config-path examples/CubeStack/cubestack_config_abs.py \
  --output-dir <GROOT_OUTPUTS>/cubestack_x1 --experiment-name cubestack_x1
```

Weitertraining (Expert-Mix 40k–150k bzw. Chunk-40 40k–90k; intern X1c, X1c2, X1h40c): `--base-model-path` auf den Checkpoint des Vorlaufs und ein neuer
`--output-dir`; Lernraten-Schedule und Warmup starten dann neu. Die Ketten-Skripte der Läufe liegen in
`Training/run_scripts/`.

Details: [`../../Dokumentation/Training/groot_n17_megamix_finetuning.md`](../../Dokumentation/Training/groot_n17_megamix_finetuning.md),
Läufe und Ergebnisse: [`../../Dokumentation/Training/experiments.md`](../../Dokumentation/Training/experiments.md).
