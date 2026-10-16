# GR00T N1.7 Modality-Configs

`cubestack_config_abs.py` / `cubestack_config_rel.py` -- registrieren den `new_embodiment`-Tag
für GR00T N1.7 Finetuning auf dem CubeStack-/Megamix-Datensatz. Beide: nur `cam_left_high` als
Video-Key, 4 State-/Action-Gruppen (`left_arm`, `right_arm`, `left_hand`, `right_hand`).
Unterschied: `abs` setzt alle 4 Gruppen auf `ActionRepresentation.ABSOLUTE`, `rel` setzt die
beiden Arm-Gruppen auf `RELATIVE` (Hand-Gruppen bleiben in beiden Varianten absolut).

Verwendung: `--modality-config-path examples/CubeStack/cubestack_config_abs.py` beim Aufruf von
`examples/finetune.sh` im [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)-Repo.

Details: [`../../Dokumentation/Training/groot_n17_megamix_finetuning.md`](../../Dokumentation/Training/groot_n17_megamix_finetuning.md).
