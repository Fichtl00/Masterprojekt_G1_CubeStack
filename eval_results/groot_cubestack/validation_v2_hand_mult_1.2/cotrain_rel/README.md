# Validierung: cotrain-rel, Hand-Action-Multiplier 1.2

## Modell
- Checkpoint: `cubestack_cotrain_rel/checkpoint-6000` (16 synth + 50 real Episoden, Arm-Aktionen
  relativ, Hand-Aktionen absolut)
- HF: [Fichtl00/GR00T-N1.7-CubeStack-cotrain-rel](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-cotrain-rel)
- Modality Config: `examples/CubeStack/cubestack_config_rel.py` (im Isaac-GR00T-Checkout; Kopie in `Training/GR00T_Configs/`)

## Geänderte Settings gegenüber vorheriger Validierungsreihe
- **Hand-Action-Multiplier: 1.2** (neu, siehe `synth_abs/README.md` für Begründung)
- Arm-Actuator-Stiffness/Damping: 100.0 / 0.3 (unverändert seit letzter Reihe)
- Env: `Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2`, nur Kopfkamera
  (`cam_left_high`), 5 Episoden, max. 500 Steps

## Ergebnis
0/5 Erfolge. Episodenlängen: 512, 512, 512, 512, 512 Steps — alle Episoden laufen bis zum
Max-Step-Limit durch (kein früher Abbruch durch Würfelsturz o.ä.). Siehe `results.json` und die
Videos in diesem Ordner.
