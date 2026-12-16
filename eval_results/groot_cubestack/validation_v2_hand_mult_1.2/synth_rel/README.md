# Validierung: synth-rel, Hand-Action-Multiplier 1.2

## Modell
- Checkpoint: `cubestack_rel/checkpoint-3000` (16 synthetische Episoden, Arm-Aktionen relativ,
  Hand-Aktionen absolut)
- HF: [Fichtl00/GR00T-N1.7-CubeStack-synth-rel](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-rel)
- Modality Config: `examples/CubeStack/cubestack_config_rel.py` (im Isaac-GR00T-Checkout; Kopie in `Training/GR00T_Configs/`)

## Geänderte Settings gegenüber vorheriger Validierungsreihe
- **Hand-Action-Multiplier: 1.2** (neu, siehe `synth_abs/README.md` für Begründung)
- Arm-Actuator-Stiffness/Damping: 100.0 / 0.3 (unverändert seit letzter Reihe)
- Env: `Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2`, nur Kopfkamera
  (`cam_left_high`), 5 Episoden, max. 500 Steps

## Ergebnis
0/5 Erfolge. Episodenlängen: 127, 63, 512, 512, 512 Steps — gemischt: zwei sehr kurze Episoden
(63, 127) analog zum abs-Modell, drei laufen bis zum Max-Step-Limit durch (eher passiv/driftend).
Siehe `results.json` und die Videos in diesem Ordner.
