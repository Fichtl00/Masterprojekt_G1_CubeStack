# Validierung: synth-abs, Hand-Action-Multiplier 1.2

## Modell
- Checkpoint: `cubestack_abs/checkpoint-3000` (16 synthetische Episoden, absolute Arm- und Hand-Aktionen)
- HF: [Fichtl00/GR00T-N1.7-CubeStack-synth-abs](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-abs)
- Modality Config: `examples/CubeStack/cubestack_config_abs.py` (im Isaac-GR00T-Checkout; Kopie in `Training/GR00T_Configs/`)

## Geänderte Settings gegenüber vorheriger Validierungsreihe
- **Hand-Action-Multiplier: 1.2** (neu) — die 14 Handgelenk-Dimensionen der vom Modell empfangenen
  Aktion werden vor dem `env.step()` mit 1.2 multipliziert (`eval_cubestack_groot.py`,
  `--hand_action_multiplier`). Grund: bei bisherigen Läufen blieb die Hand beim Greifversuch zu
  weit offen, Würfel wurden nicht gegriffen sondern nur angestoßen. Da die Handgelenke bei der
  offenen Pose nahe 0 liegen und beim Schließen betragsmäßig zunehmen, verstärkt der Multiplikator
  die Schließbewegung.
- Arm-Actuator-Stiffness/Damping: 100.0 / 0.3 (unverändert seit letzter Reihe)
- Env: `Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2`, nur Kopfkamera
  (`cam_left_high`), 5 Episoden, max. 500 Steps

## Ergebnis
0/5 Erfolge. Episodenlängen: 66, 29, 51, 41, 190 Steps — deutlich kürzer als ohne Multiplikator
(vorher 110-512), d.h. die Episoden enden jetzt viel früher (vermutlich schnellerer
Würfel-Kontakt/-Sturz durch aggressiveres Schließen). Siehe `results.json` und die Videos in
diesem Ordner.
