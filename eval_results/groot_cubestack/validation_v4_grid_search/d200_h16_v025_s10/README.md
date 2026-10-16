# Gittersuche: d200_h16_v025_s10

## Settings
- Modell: megamix checkpoint-324000 (absolut trainiert)
- hand_action_multiplier: 1.0 (NICHT verwendet -- fuehrte unabhaengig von Horizon/Speed zu
  komplett geschlossener Faust, siehe validation_v3_stability_sweep)
- Arm-Actuator Damping: 20.0 (Stiffness fix 100.0)
- action_horizon: 16
- GROOT_VEL_LIMIT_SCALE: 0.25 (Anteil von 100 rad/s Standard-velocity_limit)
- action_smoothing_alpha: 1.0 (1.0 = keine Glaettung)
- Env: Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2, nur cam_left_high, 5 Episoden, max 500 Steps

## Ergebnis
0/5 Erfolge, Episodenlaengen: [512, 512, 512, 512, 512]
