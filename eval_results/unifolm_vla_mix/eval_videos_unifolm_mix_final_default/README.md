# Unifolm-VLA_mix (final_model) -- Default-Settings

Erster Closed-Loop-Test von [Fichtl00/Unifolm-VLA_mix](https://huggingface.co/Fichtl00/Unifolm-VLA_mix)
(`final_model` = steps_30000), **vor** dem Checkpoint-Vergleich mit angepassten Settings.

## Settings
- unnorm_key: `g1_dex3_blockstacking_synth`
- action_horizon: 16 (Default), action_smoothing_alpha: 1.0 (keine Glaettung, Default)
- Arm-Actuator Stiffness/Damping: 100.0 / 0.3 (Env-Default, keine Overrides)
- Env: Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2, nur cam_left_high, 5 Episoden, max 500 Steps

## Ergebnis
0/5 Erfolge, alle Episoden liefen bis zum Max-Step-Limit (512) durch.
