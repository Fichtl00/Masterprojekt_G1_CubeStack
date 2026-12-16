# Validierung v5: Executor-Hebel in der korrigierten Eval-Env (2026-12-13)

Modell: GR00T megamix `checkpoint-324000`, abs-Config, nur `cam_left_high`.

Env: `Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2` mit Masterprojekt-Stand
2026-12-13:
- `CUBESTACK_ACTUATORS=teleop` (Arme 750/10, Hände 60/4)
- Würfel 0,05 kg, Reibung 3,0/2,5
- neue Kameras und schwarze Hände

Ablauf: 5 Episoden à 600 Schritte (50 Hz) je Konfiguration, `hand_action_multiplier` 1,0.
Skript: [`eval_cubestack_groot.py`](../../../Simulation/IsaacLab/scripts/tools/eval_cubestack_groot.py)
mit [`cubestack_chunk_executor.py`](../../../Simulation/IsaacLab/scripts/tools/cubestack_chunk_executor.py).
Pro Konfiguration liegen hier `results.json` und das Video der ersten Episode
(Kopf links/rechts, Handgelenk links/rechts).

| Ordner | Einstellungen | Erfolg | Arm-Geschw. RMS | Arm-Jerk RMS |
|---|---|---|---|---|
| `megamix_A_h16_fps50` | Chunk 16, kein Resampling (bisheriges Verhalten) | 0/5 | 0,76 rad/s | ≈ 5000 |
| `megamix_B_h16_fps30` | Chunk 16, `--policy_fps 30` | 0/5 | 0,53 rad/s | ≈ 2300 |
| `megamix_C_h8_fps30` | Chunk 8, `--policy_fps 30` | 0/5 | 0,59 rad/s | ≈ 2700 |
| `megamix_D_h8_fps30_te` | Chunk 8, `--policy_fps 30`, `--temporal_ensemble_m 0.01` | 0/5 | 0,43 rad/s | ≈ 1900 |
| `megamix_E_h16_fps30_realprompt` | wie B, Prompt „stack three block“ | 0/5 | 0,45 rad/s | ≈ 1950 |
| Teleop-Demos (Referenz) | -- | -- | 0,52 rad/s | ≈ 490 |

Nach jedem Reset liegt der Roboter 0,075 rad von der Startpose entfernt (`reset_max_dev_rad`):
Er wird also zurückgesetzt und schwingt danach unter Schwerkraft ein.

Einordnung: Erst das Resampling auf den Datentakt bringt die Geschwindigkeit auf Demo-Niveau
und halbiert den Jerk. Temporal Ensembling und der Real-Prompt senken den Jerk weiter. Greifen
kann der Checkpoint trotzdem nicht, weil seine Synth-Hand-Labels keine Greifkraft enthalten.
Siehe [`Dokumentation/Training/closed_loop_stabilitaet.md`](../../../Dokumentation/Training/closed_loop_stabilitaet.md).
