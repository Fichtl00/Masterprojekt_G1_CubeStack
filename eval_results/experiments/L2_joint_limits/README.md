# L2: Dex3-Gelenkgrenzen Sim vs. URDF, Daten außerhalb der Grenzen

Stand 2026-12-14. Grenzen in rad, Reihenfolge wie in der Env.

## Sim-Grenzen

- Isaac Lab meldet `soft_joint_pos_limits` mit `soft_joint_pos_limit_factor = 0.9` (`G1_29DOF_CFG`):
  Spanne um den Mittelpunkt auf 90 % verkleinert.
- PhysX und `JointPositionActionCfg` (ohne `clip`) nutzen sie **nicht**. Es gelten die harten Grenzen.
- Frühere Aussagen „Synth-Offenpose liegt 0,088 rad außerhalb der Grenzen“ (R6) bezogen sich auf die
  Soft-Grenzen und sind damit falsch.
- Harte Grenzen aus den Soft-Grenzen zurückgerechnet (Mittelpunkt ± halbe Spanne / 0,9):

| Gelenk | Sim hart | URDF Unitree Dex3-1 (`xr_teleoperate/assets/unitree_hand`) |
|---|---|---|
| L/R thumb_0 | ±1,047 | ±1,047 |
| L thumb_1 | [−0,724; **1,047**] | [−0,724; 0,920] |
| R thumb_1 | [**−1,047**; 0,724] | [−0,920; 0,724] |
| L thumb_2 / R thumb_2 | [0; 1,745] / [−1,745; 0] | gleich |
| L index_0, middle_0 / R | [−1,571; 0] / [0; 1,571] | gleich |
| L index_1, middle_1 / R | [−1,745; 0] / [0; 1,745] | gleich |

Abweichung nur bei thumb_1: Die Sim erlaubt 0,127 rad mehr auf der Schließseite. Die Haupt-Env bleibt
unverändert (Physik-Änderung bräuchte eine Freigabe). Die Abweichung ist klein und betrifft nur
thumb_1.

## Frames außerhalb der harten Sim-Grenzen

Cotrain-30-Hz-Datensatz, alle Episoden. Vollständige Tabelle in `frames_outside_limits.json`.

| Daten | Ergebnis |
|---|---|
| Synth, Aktion und Zustand (3195 Frames) | Praktisch innerhalb: ≤ 1,1 % der Frames, ≤ 0,001 rad. Die Offenpose 0 rad liegt genau **auf** der Grenze |
| Real, Aktion (49.304 Frames) | index_0/middle_0 in 51–62 % der Frames bis 0,19 rad außerhalb, auf der Offen-Seite (überstreckt). index_1/middle_1 in 0,6–2,8 % bis 0,35 rad außerhalb, auf der Schließseite. Daumen innerhalb |
| Real, Zustand | Wie die Aktion, zusätzlich L thumb_1 in 2,3 % bis 0,055 rad |

## Greifposen (`hand_poses.json`)

| Pose | Ergebnis |
|---|---|
| Real-Greifpose `grasp` | innerhalb |
| Real-Greifvorlage `template` | innerhalb |
| `sim_grasp` | innerhalb |
| Real-Offenpose `open` | index_0/middle_0 0,19 rad außerhalb (überstreckt) |

## Schluss

- Die Sim-Grenzen stimmen mit dem URDF überein (bis auf thumb_1, +0,127 rad).
- Die Synth-Konvention liegt innerhalb. Die Überschreitungen kommen aus den Real-Daten: Die reale Hand
  meldet bei offener Hand die Grundgelenke 0,19 rad überstreckt (Kalibrier-Offset des realen Roboters).
  In der Sim wirkt das wie „offen am Anschlag“ und ist unkritisch.
- Entscheidungsregel: Weder „nur die Synth-Offenpose liegt außerhalb“ noch „Sim weicht vom URDF ab“
  trifft voll zu. Daher **kein Clipping der Offen-Phase** für v2 und keine Änderung der Env.
- Das Clipping in R6 (alter Squeeze-Modus) auf die Soft-Grenzen hat die Finger um ≈ 5° vorgekrümmt.
  Das erklärt den Einbruch 11 → 7/16 und ist kein Datenproblem.
