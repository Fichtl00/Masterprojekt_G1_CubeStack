# Real vs. Synth: Datenvergleich (Schritt 0)

Datensatz: `<DATA_ROOT>/lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold` (30.0 Hz), real 50 / synth 541 Episoden.

Gelenke in Env-Reihenfolge. Hand-Schließgrad: Projektion zwischen Offen- und Greifpose aus den Real-Commands (`hand_poses.json`).

## Hand / Griff

| Hand | Quelle | Griffe/Episode | Gap im Griff Ø (rad) | Gap p90 | Frames mit Gap > 0,1 | Schließgrad im Griff | Schließzeit 10→90 % (s) |
|---|---|---|---|---|---|---|---|
| left | real | 1.7 | 0.251 | 0.417 | 30.0% | 0.96 | 4.22 |
| left | synth | 1.5 | 0.090 | 0.143 | 14.4% | 0.56 | nan |
| right | real | 2.4 | 0.219 | 0.341 | 35.7% | 0.97 | 5.47 |
| right | synth | 0.8 | 0.119 | 0.142 | 15.1% | 0.53 | nan |

![Schließgrad](closure_aligned.png)

PCA der Hand-Commands (Varianzanteile der ersten 3 Real-Komponenten; wie viel Synth-Varianz auf diesen Achsen liegt; |cos| der ersten Komponenten):

- left: real [0.769, 0.101, 0.084], synth auf Real-PCs [0.118, 0.018, 0.079], cos(PC1) = 0.23
- right: real [0.75, 0.104, 0.099], synth auf Real-PCs [0.065, 0.134, 0.217], cos(PC1) = 0.31

## Arm / Bewegung

| Quelle | Episodenlänge (Median, s) | Ø |Arm-Geschw.| (rad/s) | Arm-Jerk RMS (Median) | Norm Startpose |
|---|---|---|---|---|
| real | 32.5 | 0.095 | 51 | 0.86 |
| synth | 17.5 | 0.186 | 20 | 0.82 |

## Ereignisse (Median, s; aus Command-Schließgrad und Arm-Geschwindigkeit)

| Quelle | Hand | Episoden mit Griff | Bewegungsbeginn | erster Griff | Ankunft → Griff | Haltedauer |
|---|---|---|---|---|---|---|
| real | left | 96% | 0.03 | 4.88 | 0.60 | 4.93 |
| real | right | 96% | 0.03 | 5.75 | 0.62 | 5.10 |
| synth | left | 100% | 0.07 | 7.60 | 0.20 | 3.00 |
| synth | right | 65% | 0.07 | 2.20 | 0.23 | 2.70 |

Max. Unterschied der mittleren Arm-Startpose real vs. synth: 0.25 rad.

## Top-10-Unterschiede (Wasserstein-1, normiert auf Real-Std)

| # | Gelenk | State/Action | W1/std | Synth außerhalb Real-q01..q99 | Real Ø ± std | Synth Ø ± std |
|---|---|---|---|---|---|---|
| 1 | L_thumb1 | action | 6.76 | 51% | 1.01 ± 0.06 | 0.58 ± 0.45 |
| 2 | L_thumb1 | state | 4.75 | 50% | 0.97 ± 0.09 | 0.56 ± 0.45 |
| 3 | R_thumb1 | action | 4.68 | 50% | -0.97 ± 0.08 | -0.59 ± 0.44 |
| 4 | R_thumb1 | state | 3.38 | 50% | -0.93 ± 0.10 | -0.58 ± 0.44 |
| 5 | L_sh_yaw | state | 1.56 | 40% | 0.04 ± 0.21 | -0.28 ± 0.43 |
| 6 | L_sh_yaw | action | 1.56 | 40% | 0.04 ± 0.21 | -0.28 ± 0.43 |
| 7 | L_middle0 | action | 1.55 | 14% | 0.00 ± 0.22 | -0.33 ± 0.48 |
| 8 | L_middle0 | state | 1.45 | 14% | -0.01 ± 0.21 | -0.32 ± 0.44 |
| 9 | L_wr_roll | action | 1.40 | 23% | 0.27 ± 0.34 | 0.74 ± 0.58 |
| 10 | L_wr_roll | state | 1.40 | 23% | 0.27 ± 0.34 | 0.74 ± 0.58 |

## Normierung: Synth außerhalb des Real-Wertebereichs (Top 8)

Trainings-Stats = `meta/stats.json` des Datensatzes (gemeinsam für real + synth).

| Gelenk | State/Action | Synth außerhalb Real-min..max | Real min..max | Synth min..max | Stats min..max |
|---|---|---|---|---|---|
| L_thumb1 | action | 50% | 0.69..1.05 | -0.34..0.96 | 0.69..1.05 |
| L_thumb1 | state | 50% | 0.69..1.10 | -0.40..0.96 | 0.00..1.10 |
| R_thumb1 | state | 49% | -1.05..-0.68 | -0.96..0.42 | -1.05..-0.00 |
| L_thumb2 | action | 47% | 0.02..0.82 | 0.00..0.09 | -0.00..0.82 |
| L_thumb2 | state | 46% | 0.02..0.81 | -0.00..0.09 | -0.00..0.81 |
| L_middle1 | state | 45% | -2.08..-0.01 | -0.09..0.00 | -2.08..0.00 |
| L_middle1 | action | 42% | -2.09..-0.00 | -0.09..0.00 | -2.09..0.00 |
| R_middle1 | state | 42% | 0.01..1.94 | -0.00..0.09 | -0.00..1.94 |

![Histogramme](action_histograms.png)

## Bilder und Prompts

![Erster Frame und Greif-Frame](images_first_grasp.png)

Prompts im Datensatz: ['Pick up the cubes and stack them.', 'valid', 'stack three block']

`annotation.human.validity`-Werte: {'real': ['1'], 'synth': ['1']}
