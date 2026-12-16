# Real vs. Synth: Datenvergleich (Schritt 0)

Datensatz: `<DATA_ROOT>/lerobot_cubestack_groot_cotrain_handcmd_30hz` (30.0 Hz), real 50 / synth 16 Episoden.

Gelenke in Env-Reihenfolge. Hand-Schließgrad: Projektion zwischen Offen- und Greifpose aus den Real-Commands (`hand_poses.json`).

## Hand / Griff

| Hand | Quelle | Griffe/Episode | Gap im Griff Ø (rad) | Gap p90 | Frames mit Gap > 0,1 | Schließgrad im Griff | Schließzeit 10→90 % (s) |
|---|---|---|---|---|---|---|---|
| left | real | 1.7 | 0.251 | 0.417 | 30.0% | 0.96 | 4.22 |
| left | synth | 0.0 | nan | nan | 10.5% | nan | nan |
| right | real | 2.4 | 0.219 | 0.341 | 35.7% | 0.97 | 5.47 |
| right | synth | 0.5 | 0.154 | 0.293 | 8.0% | 0.58 | 1.17 |

![Schließgrad](closure_aligned.png)

PCA der Hand-Commands (Varianzanteile der ersten 3 Real-Komponenten; wie viel Synth-Varianz auf diesen Achsen liegt; |cos| der ersten Komponenten):

- left: real [0.769, 0.101, 0.084], synth auf Real-PCs [0.148, 0.114, 0.205], cos(PC1) = 0.43
- right: real [0.75, 0.104, 0.099], synth auf Real-PCs [0.164, 0.139, 0.162], cos(PC1) = 0.49

## Arm / Bewegung

| Quelle | Episodenlänge (Median, s) | Ø |Arm-Geschw.| (rad/s) | Arm-Jerk RMS (Median) | Norm Startpose |
|---|---|---|---|---|
| real | 32.5 | 0.095 | 51 | 0.86 |
| synth | 6.5 | 0.315 | 224 | 0.01 |

## Ereignisse (Median, s; aus Command-Schließgrad und Arm-Geschwindigkeit)

| Quelle | Hand | Episoden mit Griff | Bewegungsbeginn | erster Griff | Ankunft → Griff | Haltedauer |
|---|---|---|---|---|---|---|
| real | left | 96% | 0.03 | 4.88 | 0.60 | 4.93 |
| real | right | 96% | 0.03 | 5.75 | 0.62 | 5.10 |
| synth | left | 0% | 0.03 | nan | nan | nan |
| synth | right | 38% | 0.03 | 0.87 | 0.77 | 0.15 |

Max. Unterschied der mittleren Arm-Startpose real vs. synth: 0.53 rad.

## Top-10-Unterschiede (Wasserstein-1, normiert auf Real-Std)

| # | Gelenk | State/Action | W1/std | Synth außerhalb Real-q01..q99 | Real Ø ± std | Synth Ø ± std |
|---|---|---|---|---|---|---|
| 1 | R_thumb0 | state | 3.07 | 70% | -0.63 ± 0.14 | -0.18 ± 0.15 |
| 2 | R_thumb0 | action | 2.71 | 62% | -0.62 ± 0.16 | -0.19 ± 0.15 |
| 3 | R_sh_pitch | action | 2.49 | 81% | -0.79 ± 0.29 | -0.08 ± 0.23 |
| 4 | R_sh_pitch | state | 2.48 | 80% | -0.79 ± 0.29 | -0.08 ± 0.23 |
| 5 | L_thumb1 | action | 2.25 | 15% | 1.01 ± 0.06 | 0.87 ± 0.05 |
| 6 | L_thumb0 | state | 2.01 | 14% | -0.66 ± 0.16 | -0.33 ± 0.13 |
| 7 | R_index0 | action | 1.72 | 30% | 0.03 ± 0.24 | 0.45 ± 0.21 |
| 8 | L_thumb0 | action | 1.71 | 1% | -0.65 ± 0.18 | -0.34 ± 0.13 |
| 9 | L_index0 | state | 1.70 | 33% | -0.03 ± 0.22 | -0.39 ± 0.27 |
| 10 | L_thumb1 | state | 1.64 | 7% | 0.97 ± 0.09 | 0.83 ± 0.09 |

## Normierung: Synth außerhalb des Real-Wertebereichs (Top 8)

Trainings-Stats = `meta/stats.json` des Datensatzes (gemeinsam für real + synth).

| Gelenk | State/Action | Synth außerhalb Real-min..max | Real min..max | Synth min..max | Stats min..max |
|---|---|---|---|---|---|
| R_thumb2 | state | 85% | -0.87..-0.02 | -0.28..0.00 | -0.87..0.00 |
| R_thumb2 | action | 83% | -0.89..-0.02 | -0.28..0.00 | -0.89..0.00 |
| L_thumb2 | state | 83% | 0.02..0.81 | -0.00..0.18 | -0.00..0.81 |
| L_thumb2 | action | 83% | 0.02..0.82 | -0.00..0.29 | -0.00..0.82 |
| R_middle1 | state | 79% | 0.01..1.94 | -0.00..1.14 | -0.00..1.94 |
| R_index1 | state | 72% | 0.01..2.08 | -0.00..1.19 | -0.00..2.08 |
| L_middle1 | state | 64% | -2.08..-0.01 | -1.07..0.00 | -2.08..0.00 |
| R_sh_pitch | state | 51% | -1.50..-0.01 | -0.82..0.32 | -1.50..0.32 |

![Histogramme](action_histograms.png)

## Bilder und Prompts

![Erster Frame und Greif-Frame](images_first_grasp.png)

Prompts im Datensatz: ['Pick up the cubes and stack them.', 'valid', 'stack three block']

`annotation.human.validity`-Werte: {'real': ['1'], 'synth': ['1']}
