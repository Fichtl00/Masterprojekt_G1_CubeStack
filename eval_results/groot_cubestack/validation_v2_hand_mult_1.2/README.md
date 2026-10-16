# Validierungsreihe v2: Hand-Action-Multiplier 1.2

Zweite GR00T-N1.7-Validierungsreihe für das G1-Dex3-CubeStack-Masterprojekt. Gegenüber der
ersten Reihe (`eval_results/groot_cubestack/eval_videos_groot_*`) wurde ein Hand-Action-
Multiplier eingeführt, um dem beobachteten Fehlerbild "Hand bleibt beim Greifversuch zu weit
offen, Würfel wird nicht gegriffen sondern nur angestoßen" entgegenzuwirken.

## Was ist neu
- `scripts/tools/eval_cubestack_groot.py`: neuer CLI-Parameter `--hand_action_multiplier`
  (Default 1.0). Skaliert die 14 Handgelenk-Dimensionen der vom GR00T-Server empfangenen Aktion
  (env-Reihenfolge, Indizes 14:28) vor `env.step()` mit diesem Faktor. Alle vier hier getesteten
  Läufe nutzen **1.2**.
- Begründung: laut Datensatz-Statistiken (`statistics.json`) liegt die offene Handpose nahe 0,
  die geschlossene Pose betragsmäßig deutlich darüber -- eine Skalierung um den Faktor 1.2 treibt
  die Finger pro Zeitschritt weiter in Richtung geschlossen, ohne die Aktion komplett neu zu
  lernen.
- Arm-Actuator-Stiffness/Damping bleiben bei 100.0/0.3 (unverändert aus der vorherigen Reihe).

## Getestete Modelle
| Ordner | Modell | Ergebnis | Episodenlängen |
|---|---|---|---|
| `synth_abs/` | 16 synth Ep., absolut | 0/5 | 66, 29, 51, 41, 190 |
| `synth_rel/` | 16 synth Ep., Arme relativ | 0/5 | 127, 63, 512, 512, 512 |
| `cotrain_abs/` | 16 synth + 50 real Ep., absolut | 0/5 | 512, 30, 512, 512, 512 |
| `cotrain_rel/` | 16 synth + 50 real Ep., Arme relativ | 0/5 | 512, 512, 512, 512, 512 |

Details, Modell-Links und Einzelergebnisse siehe die jeweiligen `README.md` in den
Unterordnern.

## Fazit
Weiterhin 0/5 in allen 4 Varianten. Die reinen Synth-Modelle (v.a. `synth_abs`) zeigen jetzt
deutlich kürzere Episoden als ohne Multiplikator -- ein Hinweis, dass die Hände tatsächlich
aktiver/aggressiver greifen bzw. Kontakt herstellen, was zu schnelleren (aber weiterhin
erfolglosen) Terminierungen führt. Die Co-Training-Modelle zeigen dagegen kaum Veränderung
gegenüber der vorherigen Reihe. Der Multiplikator allein löst das Grasp-Problem nicht --
weitere Diagnose (z.B. Finger-Schließsequenz über Zeit plotten) bleibt offen.
