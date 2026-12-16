# GR00T N1.7 -- Multitask-Finetuning (Modell „Multitask-Megamix 324k“) + Closed-Loop-Stabilitaets-Untersuchung

Zweiter GR00T-N1.7-Strang des Projekts (nach den vier CubeStack-only-Checkpoints, siehe
`groot_vs_unifolm_vla_vergleich.md`): ein grosses Multitask-Finetuning auf allen oeffentlich
verfuegbaren `unitreerobotics/G1_Dex3_*`-Datensaetzen plus den eigenen synthetischen
Cube-Stacking-Demonstrationen, gefolgt von einer ausfuehrlichen Closed-Loop-Stabilitaets-
Untersuchung (Actuator-Damping, Action-Chunking, Joint-Velocity-Limits, Action-Smoothing,
Hand-Multiplikator).

Modelle: https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-megamix (+ die vier
CubeStack-only-Checkpoints, siehe deren eigene READMEs)
Alle Eval-Videos: https://huggingface.co/datasets/Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos

## 1. Datensatz (Megamix)

Alle 13 `unitreerobotics/G1_Dex3_*`-Datensaetze (Suche nach "dex3" im Hub) + 16 eigene
synthetische Cube-Stacking-Episoden, **nur linke Kopfkamera** (`cam_left_high`), 28-dim
Joint-State/Action im DEX3-ARM-HAND-Format, remapped auf die GR00T-LEAPP `unitree_g1`-
Registry-Konvention (index/middle/thumb pro Seite -- siehe `groot_vs_unifolm_vla_vergleich.md`
fuer die Details des Hand-Joint-Remaps).

| Datensatz | Episoden | Task-Text |
|---|---|---|
| Eigene Synth (Cube Stacking) | 16 | "Pick up the cubes and stack them." |
| G1_Dex3_BlockStacking_Dataset | 301 | "stack three block" |
| G1_Dex3_CameraPackaging_Dataset | 201 | "camera packaging" |
| G1_Dex3_GraspSquare_Dataset | 301 | "camera packaging" (Label-Dopplung im Original-Datensatz) |
| G1_Dex3_ObjectPlacement_Dataset | 210 | "object placement" |
| G1_Dex3_Pouring_Dataset | 311 | "pour water" |
| G1_Dex3_ToastedBread_Dataset | 418 | "toasted bread" |
| G1_Dex3_PickApple_Dataset | 201 | "Put the apple into the plate." |
| G1_Dex3_PickBottle_Dataset | 202 | "Put the bottle into the plate." |
| G1_Dex3_PickCharger_Dataset | 200 | "Put the charger into the plate." |
| G1_Dex3_PickGum_Dataset | 199 | "Put the gum into the plate." |
| G1_Dex3_PickSnack_Dataset | 200 | "Put the snack into the plate." |
| G1_Dex3_PickTissue_Dataset | 205 | "Put the tissue paper into the plate." |
| G1_Dex3_PickDoll_Dataset | 203 | "Put the doll into the plate." |
| **Summe** | **3168** | **2.592.840 Frames** |

Konvertierung: [`Training/GR00T_Data/convert_megamix.py`](../../Training/GR00T_Data/convert_megamix.py) (lerobot>=0.3 native v3.0-Unterstuetzung, Episode-Parquet
+ Video direkt per-Episode kopiert statt dekodiert, mit Retry/Resume-Logik gegen HF-Rate-Limits
und transiente Netzwerkfehler). **Wichtig:** `chunks_size=1000` -- bei >1000 Episoden muessen
Parquet-/Video-Dateien in `chunk-001`, `chunk-002`, ... statt alle in `chunk-000` liegen, sonst
wirft der Trainer `FileNotFoundError` beim Laden der spaeteren Episoden.

## 2. Training

- Modality-Config: `left_arm`, `right_arm`, `left_hand`, `right_hand`, alle
  `ActionRepresentation.ABSOLUTE`, nur `cam_left_high` als Video-Key.
- `meta/stats.json`/`relative_stats.json` aus dem urspruenglichen 16-Episoden-Synth-Datensatz
  **muessen vor dem Training geloescht** werden -- GR00T prueft bei vorhandener Datei nur, ob die
  Struktur (Keys mean/std/min/max/q01/q99) stimmt, nicht ob die Werte zum tatsaechlichen
  (jetzt viel groesseren) Datensatz passen. Nach dem Loeschen werden sie beim ersten Laden
  automatisch über alle 3168 Episoden neu berechnet.
- 324.000 Steps (~1 Epoche ueber alle 2,59M Frames), Batch 8, lr 1e-4, 1x L40S GPU,
  ~38.2h Laufzeit, finaler `train_loss`: **0.0532**.

## 3. Open-Loop-Evaluation (pro Task-Konfiguration)

Je eine reprasentative Trajektorie pro der 14 Task-Konfigurationen, `gr00t/eval/open_loop_eval.py`:

| Task (Start-Episode) | MSE | MAE |
|---|---|---|
| Cube Stack (0, eigene Synth) | 0.0045 | 0.043 |
| BlockStacking (16) | 0.0131 | 0.056 |
| CameraPackaging (317) | 0.0099 | 0.047 |
| GraspSquare (518) | 0.0118 | 0.056 |
| ObjectPlacement (819) | 0.0030 | 0.031 |
| Pouring (1029) | 0.0131 | 0.048 |
| ToastedBread (1340) | 0.0200 | 0.067 |
| PickApple (1758) | 0.0064 | 0.051 |
| PickBottle (1959) | 0.0055 | 0.045 |
| PickCharger (2161) | 0.0070 | 0.043 |
| PickGum (2361) | 0.0134 | 0.051 |
| PickSnack (2560) | 0.0150 | 0.054 |
| PickTissue (2760) | 0.0116 | 0.063 |
| PickDoll (2965) | 0.0425 | 0.113 |
| **Durchschnitt** | **0.0126** | **0.0548** |

Cube-Stack-Aufgabe performt open-loop sogar besser als mit den reinen CubeStack-only-
Checkpoints (MSE 0.0045 vs. 0.0066-0.014 dort). PickDoll ist deutlicher Ausreisser nach oben.

## 4. Closed-Loop-Evaluation -- Ergebnis ueber das gesamte Projekt: 0/5 ueberall

**Keine** der folgenden Konfigurationen erzielte einen erfolgreichen Stapel-Vorgang
(Isaac Lab Sim, `Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2`,
nur Kopfkamera, 5 Episoden a 500 Steps je Lauf):

| Versuchsreihe | # Configs | Ergebnis |
|---|---|---|
| 4 CubeStack-only Checkpoints (synth abs/rel, Co-Training abs/rel) | 4 | 0/5 je Config |
| Dieselben 4, mit Hand-Action-Multiplier 1.2 | 4 | 0/5 je Config |
| Megamix-Checkpoint, Default-Settings | 1 | 0/5 |
| Stability-Sweep (Megamix, Hand-Mult. 1.2): Action-Horizon {4,8,12,16} x Joint-Velocity-Scale {100,50,25,10%} | 7 | 0/5 je Config |
| Gittersuche (Megamix, ohne Hand-Mult.): Arm-Damping {1,20} x Horizon {4,16} x Velocity-Scale {100,25%} x Smoothing-Alpha {1.0,0.3} | 16 | 0/5 je Config |

Durchgaengiges qualitatives Muster: Die Reach-Bewegung ist plausibel (Hand bewegt sich zum
richtigen Objekt), aber der Griff selbst scheitert -- je nach Konfiguration bleibt die Hand zu
offen, schliesst zu einer kompletten Faust (siehe Abschnitt 5.3) oder stoesst den Wuerfel beim
Kontakt weg, statt ihn zu halten.

## 5. Stabilitaets-/Grasp-Untersuchung -- drei konkrete Funde

### 5.1 `ImplicitActuatorCfg.velocity_limit` wird von Isaac Lab ignoriert

Der erste Geschwindigkeits-Sweep (100/50/25/10% von 100 rad/s) zeigte **keinerlei** sichtbaren
Unterschied zwischen den Stufen. Ursache, direkt im Isaac-Lab-Quellcode gefunden
(`actuators/actuator_pd.py`, `__post_init__`):

> "The `<ImplicitActuatorCfg>` object has a value for 'velocity_limit'. Previously, although this
> value was specified, it was not getting used by implicit actuators... we continue to not use
> it. [...] To set the velocity limit, please use 'velocity_limit_sim' instead."

D.h. `velocity_limit` wird fuer implizite Aktuatoren (wie die "arms"/"hands"-Gruppen von
`G1_29DOF_CFG`) **nie** an PhysX weitergereicht -- auch nicht im unveraenderten Standard. Nur
`velocity_limit_sim` wirkt tatsaechlich. **Fix:** in `fixed_base_upper_body_ik_g1_env_cfg_
CubeStack_JointSpace_v2.py` wird jetzt `velocity_limit` explizit auf `None` gesetzt, bevor
`velocity_limit_sim` gesetzt wird (sonst wirft Isaac Lab einen `ValueError`, wenn beide Felder
gesetzt sind und voneinander abweichen -- trat beim ersten Fix-Versuch auf und liess den
Eval-Prozess scheinbar "haengen", weil der Fehler beim Env-Aufbau nicht sauber zum
Prozessende fuehrte).

### 5.2 Daempfungsverhaeltnis statt nur "weicher"

Arm-Stiffness/Damping wurden im Laufe des Projekts von 3000/10 (Standard) auf 100/0.3 gesenkt
("weicher", um Wackeln zu reduzieren). Das Daempfungsverhaeltnis zeta ~ damping/sqrt(stiffness)
sinkt dabei aber um Faktor sqrt(30) ~ 5.5 -- das System ist relativ **staerker unterdaempft**,
nicht einfach nur "weicher". Das erklaert Springen/Nachschwingen an Action-Chunk-Grenzen. Als
Gegenmassnahme: `GROOT_ARM_DAMPING`-Env-Var im Env-Config, um Damping bei fixer Stiffness=100
unabhaengig zu testen (Gittersuche: 1.0 vs. 20.0).

### 5.3 Hand-Action-Multiplikator fuehrt zu Feedback-Verstaerkung ("Faust")

Ein Multiplikator von 1.2 auf die (absoluten) Hand-Joint-Targets sollte das beobachtete
"Hand bleibt zu offen"-Problem beheben. Ergebnis in der Praxis: die Hand schliesst sich ueber
mehrere Action-Chunks hinweg zu einer **kompletten Faust**, weit ueber jede funktionale
Greifform hinaus -- unabhaengig von Action-Horizon oder Joint-Velocity-Limit (visuell in allen
Stichproben identisch). Mechanismus: der verstaerkte (zu stark geschlossene) Zustand wird nach
jedem Schritt wieder als Beobachtung ins Modell zurueckgespeist; da dieser Zustand ausserhalb der
Trainingsverteilung liegt, kann das Modell mit weiterem Schliessen reagieren, was erneut
verstaerkt wird -- kein Bug im Sinne eines sich aufsummierenden Codes, sondern ein
Rueckkopplungseffekt durch die veraenderte Beobachtung. **Konsequenz:** fuer die Gittersuche
(Abschnitt 4) wurde der Multiplikator komplett weggelassen statt geclampt.

## 6. Offen / naechste Schritte

- Trotz 23 getesteter Closed-Loop-Konfigurationen keine einzige erfolgreiche Stapel-Episode --
  das Kernproblem liegt in der Griff-**Ausfuehrung**, nicht in Zielerkennung/Navigation.
- Quantitative "Ruckel"-Metrik (z.B. RMS der Gelenkgeschwindigkeit/Jerk) aus geloggten
  Joint-Trajektorien waere aussagekraeftiger als Erfolg/Episodenlaenge oder visuelle
  Stichproben (beide unterscheiden die 16 Gittersuche-Configs praktisch nicht).
- GR00T-LEAPP-ONNX-Export fuer reales Deployment noch nicht durchgefuehrt (zurueckgestellt bis
  ein Closed-Loop-Erfolg in Sim vorliegt).
