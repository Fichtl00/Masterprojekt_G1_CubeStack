# Gesamt-Validierung: Alle getesteten Modelle/Konfigurationen

Konsolidierte Übersicht über **jede** Closed-Loop- und Open-Loop-Evaluation im Projekt, über
beide Modellfamilien (GR00T N1.7 und UnifoLM-VLA) hinweg. Detaillierte Einzel-Dokus:
[`groot_n17_megamix_finetuning.md`](groot_n17_megamix_finetuning.md) (GR00T),
[`groot_vs_unifolm_vla_vergleich.md`](groot_vs_unifolm_vla_vergleich.md) (Architektur-Vergleich).
Alle Rohvideos (volle 5 Episoden je Konfiguration): https://huggingface.co/datasets/Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos

## Kernergebnis

**0 erfolgreiche Closed-Loop-Stapel-Episoden über alle getesteten Modelle und Einstellungen
hinweg** -- insgesamt **~46 Konfigurationen** (GR00T: 28, UnifoLM-VLA: 9 Modell-/Checkpoint-
Varianten + weitere Settings-Kombinationen), 5 Episoden a 500 Steps je Konfiguration. In jedem
Fall ist das Reach-Verhalten (Hand bewegt sich zum richtigen Objekt) plausibel; die eigentliche
Griff-Ausführung scheitert konsistent -- die Hand bleibt zu offen, schliesst zu einer kompletten
Faust, oder stoesst das Objekt beim Kontakt weg.

> **Update 2026-12-13 — Ursache gefunden:** Die Synth-Trainingsdaten aller GR00T-Modelle (und der
> Synth-Anteil von UnifoLM-VLA mix) haben als Hand-Action den *erreichten* Folgezustand
> `state[t+1]`. Darin steckt keine Greifkraft. Selbst ein perfektes Replay dieser Labels in
> der Eval-Env schafft 0/16 Demos, mit den kommandierten Teleop-Handzielen 10/16. Dazu kommen
> gemischte Datenraten (Synth 50 Hz, real 30 Hz) und eine veraltete `stats.json` im
> Cotrain-Datensatz. Diagnose, gemessene Stabilisierungs-Hebel und die korrigierten Datensätze
> stehen in [`closed_loop_stabilitaet.md`](closed_loop_stabilitaet.md). Die Ergebnisse unten
> gelten für die alten Daten und die alte Eval-Env (weiche Arme, schwere Würfel mit wenig
> Reibung).

## 1. GR00T N1.7

### 1.1 Einzelmodelle (CubeStack-only)

| Modell | Daten | Aktionsformat | Open-Loop MSE/MAE | Closed-Loop |
|---|---|---|---|---|
| [synth-abs](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-abs) | 16 Synth-Ep. | absolut | 0.0140 / 0.0809 | 0/5 |
| [synth-rel](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-rel) | 16 Synth-Ep. | Arme relativ | 0.0066 / 0.0542 | 0/5 |
| [cotrain-abs](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-cotrain-abs) | 16 Synth + 50 real | absolut | -- | 0/5 |
| [cotrain-rel](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-cotrain-rel) | 16 Synth + 50 real | Arme relativ | -- | 0/5 |

Dieselben 4, zusaetzlich mit Hand-Action-Multiplier 1.2 getestet: ebenfalls 0/5 je Config
(fuehrte zu kuerzeren Episoden bei den Synth-only-Modellen -- aktivere, aber weiterhin erfolglose
Kontaktversuche).

### 1.2 Multitask-Megamix 324k ( 3168 Episoden: 13 unitreerobotics-Datensaetze + eigene Synth-Daten)

Details: [`groot_n17_megamix_finetuning.md`](groot_n17_megamix_finetuning.md).

- Open-Loop: Durchschnitt ueber 14 Task-Konfigurationen MSE 0.0126 / MAE 0.0548 (Cube-Stack-Task
  selbst: MSE 0.0045, bester Wert ueberhaupt in diesem Projekt).
- Closed-Loop: 0/5 bei Default-Settings.

### 1.3 Stabilitaets-Untersuchung (nur Megamix-Checkpoint)

| Reihe | Achsen | # Configs | Ergebnis |
|---|---|---|---|
| Stability-Sweep v3 | Action-Horizon {4,8,12,16} x Joint-Velocity-Scale {100,50,25,10%}, Hand-Mult. 1.2 | 7 | 0/5 je Config |
| Gittersuche v4 | Arm-Damping {1,20} x Horizon {4,16} x Velocity-Scale {100,25%} x Smoothing-Alpha {1.0,0.3}, kein Hand-Mult. | 16 | 0/5 je Config |

Drei konkrete technische Funde aus dieser Reihe (Details in
[`groot_n17_megamix_finetuning.md`](groot_n17_megamix_finetuning.md), Abschnitt 5):
1. `ImplicitActuatorCfg.velocity_limit` wird von Isaac Lab fuer implizite Aktuatoren **nie**
   an PhysX weitergereicht -- nur `velocity_limit_sim` wirkt. Der gesamte erste
   Geschwindigkeits-Sweep lief dadurch faktisch mit unbegrenzter Gelenkgeschwindigkeit.
2. Gemeinsames Absenken von Stiffness und Damping um denselben Faktor senkt das
   Daempfungsverhaeltnis zeta (~ staerker unterdaempft), nicht einfach nur "weicher".
3. Ein fixer Hand-Action-Multiplikator fuehrt zu einer Feedback-Verstaerkung ("Faust") durch
   Ruecklesen des bereits verstaerkten (ausserhalb der Trainingsverteilung liegenden) Zustands.

## 2. UnifoLM-VLA

### 2.1 Unifolm-VLA_real (nur reale Trainingsdaten)

Vorlauf: lokales Action-Head-only-Finetuning (Backbone eingefroren), 2 Episoden a 100 Steps,
0/2 -- [`eval_results/unifolm_vla_action_head_only/`](../../eval_results/unifolm_vla_action_head_only/).

Danach volles Finetuning auf KISSKI und 4 iterative Closed-Loop-Durchlaeufe waehrend der
Sim-Visuals-Angleichung an die echten Trainingsfotos (Ergebnisse unter `eval_results/unifolm_vla_real_kisski_v*/`):

| Iteration | Aenderung | Ergebnis |
|---|---|---|
| v1_baseline | Ausgangszustand (Standard-Szene, weisse Haende) | 0/5 |
| v2_blackhands | Schwarze Dex3-Haende (statt Standard-Material) | 0/5 |
| v3_scenefix | Tisch/Wuerfel/Hintergrund an Teleop-Referenzfoto angeglichen | 0/5 |
| v4_softarms | Arm-Actuator-Gains weicher gestellt | 0/5 |

### 2.2 Unifolm-VLA_mix (Real + Synth-Mix, volles Finetuning auf KISSKI HPC)

[Fichtl00/Unifolm-VLA_mix](https://huggingface.co/Fichtl00/Unifolm-VLA_mix) -- VLM-Backbone NICHT
eingefroren, Daten-Mix 75% real / 25% synthetisch (`data_mix`, Gewichtung 3:1), 30.000 Steps,
finaler `action_dit_loss=0.0076`, `mse_score=0.0010` (deutlich bessere Trainingsmetrik als jedes
GR00T-Setup in diesem Projekt).

**Default-Settings-Test** (`final_model`, Horizon 16, keine Overrides): 0/5, alle Episoden bis
Max-Step-Limit (512).

**Checkpoint-Vergleich** (6 Checkpoints: steps_2000/8000/14000/20000/26000/final=30000, fixe
Einstellung Damping 1.0 / Horizon 4 / Joint-Velocity-Scale 0.25 / keine Glaettung,
`unnorm_key=g1_dex3_blockstacking_synth` fuer die Sim-Eval):

| Checkpoint | Ergebnis | Episodenlaengen |
|---|---|---|
| steps_2000 | 0/5 | alle 500 |
| steps_8000 | 0/5 | alle 500 |
| steps_14000 | 0/5 | alle 500 |
| steps_20000 | 0/5 | alle 500 |
| steps_26000 | 0/5 | alle 500 |
| final (30000) | 0/5 | alle 500 |

Kein Checkpoint sticht hervor -- der ueber das Training fallende Loss schlaegt sich nicht in
Closed-Loop-Erfolg nieder. Qualitativ (siehe Video) haelt die Hand bei dieser Einstellung
(25% Geschwindigkeit) deutlich zu hoch ueber dem Tisch statt in Greifhoehe abzusenken.

**Hinweis Normalisierungs-Key:** `Unifolm-VLA_mix` hat zwei `dataset_statistics.json`-Keys
(`g1_dex3_blockstacking` fuer real, `g1_dex3_blockstacking_synth` fuer synthetisch) -- fuer die
Sim-Closed-Loop-Eval wurde bewusst der synth-Key verwendet (passt zur Verteilung der
Sim-Beobachtungen), fuer eine zukuenftige Open-Loop-Eval gegen echte Trajektorien waere der
reale Key korrekt.

## 3. Architektur: HTTP-/ZMQ-Server <-> Sim-Container (beide Modellfamilien)

Beide Closed-Loop-Setups laufen nach demselben Muster: EIN Python-Prozess im
`isaac-lab-base`-Container treibt sowohl `env.step()` als auch die Eval-Schleife und spricht
synchron (blockierend) mit einem separaten Inferenz-Server auf dem Host (GR00T: eigener
ZMQ-REQ/REP-Client + `msgpack_numpy`; UnifoLM-VLA: FastAPI-HTTP-`POST /act` + `json_numpy`).

Pro Zyklus: aktuellen Sim-Zustand lesen -> EIN Request an den Server -> Antwort ist ein ganzer
**Action-Chunk** (z.B. 16 Zeitschritte) -> Chunk wird komplett open-loop ausgefuehrt (`env.step()`
mehrfach, OHNE den Server erneut zu fragen) -> danach neuer Zustand -> naechster Request.

Wichtig: Die Sim ist hier **nicht echtzeitgetaktet** (kein freilaufender Wanduhr-Takt, Schritte
werden nur explizit ausgeloest) -- eine langsame/ueberlastete GPU-Inferenz macht den Lauf also
nur in Wanduhrzeit langsamer, erzeugt aber keinen Physik-Drift durch veraltete Zeitstempel, wie
es bei einer echten Echtzeit-Robotersteuerung der Fall waere.

## 4. Offene Ansaetze zur Griff-Verbesserung (noch nicht getestet)

Drei recherchierte, konkrete Ansaetze gegen das durchgaengige Griff-Ausfuehrungsproblem
(zu offen / Faust / Wegstossen), sortiert nach Implementierungsaufwand:

1. **Midpoint-relative Skalierung** (minimal, reine Nachbearbeitung): Statt die rohe absolute
   Hand-Zielposition zu multiplizieren (`a*k`, fuehrt zu Feedback-Aufschaukeln), die Abweichung
   von einem festen Referenzpunkt (Open-Pose pro Gelenk) skalieren und auf den aus den
   Trainingsdaten beobachteten Wertebereich clampen: `a_scaled = r_open + k*(a_pred - r_open)`,
   geclampt auf `[r_open, q99_closed]`. Kein Retraining noetig.
2. **Diskrete Griff-Zustaende statt kontinuierlicher Regression** (hoher Aufwand): Analog zu
   ACT/OpenVLA/RT-X, die Gripper-Dimensionen oft binarisieren/diskretisieren -- fuer Dex3 eine
   kleine Menge fester Handposen (offen/Pre-Shape/Power-Grasp/Pinch) klassifizieren statt frei
   zu regressieren. Erfordert Retraining/Relabeling.
3. **Kontakt-getriggertes Schliessen** (mittlerer Aufwand): Policy steuert nur Reach/Pre-Shape;
   bei erkanntem Kontakt (Joint-Torque-Spike o.ae.) uebernimmt ein einfacher geschlossener
   Regelkreis das inkrementelle Schliessen bis zu einem Kraft-Schwellwert, unabhaengig von
   weiteren Policy-Vorhersagen. Kein Modell-Retraining, aber neue Kontakterkennung + Mini-Regler
   in der Eval-Pipeline.

Empfehlung: mit Ansatz 1 beginnen (diese Woche testbar).

## 5. Noch offen

- Keiner der drei Griff-Verbesserungsansaetze wurde bisher implementiert/getestet.
- GR00T-LEAPP-ONNX-Export fuer reales Deployment zurueckgestellt, bis ein Closed-Loop-Erfolg in
  Sim vorliegt.
- Quantitative "Ruckel"-Metrik (RMS Gelenkgeschwindigkeit/Jerk) aus geloggten Trajektorien wurde
  als sinnvolle Ergaenzung identifiziert, aber noch nicht implementiert (Erfolg/Episodenlaenge
  und visuelle Stichproben unterscheiden die getesteten Stabilitaets-Configs praktisch nicht).
