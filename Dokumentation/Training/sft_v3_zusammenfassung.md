# Zusammenfassung SFT-Plan v3: Schritte nach Run 0 (inkl. Nachtplan Run 0b/0c)

> **Modellnamen:** Run 0 = *Co-Training Hand-Kommandos*, Run 0b = *Co-Training Hand-Hold*, Run 0c = *Co-Training Hand-Hold Synth×3*, Megamix = *Multitask-Megamix 324k*. Die späteren Expert-Mix-Modelle (intern X1…, Abgabemodell *Expert-Mix 150k*) stehen in `experiments.md`.

Stand: 2026-12-14. Details je Experiment: [`experiments.md`](experiments.md), Verlauf:
[`status.md`](status.md). Ergebnisse und Plots liegen unter `eval_results/experiments/<ID>/`.

## 1. Closed Loop von Run 0 (Cotrain ab Basis, ckpt-6000)

Jeweils 10 Episoden à 20 s. Reset geprüft: `reset_max_dev_rad` 0,075 (Unitree-Pose) bzw. 0,005
(Nullpose). Phasen nach der verschärften Metrik (siehe Abschnitt 5).

| Lauf | Executor | Erfolg | reach | contact | grip_closed | lift | Arm-Jerk (Median) |
|---|---|---|---|---|---|---|---|
| E1 | 30 Hz, h8, TE 0,01 auf allen Dims | 0/10 | 100 % | 100 % | 0 % | 30 % (zufällig) | 3074 |
| E2 | E1, Hände ohne TE + Hold | 0/10 | 100 % | 100 % | 0 % | 20 % | 2975 |
| E3 | E2 + Hand-Schwellwert 0,6/0,4 | 0/10 | 100 % | 100 % | 0 % | 0 % | 4592 |
| E3z | E2 aus der Nullpose | 0/10 | 100 % | 100 % | 0 % | 10 % | 3025 |
| E2r | E2 mit Horizon 4 | 0/10 | 100 % | 100 % | 0 % | 20 % (zufällig) | 2523 |

Die Anhebungen in E1 (Ep. 1, 8, 10: 5,1/8,3/3,1 cm für 0,4–1,2 s) entstehen, weil der Würfel zwischen
den gekrümmten Fingern hängen bleibt, nicht durch einen Griff.

## 2. Hand-Kommando vs. Zustand (Kernfrage des Reviews)

Frage: Kommandiert das Modell im Closed Loop den Real-Griff (≈ 0,9) und der Zustand bleibt bei 0,4,
oder ist schon das Kommando nur 0,4?

**Antwort: Schon das Kommando ist nur ≈ 0,5.** Der Zustand folgt ihm bis auf 0,01–0,02.

Maximaler Schließgrad pro Episode, Median (Spanne) über 10 Episoden, gemessen gegen die
Real-Greifpose (Real-Griff ≈ 0,96):

| Lauf | Vorhersage R | Kommando R | Zustand R | Vorhersage L | Zustand L |
|---|---|---|---|---|---|
| E1 | 0,49 (0,47–0,52) | 0,47 (0,46–0,50) | 0,46 (0,45–0,50) | 0,42 (0,26–0,47) | 0,40 (0,26–0,42) |
| E2 | 0,50 (0,47–0,54) | 0,50 (0,47–0,54) | 0,48 (0,46–0,51) | 0,30 (0,25–0,46) | 0,29 (0,23–0,45) |
| E3 | 0,41 (0,38–0,44) | 0,00 (Schwelle nie erreicht) | 0,17 | 0,24 (0,23–0,30) | 0,17 |
| E3z | 0,50 (0,45–0,54) | 0,50 (0,45–0,54) | 0,48 (0,44–0,52) | 0,28 (0,25–0,47) | 0,27 (0,24–0,46) |

- In E1 dämpft TE das Kommando um 0,02. Ab E2 gilt Kommando = Vorhersage (Gate Ebene 4 erfüllt).
- Die Vorhersage liegt genau auf dem Niveau der Synth-Labels (Synth-Griffe 0,4–0,5), nicht auf dem
  Real-Griff, obwohl das Modell im Open Loop auf Real-Episoden ≈ 0,9–1,0 vorhersagt (O2).
- Die Sim-Szene sieht für das Modell also wie eine Synth-Episode aus, und es reproduziert den
  schwachen Synth-Griff.
- Plots pro Episode: `eval_results/experiments/<Lauf>/episode_logs/episode_XXX_hands.png`.
  Tabellen pro Episode: `hand_cmd_report.json`.

## 3. Arm-Zittern (J1)

| | Kommando-Jerk | Zustands-Jerk | Sprung an Chunk-Grenze | Sprung innerhalb |
|---|---|---|---|---|
| E1 | 4337 | 2821 | 0,092 rad | 0,019 rad |
| E2 | 4182 | 2728 | 0,084 rad | 0,018 rad |
| Demo-Replays | 463 | 376 | – | – |

- Tracking-Fehler 0,0075 rad: Der Arm folgt dem Kommando. Er ist nicht unterdämpft, das
  Dämpfungs-Replay (2d) ist nicht angezeigt.
- Ursache: Aufeinanderfolgende Chunks der Policy sind sich uneinig. TE 0,01 glättet nur teilweise.
- **E2r** (Horizon 4, Nachplanen alle 7 statt 13 Env-Schritte): Sprung an Chunk-Grenzen 0,030 statt
  0,084 rad, Kommando-Jerk 3378 statt 4182, Zustands-Jerk 2189 statt 2728. Das hilft gegen das
  Zittern, ändert aber nichts am Greifen. Für künftige Evals h4 verwenden.
- Plots und Tabellen: `eval_results/experiments/J1_arm_jitter/` (Werkzeug `cubestack_arm_jitter.py`).

## 4. Weitere Prüfungen

- **Startlayout (L1):** Hand–Würfel-Abstand beim Start 10–13 cm wie in den Real-Daten. Abweichungen:
  Real-Würfel liegen zufällig und näher am Band, Sim-Würfel fest in einer Reihe. Die Sim-Kamera sitzt
  höher und zeigt mehr. Kein alleiniger Grund für das Scheitern, aber eine Bildlücke zwischen Sim und
  Real.
- **Megamix-Plate-Tasks (D3):** Andere Kommando-Konvention. Arm-Lag 4–5 statt 2 Frames, Arm-MAE
  0,013–0,031 statt 0,006, eingefrorener Daumen0-Zustand in vier Tasks, Hand-Lücke > 0,1 rad in
  84–100 % der Frames. Empfehlung: für CubeStack ausschließen oder die Hand maskieren.
- **Orakel-Griff (O3):** v1 ungültig (schloss in Schritt 2–4 wegen veralteter Positionen, öffnete
  nie). O3v2 (kein Schließen vor Schritt 25, Wiederöffnen nach Fehlgriff) mit Run 0b: 0/10,
  `lift` 20 %; in 3/10 Episoden kommt die Hand nie < 5 cm an einen Würfel, 13 von 15 Schließvorgängen
  enden als Fehlgriff. Mit Run 0c: 0/10, `lift` 0 %. **Engpass ist die Armführung zum Würfel, nicht
  nur das Schließen der Hand.**
- **Gelenkgrenzen (L2):** Synth-Daten, Greifvorlage und Greifposen liegen innerhalb der Grenzen.
  Real-Daten überstrecken Zeige-/Mittelfinger0 bis 0,19 rad in 51–62 % der Frames
  (Kalibrier-Offset). Sim-Grenzen = URDF bis auf Daumen1 (Sim 0,127 rad weiter). Nichts geändert.

## 5. Metrik-Änderungen

- Alle Phasen zählen erst nach 0,5 s Settle. Die Würfelhöhe `z0` ist das Minimum im Settle-Fenster.
- `reach`/`contact` zählen nur für Hände, die sich > 3 cm von ihrer Position nach dem Settle bewegt
  haben.
- `grip_closed` = Daumen und Finger (Zeige/Mittel) in Kontakt mit demselben Würfel (Sim-Kontaktsensor)
  und Kommando-Schließgrad ≥ 0,7 für 15 Schritte (0,3 s). Kalibriert am Real-Griff (≈ 0,96). Die
  Kontaktsensoren sind physikneutral (R3c identisch zu R3b).
- `lift` = Würfel > 2 cm über `z0`, nächste Hand in Kontaktdistanz, Zustands-Schließgrad ≥ 0,36,
  Fingerspalt ≥ 0,02 rad, 10 Schritte.
- E1 und E2 liefen ohne Kontaktsensoren. `grip_closed` ist dort nur über den Kommando-Schließgrad
  bewertbar, der nie 0,7 erreicht. Das Ergebnis 0 % gilt also auch dort.

## 6. Schritt 3: Hand-Label-Varianten im Replay

16 Synth-Demos, Replay im Eval-Env mit 30 Hz. Physik A: Würfelreibung 3,0, 0,05 kg; Physik B:
Reibung 1,0, 0,1 kg. Erfolg = Demo-Ziel erreicht. Ein Wiederholungslauf (R5a_hold_A_rep) war
bitidentisch, Unterschiede von 1/16 sind trotzdem als Gleichstand zu werten.

| Variante | Physik A | Physik B | Bemerkung |
|---|---|---|---|
| R3: 50 Hz, Original-Labels | 10/16 | 9/16 | Referenz |
| R5c: 30 Hz, Hände linear | 9/16 | 11/16 | |
| **R5a: 30 Hz, Hände hold** | **11/16** (Wdh. identisch) | 8/16 | **Gewinner** |
| R5b: max. Schließen | 7/16 | – | |
| R6t: Greifvorlage + hold | 0/16 | 0/16 | Fingerspitzen schieben den Würfel weg: 13/48 Würfel angehoben (R5a: 44/48) |
| R6i: Intervall-Squeeze δ 0,5 | 0/16 | 3/16 | Gelber Würfel wird beim Loslassen mitgezogen |
| R6t / R6i δ 0,5 / δ 0,8, mit frühem Öffnen | 0/16 | – | Würfel kippt bzw. fällt; Schließgrad 0,79–0,84 |
| R6t ohne Vorlauf, frühes Öffnen | 0/16 | – | Lift 100 %, Schließgrad 0,87/0,91, Ablegen scheitert |
| Altes Squeeze (closure-Modus) | ungültig | ungültig | Gewicht ≈ 0 und Clipping aller Frames auf Soft-Limits |

- **Kein starker Griff übersteht den Replay** auf den alten Synth-Armbahnen. Die Bahnen sind für den
  schwachen Griff (≈ 0,45) gebaut; mit Real-Griff stoßen die Finger den Würfel an oder er bleibt
  beim Ablegen hängen.
- Datensatz v2hold (D4) = 16 Synth-Episoden mit hold-Resampling + 50 Real-Episoden, frische Stats.
  Replay aus den Datensatzdateien 11/16 (= Gewinner). Das Kriterium „Synth-Schließgrad beim Halten
  ≥ 0,8“ ist **nicht** erfüllt (bleibt ≈ 0,45).

## 7. Nachtplan: Run 0b, Run 0c, Skript-Experte, TE

### 7.1 Run 0b und Run 0c (Closed Loop E2-Konfiguration, 10 Episoden, Unitree-Pose)

| Lauf | Daten | Erfolg | echter Lift | Kommando-Schließgrad am Greifversuch (Median) | Abstand Hand–Würfel am Versuch | Orakel O3v2 |
|---|---|---|---|---|---|---|
| Co-Training Hand-Kommandos (Run 0, E2) | Cotrain 30 Hz | 0/10 | 20 % | 0,42 | – | – |
| Co-Training Hand-Hold (Run 0b) | v2hold (D4) | 0/10 | 50 % (Halten 0,12 s, 2,1 cm) | 0,37 | 6,5–7,5 cm | 0/10, Lift 20 % |
| Co-Training Hand-Hold Synth×3 (Run 0c) | v2hold, Synth ×3 (D5) | 0/10 | 20 % | 0,41 | 6,6–7,5 cm | 0/10, Lift 0 % |

- Demo-Replay beim Anheben: Abstand Hand–Würfel 4,9 cm. Das Modell bleibt rund 2 cm zu weit weg.
- Open Loop: Run 0c senkt die Arm-MSE auf Synth-Trajektorien von 0,0113 auf 0,0068 (real
  unverändert 0,0052), Greif-Timing ±0,3 s real 6/9 (Run 0b 5/9). Im Closed Loop ohne Wirkung.
- Regel 7: Schließgrad ≤ 0,6 nach Run 0b → Run 0c. Nach Run 0c wieder ≤ 0,6, aber das Maximum von
  zwei Trainingsläufen ist erreicht. Run 6 (1-D-Griff) entfällt, weil das Kommando niedrig und nicht
  gestreut ist (Streuung ≤ 0,006).
- **Fazit:** Solange die Synth-Labels selbst nur ≈ 0,45 schließen, lernt das Modell keinen starken
  Griff. Die Gewichtung der Synth-Episoden ändert daran nichts.

### 7.2 Skript-Experte (Schritt 6b.1)

`cubestack_scripted_grasp.py`: rechte Hand, roter Würfel, Würfel ±3 cm zufällig verschoben.
Vorgriff 8 cm über der Greifpose (1,5 s) → Absenken (0,6 s) → Schließen mit Real-Greifvorlage
(0,5 s) → Heben → 2 s Halten. Greifpose = Median der Handgelenkpose relativ zum Würfel aus den
Demo-Replays (FK). DLS-IK mit pinocchio auf 7 Armgelenken (statt Pink, gleiche Kinematik), Min-Jerk. Erfolg: Würfel am Ende
≥ 8 cm über der Starthöhe.

| Lauf | Variante | Physik | Erfolg | Bemerkung |
|---|---|---|---|---|
| X2_smoke | Heben 10 cm | A | 0/3 | Würfel stabil 5,7–6,5 cm gehalten, Schließgrad 0,9 |
| X2_expert_A | Heben 10 cm | A | 7/50 (14 %) | 40/50 halten ≥ 5 cm über 2 s, 10/50 rutschen sofort heraus |
| X2_expert_B | Heben 10 cm | B | 0/50 | Würfel hebt nie > 6 mm ab |
| X2d_off2 | Greifpose 2 cm tiefer | A | 5/20 (25 %) | Hubhöhe Median nur 4,5 cm |
| X2d_lift14 | Heben 14 cm | A | 16/20 (80 %) | Alle gehaltenen Würfel ≈ 10,5 cm hoch, 4/20 rutschen sofort heraus |
| X2d_off2_lift14 | 2 cm tiefer + Heben 14 cm | A | 8/20 (40 %) | 10/20 rutschen sofort heraus: tieferes Greifen verschlechtert den Halt |
| **X2d_lift14_A50** | **Heben 14 cm** | **A** | **47/50 (94 %)** | Hubhöhe Median 10,5 cm, 3/50 rutschen heraus |
| X2d_lift14_B | Heben 14 cm | B | 0/20 | Würfel hebt nie > 6 mm ab, Schließgrad 0,91 |

- Diagnose aus den Logs (FK): Beim Schließen steht das Handgelenk 1,9 cm über dem IK-Ziel (die
  Finger liegen auf), der Griff sitzt zu hoch. Beim Heben rutscht der Würfel ≈ 2,5 cm durch, dann
  hält er. Die Geometrie gehaltener und herausgerutschter Versuche unterscheidet sich nur um ≈ 5 mm:
  Der Griff ist knapp.
- Wiederholungen derselben Würfelpose sind nicht bitidentisch (GPU-Physik), einzelne Versuche
  kippen zwischen „gehalten“ und „herausgerutscht“.
- Mit 14 cm Hub (der Würfel rutscht ≈ 3,5 cm durch, Netto-Hub ≈ 10,5 cm) **erfüllt der Experte das
  Gate unter Physik A (94 %)**.
- **Unter Physik B nicht (0/50 bzw. 0/20).** Unter Physik B hält die Real-Greifvorlage den
  Würfel überhaupt nicht. Mit Reibung 1,0 braucht der Experte einen anderen Griff (tiefer, mehr
  Fingerkraft bzw. Squeeze über die Vorlage hinaus, oder Zwei-Finger-Pinch an den Seitenflächen).

### 7.3 TE-Tests (Schritt 9) – **nur Sim, nicht echtzeitfähig**

Run 0, E2-Konfiguration, TE nur auf den Armen. Inferenz Median 148–150 ms, p95 183–193 ms (L40S,
lokaler Server). Echtzeit bei 30 Hz und h2 bräuchte < 66 ms.

| Lauf | Nachplanen (Env-Schritte) | m | Überlappende Chunks (Mittel) | Kommando-Jerk | Sprung an Chunk-Grenze / innerhalb (rad) | Lift |
|---|---|---|---|---|---|---|
| E2 | 13 (h8) | 0,01 | 2,0 | 4182 | 0,084 / 0,018 | 20 % |
| E2r / E2r_timing | 7 (h4) | 0,01 | 3,7 | 3378 | 0,030 / – | 20 % |
| TE_h2_m001 | 3 (h2) | 0,01 | 8,6 | 2068 | 0,014 / 0,013 | 0 % |
| TE_h2_m01 | 3 (h2) | 0,1 | 8,6 | 2365 | 0,012 / 0,015 | 0 % |

- Häufiges Nachplanen halbiert den Kommando-Jerk, der Sprung an der Chunk-Grenze verschwindet
  (≈ Sprung innerhalb). m = 0,01 ist etwas glatter als 0,1.
- Auf das Greifen hat das keinen Einfluss (Kommando-Schließgrad 0,43–0,49, kein Lift).

## 8. Bewertung (a) Greifvorlage-Relabel vs. (b) Skript-Experte vs. (c) neue Teleop-Demos

| | Ergebnis heute Nacht | Bewertung |
|---|---|---|
| (a) Relabel der Synth-Hände | Jede starke Variante scheitert physikalisch im Replay (0/16), nur die schwache hold-Variante bleibt (11/16). Run 0b/0c damit ohne Griffgewinn | **Gescheitert.** Alte Armbahnen und starker Griff passen nicht zusammen |
| (b) Skript-Experte | Unter Physik A 94 % (Heben 14 cm, Gate erfüllt), unter Physik B 0 % | **Vielversprechend, aber nicht fertig.** Eigene Armbahnen lösen das Anfahr-Problem; der Griff muss für Reibung 1,0 robuster werden |
| (c) Neue Teleop-Demos | nicht getestet | Hoher Aufwand; Risiko derselben schwachen Hand-Kalibrierung |

## 9. Empfehlung für das nächste Training

1. **Kein weiteres Training auf den bestehenden Synth-Daten.** Run 0, 0b und 0c zeigen dasselbe
   Bild: Kommando-Schließgrad ≈ 0,4, Hand 2 cm zu weit vom Würfel.
2. **Skript-Experten fertigstellen** (Schritt 6b):
   - Griff für Physik B: Greifpose tiefer und weiter am Würfel, Schließen über die Real-Vorlage
     hinaus (Squeeze), ggf. Pinch an den Seitenflächen. Gate erneut ≥ 90 % unter A und B.
   - Erst danach Pick-and-Place (Ablegen, beide Hände). Für die linke Hand braucht die IK die
     Taille oder eine andere Greiforientierung (Offline-Test: 1,7–5 cm Restfehler).
3. Mit dem Experten neue Synth-Episoden erzeugen (Bahnen und Labels aus einer Hand, Griff ≥ 0,8),
   dann Run 0b-Konfiguration mit diesen Daten trainieren.
4. Für Evals h4 (Nachplanen alle 7 Env-Schritte) verwenden. h2 nur als Sim-Diagnose.
