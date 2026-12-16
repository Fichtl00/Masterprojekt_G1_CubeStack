# Trainingsmethodik mit Belegen (Vorlage für die Präsentation)

Stand: 15.12.2026, 23 Uhr. Die Evals von Expert-Mix 70k–90k (X1c ckpt-40000 bis -60000) und der Lauf Expert-Mix Chunk-40 (X1h40) stehen noch aus.

So ist dieses Dokument zu lesen:
- **Parameter** stammen aus den gespeicherten Trainingskonfigurationen (`experiment_cfg/conf.yaml`, `trainer_state.json`), nicht aus der Doku.
- **Dokumentiert** heißt: Der Grund steht in unserer Doku oder im Arbeitsverlauf.
- **Nicht dokumentiert** heißt: Es gibt keinen schriftlichen Grund. Das bitte auch so sagen.
- **Literatur** stützt unsere Entscheidungen meist nachträglich. Auf der Folie deshalb „im Einklang mit“ schreiben, nicht „auf Basis von“. Ausnahmen sind in Abschnitt 5 markiert.

## 1. Vor dem Vortrag korrigieren

1. **„Bisher kein Stapel“ stimmt nur noch eingeschränkt.** Expert-Mix 60k (X1c ckpt-30000) erfüllte in 1 von 10 Episoden das Erfolgskriterium (Episode 4, 21,7 s).
   - Gelb lag stabil und losgelassen auf Rot. Das ist der erste belegte Zweierstapel nach korrigiertem Reset.
   - Grün war beim Auslösen noch in der Hand, rund 1 cm über der Ablage. Das Kriterium prüft nur Lage und Höhe (±1 cm), nicht das Loslassen.
   - Formulierung: „Erfolgskriterium erstmals erfüllt (1/10), Ablegen des dritten Würfels noch nicht nachgewiesen.“
2. **Der Reset war bis zum 15.12. fehlerhaft.** Ab Episode 2 startete der Arm nicht in der Startpose, sondern nahe der Endpose der vorigen Episode.
   - Nachgemessen in den Logs der drei Co-Training-Läufe (Run 0, 0b, 0c): 0,16–0,59 rad Abweichung, bei X1_short bis 1,37 rad.
   - Für die Evals bis Oktober gibt es keine solchen Logs. Sie nutzen denselben Reset-Aufruf, sind also wahrscheinlich ebenfalls betroffen.
   - Folge: „0 von 222“ ist das gemessene Ergebnis, aber kein sauberer Modellvergleich. Sauber sind X1_short2, X1_s20 und Expert-Mix bis 90k.
3. **222 Episoden, nicht 215.** Nachgezählt: 46 Ergebnisdateien mit 227 Episoden. Zwei Dateien sind identisch (UnifoLM mix, `final` und Default-Test), bleiben 222: **GR00T 170, UnifoLM 52**. Stand ist Oktober; die Läufe ab 13.12. kommen hinzu.
4. **Loss-Werte nicht mischen.** In der Doku stehen zwei Größen nebeneinander: der Mittelwert über das ganze Training (Multitask-Megamix 0,0532, Expert-Mix 30k (X1) 0,070) und der letzte Wert (Co-Training Hand-Kommandos 0,0771). Die Tabelle unten nutzt einheitlich das Mittel der letzten 10 Log-Einträge.
5. **„Würfel in 50 % der Episoden gehoben“ (Co-Training Hand-Hold (Run 0b))** nur mit Zusatz: Hubhöhe im Median 2,1 cm, Haltedauer 0,12 s, Läufe mit fehlerhaftem Reset.
6. **UnifoLM-Lernrate:** 4e-5 ist nur der Basiswert. In der Konfiguration von UnifoLM real steht 1e-5 für das VLM und 1e-4 für den Action-Head.

## 2. Wann haben wir warum weitertrainiert?

| Nr. | Datum | Lauf | Auslöser | Änderung | Ergebnis |
|---|---|---|---|---|---|
| 1 | Aug. | UnifoLM, nur Action-Head | Volles Finetuning passt nicht auf eine L40S (46 GB) | VLM eingefroren | 0/2 |
| 2 | Sept. | UnifoLM real | Das eingefrorene VLM kennt die Sim-Bilder nicht; HPC verfügbar | Volles Finetuning, 4× A100 | 0/20 (4 Szenenvarianten) |
| 3 | Sept. | UnifoLM mix | Lücke zwischen realen und simulierten Bildern | 16 Teleop-Demos dazu, real : synth 3:1 | 0/30 (6 Checkpoints) |
| 4 | 15.09. | GR00T synth und cotrain, je absolut und relativ | Zweite Modellfamilie; Aktionsformat gezielt testen | 2 × 2 Varianten | je 0/5 im ersten Test |
| 5 | 09.–11.10. | GR00T Multitask-Megamix | Zu wenig Daten; Multitask als Zusatztest (Grund nicht ausführlich dokumentiert) | 13 Unitree-Datensätze + 16 Demos | 0 Erfolge, Open Loop auf CubeStack am besten (MSE 0,0045) |
| 6 | 13.12. | Synth-abs Hand-Kommandos (S1) und Co-Training Hand-Kommandos | Replay der eigenen Labels schafft **0/16**, mit kommandierten Handzielen **10/16** | Hand-Labels korrigiert, alles auf 30 Hz, Statistik neu | S1 0/5, Co-Training Hand-Kommandos 0/10 |
| 7 | 14.12. | Co-Training Hand-Hold | Kommando schließt die Hand nur zu 0,4–0,5 (real 0,96) | Hand-Labels gehalten statt interpoliert | 0/10 |
| 8 | 14.12. | Co-Training Hand-Hold Synth×3 (Run 0c) | Vorab festgelegte Regel: Schließgrad ≤ 0,6 → Synth-Anteil erhöhen | Synth-Episoden ×3 | 0/10, Schließgrad bleibt bei 0,41 |
| 9 | 15.12. | Expert-Mix 30k | Schwacher Griff steckt in den Demos selbst; mehr Gewicht hilft nicht | 541 Experten-Episoden statt der Teleop-Demos | 0/3 (Reset korrekt), Lift in 3/3 |
| 10 | 15.12. | Expert-Mix bis 90k | Loss fiel bis zum Schluss, erst 0,7 Epochen gesehen | +60.000 Schritte, neuer Warmup | 40k: 0/10, 50k: 0/10, **60k: 1/10** |
| 11 | geplant | Expert-Mix Chunk-40 | Arm verharrt vor dem Würfel | Action-Chunk 40 statt 16, neu ab Basis | offen |

**Nur Expert-Mix bis 90k ist ein echtes Weitertrainieren.** Alle anderen Läufe starten neu vom Basismodell, mit geänderten Daten. Die Lernrate von Expert-Mix 30k war am Ende auf 0 abgeklungen, deshalb beginnt Expert-Mix bis 90k mit einem neuen Warmup.

Belege: `Dokumentation/Training/` mit `experiments.md` (R1–R3, T0–T2, D1–D5), `status.md`, `sft_v3_zusammenfassung.md`, `gesamt_validierung.md` und `unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md` (Abschnitte 5.2 und 8.4).

### Verlauf von Expert-Mix bis 90k

Physik B, breite Würfelstreuung, 40 s, 10 Episoden je Checkpoint, korrekter Reset.

| Checkpoint | Schritte gesamt | Lift | Gelb auf Rot | Kriterium erfüllt | Arm-Jerk (Spanne) |
|---|---|---|---|---|---|
| 10k | 40k | 0/10 | 0/10 | 0/10 | 976–1059 |
| 20k | 50k | 2/10 | 0/10 | 0/10 | 743–911 |
| 30k | 60k | 3/10 | 1/10 | 1/10 | 613–879 |
| 40k–60k | 70k–90k | offen | offen | offen | offen |

- Die Tendenz steigt, aber 10 Episoden sind wenig: Bei 1/10 reicht das 95-%-Intervall von 0,3 % bis 45 %.
- Expert-Mix 30k selbst lief in Physik B nur 6 Episoden, 0 Erfolge, dann abgebrochen. Ein direkter Vergleich Expert-Mix 30k gegen Expert-Mix bis 90k fehlt.

## 3. Mix-Varianten

| Datensatz | Real | Synthetisch | Episoden | Frames | Synth-Anteil (Frames) |
|---|---|---|---|---|---|
| GR00T synth | – | 16 Teleop | 16 | 5.325 | 100 % |
| GR00T cotrain (alt) | 50 | 16 Teleop | 66 | 54.629 | 10 % |
| UnifoLM mix | 301 | 16 Teleop | 317 | – | 25 % (gewichtetes Sampling) |
| Multitask-Megamix | 3.152 | 16 Teleop | 3.168 | 2.592.840 | 0,2 % |
| Co-Training Hand-Kommandos und 0b | 50 | 16 Teleop, korrigiert | 66 | 52.499 | 6 % |
| Co-Training Hand-Hold Synth×3 | 50 | 16 × 3 | 98 | 58.889 | 16 % |
| Expert-Mix 30k, Expert-Mix bis 90k, Expert-Mix Chunk-40 | 50 | 541 Experte | 591 | 334.633 | 85 % |

**Warum diese Verhältnisse?**
- **3:1 (UnifoLM):** Voreinstellung in unserem Startskript (`COTRAIN_MIX_RATIO=0.25`). Ein Grund ist nicht dokumentiert, andere Werte wurden nicht getestet.
- **50 reale Episoden:** Auswahl aus 301, Grund nicht dokumentiert.
- **×3 (Co-Training Hand-Hold Synth×3):** Auslöser war die Regel oben, der Faktor selbst ist eine eigene Wahl.
- **85 : 15 (Expert-Mix 30k):** ergibt sich aus der Datenmenge, ohne Gewichtung.

## 4. Parameter

### GR00T N1.7

Bei allen Läufen gleich, per Vergleich der Konfigurationen geprüft:

| Parameter | Wert | Herkunft |
|---|---|---|
| Basis | `nvidia/GR00T-N1.7-3B` (Expert-Mix bis 90k: ab Expert-Mix 30k) | Wahl |
| Trainiert | Projektor und Diffusion-Action-Head | NVIDIA-Standard |
| Eingefroren | Sprachmodell und Bild-Encoder | NVIDIA-Standard |
| Lernrate | 1e-4, Cosine, 5 % Warmup | NVIDIA-Standard |
| Weight Decay / State Dropout | 1e-5 / 0,2 | 0,2 ist NVIDIA-Standard |
| Batch Size | **8** | eigene Wahl; Standard 64, Hardware-Empfehlung für eine GPU 32 |
| Action-Chunk | 16 (Expert-Mix Chunk-40: 40) | 16 ist laut NVIDIA-Leitfaden der Standard |
| Kamera | nur linke Kopfkamera | Wahl |
| Hardware | 1× L40S | – |

| Lauf | Schritte | Epochen | Aktionen | Loss am Ende | Laufzeit |
|---|---|---|---|---|---|
| synth-abs | 3.000 | 4,5 | absolut | 0,187 | 24 min |
| synth-rel | 3.000 | 4,5 | Arme relativ | 0,140 | 25 min |
| cotrain-abs | 6.000 | 0,9 | absolut | 0,072 | 45 min |
| cotrain-rel | 6.000 | 0,9 | Arme relativ | 0,078 | 45 min |
| Multitask-Megamix | 324.000 | 1,0 | absolut | 0,031 | 38,2 h |
| S1 | 3.000 | 7,5 | absolut | 0,316 | 22 min |
| Co-Training Hand-Kommandos | 6.000 | 0,9 | absolut | 0,064 | 45 min |
| Co-Training Hand-Hold | 6.000 | 0,9 | absolut | 0,065 | 45 min |
| Co-Training Hand-Hold Synth×3 | 6.000 | 0,8 | absolut | 0,068 | 46 min |
| Expert-Mix 30k | 30.000 | 0,7 | absolut | 0,023 | 3,5 h |
| Expert-Mix bis 90k | +60.000 | +1,4 | absolut | 0,014 | 6,9 h |

- Epochen = Schritte × 8 / Frames. Loss-Werte verschiedener Datensätze oder Aktionsformate sind nicht direkt vergleichbar.
- Bei Batch 8 hat Expert-Mix 30k 240.000 Frames gesehen. Das NVIDIA-Beispiel für den G1 nutzt 20.000 Schritte mit Batch 12, also ebenfalls 240.000. Dort geht es aber um einen einzelnen Apfel statt um drei Würfel, und der Bild-Encoder wird mittrainiert.

### UnifoLM-VLA

| | Nur Action-Head | real | mix |
|---|---|---|---|
| Daten | 301 real | 301 real | 301 real + 16 synthetisch |
| Trainiert | 599,6 Mio. Parameter (VLM eingefroren) | alles | alles |
| Schritte | 24.000 (Abbruch, Platte voll) | 30.000 | 30.000 |
| Batch Size | – | 24 (6 × 4 GPUs) | 24 |
| Lernrate | – | Basis 4e-5, VLM 1e-5, Action-Head 1e-4 | Basis 4e-5 (Model Card) |
| Action-Chunk | 16 | 16 | 16 |
| Hardware | 1× L40S | 4× A100 | 4× A100 |

Belege: `config.yaml` von `Fichtl00/Unifolm-VLA_real`, Model Card von `Fichtl00/Unifolm-VLA_mix`, `Training/Kisski_Submit/`.

## 5. Entscheidungen und Literatur

Zitate am Volltext geprüft, außer wo anders angegeben.

| Entscheidung | Was die Literatur sagt | Passt das zu uns? |
|---|---|---|
| **Real und Sim mischen** | Sim-Daten verbessern reale Aufgaben im Mittel um 38 % [1]. 90 % statt 50 % Erfolg mit 50 realen und 2000 Sim-Demos (nur Suchtreffer, vor dem Zitieren prüfen) [2]. | Nur teilweise: Beide Arbeiten testen am **realen** Roboter, wir in der Simulation. |
| **Viel mehr Sim- als Realdaten (Expert-Mix 30k)** | „ideally, orders of magnitude more than real-world data“ [1, V-E]. 1:1 ist nicht optimal, 99 % Sim war am besten, darüber fällt der Erfolg [1, V-D]. | Richtung passt (541 : 50). Stützt auch, warum 16 Demos zu wenig waren. |
| **Mix-Verhältnis** | Muss je Aufgabe abgestimmt werden [1, V-D]; Ergebnis ist empfindlich gegenüber dem Verhältnis [2, IV-C1]. | Lücke: Wir haben das Verhältnis nie systematisch variiert. |
| **Physik der Sim angleichen** | Physik-Abweichung schadet mehr als Bild-Abweichung [2, V-C]. | Stützt die Korrektur von Aktuatoren und Würfelphysik. |
| **Kommandierte statt erreichte Handziele** | Leader-Positionen als Aktion nehmen, weil die Kraft in der Differenz zum Follower steckt [3, IV-A]. | **Stärkster Beleg.** Genau unser Befund: 0/16 gegen 10/16 im Replay. |
| **Action-Chunking** | Erfolg steigt von 1 % (k = 1) auf 44 % (k = 100) [3, VI-A]. Ausführung von 8 Schritten meist optimal [4, 5.3]. | Wir sagen 16 voraus und führen 4–8 aus. |
| **Temporal Ensembling (m = 0,01)** | Formel wᵢ = exp(−m·i), Gewinn 3,3 % bei ACT [3]. | Aus ACT übernommen (dokumentiert). Bei uns weniger Jerk, kein Erfolg. |
| **Chunk 40 (Expert-Mix Chunk-40)** | G1-Anleitung von NVIDIA nutzt 40 [5]; der GR00T-Leitfaden empfiehlt mindestens 32, dort aber in Verbindung mit RTC [6]. | Literatur war der Anlass (dokumentiert). |
| **Absolut oder relativ** | NVIDIA empfiehlt relativ: konvergiert leichter [6]. UMI bevorzugt relative Trajektorien [7]. | **Spricht gegen uns:** Ab Multitask-Megamix nutzen wir absolut. Relativ hatte den kleineren Open-Loop-Fehler (0,0066 gegen 0,0140). Grund für absolut nicht dokumentiert. |
| **Rauschen in den Experten-Demos (DART)** | +62 % gegenüber Behavior Cloning; das Rauschen soll dem Fehler der Policy entsprechen [8]. | Methode übernommen. Unser Rauschen (0,01 rad) ist nicht an den Policy-Fehler angepasst. |
| **Backbone einfrieren** | GR00T N1 friert nur das Sprachmodell ein [9, 2.3]. Der Standard von N1.7 friert auch den Bild-Encoder ein [6]. | Standard übernommen. Für Sim-Bilder wäre ein trainierter Bild-Encoder einen Test wert. |
| **Checkpoint nach Erfolgsrate wählen** | Auswahl nach Validierungs-Loss oder letztem Checkpoint ist 10–100 % schlechter als der beste [10, 4.5]. | Bei Expert-Mix bis 90k umgesetzt. Unsere Daten zeigen dasselbe: guter Loss, 0 Erfolge. |
| **Neuer Warmup bei Expert-Mix bis 90k** | Neustarts der Lernrate verschlechtern das Ergebnis oft vorübergehend (nur Suchtreffer) [11]. | Passt zum Verlauf 0 → 2 → 3 Lifts, ist aber nicht bewiesen. |
| **Datenmenge** | Mindestens 100, besser 200+ Episoden je Aufgabe [6]. | Erklärt, warum 16 Episoden (S1) nicht reichen. |

### Quellen

1. Maddukuri et al., *Sim-and-Real Co-Training: A Simple Recipe for Vision-Based Robotic Manipulation*, RSS 2025, [arXiv:2503.24361](https://arxiv.org/abs/2503.24361)
2. Wei et al., *Empirical Analysis of Sim-and-Real Cotraining of Diffusion Policies for Planar Pushing from Pixels*, IROS 2025, [arXiv:2503.22634](https://arxiv.org/abs/2503.22634)
3. Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), 2023, [arXiv:2304.13705](https://arxiv.org/abs/2304.13705)
4. Chi et al., *Diffusion Policy*, 2023, [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)
5. NVIDIA, *GR00T E2E Reference Workflow: Fine-Tune GR00T*, [Webseite](https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/fine-tune-gr00t.html)
6. NVIDIA, *Isaac-GR00T* (Commit 3df8b38), [GitHub](https://github.com/NVIDIA/Isaac-GR00T): `getting_started/real_world_deployment.md` Abschnitt 4, `hardware_recommendation.md`, `gr00t/configs/finetune_config.py`
7. Chi et al., *Universal Manipulation Interface*, 2024, [arXiv:2402.10329](https://arxiv.org/abs/2402.10329) (nur Suchtreffer)
8. Laskey et al., *DART: Noise Injection for Robust Imitation Learning*, CoRL 2017, [arXiv:1703.09327](https://arxiv.org/abs/1703.09327) (nur Suchtreffer)
9. NVIDIA, *GR00T N1*, 2025, [arXiv:2503.14734](https://arxiv.org/abs/2503.14734)
10. Mandlekar et al., *What Matters in Learning from Offline Human Demonstrations for Robot Manipulation*, CoRL 2021, [arXiv:2108.03298](https://arxiv.org/abs/2108.03298)
11. Loshchilov und Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts*, ICLR 2017, [arXiv:1608.03983](https://arxiv.org/abs/1608.03983) (nur Suchtreffer)

## 6. Folientexte für den Block Training (Fabian)

### Folie A: Vorgehen – vom Befund zum nächsten Training

- Jeder neue Lauf beantwortet einen konkreten Befund aus der Evaluation
- Labels falsch (Replay 0/16) → Hand-Ziele korrigiert (10/16) → Co-Training Hand-Kommandos
- Griff zu schwach (0,4–0,5 statt 0,96) → Co-Training Hand-Hold und 0c → keine Besserung
- Ursache liegt in den Demos → 541 Experten-Episoden → Expert-Mix 30k
- Loss fällt noch nach 0,7 Epochen → 60.000 Schritte mehr → Expert-Mix bis 90k

*Notiz:* Nur Expert-Mix bis 90k trainiert einen vorhandenen Checkpoint weiter, alle anderen starten vom Basismodell. Quelle: `experiments.md`, `status.md`.

### Folie B: Datenmix

Tabelle aus Abschnitt 3, Spalten Real, Synthetisch, Synth-Anteil.

- Vom 16-Demo-Datensatz zu 85 % Experten-Daten
- Im Einklang mit Maddukuri et al. (2025): deutlich mehr Sim- als Realdaten
- Grenze: Verhältnis nicht systematisch variiert

*Notiz:* Die Literatur misst am realen Roboter, wir in der Simulation.

### Folie C: Trainingsparameter

| | GR00T N1.7 | UnifoLM-VLA |
|---|---|---|
| Trainiert | Projektor + Action-Head | gesamtes Modell |
| Lernrate | 1e-4 | 1e-5 (VLM) / 1e-4 (Action-Head) |
| Batch Size | 8 | 24 |
| Schritte | 3.000–324.000 | 30.000 |
| Action-Chunk | 16 | 16 |
| Hardware | 1× L40S | 4× A100 |

*Notiz:* GR00T-Werte sind NVIDIA-Standard, außer Batch Size (Standard 64). Die getrennten Lernraten von UnifoLM sind für den real-Lauf belegt.

### Folie D: Aktueller Stand Expert-Mix bis 90k

Tabelle aus Abschnitt 2 („Verlauf von Expert-Mix bis 90k“).

- Lift steigt mit der Trainingsdauer: 0 → 2 → 3 von 10
- Erfolgskriterium erstmals erfüllt (1/10), dritter Würfel dabei noch in der Hand
- Auswahl nach Erfolgsrate, nicht nach Loss (Mandlekar et al., 2021)

*Notiz:* Nur 10 Episoden je Checkpoint. Video: `X1c_30k_episode4_kriterium_erfuellt.mp4` in diesem Ordner.

## 7. Wahrscheinliche Nachfragen

- **Warum absolute Aktionen, obwohl NVIDIA relative empfiehlt?** Der frühe Test zeigte im Closed Loop keinen Unterschied, wahrscheinlich aber mit fehlerhaftem Reset. Danach blieb die Konfiguration gleich, damit die Läufe vergleichbar sind. Offener Punkt.
- **Warum Batch Size 8?** Eigene Wahl, kein dokumentierter Grund. NVIDIA empfiehlt so groß wie möglich.
- **Gibt es Overfitting?** Nicht messbar, es gibt keinen Validierungs-Split. Der Open-Loop-Fehler stammt aus Trainingsdaten.
- **Ist Expert-Mix bis 90k besser wegen der Daten oder der Schrittzahl?** Gegenüber Expert-Mix 30k änderte sich nur das Training. Expert-Mix 30k wurde in derselben Einstellung aber nur 6 Episoden lang getestet.
