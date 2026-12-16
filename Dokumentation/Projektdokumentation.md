# Projektdokumentation zum Masterprojekt VLA Finetuning mit Validierung in der Simulation

**Status:** Stand 16.12.2026 (Phase 8 ergänzt). Grundgerüst zur Ausarbeitung -- Inhalte sind vollständig, aber als Stichpunkte/Kurzprosa gehalten und noch nicht in finalem Berichtsstil ausformuliert.

## Inhaltsverzeichnis

1. Projekt Ziel
2. Vorgehen und Methodik
3. Umsetzung und Meilensteine
4. Ergebnisse
5. Lessons Learned
6. Appendix

---

## 1. Projekt Ziel

### 1.1 Aufgabe

- Unitree G1 Humanoid + Dex3-Dreifinger-Hand soll per Vision-Language-Action-Modell lernen, drei Würfel in fester Reihenfolge (rot → gelb → grün) zu stapeln.
- Zwei parallele Modell-Ansätze verglichen: UnifoLM-VLA (Qwen2.5-VL-Backbone) und NVIDIA GR00T N1.7.
- Die Policy soll aus Teleoperations-/Simulationsdaten lernen und anschließend in Isaac Lab sowohl geschlossen (closed-loop) als auch offen (open-loop) validiert werden.
- Identifikation und Analyse von Einflussparametern bei Training, Modellinferenz und Simulation (z.B. Aktionsrepräsentation, Aktuator-Dynamik, Action-Chunking).
- Entwicklung von Metriken zur Modellbewertung und Test dieser Metriken in der Simulation.
- **Ursprüngliche Projektidee:** zunächst das jeweilige vortrainierte Basismodell (ohne Finetuning) auf der Cube-Stacking-Aufgabe testen, anschließend ein Finetuning auf dem Zieldatensatz durchführen, und abschließend vortrainiertes Basismodell und finegetuntes Modell direkt miteinander vergleichen (siehe 2.3 zur tatsächlichen Umsetzung dieses Schritts).
- Langfristiges Ziel (**nicht Teil dieses Projekts**): ein deployment-fähiger Checkpoint für den realen Roboter (ONNX-/LEAPP-Export). Der Export selbst wurde nicht durchgeführt, da die Vorbedingung (ein erfolgreicher Closed-Loop-Griff in der Simulation) nicht erreicht wurde. Das Projekt ist mit diesem Ergebnis abgeschlossen; eine Fortführung ist nicht vorgesehen.

---

## 2. Vorgehen und Methodik

### 2.1 Simulationsumgebung

- Isaac Lab als Trainings-/Validierungsplattform, G1 + Dex3-Hand, sowohl Pink-IK- als auch direkte Joint-Space-Steuerung.
- Kamera-Fix, Szenenaufbau und Validierung von Würfelgröße, physikalischen Eigenschaften (Masse, Reibung, Kollisionsgeometrie) etc. gegen die reale Teleop-Referenz.
- Eigene Env-Varianten (`CubeStack`, `CubeStack_JointSpace`, `JointSpaceV2`) mit zunehmender visueller Annäherung an reale Teleop-Referenzfotos (Tischgeometrie, schwarze Hände, Hintergrund-Plane).

### 2.2 Datengrundlage

- Teleoperierte Aufnahmen (CloudXR/OpenXR-Handtracking) als eigene synthetische Datensätze.
- Öffentlicher realer Referenzdatensatz `unitreerobotics/G1_Dex3_BlockStacking_Dataset`.
- Spätere Erweiterung auf alle 13 öffentlichen `unitreerobotics/G1_Dex3_*`-Datensätze für ein Multitask-Finetuning ("Megamix") -- **war nicht Teil der ursprünglichen Aufgabenstellung**, sondern wurde zusätzlich als eigenständiger Test ergänzt, um zu prüfen, ob breiteres Multitask-Pretraining die Griff-Ausführung verbessert.
- Joint-Konventions-Abgleich zwischen Datensatz-, Env- und Zielmodell-Konvention wurde durchgehend empirisch verifiziert (gegen live laufende Objekte/Prozesse), nie nur angenommen -- mehrfach Grundlage für Fehlerkorrekturen im Projektverlauf.

### 2.3 Trainingsmethodik

- **Abweichung von der ursprünglichen Idee (Vortrainiert-vs-Finegetunt-Vergleich):** Ein direkter Zero-Shot-Test des unveränderten, nicht finegetunten Basismodells auf der Cube-Stacking-Aufgabe erwies sich für beide Modellfamilien als nicht sinnvoll durchführbar und wurde daher nicht wie ursprünglich geplant umgesetzt:
  - *UnifoLM-VLA:* Es existierte kein für G1/Dex3 vortrainierter Checkpoint. Die verfügbaren vortrainierten Checkpoints (`UnifoLM-VLA-Base`, `UnifoLM-VLA-Libero`) sind auf andere Roboter-Embodiments bzw. die LIBERO-Benchmark-Suite trainiert und damit für einen aussagekräftigen Zero-Shot-Vergleich auf dieser Aufgabe ungeeignet. Deshalb wurde stattdessen ein Finetuning "from scratch" (eingefrorenes VLM-Backbone, Action-Head komplett neu trainiert) als praktikable Baseline gewählt.
  - *GR00T N1.7:* Das Basismodell (`nvidia/GR00T-N1.7-3B`) ist zwar ein allgemeines Foundation-Modell, benötigt aber für ein neues Embodiment zwingend eine eigene Modality-Config/einen eigenen Action-Head -- ohne mindestens diese embodiment-spezifische Anpassung ist ein Zero-Shot-Test architektonisch nicht möglich.
  - Der geplante Vergleich wurde dadurch faktisch zu einem Vergleich verschiedener Finetuning-Strategien (from-scratch vs. volles Finetuning bei UnifoLM-VLA; verschiedene Datensatz-/Aktionsrepräsentations-Varianten bei GR00T) statt vortrainiert-vs-finegetunt.
- **UnifoLM-VLA:**
  - Action-Head-only-Finetuning ("from scratch", Backbone eingefroren), lokal trainiert.
  - Volles Finetuning (Backbone nicht eingefroren) auf KISSKI-HPC (4× A100 80GB), DeepSpeed ZeRO Stage 2, bf16, zwei Varianten:
    - **real-only** (`Unifolm-VLA_real`): nur `G1_Dex3_BlockStacking_Dataset`.
    - **Real+Synth-Mix** (`Unifolm-VLA_mix`): `data_mix` mit 3:1-Gewichtung (~75% real / ~25% synthetisch), globale Batch-Size 24 (6 pro Device × 4 GPUs), Lernrate 4e-5, 30.000 Schritte, Checkpoints alle 2.000 Schritte gespeichert (15 Zwischen-Checkpoints + `final_model`).
- **GR00T N1.7:**
  - Finetuning auf einzelnen CubeStack-Datensätzen in vier Varianten: synth/Co-Training × absolut/relativ, Batch-Size 8, Lernrate 1e-4, 3.000 (synth) bzw. 6.000 (Co-Training) Schritte.
  - Großes Multitask-Finetuning ("Megamix") über alle 13 verfügbaren `G1_Dex3_*`-Datensätze + eigene Daten (3.168 Episoden, 2,59 Mio. Frames), Batch-Size 8, Lernrate 1e-4, 324.000 Schritte (~38h), Checkpoints alle 4.000 Schritte (Rolling-Retention: letzte 5).
- **Aktionsrepräsentation (absolut vs. relativ)** wurde explizit für beide Modellfamilien bei GR00T getestet statt angenommen:
  - *Absolut:* einfacher zu interpretieren und zu debuggen, keine Drift durch fehlerhafte Zustandsschätzung, aber keine eingebaute Korrektur bei Abweichung von der Trainingsverteilung.
  - *Relativ* (Delta zum aktuellen Zustand): zeigte in Open-Loop-Tests durchgehend bessere Rekonstruktionsfehler (z.B. MSE 0,0066 vs. 0,0140 bei den CubeStack-only-Modellen), da die Policy auf den tatsächlich beobachteten Zustand reagiert statt auf eine feste absolute Zielvorgabe -- potenziell robuster gegenüber leicht abweichenden Startzuständen. Nachteil: setzt eine korrekte, unverrauschte Zustandsrückmeldung voraus, sonst können sich kleine Fehler pro Schritt aufsummieren.
  - In der Closed-Loop-Praxis zeigte sich in diesem Projekt **kein** messbarer Unterschied im Erfolg zwischen beiden Repräsentationen (siehe Kapitel 4).

### 2.4 Evaluationsmethodik

- **Open-Loop:** Rekonstruktionsfehler (MSE/MAE) der vorhergesagten Aktionen gegen Ground-Truth-Trajektorien aus dem Trainings-/Validierungsdatensatz.
- **Closed-Loop -- zwei Architekturen, chronologisch:**
  1. **Erster Ansatz (verworfen):** Asynchrone Shared-Memory-/DDS-Kopplung zwischen UnifoLM-VLA und der Simulation (`cubestack_jointspace_unifolm_vla_bridge.py` + `vla_dds_client.py`). Blieb reproduzierbar (sowohl mit `--device cpu` als auch `--device cuda`) bereits bei der Szeneninitialisierung mit unbegrenzt wachsendem Host-RAM (~90GB) hängen und wurde nie erfolgreich bis zum Ende durchlaufen -- daher verworfen zugunsten von Ansatz 2.
  2. **Tatsächlich verwendeter Ansatz:** Ein einzelner Prozess im Isaac-Lab-Container treibt gleichzeitig `env.step()` und die Eval-Schleife und spricht **synchron** (blockierend) mit einem separaten Inferenz-Server auf dem Host -- bei GR00T über eine eigene ZMQ-REQ/REP-Verbindung (`msgpack_numpy`), bei UnifoLM-VLA über einen FastAPI-HTTP-Server (`POST /act`, `json_numpy`). Pro Zyklus liefert eine Anfrage einen ganzen Action-Chunk (z.B. 16 Zeitschritte), der anschließend komplett open-loop ausgeführt wird, bevor der nächste Zustand abgefragt wird. Erfolgskriterium: alle drei Würfel korrekt gestapelt.
- **Systematische Stabilitäts-/Robustheits-Untersuchung** (nur mit dieser zweiten Architektur durchgeführt): Aktuator-Dämpfung, Action-Chunking-Horizont, Gelenk-Geschwindigkeitslimits, Action-Smoothing (exponentielle Glättung), Hand-Action-Multiplikator -- einzeln und in Kombination (Gittersuche) getestet.

---

## 3. Umsetzung und Meilensteine

### 3.1 Phase 1 -- Simulationsumgebung & Datenaufnahme

- Teleop-Env-Entwicklung und -Tuning, Aufnahme der Cube-Stacking-Demonstrationen.

### 3.2 Phase 2 -- UnifoLM-VLA Finetuning

- From-scratch Action-Head-Training lokal.
- Volles Finetuning auf KISSKI HPC (real-only und Real+Synth-Mix).

### 3.3 Phase 3 -- GR00T N1.7 Finetuning (CubeStack-only)

- Vier Varianten: synth/Co-Training × absolut/relativ.

### 3.4 Phase 4 -- Visuelle Fidelity & Closed-Loop-Infrastruktur

- Schwarze Hände, Szenengeometrie-Angleichung, Aufbau der ZMQ-/HTTP-Brücken zu beiden Modell-Servern (nach Verwerfen des DDS-Ansatzes, siehe 2.4).

### 3.5 Phase 5 -- GR00T Megamix (Multitask-Finetuning, Zusatztest)

- Konvertierung von 13 Datensätzen + eigenen Daten (3.168 Episoden), Behebung eines Chunking-Fehlers (Isaac-Lab-Konvention: max. 1.000 Episoden pro Chunk-Ordner), Neuberechnung der Normalisierungsstatistiken.
- 324.000 Trainingsschritte (~38h).

### 3.6 Phase 6 -- Stabilitäts-/Grasp-Untersuchung

- Stability-Sweep, Gittersuche, Entdeckung und Behebung des `velocity_limit_sim`-Bugs, Dämpfungsverhältnis-Analyse, Diagnose des Feedback-"Faust"-Effekts.
- Checkpoint-Vergleich bei `Unifolm-VLA_mix` (6 Trainingsstände: steps_2000 bis steps_30000).

### 3.7 Phase 7 -- Dokumentation & Veröffentlichung

- Modelle und Eval-Videos auf Hugging Face veröffentlicht, konsolidierte Dokumentation im GitHub-Repo.

### 3.8 Phase 8 -- Skript-Experte und Expert-Mix (Dezember 2026)

- Skriptbasierter IK-Experte in Isaac Lab erzeugt 541 erfolgreiche Demonstrationen (`synth_expert_v1`, HF `Fichtl00/Cube_Stacking_synth_expert_v1`), gemischt mit 50 echten BlockStacking-Episoden zu `lerobot_cubestack_x1` (591 Episoden).
- Eval-Fix: Die Closed-Loop-Evals setzten die Szene zwischen den Episoden nicht vollständig zurück (behoben 15.12.2026). Alle Closed-Loop-Ergebnisse davor sind ab Episode 2 verfälscht.
- Modelle (GR00T N1.7, absolute Actions, nur Kopfkamera): **Expert-Mix 30k → 90k → 150k** (Weitertraining in zwei Stufen, intern X1, X1c, X1c2) und **Expert-Mix Chunk-40** (Action-Chunk 40 statt 16, intern X1h40/X1h40c).
- Abgabemodell: **Expert-Mix 150k** (HF `Fichtl00/GR00T-N1.7-CubeStack-X1`, Repo-Root), Details in [`Training/experiments.md`](Training/experiments.md).

---

## 4. Ergebnisse

### 4.1 Quantitative Open-Loop-Ergebnisse

- GR00T Megamix: Ø MSE 0,0126 / MAE 0,0548 über 14 Aufgaben-Konfigurationen hinweg, Cube-Stack-Aufgabe selbst mit dem besten Wert im gesamten Vergleich (MSE 0,0045).
- UnifoLM-VLA_mix: finaler Trainings-`mse_score` 0,0010 -- der beste reine Trainingsmetrik-Wert im gesamten Projekt, bei keinem der beiden Modelle korrelierte dieser Wert jedoch mit Closed-Loop-Erfolg (siehe 4.2 und 5.2).

### 4.2 Closed-Loop-Ergebnis

- **Expert-Mix 150k: 5/10 erfolgreiche Stapel-Episoden** (Physik B, Würfel-Streuung `wide`, 40 s, Szenen-Reset zwischen den Episoden). Expert-Mix Chunk-40 30k: 3/10. Expert-Mix 90k: 1/10. Bei 10 Episoden je Checkpoint sind die Unterschiede statistisch unsicher.
- Phasen 2–6 (vor dem Skript-Experten und vor dem Eval-Fix): **0 erfolgreiche Stapel-Episoden über alle ca. 46 getesteten Modell-/Settings-Kombinationen hinweg** (beide Modellfamilien, alle Checkpoints, alle Stabilitäts-/Gittersuche-Konfigurationen).
- Konsistentes Fehlerbild über das gesamte Projekt: Das Reach-Verhalten (Hand bewegt sich zielgerichtet zum richtigen Würfel) ist durchgehend plausibel; die eigentliche Greif-Ausführung scheitert -- je nach Konfiguration bleibt die Hand zu offen, schließt sich zu einer kompletten Faust, oder der Würfel wird beim Kontakt weggestoßen statt gehalten.

### 4.3 Technische Einzelfunde

- `ImplicitActuatorCfg.velocity_limit` wird von Isaac Lab für implizite Aktuatoren stillschweigend ignoriert -- nur `velocity_limit_sim` wirkt tatsächlich in der Simulation. **Hinweis:** Dieser Fund war zwar real und wurde korrigiert, erklärte aber **nicht** das in späteren UnifoLM-VLA_mix-Videos beobachtete Symptom einer zu hohen "Flughöhe" der Hand über dem Tisch -- dieses Problem besteht unabhängig davon fort und ist weiterhin ungeklärt.
- Gemeinsames Skalieren von Aktuator-Stiffness und -Damping um denselben Faktor verändert das Dämpfungsverhältnis (ζ), nicht nur die gefühlte "Weichheit" der Bewegung -- ein System kann dabei relativ stärker unterdämpft werden, auch wenn beide Einzelwerte sinken.
- Ein fixer Hand-Action-Multiplikator erzeugt einen Rückkopplungseffekt (zunehmendes Schließen über mehrere Chunks hinweg bis zur kompletten Faust) statt einer stabilen Korrektur des "zu offen"-Problems.

---

## 5. Lessons Learned

### 5.1 Methodische Erkenntnisse

- Joint-Konventionen/Koordinatensysteme nie annehmen, sondern immer empirisch gegen live laufende Objekte/Prozesse verifizieren.
- Parameter, die "offensichtlich wirken sollten" (z.B. `velocity_limit`), auf tatsächliche Wirksamkeit im Quellcode prüfen, statt der Dokumentation/Intuition zu vertrauen.
- Erfolg/Episodenlänge als alleinige Metrik reicht nicht aus, um feine Verhaltensunterschiede (Ruckeln, Stabilität) zu erfassen -- quantitative Trajektorien-Metriken (z.B. Gelenkgeschwindigkeit, Jerk) wären nötig gewesen, wurden aber nicht mehr umgesetzt.

### 5.2 Technische Erkenntnisse

- Trainingsmetrik (Loss/MSE) korreliert nicht zwangsläufig mit Closed-Loop-Erfolg -- in diesem Projekt bei keinem der beiden Modelle.
- Naive Verstärkung einzelner Aktionsdimensionen (Hand-Multiplikator) kann Rückkopplungseffekte erzeugen statt das zugrunde liegende Problem zu lösen.
- Datenpipeline-Robustheit (Retry/Resume bei Rate-Limits, transienten Netzwerkfehlern) ist bei großen Multi-Datensatz-Konvertierungen unverzichtbar.

### 5.3 Prozess-/Projektmanagement-Erkenntnisse

- Schrittweise Validierung (z.B. ein kurzer 1h-Testlauf vor einem Volltraining) spart Zeit bei Pipeline-Fehlern.
- Kuratierte Teilmengen (Videos, Checkpoints) statt Vollumfang sind für praktikable Repository-/Speichergrößen nötig; der volle Umfang gehört in ein separates, dafür geeignetes Speichersystem (Hugging Face Hub).
- Offene Fragen klar als "nicht getestet" markieren, statt einen impliziten Abschluss zu suggerieren.

---

## 6. Appendix

### 6.1 Modelle (Hugging Face)

- Liste aller veröffentlichten Checkpoints mit Links (GR00T N1.7 × 6, UnifoLM-VLA × 2). Neu: [`Fichtl00/GR00T-N1.7-CubeStack-X1`](https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-X1) mit dem Abgabemodell Expert-Mix 150k im Root und allen Expert-Mix-Checkpoints unter `checkpoints/`.

### 6.2 Datensätze

- Eigene synthetische Datensätze, verwendete reale/öffentliche Datensätze: Übersicht in [`../Data/README.md`](../Data/README.md).

### 6.3 Code-Repository

- GitHub `Fichtl00/Masterprojekt_G1_CubeStack`, Repo-Struktur, Env-Configs, Eval-Scripts.

**Übersicht aller verwendeten Repositories/Frameworks/Artefakte:**
(als Bild: [`repo_uebersicht.png`](Training/repo_uebersicht.png) / [`repo_uebersicht.svg`](Training/repo_uebersicht.svg))

```mermaid
flowchart TB
    subgraph EXT["Externe Basis-Frameworks (nicht selbst erstellt)"]
        IsaacLab["isaac-sim/IsaacLab<br/>(Simulationsplattform)"]
        GR00T["NVIDIA Isaac-GR00T<br/>(Finetuning-/Eval-Code GR00T N1.7)"]
        UnifolmVLA["unitreerobotics/UnifoLM-VLA<br/>(Trainings-/Eval-Code)"]
        GR00TBase["nvidia/GR00T-N1.7-3B<br/>(Basismodell, HF)"]
        VLMBase["unitreerobotics/UnifoLM-VLM-Base<br/>(Qwen2.5-VL-Backbone, HF)"]
    end

    subgraph DATA["Verwendete externe Datensätze (HF)"]
        RealDS["unitreerobotics/G1_Dex3_BlockStacking_Dataset"]
        MegamixDS["12 weitere unitreerobotics/G1_Dex3_*-Datensätze<br/>(nur für Megamix-Zusatztest)"]
    end

    subgraph OWN["Eigenes Projekt-Repo"]
        MainRepo["GitHub: Fichtl00/Masterprojekt_G1_CubeStack<br/>(Env-Configs, Eval-Scripts, Dokumentation)"]
    end

    subgraph PUB["Eigene veröffentlichte Artefakte (Hugging Face)"]
        SynthDS["Fichtl00/Cube_Stacking_synth*<br/>(eigene Teleop-/Sim-Datensätze)"]
        GR00TModels["Fichtl00/GR00T-N1.7-CubeStack-*<br/>(5 Checkpoints: synth-abs/-rel,<br/>cotrain-abs/-rel, megamix)"]
        UnifolmModels["Fichtl00/Unifolm-VLA_real,<br/>Fichtl00/Unifolm-VLA_mix"]
        EvalVideos["Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos<br/>(voller Eval-Video-Korpus)"]
    end

    IsaacLab --> MainRepo
    GR00T --> MainRepo
    UnifolmVLA --> MainRepo
    GR00TBase -. Basis fuer Finetuning .-> GR00TModels
    VLMBase -. Basis fuer Finetuning .-> UnifolmModels
    RealDS --> MainRepo
    MegamixDS --> MainRepo
    SynthDS --> MainRepo
    MainRepo --> GR00TModels
    MainRepo --> UnifolmModels
    MainRepo --> EvalVideos
    MainRepo --> SynthDS
```

### 6.4 Vollständige Eval-Video-Sammlung

- Hugging-Face-Dataset mit allen Episoden/Konfigurationen.

### 6.5 Identifizierte, nicht mehr umgesetzte Verbesserungsansätze

- Im Projektverlauf recherchierte, aber nicht mehr umgesetzte Ansätze zur Verbesserung der Griff-Ausführung (midpoint-relative Skalierung, diskrete Griff-Zustände, kontakt-getriggertes Schließen). Das Projekt wurde ohne deren Umsetzung abgeschlossen; eine Fortführung ist nicht vorgesehen.
