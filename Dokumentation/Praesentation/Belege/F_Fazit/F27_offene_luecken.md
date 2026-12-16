# 27. Offene Lücken: Fragen, die nur das Team beantworten kann

Stand: 15.12.2026, 23:50. Für jede Lücke: was die Doku sagt (mit Pfad), was belegt ist, und eine Frage an das Team.
Pfade relativ zu `Masterprojekt_G1_CubeStack/`, sofern nicht absolut; `scratchpad/` =
`$WORK_LOGS/` (Sicherung der Arbeitslogs, nicht im Repo).

## 1. Warum ab Multitask-Megamix absolute Aktionen?

**Was die Doku sagt**
- Multitask-Megamix: „`left_arm`, `right_arm`, `left_hand`, `right_hand`, alle `ActionRepresentation.ABSOLUTE`“, ohne Begründung
  (`Dokumentation/Training/groot_n17_megamix_finetuning.md` §2).
- Der Vergleich davor (15.09.) testete beides: Open-Loop-MSE synth-abs 0,0140 gegen synth-rel 0,0066, Closed Loop
  beide 0/5 (`Dokumentation/Training/gesamt_validierung.md` §1.1, Tabelle).
- Alle späteren Läufe (Synth-abs Hand-Kommandos, die drei Co-Training-Läufe, Expert-Mix 30k (X1), Expert-Mix bis 90k (X1c), Expert-Mix Chunk-40 (X1h40)) nutzen `examples/CubeStack/cubestack_config_abs.py` bzw.
  `…_abs_h40.py` (`scratchpad/chain_x1c_h40.sh`; `Dokumentation/Praesentation/trainingsmethodik_belege.md` §4).
- `trainingsmethodik_belege.md` §5 und §7: „Grund für absolut nicht dokumentiert“; NVIDIA empfiehlt relativ.

**Belegt:** dass ab Multitask-Megamix nur noch absolut trainiert wurde. **Nicht dokumentiert:** warum. Die Closed-Loop-Tests
vom 15.09. liefen mit fehlerhaftem Reset und alten Hand-Labels (E21, E22), sie entscheiden die Frage also nicht.

**Frage an das Team:** „Warum habt ihr ab dem Megamix-Lauf nur noch absolute Aktionen genutzt, obwohl die relative
Variante im Open Loop besser war (0,0066 gegen 0,0140)? War das eine bewusste Entscheidung (z. B. Megamix-Daten,
Vergleichbarkeit, Deployment am Roboter) oder Übernahme der Voreinstellung?“

**Antwort Team (16.12.2026):** Beim Start des Megamix-Finetunings war es spät; eigentlich sollte relativ trainiert werden (für robuster gehalten). Beobachtung des Teams: Bei relativen Aktionen rollt sich der Roboter bei Out-of-Distribution-Zuständen in Extrempositionen. Seitdem absolut.

## 2. Warum Batch Size 8?

**Was die Doku sagt**
- „Batch-Size 8“ für alle GR00T-Läufe, ohne Begründung (`Dokumentation/Projektdokumentation.md` §2.3; `groot_n17_megamix_finetuning.md` §2; `GLOBAL_BATCH_SIZE=8` in `scratchpad/chain_x1c_h40.sh`).
- `trainingsmethodik_belege.md` §4: „eigene Wahl; Standard 64, Hardware-Empfehlung für eine GPU 32“.
- Speicherprobleme sind nur für UnifoLM dokumentiert (OOM bei Batch 8 und 2 beim vollen Finetuning,
  `Dokumentation/Training/unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md` §5.2), nicht für GR00T.

**Nicht dokumentiert:** Grund, und ob größere Batches auf der L40S getestet wurden.

**Frage an das Team:** „Warum Batch Size 8 bei GR00T? Gab es ein Speicherlimit auf der L40S (46 GB), wurde 16/32
ausprobiert, oder ist 8 aus einem früheren Projekt bzw. Beispiel übernommen?“

**Antwort Team (16.12.2026):** Batch Size 8 entspricht der Empfehlung für das Training auf einer L40S. **Prüfung (16.12.2026, 03:40):** Die Empfehlung ist **nicht belegt**. NVIDIA nennt für 1× L40/H100/A100 (40–80 GB) eine globale Batch Size von 32 (`Isaac-GR00T/getting_started/hardware_recommendation.md` Z. 45–47) und gibt für das Default-Finetuning unter ~35 GB VRAM an (Z. 53). Alle 13 GR00T-Läufe nutzen von Anfang an `GLOBAL_BATCH_SIZE=8` (`finetune_*.log`); ein Versuch mit größerer Batch oder ein OOM ist nirgends protokolliert. **Messung:** Expert-Mix Chunk-40 (Batch 8) belegt 39,0 GB der 46 GB der L40S (`nvidia-smi`, 16.12. 03:40), also mehr als NVIDIAs ~35 GB. Wahrscheinliche Ursache: `launch_finetune.py` Z. 88/91 lädt fp32 statt bf16 (`load_bf16=False`, `backbone_trainable_params_fp32=True`). Batch 32 passt daher vermutlich nicht direkt in den Speicher; sie wäre über `--gradient_accumulation_steps 4` erreichbar gewesen (`finetune_config.py` Z. 111). **Vorschlag für die Folie:** „Batch Size 8: konservativ gewählt für eine einzelne L40S (46 GB; gemessen 39 GB belegt). NVIDIA empfiehlt 32; mit Gradient Accumulation wäre das möglich gewesen und ist ein offener Punkt.“

## 3. Warum diese 50 Real-Episoden?

**Belegt (für diesen Beleg nachgeprüft):** Die 50 Real-Episoden sind die **BlockStacking-Episoden 0–49**.
`lerobot_cubestack_x1` Ep. 541–590 = `lerobot_groot_megamix` Ep. 16–65, `observation.state` bitgleich in 50/50
Episoden, Frame-Zahlen gleich wie `G1_Dex3_BlockStacking_Dataset_v21` Ep. 0–49 in 50/50 Episoden (Prüfung mit
`pandas`, Datensätze unter `<DATA_ROOT>/`). Dieselben 50 stecken in cotrain (Sept.), Co-Training-Läufe (Hand-Kommandos, Hand-Hold, Hand-Hold Synth×3)
und X1/X1c.

**Was die Doku sagt**
- HF-Model-Card cotrain-abs: „50 real-robot episodes (subset of `unitreerobotics/G1_Dex3_BlockStacking_Dataset`)“
  (`Dokumentation/Praesentation/Belege/C_Training/_quellen_hf/cotrain-abs/README.md`).
- Run Expert-Mix 30k: „50 reale BlockStacking-Episoden (validity-gefiltert, alle 50 gültig)“ (`Dokumentation/Training/status.md`,
  14.12. Nachmittag); die Validity-Prüfung kam erst danach, sie war nicht der Auswahlgrund.
- `trainingsmethodik_belege.md` §3: „Auswahl aus 301, Grund nicht dokumentiert“.

**Nicht dokumentiert:** warum 50 und warum die ersten 50 (statt Zufallsauswahl oder aller 301).

**Frage an das Team:** „Die 50 Real-Episoden sind genau die ersten 50 des Unitree-Datensatzes. War das eine bewusste
Auswahl (z. B. Qualität, Trainingszeit, Verhältnis zu den 16 Demos) oder einfach die ersten 50? Wurden mehr Real-Episoden
erwogen?“

**Antwort Team (16.12.2026):** Realdaten im Training wegen der potentiellen Transfermöglichkeit auf den realen Roboter. Warum genau die ersten 50 Episoden gewählt wurden, bleibt offen.

## 4. Warum der Megamix-Lauf?

**Was die Doku sagt (teilweise dokumentiert)**
- „Spätere Erweiterung auf alle 13 öffentlichen `unitreerobotics/G1_Dex3_*`-Datensätze … war nicht Teil der
  ursprünglichen Aufgabenstellung, sondern wurde zusätzlich als eigenständiger Test ergänzt, um zu prüfen, ob breiteres
  Multitask-Pretraining die Griff-Ausführung verbessert.“ (`Dokumentation/Projektdokumentation.md` §2.2, Zeile 42)
- `trainingsmethodik_belege.md` §2, Nr. 5: „Zu wenig Daten; Multitask als Zusatztest (Grund nicht ausführlich dokumentiert)“.
- Ein ~1-h-Testlauf `megamix_val1h` ging am 09.10. voraus (`<GROOT_OUTPUTS>/finetune_megamix_val1h.log`),
  Zweck nicht dokumentiert.

**Nicht dokumentiert:** wer es entschieden hat, warum 1 Epoche (324.000 Schritte, 38 h) und warum die Plate-Tasks mit
anderer Kommando-Konvention (`experiments.md` D3) nicht ausgeschlossen wurden.

**Frage an das Team:** „Was war der Auslöser für den Megamix-Lauf im Oktober: mehr Daten allgemein, Hoffnung auf
bessere Griffe durch andere Greifaufgaben, oder Interesse am Multitask-Vergleich? Warum eine volle Epoche, und war der
Lauf `megamix_val1h` ein Lauf-/Speichertest?“

## Weitere Lücken aus den Belegen E und F

| Lücke | Stand | Frage an das Team |
|---|---|---|
| Datum und Aufwand der Teleop-Aufnahmen (16 Demos) | nicht dokumentiert (F25; HDF5 lokal nicht mehr vorhanden) | „Wann und in wie vielen Sitzungen habt ihr batch01/batch02 aufgenommen?“ |
| November 2026 | **Antwort Team (16.12.2026): kurze Projektpause wegen viel Arbeit.** Keine Einträge in Doku, git, Logs | „Gab es im November Arbeit am Projekt, die nicht im Repo steht?“ |
| Hand-Labels im UnifoLM-mix-Synth-Anteil | nicht dokumentiert, ob `state[t+1]` (E22) | „Mit welchem Skript/Stand wurde `Fichtl00/Cube_Stacking_synth_jointspace` erzeugt?“ |
| Verhältnis 3:1 bei UnifoLM mix | Voreinstellung `COTRAIN_MIX_RATIO=0.25`, Grund nicht dokumentiert (`trainingsmethodik_belege.md` §3) | „Warum 3:1?“ |
| GPU-Zeit für Evals, Replays, Experten-Aufnahme | nicht dokumentiert (nur Episodenlaufzeit ≥ 12,2 h, F24) | – (nur Schätzung möglich) |
| KISSKI-Testläufe | Laufzeit nicht dokumentiert (Commit 06.09.) | „Wie viele GPU-Stunden haben die KISSKI-Testläufe gekostet?“ |
| Methode der Reset-Zahlen „0,16–0,59 rad, 1,37 rad“ | nicht nachrechenbar, ersetzt durch E21 | – |
