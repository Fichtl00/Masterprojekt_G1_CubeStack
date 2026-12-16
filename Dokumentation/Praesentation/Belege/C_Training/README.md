# Belege C – Training (Punkte 9–13)

Stand: 15.12.2026, 23:50 Uhr.
- Für diese Belege gab es keine GPU-Läufe. Es wurden nur vorhandene Logs, Configs, Checkpoint-Header und Doku ausgewertet.
- Skript für alle Abbildungen und Tabellen: `Belege/_scripts/C_training_belege.py`. Aufruf mit `python (Conda-Env `unifolm-vla`)`.
- Stil: `belege_style.py`. Alle PNG haben 1500×780 Pixel, zu jeder Abbildung liegt eine CSV mit gleichem Namen daneben.
- `~` steht für das Home-Verzeichnis der Projekt-VM (extern, nicht im Repo).
- Unter `_quellen_hf/` liegen Kopien kleiner Metadaten von Hugging Face, abgerufen am 15.12.2026: `trainer_state.json`, `conf.yaml`, README und TensorBoard-Events.
  - Sie stammen von `Fichtl00/GR00T-N1.7-CubeStack-{synth-abs,synth-rel,cotrain-abs,cotrain-rel,megamix}`, `Fichtl00/Unifolm-VLA_real` und `Fichtl00/Unifolm-VLA_mix`.
  - Grund: Die lokalen Ordner `cubestack_abs`, `cubestack_rel`, `cubestack_cotrain_abs` und `cubestack_cotrain_rel` wurden heute gelöscht.

## 9. Run-Zeitstrahl August bis Dezember

Dateien: `C09_run_zeitstrahl.png`, `C09_run_zeitstrahl.csv`. Die CSV enthält je Lauf Start, Ende, Output, Schritte, Daten, Befund, Änderung, Ergebnis und Belegpfade.

**Antwort:** 15 Trainingsläufe (12 GR00T, 3 UnifoLM), dazu Expert-Mix Chunk-40 (X1h40) als geplanter Lauf.
- **Woher die Zeitstempel stammen:**
  - GR00T: Zeile `Total parameters` in `~/Groot/outputs/finetune_<run>.log` (Start) und Änderungszeit der Logdatei (Ende).
  - UnifoLM: `wall_time` der TensorBoard-Events.
- **Ablauf:**
  - 15.08.: UnifoLM nur Action-Head.
  - 09./10.09.: UnifoLM real.
  - 15.09.: GR00T synth und cotrain, je absolut und relativ.
  - 18.09.: UnifoLM mix.
  - 09.10.: Multitask-Megamix-Probelauf (val1h).
  - 09.–11.10.: Multitask-Megamix.
  - 13.12.: Synth-abs Hand-Kommandos (S1) und Co-Training Hand-Kommandos (Run 0).
  - 14.12.: Co-Training Hand-Hold (Run 0b) und Co-Training Hand-Hold Synth×3 (Run 0c).
  - 15.12.: Expert-Mix 30k (X1) und Expert-Mix bis 90k (X1c).
  - Expert-Mix Chunk-40: Stand 23:45 noch kein Output-Ordner, also noch nicht gestartet.

Auslöser in Kurzform:

| Lauf | Befund → Änderung → Ergebnis |
|---|---|
| UnifoLM nur Action-Head | Volles Finetuning passt nicht auf die L40S → VLM eingefroren → 0/2 |
| UnifoLM real | VLM sieht nie Sim-Bilder → volles Finetuning auf KISSKI → 0/20 |
| UnifoLM mix | Bildlücke real/Sim → 16 Teleop-Demos, 3:1 → 0/30 |
| GR00T synth/cotrain abs/rel | Zweite Modellfamilie, Aktionsformat testen → 2×2 → je 0/5 |
| Multitask-Megamix-Probelauf (val1h) | Grund **nicht dokumentiert** (8000 Schritte, 59 min), keine Eval |
| Multitask-Megamix | Zu wenig Daten → 13 Unitree-Datensätze → 0/5 |
| Synth-abs Hand-Kommandos (S1) und Co-Training Hand-Kommandos (Run 0) | Replay 0/16 gegen 10/16 → Hand-Labels korrigiert, 30 Hz → 0/5 bzw. 0/10 |
| Co-Training Hand-Hold | Schließgrad 0,4–0,5 → Labels gehalten → 0/10 |
| Co-Training Hand-Hold Synth×3 | Regel 7 → Synth ×3 → 0/10 |
| Expert-Mix 30k | Griff steckt in den Demos → 541 Experten-Episoden → 0/3 (Lift 3/3) |
| Expert-Mix bis 90k | Loss fällt noch → +60k, neuer Warmup → ab 30k je 1/10 |

Belege:
- Spalte `Beleg_Ausloeser_Ergebnis` in der CSV.
- `Dokumentation/Training/experiments.md`, `status.md`, `gesamt_validierung.md`, `unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md`.
- `Praesentation/trainingsmethodik_belege.md` §2.
- `eval_results/experiments/X1c_{10000..50000}_wide_B/results.json` mit `num_success` 0, 0, 1, 1, 1.

**Neu gegenüber `trainingsmethodik_belege.md`:**
- Expert-Mix bis 90k bei 40k und 50k ist jetzt ausgewertet, jeweils 1/10. Dort steht noch „offen“.
- Expert-Mix 90k: 1/10 (nachgetragen 16.12. 00:15; `eval_results/experiments/X1c_60000_wide_B/results.json`).

## 10. Datenmix (Real- und Synth-Frames je Lauf)

Dateien: `C10_datenmix.png`, `C10_datenmix.csv`.

Die Frames sind nachgezählt:
- GR00T: `~/IsaacLab/Datasets/<datensatz>/meta/episodes.jsonl`. Als Synth zählen Episoden mit dem Prompt „Pick up the cubes and stack them.“.
- UnifoLM: `num_transitions` in `~/Groot/outputs_unifolm_vla/<run>/dataset_statistics.json`.

| Lauf | Real Ep. / Frames | Synth Ep. / Frames | Synth-Anteil (Frames) |
|---|---|---|---|
| UnifoLM nur Action-Head, UnifoLM real | 301 / 281.196 | – | 0 % |
| UnifoLM mix | 301 / 281.196 | 16 Teleop / 5.325 | 1,9 % (Sampling-Gewicht 3:1 ≈ 25 %, `kisski_submit.sh` Z. 138) |
| GR00T synth-abs/-rel | – | 16 / 5.325 | 100 % |
| GR00T cotrain-abs/-rel | 50 / 49.304 | 16 / 5.325 | 9,7 % |
| Multitask-Megamix | 3.152 / 2.587.515 | 16 / 5.325 | 0,2 % (gesamt 3.168 / 2.592.840) |
| Synth-abs Hand-Kommandos (S1) | – | 16 / 3.195 (30 Hz) | 100 % |
| Co-Training Hand-Kommandos, Co-Training Hand-Hold | 50 / 49.304 | 16 / 3.195 | 6,1 % |
| Co-Training Hand-Hold Synth×3 | 50 / 49.304 | 48 (16 × 3) / 9.585 | 16,3 % |
| Expert-Mix 30k, Expert-Mix bis 90k | 50 / 49.304 | 541 Experte / 285.329 | 85,3 % |

Abgleich mit den vorgegebenen Zahlen:
- Alle stimmen: Expert-Mix 30k 334.633, Cotrain 30 Hz 52.499, Multitask-Megamix 3.168 / 2.592.840, UnifoLM 281.196 + 5.325.
- Multitask-Megamix enthält im Datensatz nur **12** unterschiedliche Real-Prompts. Laut `groot_n17_megamix_finetuning.md` §1 sind es trotzdem 13 Datensätze: GraspSquare trägt im Original den Prompt „camera packaging“.

## 11. Loss Expert-Mix 30k und Expert-Mix bis 90k auf durchgehender Achse

Dateien: `C11_loss_x1_x1c.png`, `C11_loss_x1_x1c.csv` (Schritt im Lauf, Schritt gesamt, Loss roh, Loss EMA, Lernrate).

Quellen:
- `~/Groot/outputs/cubestack_x1/cubestack_x1/checkpoint-30000/trainer_state.json`
- `~/Groot/outputs/cubestack_x1c/cubestack_x1c/checkpoint-60000/trainer_state.json`
- Expert-Mix bis 90k-Start ab Expert-Mix 30k: `~/Groot/outputs/cubestack_x1c/cubestack_x1c/experiment_cfg/conf.yaml` Z. 184 (`start_from_checkpoint`).

Darstellung:
- Loss roh (transparent) und als EMA mit α 0,98 über die geloggten Punkte, geloggt alle 10 Schritte.
- Lernrate auf der zweiten y-Achse.
- Warmup von Expert-Mix bis 90k zwischen 30k und 33k (5 % von 60k, `warmup_ratio: 0.05`) orange markiert.

**Antwort:**
- Expert-Mix 30k endet bei einem EMA-Loss von 0,0207.
- Mit dem neuen Warmup steigt der Loss bis etwa 33–35k wieder auf ≈ 0,05.
- Danach fällt er bis 90k auf 0,0136 (EMA).
- Die Lernrate klingt in beiden Läufen per Cosine auf ≈ 0 ab: Ende Expert-Mix 30k 3,0e-13, Ende Expert-Mix bis 90k 7,6e-14.

## 12. Einheitliche Loss-Werte

Dateien: `C12_loss_endwerte.md` (Tabelle) und `C12_loss_endwerte.csv` (mit Quelle und Log je Zeile).

Methode:
- EMA mit α = 0,98 auf die geloggten Punkte. GR00T loggt alle 10 Schritte, UnifoLM alle 50.
- Zusätzlich angegeben: letzter Rohwert, Mittel der letzten 10 Logs (wie in `trainingsmethodik_belege.md`) und `train_loss` aus dem Log. `train_loss` ist der Mittelwert über das ganze Training.

| Lauf | EMA-Endwert | letzter Rohwert | train_loss (Mittel) |
|---|---|---|---|
| synth-abs / synth-rel | 0,2318 / 0,1610 | 0,1998 / 0,1478 | 0,4813 / 0,3361 |
| cotrain-abs / cotrain-rel | 0,0732 / 0,0790 | 0,0856 / 0,0892 | 0,2190 / 0,2039 |
| Megamix-Probelauf / Multitask-Megamix | 0,0732 / 0,0299 | 0,0647 / 0,0358 | 0,1713 / 0,0532 |
| Synth-abs Hand-Kommandos (S1) | 0,3699 | 0,3209 | 0,6420 |
| Co-Training Hand-Kommandos / 0b / 0c | 0,0642 / 0,0661 / 0,0657 | 0,0771 / 0,0780 / 0,0844 | 0,2317 / 0,2258 / 0,2266 |
| Expert-Mix 30k / Expert-Mix bis 90k | 0,0207 / 0,0136 | 0,0171 / 0,0106 | 0,0695 / 0,0266 |
| UnifoLM nur Action-Head / real / mix (`action_dit_loss`) | 0,0732 / 0,0072 / 0,0081 | 0,1879 / 0,0041 / 0,0076 | nicht geloggt |

Was beim Lesen zu beachten ist:
- **Doku-Werte zuordnen:**
  - „Co-Training Hand-Kommandos: 0,0771“ und „alter Cotrain: 0,0856“ in `experiments.md` sind **letzte Rohwerte**.
  - „Multitask-Megamix 0,0532“ und „Expert-Mix 30k 0,070“ sind **train_loss-Mittel**.
- **Vergleichbarkeit:**
  - Zwischen GR00T und UnifoLM ist der Loss nicht vergleichbar.
  - Innerhalb GR00T nur eingeschränkt, weil Daten und Aktionsformat verschieden sind.
- **UnifoLM nur Action-Head:**
  - Der TensorBoard-Verlauf reicht bis 26k.
  - Der Checkpoint 24k wurde als final akzeptiert (Doku §6).

## 13. Schema eingefroren und trainiert

Dateien: `C13_eingefroren_trainiert.png`, `C13_eingefroren_trainiert.csv`, `C13_eingefroren_trainiert.md` (ausführliche Belege).

**GR00T N1.7 (alle 12 Läufe gleich):**
- Eingefroren: Bild-Encoder inkl. VLM-Merger (407 Mio.) und Sprachmodell (1,12 Mrd., 16 Schichten).
- Trainiert:
  - Projektoren, also State-/Action-Encoder und -Decoder (327 Mio.)
  - DiT (1,09 Mrd.)
  - VL-Self-Attention + VLLN (201 Mio.)
- Trainierbar sind 1.620.515.968 von 3.144.016.000 Parametern (51,54 %). Das entspricht **genau dem Action-Head**. Teile des Sprachmodells werden nicht trainiert (`tune_top_llm_layers: 0`).
- Die Behauptung der Folie stimmt. Ergänzen: „Projektor“ meint die Action-Head-Projektoren, nicht den VLM-Merger. VL-Self-Attention wird ebenfalls trainiert.

**UnifoLM-VLA:**
- a) Aug.: nur Action-Head, 599,6 Mio. von ≈ 8,89 Mrd. (6,7 %), `freeze_modules: qwen_vl_interface`.
- b) und c) Sept., real und mix: volles Finetuning (`freeze_modules: ''`) mit LR 1e-5 für das VLM und 1e-4 für den Action-Head.
- Korrektur: Das gilt laut `config.yaml` auch für mix. In `trainingsmethodik_belege.md` steht dort nur „4e-5“.

## Offene Lücken

- **Multitask-Megamix-Probelauf `megamix_val1h`:** Zweck nicht dokumentiert, keine Eval gefunden.
- **Expert-Mix Chunk-40:** noch nicht gestartet. Es gibt weder Datum noch Loss.
- **Expert-Mix 90k:** 1/10, nachgetragen 16.12. 00:15 (C09 neu erzeugt).
- **Startzeiten der UnifoLM-Läufe auf KISSKI:** stammen aus den TensorBoard-`wall_time`-Werten. Die Zeitzone ist die des lokalen Rechners, die Umrechnung von der KISSKI-Zeit wurde nicht geprüft.
- **Action-Head von UnifoLM:** 599,6 Mio. nur aus der Doku, nicht aus Gewichten nachgezählt. Der Checkpoint ist eine `.pt`-Datei mit 17,8 GB und wurde nicht geladen.
- **`select_layer`:** `conf.yaml` nennt 12, der Checkpoint enthält 16 LLM-Schichten. Ursache nicht geprüft.

## 14. Hand und Greifen (Backup-Notizen Folie „Finetuning“)

Siehe `C14_hand_und_greifen.md`: Hand-Steuerung des Experten, Schließgrade Expert/Teleop/Real, Labels, Retargeting-Multiplikator, Modelleingaben, Tastsensoren, Definition von `grip_closed`.
