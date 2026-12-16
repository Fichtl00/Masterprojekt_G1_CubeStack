# A – Recherche (Saeed): Belege

Stand: 15.12.2026, ca. 23:55 Uhr. Nur bestehende Daten, Doku und öffentliche Seiten (HF/GitHub, nur lesend) ausgewertet.
Skripte: `../_scripts/A_recherche_belege.py` (Abb. 2), `../_scripts/A_tabellen_modelle_links.py` (Tabellen 1 und 3).
Pfade ohne führenden `/` beziehen sich auf das Repo `Masterprojekt_G1_CubeStack/`.

## 1. Modellvergleich GR00T N1.5 / N1.6 / N1.7 und UnifoLM-VLA

Vollständige Tabelle mit einer Quellenspalte je Zelle: `A1_modellvergleich.csv`. Kurzfassung:

| Modell | Parameter | Backbone | Aktionsraum / Action-Head | Hardware Training | Hardware Inferenz | Dex3 | Lizenz | Grund der Auswahl |
|---|---|---|---|---|---|---|---|---|
| GR00T N1.5 | 2.724.163.520 (bf16) | Eagle-VLM (Model Card zitiert Eagle 2; Card-Text: SigLip2-Bildencoder, T5-Textencoder) | Flow-Matching-Transformer (DiT, AdaLN) sagt Aktions-Chunk voraus; Zustand/Aktion je Embodiment über eigenes MLP; Bilder 224x224 | nicht dokumentiert | NVIDIA-GPU (Ampere, Hopper, Lovelace, Blackwell, Jetson); VRAM nicht dokumentiert | nicht dokumentiert (kein Dex3 in der Model Card; nicht im Projekt geprüft) | NVIDIA OneWay Noncommercial License (nur nicht-kommerziell) | nicht genutzt; Grund gegen N1.5 nicht dokumentiert |
| GR00T N1.6 | 3.286.608.832 (bf16) | Eagle-VLM (Model Card zitiert Eagle 2.5; Card-Text: SigLip2-Bildencoder, T5-Textencoder) | Flow-Matching-DiT, Aktions-Chunk; Embodiment-spezifische MLPs; Bilder beliebiger Auflösung | nicht dokumentiert | NVIDIA-GPU (Ampere, Hopper, Lovelace, Blackwell, Jetson); VRAM nicht dokumentiert | nicht dokumentiert (kein Dex3 in der Model Card; nicht im Projekt geprüft) | NVIDIA OneWay Noncommercial License (nur nicht-kommerziell) | nicht genutzt; Grund gegen N1.6 nicht dokumentiert |
| GR00T N1.7 | 3.144.016.000 (HF-API; Model Card: 3.000.000.000) | Cosmos-Reason2-2B (VLM); im Projekt eingefroren: Sprachmodell + Bild-Encoder | Flow-Matching-DiT-Action-Head (trainiert: Projektor + Action-Head). Im Projekt: 28-D absolute Gelenkwinkel (2x7 Arm + 2x7 Dex3-Hand), Chunk 16 (Expert-Mix Chunk-40 (X1h40): 40), nur cam_left_high | min. 1 GPU mit 40 GB+ (Default-Finetuning < ca. 35 GB je GPU); Projekt: 1x L40S (46 GB), Batch 8 | min. 1 GPU mit 16 GB+; L40: 7,8 Hz eager / 26 Hz TensorRT; Projekt: Median 148–150 ms je Anfrage (L40S) | keine vordefinierte Dex3-Konfiguration im Upstream-Repo (grep 'dex3' nur in eigenen, nicht eingecheckten examples/CubeStack); eigene Modality-Config als NEW_EMBODIMENT | Gewichte: NVIDIA Open Model License (kommerziell und nicht-kommerziell); Code Isaac-GR00T: Apache-2.0 | nicht dokumentiert (Projektdokumentation nennt nur 'zwei parallele Modell-Ansätze'; Basis = 'Wahl') |
| UnifoLM-VLA (UnifoLM-VLA-0) | ca. 8,9 Mrd. gesamt, davon Action-Head 599,6 Mio.; VLM-Base laut HF-API 8.292.166.656 (bf16) | Qwen2.5-VL (UnifoLM-VLM-Base); bei 'nur Action-Head' eingefroren, bei real/mix mittrainiert | Diffusions-/Flow-Matching-Action-Head (action_model). Original UnifoLM-VLA-Base: 23-D EE-Pose (xyz + 6D-Rotation je Hand, Greifer-Skalar). Im Projekt: eigener Key g1_dex3_blockstacking, 28-D Gelenkwinkel, Chunk 16 | volles Finetuning ca. 65–70 GB -> nicht auf 1x L40S; genutzt 4x A100 (KISSKI, ZeRO-2, Batch 24); Action-Head-only auf 1x L40S (Batch 2/Device) | nicht dokumentiert | nicht nativ: UnifoLM-VLA-Base ist auf Unitree-G1-Dex1-Datensätzen (Greifer) trainiert; Dex3 nur über eigene Daten-Pipeline (28-D) | Gewichte: CC BY-NC-SA 4.0 (nicht-kommerziell); Code: BSD-3-Clause laut pyproject.toml (keine LICENSE-Datei im GitHub-Repo) | nicht dokumentiert (Projektdokumentation nennt nur 'zwei parallele Modell-Ansätze') |

Kernaussagen mit Beleg:
- **Im Projekt genutzt wurden nur GR00T N1.7 und UnifoLM-VLA.** N1.5 und N1.6 tauchen in der Projekt-Doku nicht auf. Warum N1.7 und nicht N1.5/N1.6: **nicht dokumentiert**. Warum UnifoLM-VLA: **nicht dokumentiert**. `Dokumentation/Projektdokumentation.md` §1.1 nennt nur „zwei parallele Modell-Ansätze“, `Dokumentation/Praesentation/trainingsmethodik_belege.md` §4 führt die Basis als „Wahl“.
- **Lizenz:** N1.5 und N1.6 sind nur nicht-kommerziell nutzbar (NVIDIA OneWay Noncommercial). N1.7 steht unter der NVIDIA Open Model License (kommerziell und nicht-kommerziell). UnifoLM-Gewichte stehen unter CC BY-NC-SA 4.0. Quellen: jeweilige Model Card auf HF, abgerufen am 15.12.2026.
- **Korrigiert am 16.12.2026:** Die eigenen Modelle `Fichtl00/GR00T-N1.7-CubeStack-*` (5 Repos) waren auf HF als `apache-2.0` markiert und tragen jetzt `other` / `nvidia-open-model-license` (wie das Basismodell nvidia/GR00T-N1.7-3B). `Fichtl00/Unifolm-VLA_mix` (vorher `apache-2.0`) und `Fichtl00/Unifolm-VLA_real` (vorher `cc` ohne Version) tragen jetzt `cc-by-nc-sa-4.0` (wie UnifoLM-VLM-Base). Geprüft per HF-API nach dem Update.
- **Dex3:** Keines der Basismodelle bringt eine Dex3-Konfiguration mit. GR00T N1.7 bekam eine eigene Modality-Config (`NEW_EMBODIMENT`, `<ISAAC_GROOT>/examples/CubeStack/cubestack_config_abs.py` Z. 83). UnifoLM-VLA-Base ist auf G1-Dex1-Daten (Greifer) trainiert (`~/unifolm-vla/unifolm-vla/README.md` Z. 68). Für Dex3 entstand ein eigener 28-D-Datensatz-Key (`Dokumentation/Training/unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md` Z. 112–131).
- **Hardware:** Für GR00T N1.7 empfiehlt NVIDIA mindestens 40 GB für das Finetuning und 16 GB für die Inferenz (`<ISAAC_GROOT>/getting_started/hardware_recommendation.md`, Commit 3df8b38). Das volle UnifoLM-Finetuning braucht ca. 65–70 GB und passt damit nicht auf eine L40S mit 46 GB, deshalb lief es auf 4× A100 (`unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md` §5.2, `kisski_hpc_ausweichen.md`).
- **Parameterzahlen:** Die Werte stammen aus der HF-API (`safetensors.total`). Die Model Card von N1.7 nennt gerundet 3 Mrd. Für UnifoLM nennt die Doku 8,9 Mrd. gesamt und einen Action-Head mit 599,6 Mio. Parametern. Das VLM-Base allein hat laut HF 8,29 Mrd.
- **Hinweis zur Backbone-Spalte bei N1.5/N1.6:** Die Model Cards zitieren Eagle 2 bzw. Eagle 2.5 als VLM. Im Architekturtext nennen sie aber SigLip2 und T5. Wir geben beides wieder und bewerten es nicht.

## 2. Datensatz-Übersicht: 13 Unitree-G1-Dex3-Datensätze

Dateien: `A2_datensaetze_g1_dex3.png` (Balkendiagramm Episoden je Datensatz), `A2_datensaetze_g1_dex3.csv` (Episoden, Frames, Indexbereich im Multitask-Megamix, Task-Text, Abgleich mit HF-`meta/info.json`). Die HF-Metadaten liegen als Kopie in `hf_metadaten/`.

| Datensatz | Episoden | Frames | Megamix-Episoden |
|---|---|---|---|
| BlockStacking | 301 | 281.196 | 16–316 |
| CameraPackaging | 201 | 256.253 | 317–517 |
| GraspSquare | 301 | 281.196 | 518–818 |
| ObjectPlacement | 210 | 98.266 | 819–1028 |
| Pouring | 311 | 121.587 | 1029–1339 |
| ToastedBread | 418 | 352.022 | 1340–1757 |
| PickApple | 201 | 152.569 | 1758–1958 |
| PickBottle | 202 | 176.774 | 1959–2160 |
| PickCharger | 200 | 123.260 | 2161–2360 |
| PickGum | 199 | 113.592 | 2361–2559 |
| PickSnack | 200 | 163.487 | 2560–2759 |
| PickTissue | 205 | 166.756 | 2760–2964 |
| PickDoll | 203 | 300.557 | 2965–3167 |
| **Summe real** | **3.152** | **2.587.515** | |
| + eigene Teleop-Demos | 16 | 5.325 | 0–15 |
| **Multitask-Megamix gesamt** | **3.168** | **2.592.840** | |

- **Quelle:** `<DATA_ROOT>/lerobot_groot_megamix/meta/episodes.jsonl`. Die Frames sind die Summe der `length`-Werte. Die Gesamtsumme stimmt mit `meta/info.json` (`total_frames` 2.592.840) und mit `Dokumentation/Training/groot_n17_megamix_finetuning.md` §1 überein. Alle 13 Werte stimmen exakt mit `total_episodes`/`total_frames` der HF-`meta/info.json` überein (Spalten `hf_*` in der CSV).
- **Trennung GraspSquare / CameraPackaging:** Beide haben im Original den Task-Text „camera packaging“. In `episodes.jsonl` bilden sie deshalb einen gemeinsamen Block von 502 Episoden (317–818). Getrennt wurde über die Konvertierungsreihenfolge in `~/convert_megamix.py` (Liste `REAL_DATASETS` Z. 36–49: CameraPackaging vor GraspSquare, sequenziell konvertiert Z. 178–183) und die Episodenzahl laut HF (`CameraPackaging` 201). Daraus folgt: 317–517 = CameraPackaging, 518–818 = GraspSquare. Das deckt sich mit den Start-Episoden der Open-Loop-Tabelle in `groot_n17_megamix_finetuning.md` §3 (317 bzw. 518). Die Frame-Summen beider Teile stimmen mit HF überein (256.253 bzw. 281.196).
- **Neuer Befund: GraspSquare ist ein Duplikat von BlockStacking.** Auf HF haben `G1_Dex3_GraspSquare_Dataset` und `G1_Dex3_BlockStacking_Dataset` identische Daten- und Videodateien (gleiche LFS-Hashes, z. B. `data/chunk-000/file-000.parquet` oid `d49fd8e3e8d5…`, geprüft per HF-API `tree/main` am 15.12.2026). Im Multitask-Megamix sind Zustand und Aktion der Episoden 16↔518, 100↔602 und 316↔818 identisch (max. Abweichung 0,0). Das Video von Episode 16 hat dieselbe MD5 wie das von Episode 518 (`5e96b211…`). Folgen:
  - Der Multitask-Megamix enthält **12 verschiedene** reale Datensätze.
  - BlockStacking ist doppelt gewichtet (602 von 3.168 Episoden).
  - Die Aussage „alle 13 Datensätze“ auf der Folie bitte mit diesem Zusatz versehen.
- **Nebenbefund (nicht weiter geprüft):** `lerobot_groot_megamix/meta/info.json` gibt `fps` 50 an (Z. 9). Die realen Unitree-Daten haben laut HF aber 30 fps. Nur die 16 eigenen Teleop-Demos liegen bei 50 Hz.

## 3. Repo- und HF-Links je Vortragsabschnitt

Datei: `A3_links.csv` mit Name, URL, Typ, HTTP-Status, „öffentlich erreichbar“, Prüfzeitpunkt, Lizenz, Lizenzquelle und der Fundstelle im Projekt. Den HTTP-Status hat `curl` geprüft (GET ohne Login, ohne Weiterleitung), Prüfzeitpunkt siehe Spalte `geprueft_am`. Die Lizenzen stammen aus der HF-API (`cardData.license`), der GitHub-API und den Model Cards.

| Abschnitt | Name | URL | HTTP | öffentlich | Lizenz |
|---|---|---|---|---|---|
| A Recherche | GR00T N1.5 (Basismodell, nicht genutzt) | https://huggingface.co/nvidia/GR00T-N1.5-3B | 200 | ja | NVIDIA OneWay Noncommercial |
| A Recherche | GR00T N1.6 (Basismodell, nicht genutzt) | https://huggingface.co/nvidia/GR00T-N1.6-3B | 200 | ja | NVIDIA OneWay Noncommercial |
| A Recherche | GR00T N1.7 (Basismodell) | https://huggingface.co/nvidia/GR00T-N1.7-3B | 200 | ja | NVIDIA Open Model License |
| A Recherche | Cosmos-Reason2-2B (Backbone N1.7) | https://huggingface.co/nvidia/Cosmos-Reason2-2B | 200 | ja | nicht geprüft |
| A Recherche | UnifoLM-VLM-Base (Backbone UnifoLM) | https://huggingface.co/unitreerobotics/UnifoLM-VLM-Base | 200 | ja | CC BY-NC-SA 4.0 |
| A Recherche | UnifoLM-VLA-Base (G1-Checkpoint, nicht genutzt) | https://huggingface.co/unitreerobotics/UnifoLM-VLA-Base | 200 | ja | CC BY-NC-SA 4.0 |
| A Recherche | Isaac-GR00T (Code) | https://github.com/NVIDIA/Isaac-GR00T | 200 | ja | Apache-2.0 |
| A Recherche | unifolm-vla (Code) | https://github.com/unitreerobotics/unifolm-vla | 200 | ja | BSD-3-Clause (pyproject.toml), keine LICENSE-Datei |
| A Recherche | G1_Dex3_BlockStacking_Dataset (+12 weitere G1_Dex3_*) | https://huggingface.co/datasets/unitreerobotics/G1_Dex3_BlockStacking_Dataset | 200 | ja | Apache-2.0 (alle 13) |
| B Simulation | Isaac Lab | https://github.com/isaac-sim/IsaacLab | 200 | ja | BSD-3-Clause (Haupt-LICENSE; GitHub-API: NOASSERTION) |
| B Simulation | unitree_sim_isaaclab (Referenz-Sim, nicht genutzt) | https://github.com/unitreerobotics/unitree_sim_isaaclab | 200 | ja | Apache-2.0 (LICENSE-Text; GitHub-API: NOASSERTION) |
| B Simulation | Eigene Teleop-Daten (16 Demos) | https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth | 200 | ja | unknown (Card) |
| B Simulation | Experten-Daten synth_expert_v1 (541 Ep.) | https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth_expert_v1 | 200 | ja | keine Lizenz angegeben |
| C Training | GR00T-N1.7-CubeStack-synth-abs | https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-abs | 200 | ja | other / nvidia-open-model-license (korrigiert 16.12.) |
| C Training | GR00T-N1.7-CubeStack-synth-rel | https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-rel | 200 | ja | other / nvidia-open-model-license (korrigiert 16.12.) |
| C Training | GR00T-N1.7-CubeStack-cotrain-abs | https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-cotrain-abs | 200 | ja | other / nvidia-open-model-license (korrigiert 16.12.) |
| C Training | GR00T-N1.7-CubeStack-cotrain-rel | https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-cotrain-rel | 200 | ja | other / nvidia-open-model-license (korrigiert 16.12.) |
| C Training | GR00T-N1.7-CubeStack-megamix | https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-megamix | 200 | ja | other / nvidia-open-model-license (korrigiert 16.12.) |
| C Training | Unifolm-VLA_real | https://huggingface.co/Fichtl00/Unifolm-VLA_real | 200 | ja | cc-by-nc-sa-4.0 (korrigiert 16.12.) |
| C Training | Unifolm-VLA_mix | https://huggingface.co/Fichtl00/Unifolm-VLA_mix | 200 | ja | cc-by-nc-sa-4.0 (korrigiert 16.12.) |
| C Training | NVIDIA GR00T E2E Reference Workflow (Fine-Tune) | https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/fine-tune-gr00t.html | 200 | ja | nicht geprüft |
| D Evaluation | Eval-Videos (alle Episoden) | https://huggingface.co/datasets/Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos | 200 | ja | keine Lizenz angegeben |
| Global | Projekt-Repo | https://github.com/Fichtl00/Masterprojekt_G1_CubeStack | 200 | ja | keine Lizenz angegeben |

Lizenz-Lücken:
- Ohne Lizenzangabe sind `Fichtl00/Cube_Stacking_synth` („unknown“), `Fichtl00/Cube_Stacking_synth_expert_v1`, `Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos` und das GitHub-Projekt-Repo.
- `Fichtl00/Unifolm-VLA_real` ist nur als „cc“ ohne Version angegeben.
- Nicht geprüft wurden die Lizenzen von Cosmos-Reason2-2B und der NVIDIA-Workflow-Seite.

## Dateien

| Datei | Inhalt |
|---|---|
| `A1_modellvergleich.csv` | Modellvergleich mit Quellen je Spalte |
| `A2_datensaetze_g1_dex3.png` / `.csv` | Balkendiagramm Episoden je Datensatz und Rohdaten (inkl. Frames und Indexbereiche) |
| `A3_links.csv` | Links je Abschnitt mit HTTP-Status und Lizenz |
| `hf_metadaten/*.info.json` | Kopie der HF-`meta/info.json` der 13 Datensätze (Abruf 15.12.2026) |
| `_A1_tabelle.md`, `_A3_tabelle.md` | generierte Markdown-Tabellen (in diese README übernommen) |
