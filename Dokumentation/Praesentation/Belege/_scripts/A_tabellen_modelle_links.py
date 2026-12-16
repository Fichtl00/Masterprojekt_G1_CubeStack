"""Belege Abschnitt A, Punkte 1 und 3: Modellvergleich und Link-Liste (CSV + Markdown).
Werte stammen aus Projekt-Doku, lokalen Repos und öffentlichen HF/GitHub-Seiten (abgerufen 15.12.2026, 23:43 CET)."""
import pandas as pd
import sys as _sys, os as _os2; _sys.path.insert(0, _os2.path.dirname(_os2.path.abspath(__file__)))
from belege_style import REPO, BELEGE, HOME, GROOT_OUTPUTS, UNIFOLM_OUTPUTS, DATA_ROOT, WORK_LOGS, ext  # noqa: E402

OUT = REPO + "/Dokumentation/Praesentation/Belege/A_Recherche"
ND = "nicht dokumentiert"
D = "Dokumentation/"
HFAPI = "HF-API https://huggingface.co/api/models/{} (safetensors.total, abgerufen 15.12.2026)"

models = [
    dict(modell="GR00T N1.5", hf_repo="nvidia/GR00T-N1.5-3B", im_projekt_genutzt="nein",
         parameter="2.724.163.520 (bf16)", parameter_quelle=HFAPI.format("nvidia/GR00T-N1.5-3B"),
         backbone="Eagle-VLM (Model Card zitiert Eagle 2; Card-Text: SigLip2-Bildencoder, T5-Textencoder)",
         backbone_quelle="https://huggingface.co/nvidia/GR00T-N1.5-3B (README: References, Model Architecture)",
         aktionsraum_action_head="Flow-Matching-Transformer (DiT, AdaLN) sagt Aktions-Chunk voraus; Zustand/Aktion je Embodiment über eigenes MLP; Bilder 224x224",
         aktionsraum_quelle="https://huggingface.co/nvidia/GR00T-N1.5-3B (README: Model Architecture, Input)",
         hardware_training=ND, hardware_inferenz="NVIDIA-GPU (Ampere, Hopper, Lovelace, Blackwell, Jetson); VRAM " + ND,
         hardware_quelle="https://huggingface.co/nvidia/GR00T-N1.5-3B (README: Software Integration)",
         dex3_unterstuetzung=ND + " (kein Dex3 in der Model Card; nicht im Projekt geprüft)", dex3_quelle="Model Card",
         lizenz="NVIDIA OneWay Noncommercial License (nur nicht-kommerziell)",
         lizenz_quelle="https://huggingface.co/nvidia/GR00T-N1.5-3B (README: License/Terms of Use)",
         grund_auswahl="nicht genutzt; Grund gegen N1.5 " + ND, grund_quelle="–"),
    dict(modell="GR00T N1.6", hf_repo="nvidia/GR00T-N1.6-3B", im_projekt_genutzt="nein",
         parameter="3.286.608.832 (bf16)", parameter_quelle=HFAPI.format("nvidia/GR00T-N1.6-3B"),
         backbone="Eagle-VLM (Model Card zitiert Eagle 2.5; Card-Text: SigLip2-Bildencoder, T5-Textencoder)",
         backbone_quelle="https://huggingface.co/nvidia/GR00T-N1.6-3B (README: References, Model Architecture)",
         aktionsraum_action_head="Flow-Matching-DiT, Aktions-Chunk; Embodiment-spezifische MLPs; Bilder beliebiger Auflösung",
         aktionsraum_quelle="https://huggingface.co/nvidia/GR00T-N1.6-3B (README: Model Architecture, Input)",
         hardware_training=ND, hardware_inferenz="NVIDIA-GPU (Ampere, Hopper, Lovelace, Blackwell, Jetson); VRAM " + ND,
         hardware_quelle="https://huggingface.co/nvidia/GR00T-N1.6-3B (README: Software Integration)",
         dex3_unterstuetzung=ND + " (kein Dex3 in der Model Card; nicht im Projekt geprüft)", dex3_quelle="Model Card",
         lizenz="NVIDIA OneWay Noncommercial License (nur nicht-kommerziell)",
         lizenz_quelle="https://huggingface.co/nvidia/GR00T-N1.6-3B (README: License/Terms of Use)",
         grund_auswahl="nicht genutzt; Grund gegen N1.6 " + ND, grund_quelle="–"),
    dict(modell="GR00T N1.7", hf_repo="nvidia/GR00T-N1.7-3B", im_projekt_genutzt="ja (9 Läufe + Expert-Mix-Serie, siehe trainingsmethodik_belege.md §4)",
         parameter="3.144.016.000 (HF-API; Model Card: 3.000.000.000)",
         parameter_quelle=HFAPI.format("nvidia/GR00T-N1.7-3B") + "; Model Card 'Number of Model Parameters'",
         backbone="Cosmos-Reason2-2B (VLM); im Projekt eingefroren: Sprachmodell + Bild-Encoder",
         backbone_quelle="https://huggingface.co/nvidia/GR00T-N1.7-3B (README: License, Model Architecture); " + D + "Praesentation/trainingsmethodik_belege.md §4 Tabelle 'GR00T N1.7'",
         aktionsraum_action_head="Flow-Matching-DiT-Action-Head (trainiert: Projektor + Action-Head). Im Projekt: 28-D absolute Gelenkwinkel (2x7 Arm + 2x7 Dex3-Hand), Chunk 16 (Expert-Mix Chunk-40: 40), nur cam_left_high",
         aktionsraum_quelle=D + "Praesentation/trainingsmethodik_belege.md §4; " + D + "Training/groot_n17_megamix_finetuning.md §2",
         hardware_training="min. 1 GPU mit 40 GB+ (Default-Finetuning < ca. 35 GB je GPU); Projekt: 1x L40S (46 GB), Batch 8",
         hardware_inferenz="min. 1 GPU mit 16 GB+; L40: 7,8 Hz eager / 26 Hz TensorRT; Projekt: Median 148–150 ms je Anfrage (L40S)",
         hardware_quelle="Isaac-GR00T/ (extern) getting_started/hardware_recommendation.md (Commit 3df8b38, Abschn. Inference/Fine-Tuning Hardware); " + D + "Training/sft_v3_zusammenfassung.md Z. 171; " + D + "Training/kisski_hpc_ausweichen.md Z. 5",
         dex3_unterstuetzung="keine vordefinierte Dex3-Konfiguration im Upstream-Repo (grep 'dex3' nur in eigenen, nicht eingecheckten examples/CubeStack); eigene Modality-Config als NEW_EMBODIMENT",
         dex3_quelle="Isaac-GR00T/ (extern) examples/CubeStack/cubestack_config_abs.py Z. 83 (git status: untracked); gr00t/configs/data/embodiment_configs.py (nur unitree_g1_sonic / unitree_g1_full_body...)",
         lizenz="Gewichte: NVIDIA Open Model License (kommerziell und nicht-kommerziell); Code Isaac-GR00T: Apache-2.0",
         lizenz_quelle="https://huggingface.co/nvidia/GR00T-N1.7-3B (README: License); GitHub-API repos/NVIDIA/Isaac-GR00T (license Apache-2.0)",
         grund_auswahl=ND + " (Projektdokumentation nennt nur 'zwei parallele Modell-Ansätze'; Basis = 'Wahl')",
         grund_quelle=D + "Projektdokumentation.md §1.1; " + D + "Praesentation/trainingsmethodik_belege.md §4 (Herkunft 'Wahl')"),
    dict(modell="UnifoLM-VLA (UnifoLM-VLA-0)", hf_repo="unitreerobotics/UnifoLM-VLM-Base (Backbone) / UnifoLM-VLA-Base (G1-Checkpoint, nicht genutzt)",
         im_projekt_genutzt="ja (Action-Head-only lokal; voll real/mix auf KISSKI)",
         parameter="ca. 8,9 Mrd. gesamt, davon Action-Head 599,6 Mio.; VLM-Base laut HF-API 8.292.166.656 (bf16)",
         parameter_quelle=D + "Training/unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md §5.2 und Tabelle 'Zusammenfassung Entscheidungen'; " + HFAPI.format("unitreerobotics/UnifoLM-VLM-Base"),
         backbone="Qwen2.5-VL (UnifoLM-VLM-Base); bei 'nur Action-Head' eingefroren, bei real/mix mittrainiert",
         backbone_quelle=D + "Projektdokumentation.md §1.1, §2.3; " + D + "Training/unifolm_vla_local_training.md Z. 52",
         aktionsraum_action_head="Diffusions-/Flow-Matching-Action-Head (action_model). Original UnifoLM-VLA-Base: 23-D EE-Pose (xyz + 6D-Rotation je Hand, Greifer-Skalar). Im Projekt: eigener Key g1_dex3_blockstacking, 28-D Gelenkwinkel, Chunk 16",
         aktionsraum_quelle=D + "Training/groot_vs_unifolm_vla_vergleich.md §2; " + D + "Training/unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md Z. 112–131, 187–190",
         hardware_training="volles Finetuning ca. 65–70 GB -> nicht auf 1x L40S; genutzt 4x A100 (KISSKI, ZeRO-2, Batch 24); Action-Head-only auf 1x L40S (Batch 2/Device)",
         hardware_inferenz=ND,
         hardware_quelle=D + "Training/unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md §5.2; " + D + "Training/kisski_hpc_ausweichen.md; " + D + "Praesentation/trainingsmethodik_belege.md §4 Tabelle 'UnifoLM-VLA'",
         dex3_unterstuetzung="nicht nativ: UnifoLM-VLA-Base ist auf Unitree-G1-Dex1-Datensätzen (Greifer) trainiert; Dex3 nur über eigene Daten-Pipeline (28-D)",
         dex3_quelle="unifolm-vla/ (extern) README.md Z. 68 (Collection g1-dex1-datasets); " + D + "Projektdokumentation.md §2.3",
         lizenz="Gewichte: CC BY-NC-SA 4.0 (nicht-kommerziell); Code: BSD-3-Clause laut pyproject.toml (keine LICENSE-Datei im GitHub-Repo)",
         lizenz_quelle="https://huggingface.co/unitreerobotics/UnifoLM-VLA-Base (README: License); unifolm-vla/ (extern) pyproject.toml; GitHub-API repos/unitreerobotics/unifolm-vla (license: null)",
         grund_auswahl=ND + " (Projektdokumentation nennt nur 'zwei parallele Modell-Ansätze')",
         grund_quelle=D + "Projektdokumentation.md §1.1"),
]
m = pd.DataFrame(models)
m.to_csv(f"{OUT}/A1_modellvergleich.csv", index=False)

links = [
    # (Abschnitt, Name, URL, Typ, Lizenz, Lizenzquelle, im Projekt genannt in)
    ("A Recherche", "GR00T N1.5 (Basismodell, nicht genutzt)", "https://huggingface.co/nvidia/GR00T-N1.5-3B", "HF-Modell", "NVIDIA OneWay Noncommercial", "Model Card", "Auftrag (Vergleich)"),
    ("A Recherche", "GR00T N1.6 (Basismodell, nicht genutzt)", "https://huggingface.co/nvidia/GR00T-N1.6-3B", "HF-Modell", "NVIDIA OneWay Noncommercial", "Model Card", "Auftrag (Vergleich)"),
    ("A Recherche", "GR00T N1.7 (Basismodell)", "https://huggingface.co/nvidia/GR00T-N1.7-3B", "HF-Modell", "NVIDIA Open Model License", "HF-API license: other / Model Card", "Projektdokumentation.md §2.3"),
    ("A Recherche", "Cosmos-Reason2-2B (Backbone N1.7)", "https://huggingface.co/nvidia/Cosmos-Reason2-2B", "HF-Modell", "nicht geprüft", "–", "Model Card GR00T N1.7"),
    ("A Recherche", "UnifoLM-VLM-Base (Backbone UnifoLM)", "https://huggingface.co/unitreerobotics/UnifoLM-VLM-Base", "HF-Modell", "CC BY-NC-SA 4.0", "Model Card", "Projektdokumentation.md §6.3"),
    ("A Recherche", "UnifoLM-VLA-Base (G1-Checkpoint, nicht genutzt)", "https://huggingface.co/unitreerobotics/UnifoLM-VLA-Base", "HF-Modell", "CC BY-NC-SA 4.0", "Model Card", "Projektdokumentation.md §2.3"),
    ("A Recherche", "Isaac-GR00T (Code)", "https://github.com/NVIDIA/Isaac-GR00T", "GitHub", "Apache-2.0", "GitHub-API", "README.md, trainingsmethodik_belege.md [6]"),
    ("A Recherche", "unifolm-vla (Code)", "https://github.com/unitreerobotics/unifolm-vla", "GitHub", "BSD-3-Clause (pyproject.toml), keine LICENSE-Datei", "GitHub-API license null; lokales pyproject.toml", "README.md"),
    ("A Recherche", "G1_Dex3_BlockStacking_Dataset (+12 weitere G1_Dex3_*)", "https://huggingface.co/datasets/unitreerobotics/G1_Dex3_BlockStacking_Dataset", "HF-Datensatz", "Apache-2.0 (alle 13)", "HF-API cardData.license je Datensatz", "README.md, groot_n17_megamix_finetuning.md §1"),
    ("B Simulation", "Isaac Lab", "https://github.com/isaac-sim/IsaacLab", "GitHub", "BSD-3-Clause (Haupt-LICENSE; GitHub-API: NOASSERTION)", "raw LICENSE (SPDX-Kopf)", "README.md"),
    ("B Simulation", "unitree_sim_isaaclab (Referenz-Sim, nicht genutzt)", "https://github.com/unitreerobotics/unitree_sim_isaaclab", "GitHub", "Apache-2.0 (LICENSE-Text; GitHub-API: NOASSERTION)", "raw LICENSE", "groot_vs_unifolm_vla_vergleich.md §0"),
    ("B Simulation", "Eigene Teleop-Daten (16 Demos)", "https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth", "HF-Datensatz (eigen)", "unknown (Card)", "HF-API cardData.license", "README.md Z. 96"),
    ("B Simulation", "Experten-Daten synth_expert_v1 (541 Ep.)", "https://huggingface.co/datasets/Fichtl00/Cube_Stacking_synth_expert_v1", "HF-Datensatz (eigen)", "keine Lizenz angegeben", "HF-API cardData", "status.md Z. 12–13"),
    ("C Training", "GR00T-N1.7-CubeStack-synth-abs", "https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-abs", "HF-Modell (eigen)", "apache-2.0 (Card)", "HF-API", "groot_n17_megamix_finetuning.md"),
    ("C Training", "GR00T-N1.7-CubeStack-synth-rel", "https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-synth-rel", "HF-Modell (eigen)", "apache-2.0 (Card)", "HF-API", "Projektdokumentation.md §6.3"),
    ("C Training", "GR00T-N1.7-CubeStack-cotrain-abs", "https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-cotrain-abs", "HF-Modell (eigen)", "apache-2.0 (Card)", "HF-API", "Projektdokumentation.md §6.3"),
    ("C Training", "GR00T-N1.7-CubeStack-cotrain-rel", "https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-cotrain-rel", "HF-Modell (eigen)", "apache-2.0 (Card)", "HF-API", "Projektdokumentation.md §6.3"),
    ("C Training", "GR00T-N1.7-CubeStack-megamix", "https://huggingface.co/Fichtl00/GR00T-N1.7-CubeStack-megamix", "HF-Modell (eigen)", "apache-2.0 (Card)", "HF-API", "groot_n17_megamix_finetuning.md Z. 10"),
    ("C Training", "Unifolm-VLA_real", "https://huggingface.co/Fichtl00/Unifolm-VLA_real", "HF-Modell (eigen)", "cc (Card, ohne Version)", "HF-API", "trainingsmethodik_belege.md §4"),
    ("C Training", "Unifolm-VLA_mix", "https://huggingface.co/Fichtl00/Unifolm-VLA_mix", "HF-Modell (eigen)", "apache-2.0 (Card)", "HF-API", "gesamt_validierung.md Z. 87"),
    ("C Training", "NVIDIA GR00T E2E Reference Workflow (Fine-Tune)", "https://nvidia-isaac.github.io/GR00T-E2E-Reference-Workflow/how-to/fine-tune-gr00t.html", "Webseite", "nicht geprüft", "–", "trainingsmethodik_belege.md [5]"),
    ("D Evaluation", "Eval-Videos (alle Episoden)", "https://huggingface.co/datasets/Fichtl00/Masterprojekt_G1_CubeStack_Eval_Videos", "HF-Datensatz (eigen)", "keine Lizenz angegeben", "HF-API cardData", "groot_n17_megamix_finetuning.md Z. 12"),
    ("Global", "Projekt-Repo", "https://github.com/Fichtl00/Masterprojekt_G1_CubeStack", "GitHub (eigen)", "keine Lizenz angegeben", "GitHub-API license null", "git remote origin"),
]
import subprocess, datetime
status = {}
for u in [l[2] for l in links]:  # HTTP-Status per curl (GET, ohne Login, ohne Weiterleitung)
    status[u] = int(subprocess.run(["curl", "-s", "-o", "/dev/null", "-A", "generic-client", "-w", "%{http_code}", u],
                                   capture_output=True, text=True).stdout or 0)
STAMP = datetime.datetime.now().strftime("%Y-%m-%d %H:%M") + " CET"
L = pd.DataFrame(links, columns=["abschnitt", "name", "url", "typ", "lizenz", "lizenz_quelle", "im_projekt_genannt_in"])
L["http_status"] = L.url.map(status)
L["oeffentlich_erreichbar"] = L.http_status.map(lambda s: "ja" if s == 200 else "nein")
L["geprueft_am"] = STAMP
L.to_csv(f"{OUT}/A3_links.csv", index=False)


def md(df, cols, header):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |\n"
    return s


open(f"{OUT}/_A1_tabelle.md", "w").write(md(m, ["modell", "parameter", "backbone", "aktionsraum_action_head", "hardware_training",
                                                 "hardware_inferenz", "dex3_unterstuetzung", "lizenz", "grund_auswahl"],
                                              ["Modell", "Parameter", "Backbone", "Aktionsraum / Action-Head", "Hardware Training",
                                               "Hardware Inferenz", "Dex3", "Lizenz", "Grund der Auswahl"]))
open(f"{OUT}/_A3_tabelle.md", "w").write(md(L, ["abschnitt", "name", "url", "http_status", "oeffentlich_erreichbar", "lizenz"],
                                              ["Abschnitt", "Name", "URL", "HTTP", "öffentlich", "Lizenz"]))
print("ok")
