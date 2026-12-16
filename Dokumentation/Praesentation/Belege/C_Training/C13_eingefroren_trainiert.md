# C13 Eingefroren und trainiert

Abbildung: `C13_eingefroren_trainiert.png`, Rohdaten: `C13_eingefroren_trainiert.csv`.
Skript: `Belege/_scripts/C_training_belege.py`. Die Parameter wurden aus den Safetensors-Headern gezählt. Dafür wurde nur gelesen, kein Modell geladen.

## GR00T N1.7 (alle 12 GR00T-Läufe)

Flags in allen 12 Läufen gleich: `tune_llm: false`, `tune_visual: false`, `tune_top_llm_layers: 0`, `tune_projector: true`, `tune_diffusion_model: true`, `tune_vlln: true`, Batch 8, LR 1e-4.
- Belege lokal: `~/Groot/outputs/{megamix_full,megamix_val1h}/experiment_cfg/conf.yaml` und `~/Groot/outputs/cubestack_*/*/experiment_cfg/conf.yaml` (S1, Co-Training Hand-Kommandos (Run 0), 0b, 0c, Expert-Mix 30k (X1), Expert-Mix bis 90k (X1c)).
- Belege für die gelöschten Läufe (HF, Kopie hier): `_quellen_hf/{synth-abs,synth-rel,cotrain-abs,cotrain-rel,megamix}/experiment_cfg/conf.yaml`.
- Defaults im Code: `~/Groot/Isaac-GR00T/gr00t/configs/finetune_config.py` Z. 48–57 und `gr00t/configs/model/gr00t_n1d7.py` Z. 43–47 und 112–114.

| Block | Parameter | Flag | Status |
|---|---|---|---|
| Bild-Encoder (Qwen3-VL Vision) | 306.242.560 | `tune_visual=false` | eingefroren |
| Vision-Sprach-Merger inkl. Deepstack-Merger (gehört zu `visual`) | 100.714.496 | `tune_visual=false` | eingefroren |
| Sprachmodell (16 Schichten im Checkpoint, inkl. Embedding) | 1.116.542.976 | `tune_llm=false` | eingefroren |
| VL-Self-Attention + VLLN | 201.437.184 | `tune_vlln=true` | trainiert |
| Projektoren: State-Encoder, Action-Encoder, Action-Decoder, Positions-Embedding | 327.356.544 | `tune_projector=true` | trainiert |
| Diffusion-Transformer (DiT, 32 Schichten) | 1.091.722.240 | `tune_diffusion_model=true` | trainiert |
| **Summe trainiert** | **1.620.515.968 von 3.144.016.000 (51,54 %)** | | |

Die Summe stimmt genau mit dem Log überein: `Trainable parameters: 1,620,515,968 (51.54%)` steht in jedem `~/Groot/outputs/finetune_cubestack_*.log` und `finetune_megamix_*.log`. Gezählt wurde aus den Headern von `~/Groot/outputs/cubestack_x1c/cubestack_x1c/checkpoint-60000/model-0000{1,2,3}-of-00003.safetensors`.

**Prüfung der Behauptung „Sprachmodell und Bild-Encoder fest, Projektor und Action-Head trainiert“:** Sie stimmt, braucht aber zwei Präzisierungen.
1. **Die 51,5 % stammen vollständig aus dem Action-Head. Vom Sprachmodell wird nichts trainiert.**
   - `tune_top_llm_layers` steht auf 0.
   - Im Code (`gr00t/model/modules/qwen3_backbone.py`, `set_trainable_parameters`, Z. 99–112) sind `language_model` und `visual` vollständig eingefroren.
   - Der Anteil ist nur deshalb so hoch, weil der Action-Head mit 1,62 Mrd. Parametern größer ist als das gekürzte Backbone mit 1,52 Mrd.
2. **„Projektor“ meint bei GR00T die State-/Action-Encoder und -Decoder im Action-Head.** Der Merger des VLM (Bild → Sprachraum) gehört zum Bild-Encoder und bleibt fest.
   - Zusätzlich trainiert werden VL-Self-Attention und Layer-Norm (`tune_vlln`, 201 Mio.). Das ist in der bisherigen Folie nicht erwähnt.
   - Code: `gr00t/model/gr00t_n1d7/gr00t_n1d7.py`, Z. 108–125.
3. **Hinweis zu den Konfigurationen:**
   - `conf.yaml` nennt `select_layer: 12`. Im Checkpoint liegen aber 16 LLM-Schichten, und `config.json` des Checkpoints sagt `select_layer: 16`.
   - Vermutlich gilt beim Start von `nvidia/GR00T-N1.7-3B` die Modellkonfiguration des Basismodells. Nicht weiter geprüft.
   - Der Wert 16 ist aus den Safetensors gezählt.

## UnifoLM-VLA

| Variante | Konfiguration | Trainiert | Beleg |
|---|---|---|---|
| a) nur Action-Head (Aug., 1× L40S) | `freeze_modules: qwen_vl_interface`, Batch 2 je GPU | nur Action-Head (DiT, Flow Matching), **599,6 Mio.** von ≈ 8,89 Mrd. (6,7 %) | `~/Groot/outputs_unifolm_vla/g1_dex3_blockstacking_scratch/config.yaml`; `Dokumentation/Training/unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md` §5.2 |
| b) real (Sept., KISSKI 4× A100) | `freeze_modules: ''`, Batch 6 × 4 = 24; LR Basis 4e-5, `qwen_vl_interface` 1e-5, `action_model` 1e-4 | alles (100 %) | `~/Groot/outputs_unifolm_vla/g1_dex3_blockstacking_full/config.yaml`, `_quellen_hf/unifolm_real/config.yaml` |
| c) mix (Sept., KISSKI 4× A100) | wie b), `data_mix: g1_dex3_blockstacking_mix` | alles (100 %) | `~/Groot/outputs_unifolm_vla/unifolm_vla_mix/config.yaml`; `_quellen_hf/unifolm_mix/README.md` („Full finetune (VLM backbone not frozen)“) |

Die VLM-Größe ist aus den Headern von `~/UnifoLM-VLM-Base/model-0000{1..4}-of-00004.safetensors` gezählt:

| Teil | Parameter |
|---|---|
| Bild-Encoder inkl. Merger | 676.550.144 |
| Sprachmodell (28 Schichten, Hidden 3584, inkl. Embedding) | 7.070.619.136 |
| LM-Head | 544.997.376 |
| Summe VLM | 8.292.166.656 |
| Action-Head (laut Doku §5.2, nicht nachgezählt) | 599,6 Mio. |
| Gesamt | ≈ 8,89 Mrd. |

Die Doku nennt „8,9 Mrd.“ (§5.2). Das passt.

**Korrektur zu `trainingsmethodik_belege.md` §4:** Dort steht für UnifoLM mix „Basis 4e-5 (Model Card)“. Laut `config.yaml` des mix-Laufs gelten dieselben getrennten Lernraten wie bei real: VLM 1e-5, Action-Head 1e-4, Basis 4e-5.
