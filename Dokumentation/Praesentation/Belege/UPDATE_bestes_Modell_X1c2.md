# Präsentations-Update: bestes Modell Expert-Mix 150k (X1c2)

Stand: 16.12.2026, ca. 17:50 Uhr. Festlegung des Teams: **Expert-Mix 150k ist das Abgabe- und Präsentationsmodell.**

## Kernaussage (neu)

> GR00T N1.7, feinabgestimmt auf 541 synthetische Expert-Demos und 50 echte Demos, schafft nach 150.000 Trainingsschritten
> **5 von 10** Episoden Würfelstapeln im Closed Loop (Isaac Lab, Physik B). Längeres Training und längere Action-Chunks
> wirken beide: Chunk 40 erreicht 3/10 schon nach 30.000 Schritten.

Die alte Aussage „Längere Action-Chunks bringen mehr als längeres Training“ ist **überholt**.

## Zahlen für die Folien

| Größe | Wert | Quelle |
|---|---|---|
| Erfolg Expert-Mix 150k = voller Turm (Rot–Gelb–Grün, beide Paare gestapelt) | **5/10** (Episoden 3, 4, 5, 8, 10) | `eval_results/experiments/X1c2_60000_wide_B/results.json` |
| Würfel angehoben | 9/10 | ebd. (`phase_lift`) |
| Gelb auf Rot (`phase_place_2`) | 5/10 | ebd. |
| Grün auf Gelb = voller Turm (`phase_place_3`) | 5/10 | ebd. |
| Schritte bis Erfolg | 518–547 (ca. 17–18 s), Episode 8: 1018 (ca. 34 s) | ebd. (`num_steps`) |
| Arm-Jerk (Mittel) | 650 | ebd. (`arm_jerk_rms`) |
| Trainingsschritte gesamt | 150.000: 30k ab Basis (X1), +60k bis 90k (X1c), +60k bis 150k (X1c2) | `Dokumentation/Training/experiments.md` |
| Laufzeit Expert-Mix bis 150k | 6,9 h (24.692 s), `train_loss` 0,019 | `<GROOT_OUTPUTS>/finetune_cubestack_x1c2.log` |
| Trainingsdaten | 591 Episoden (541 Expert + 50 Real), 334.633 Frames, 30 Hz | `lerobot_cubestack_x1/meta/info.json` |
| Statistische Einordnung | n = 10 je Checkpoint, der Sprung 1 → 5 ist unsicher | – |

Verlauf aller Checkpoints (Physik B, wide, 40 s, 10 Ep.):

| Modell (Gesamtschritte) | Erfolg je Checkpoint |
|---|---|
| Expert-Mix 40k / 50k / 60k / 70k / 80k / 90k (X1c) | 0 / 0 / 1 / 1 / 1 / 1 von 10 |
| Expert-Mix 100k / 110k / 120k / 130k / 140k / **150k** (X1c2) | 0 / 0 / 0 / 1 / 1 / **5** von 10 |
| Expert-Mix Chunk-40 10k / 20k / 30k (X1h40) | 0 / 0 / 3 von 10 |

## Neues Material

- **Abbildung C11b** (neu): `C_Training/C11b_loss_x1_bis_x1c2.png` + CSV. Loss über 150k Schritte mit Lernraten-Sprüngen und Closed-Loop-Erfolg als Balken. Ersetzt C11 als Hauptfolie zum Training.
- **Abbildung D17b** (aktualisiert, inkl. Expert-Mix 150k): `D_Evaluation/D17b_vergleich_x1c_x1h40.png`.
- **Abbildung D15** (Trichter, inkl. Expert-Mix bis 150k): `D_Evaluation/D15_teilmetrik_trichter.png`.
- **Video**: `Material/videos/it4_x1c2_60k_ep010_ERFOLG.mp4` (schnellster Erfolg, 518 Schritte). Weitere: `eval_results/experiments/X1c2_60000_wide_B/episode_{003,004,005,008,010}_grid.mp4`.
- **Modell auf Hugging Face**: `Fichtl00/GR00T-N1.7-CubeStack-X1` (Root = Expert-Mix 150k, alle Expert-Mix-Checkpoints unter `checkpoints/` mit den internen Ordnernamen X1, X1c, X1c2, X1h40, Lizenz NVIDIA Open Model License).

## Folien, die angepasst werden müssen

| Folie / Beleg | Was ändern |
|---|---|
| Ergebnis / Fazit | Bestes Modell Expert-Mix 150k mit 5/10 statt Expert-Mix 90k (1/10) bzw. Expert-Mix Chunk-40 (3/10) |
| Training (C11) | C11b statt C11 verwenden: zeigt Expert-Mix bis 150k und den Erfolg pro Checkpoint |
| Vergleich (D17b) | Kernaussage: beide Hebel wirken (siehe oben) |
| Projekt in Zahlen (F24) | Trainingsläufe +2 in `F24_trainingslaeufe.csv` nachgetragen (Expert-Mix Chunk-40 30k, Expert-Mix bis 150k); Expert-Mix Chunk-40 bis 90k (X1h40c) läuft. Der Fließtext in F24_projekt_in_zahlen.md hat Stand 16.12. 00:15 |
| Meilensteine (F25) | aktualisiert: 16.12. Expert-Mix Chunk-40 30k (3/10), Expert-Mix 150k (5/10), Chunk-40 bis 90k läuft |
| Warteschlange (F26) | veraltet (Stand 00:09); auf der Folie weglassen oder durch „Expert-Mix Chunk-40 bis 90k läuft“ ersetzen |
| Ausblick | (1) Expert-Mix Chunk-40 bis 90k: Chunk 40 länger trainiert, läuft seit 16.12. 17:33, Ergebnis ca. 17.12. 03:00. (2) Multitask-Megamix auf Expert-Daten weitertrainieren. (3) Mehr Episoden je Checkpoint (n = 10 ist zu wenig). (4) Transfer auf den realen G1 |
