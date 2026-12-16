# C12 Einheitliche Loss-Werte je Lauf

EMA mit alpha = 0.98 auf die geloggten Punkte (Startwert = erster Logpunkt), Skript `Belege/_scripts/C_training_belege.py` (Funktion `ema` aus `belege_style.py`).
GR00T loggt alle 10 Schritte (alpha 0,98 ≈ Fenster ~50 Logs ≈ 500 Schritte), UnifoLM alle 50 Schritte (≈ 2.500 Schritte). GR00T-Loss (Flow-Matching, GR00T-Normierung) und UnifoLM-`action_dit_loss` sind **nicht direkt vergleichbar**; auch innerhalb GR00T unterscheiden sich Daten und Aktionsformat.

| Lauf | Modell | Schritte_letzter_Log | Log_Intervall_Schritte | EMA_Endwert | letzter_Rohwert | Mittel_letzte_10_Logs | train_loss_Mittel_Log |
|---|---|---|---|---|---|---|---|
| synth-abs | GR00T N1.7 | 3000 | 10 | 0,2318 | 0,1998 | 0,1874 | 0,4813 |
| synth-rel | GR00T N1.7 | 3000 | 10 | 0,161 | 0,1478 | 0,1404 | 0,3361 |
| cotrain-abs | GR00T N1.7 | 6000 | 10 | 0,0732 | 0,0856 | 0,0721 | 0,219 |
| cotrain-rel | GR00T N1.7 | 6000 | 10 | 0,079 | 0,0892 | 0,0783 | 0,2039 |
| Multitask-Megamix Probelauf (val1h) | GR00T N1.7 | 8000 | 10 | 0,0732 | 0,0647 | 0,0792 | 0,1713 |
| Multitask-Megamix 324k | GR00T N1.7 | 324000 | 10 | 0,0299 | 0,0358 | 0,0307 | 0,0532 |
| Synth-abs Hand-Kommandos (30 Hz) | GR00T N1.7 | 3000 | 10 | 0,3699 | 0,3209 | 0,3158 | 0,642 |
| Co-Training Hand-Kommandos | GR00T N1.7 | 6000 | 10 | 0,0642 | 0,0771 | 0,0639 | 0,2317 |
| Co-Training Hand-Hold | GR00T N1.7 | 6000 | 10 | 0,0661 | 0,078 | 0,0654 | 0,2258 |
| Co-Training Hand-Hold Synth×3 | GR00T N1.7 | 6000 | 10 | 0,0657 | 0,0844 | 0,0676 | 0,2266 |
| Expert-Mix 30k | GR00T N1.7 | 30000 | 10 | 0,0207 | 0,0171 | 0,0229 | 0,0695 |
| Expert-Mix 90k (+60k ab 30k) | GR00T N1.7 | 60000 | 10 | 0,0136 | 0,0106 | 0,0142 | 0,0266 |
| Expert-Mix 150k (+60k ab 90k) | GR00T N1.7 | 60000 | 10 | 0,0122 | 0,009 | 0,0126 | 0,0186 |
| Expert-Mix Chunk-40 30k | GR00T N1.7 | 30000 | 10 | 0,0199 | 0,018 | 0,0199 | 0,0629 |
| UnifoLM nur Action-Head | UnifoLM-VLA | 26000 | 50 | 0,0732 | 0,1879 | 0,07 | – |
| UnifoLM real | UnifoLM-VLA | 30000 | 50 | 0,0072 | 0,0041 | 0,0054 | – |
| UnifoLM mix | UnifoLM-VLA | 30000 | 50 | 0,0081 | 0,0076 | 0,0068 | – |

Quellen je Zeile: Spalten `Quelle` und `Log` in `C12_loss_endwerte.csv`.
