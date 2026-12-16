# R3b: Fehlschläge der 50-Hz-Replays (6 von 16, Schritt 3.3)

Alle Fehlschläge in `batch02` (`dataset_g1_1_cube_stack_28dim_v2.hdf5`). Endlage aus den Replay-Logs, Aufnahme-Endlage zum Vergleich.

| Demo | Ursache |
|---|---|
| demo_4, demo_6 | Gelb liegt korrekt auf Rot; Grün wird nie angehoben (max. 2,3 cm, nur angestoßen) → Griff an Grün scheitert |
| demo_10 | Gelb landet 5,6 cm neben Rot und kippt; Grün wird nicht gegriffen |
| demo_2 | Gelb 5,8 cm neben Rot, gekippt; Grün landet danach auf Rot |
| demo_11, demo_9 | Gelb 5,4–5,6 cm neben Rot auf dem Tisch; Grün landet danach auf Rot |

Bild: 2× Griff an Grün scheitert, 4× verfehlt Gelb Rot um gleichbleibend ≈ 5,5 cm. Der gleichbleibende Versatz spricht für
Rutschen des gelben Würfels im schwachen Synth-Griff beim Transport/Loslassen, nicht für einen Armfehler (Arm-MAE 0,0035 rad).
