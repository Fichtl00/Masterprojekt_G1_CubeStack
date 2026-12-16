# 22. Zeitleiste „Replay-Test“: 0/16 gegen 10/16 (bzw. 11/16)

Stand: 15.12.2026, 23:50. Abbildungen und Tabellen erzeugt mit `Belege/_scripts/E_22_replay.py`; alle Erfolgszahlen
werden dort direkt aus den Replay-JSONs gelesen.

## Kurzfassung für die Folie

- **Frage:** Kann die Eval-Env überhaupt gelöst werden, wenn ein Modell seine Trainings-Labels perfekt vorhersagt?
- **Protokoll:** Die 16 erfolgreichen Teleop-Demos werden ohne Modell in der Eval-Env abgespielt, mit ihrem
  aufgezeichneten Startzustand. Arme: Ziel = aufgezeichneter Folgezustand `q[t+1]`. Hände: zwei Varianten.
  Erfolg = gleiches Kriterium wie in der Closed-Loop-Eval (xy < 3 cm, Höhe ±1 cm).
- **Ergebnis:** Mit den alten Hand-Labels (`q[t+1]`) **0/16**, mit den kommandierten Handzielen der Aufnahme **10/16**.
  Auf 30 Hz mit Hold-Abtastung **11/16** (bestes Ergebnis, Wiederholung bitgleich).
- **Ursache:** Beim Greifen blockiert der Würfel die Finger. Der erreichte Zustand bleibt an der Würfeloberfläche
  stehen, das Kommando schließt weiter. Die Greifkraft ist `Kp · (Ziel − q)`. Ist das Ziel der erreichte Zustand,
  gibt es keine Kraft. Ein Multiplikator hilft nicht (Gain 1,2/1,5/2,0: je 0/16).
- **Fix der Hand-Labels:** Synth-Hände auf das kommandierte Teleop-Ziel umgelabelt
  (`relabel_lerobot_hand_actions.py`), danach auf 30 Hz gebracht (`resample_lerobot_synth_fps.py`), Hand mit
  Hold-Abtastung (`--hand_variant hold`, Datensatz `…_v2hold`).
- **Grenze:** Ein starker Griff (Real-Greifvorlage, Squeeze) lässt sich nicht nachträglich auf die alten Armbahnen
  setzen (0/16). Daraus folgte der Skript-Experte mit eigenen Bahnen.

![Zeitleiste](E22_replay_zeitleiste.png)

## Zeitleiste

| Datum | Ereignis | Ergebnis | Beleg |
|---|---|---|---|
| 15.09.2026 | Synth-Datensätze `lerobot_cubestack_groot_{abs,cotrain}` erstellt; Hand-Label = `state[t+1]` (Abweichung 0) | – | `IsaacLab/Datasets/lerobot_cubestack_groot_abs/meta/info.json` (Änderungsdatum 15.09.); `Dokumentation/Training/closed_loop_stabilitaet.md` §1 |
| 09.10.2026 | Multitask-Megamix übernimmt denselben Synth-Anteil | – | `IsaacLab/Datasets/lerobot_groot_megamix/meta/info.json` (09.10.); `closed_loop_stabilitaet.md` §1 |
| 13.12.2026, 17:20 | R1: Replay mit `q[t+1]`-Händen | **0/16** | `eval_results/replay_upper_bound/replay_hand_next_state.json` |
| 13.12.2026, 17:20 | R3: Replay mit kommandierten Handzielen (Pink-IK `actions[:,14:28]`) | **10/16** | `eval_results/replay_upper_bound/replay_hand_recorded_action.json` |
| 13.12.2026, 17:28–17:38 | R2: `q[t+1]` × Gain 1,2 / 1,5 / 2,0 | je 0/16 | `eval_results/replay_upper_bound/replay_hand_next_state_gain_{1.2,1.5,2.0}.json` |
| 13.12.2026, 17:36–17:44 | Fix: Datensätze `*_handcmd`, `*_handcmd_30hz` (Hände kommandiert, 30 Hz, Stats neu) | – | `IsaacLab/Datasets/lerobot_cubestack_groot_*_handcmd*/meta/info.json`; `Dokumentation/Training/experiments.md` D1 |
| 13.12.2026, 17:44 | R4: kommandierte Labels auf 30 Hz, linear zurück auf 50 Hz | 6/16 | `eval_results/replay_upper_bound/replay_hand_recorded_action_30hz.json` |
| 13.12.2026, 21:05 | R3b: R3 wiederholt, mit Phasenmetrik (Kalibrierung) | 10/16 | `eval_results/experiments/R3b_calib/summary.json` |
| 13.12.2026, 23:40–23:47 | R5c linear + Hold 9/16, R5b Max-Schließen 7/16 | 9/16, 7/16 | `eval_results/experiments/R5c_linear_A/`, `R5b_maxclose_A/summary.json` |
| 14.12.2026, 00:09 | R5a Hold-Abtastung, Wiederholung bitgleich | **11/16** | `eval_results/experiments/R5a_hold_A{,_rep}/summary.json`; `experiments.md` R5a_hold_A_rep |
| 13.–14.12.2026 | Starke Griffe auf alten Bahnen: Vorlage (R6t), Squeeze (R6i) | 0/16 | `eval_results/experiments/R6t_*`, `R6i_*/summary.json`; `experiments.md` S3 |
| 14.12.2026, 00:33–00:43 | D4 `…_v2hold`: Replay direkt aus den Datensatz-Dateien | 11/16 | `eval_results/experiments/V2hold_replay_A/summary.json`; `experiments.md` D4 |
| 14.12.2026 | Co-Training Hand-Hold (Run 0b) auf v2hold trainiert; Kommando-Schließgrad bleibt 0,37 | 0/10 Closed Loop | `experiments.md` T1, E2_run0b |
| 15.12.2026, Nacht | Experten-Daten: Replay-Werkzeug zuerst 20 %, nach Fix (Würfel parken) 10/10 | 10/10 | `Dokumentation/Training/status.md` (15.12. Nacht); `experiments.md` E4_replayfix |
| 15.12.2026, Nacht | Gate E4: Labels A 86/100, B 95/100; ausgeführte Aktionen A 96/100, B 99/100 | Gate per Nutzerentscheid bestanden | `eval_results/experiments/E4_gate/gate.json`, `replay_executed/replay_exec_*.json`; `status.md` (15.12. Morgen) |

**Hinweis:** In den Replay-JSONs von `replay_upper_bound` ist `cube_final_pos_err_m` bei erfolgreichen Episoden nicht
aussagekräftig (Env schon zurückgesetzt), siehe `eval_results/replay_upper_bound/README.md`.

![Ergebnisse](E22_replay_ergebnisse.png)

## Was das Ergebnis bedeutet

- 10/16 ist die **Obergrenze** der alten Teleop-Daten in dieser Env, nicht 16/16: Kleine Startabweichungen summieren
  sich, die Fehlschläge liegen 1–5 cm neben dem Ziel (`eval_results/replay_upper_bound/README.md`).
- Alle Modelle, die auf Synth-Daten mit `q[t+1]`-Händen trainiert wurden (synth-abs/-rel, cotrain-abs/-rel, Synth-Anteil
  im Multitask-Megamix), konnten selbst bei perfekter Vorhersage nicht stapeln (`closed_loop_stabilitaet.md` §1).
- Ob der UnifoLM-mix-Synth-Anteil dieselben Labels hatte: **nicht dokumentiert** (die Doku nennt nur GR00T-Datensätze;
  `shift_state_to_action.py` erzeugt heute kommandierte Hände, der damalige Stand ist nicht belegt).

## Lesson Learned (Folientext)

- Vor jedem Training prüfen, ob die Labels die Aufgabe überhaupt lösen: Replay der Trainings-Labels als „perfekte Policy“.
- Bei Greifaufgaben ist das Kommando das Label, nicht der erreichte Zustand: Die Kraft steckt in der Differenz
  (im Einklang mit ACT, Zhao et al. 2023, siehe `trainingsmethodik_belege.md` Abschnitt 5).
- Der Test ist billig: 6 Replays lagen zwischen 17:20 und 17:44 (Dateizeitstempel). Die betroffenen Daten gab es seit dem 15.09.

## Dateien

- `E22_replay_zeitleiste.png` / `.csv`
- `E22_replay_ergebnisse.png` / `.csv` (Erfolg je Variante, mit Quelle und Zeitstempel)
- Skript: `Belege/_scripts/E_22_replay.py`
