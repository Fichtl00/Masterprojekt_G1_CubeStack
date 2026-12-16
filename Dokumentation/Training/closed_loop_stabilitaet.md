# Closed-Loop-Eval stabil bekommen: Diagnose, Hebel, Datenkorrektur

Stand 2026-12-13. Ausgangslage: In der Closed-Loop-Eval gab es bisher **0 Erfolge in 222 Episoden**
über rund 46 Konfigurationen ([`gesamt_validierung.md`](gesamt_validierung.md)). Das Muster war
immer gleich: Die Hand erreicht den richtigen Würfel, dann misslingt der Griff. Die Hand bleibt zu
offen, schließt sich zur Faust oder schiebt den Würfel weg.

Dieses Dokument beantwortet drei Fragen:
1. Kann die Eval-Env überhaupt gelöst werden?
2. Welche der Stabilisierungs-Hebel (Chunk-Länge, Frequenz, Glättung, Δ-Skalierung) wirken?
3. Was muss an den Trainingsdaten korrigiert werden?

## Kurzfassung

| Befund | Wirkung | Maßnahme |
|---|---|---|
| **Synth-Hand-Labels ohne Greifkraft**: `action = state[t+1]` (erreichter statt kommandierter Zustand) | Selbst ein perfektes Replay schafft **0/16**, mit kommandierten Handzielen **10/16** | Relabel: [`relabel_lerobot_hand_actions.py`](../../Simulation/IsaacLab/scripts/tools/relabel_lerobot_hand_actions.py) |
| **Gemischte Raten**: Synth 50 Hz, real 30 Hz, im selben Datensatz | Ein Chunk von 16 Schritten = 0,32 s (Synth) oder 0,53 s (real) | Synth auf 30 Hz: [`resample_lerobot_synth_fps.py`](../../Simulation/IsaacLab/scripts/tools/resample_lerobot_synth_fps.py); Eval mit `--policy_fps 30` |
| **Veraltete `stats.json` in `lerobot_cubestack_groot_cotrain`**: identisch mit den Stats des 16-Episoden-Synth-Datensatzes | Die 50 Real-Episoden wurden mit falschen Grenzen normalisiert | Stats neu erzeugen (macht `resample_lerobot_synth_fps.py --gr00t_dir`) |
| **Eval-Env-Dynamik ≠ Aufnahme**: weiche Arme (100/0,3), Würfel 0,1 kg mit Reibung 1,0 | Andere Bewegung und anderer Kontakt als in den Demos | Env auf Teleop-Aktuatoren und Würfelphysik der Aufnahme gesetzt (Default `CUBESTACK_ACTUATORS=teleop`) |
| Ruckeln an Chunk-Grenzen | Arm-Jerk ≈ 2300 (Modell) gegenüber ≈ 490 (Demos) | Temporal Ensembling senkt ihn auf ≈ 1900; Erfolg bringt das allein nicht |
| Hand-Multiplier (global) | Ersetzt fehlende Greifkraft nicht: Replay mit Gain 1,2/1,5/2,0 → 0/16 | Nicht weiterverfolgen; Daten korrigieren |

Mit den bestehenden Checkpoints ist kein Erfolg zu erwarten: Die Ursache steckt in den
Trainingsdaten, nicht in der Ausführung. Nächster Schritt ist ein neues Finetuning auf den
korrigierten Daten (siehe [Weiteres Vorgehen](#weiteres-vorgehen)).

## 1. Ist die Eval-Env lösbar? Replay-Obergrenze

Die 16 erfolgreichen Teleop-Demos werden mit ihrem aufgezeichneten Startzustand in der Eval-Env
`…-CubeStack-JointSpaceV2` abgespielt. Die Arme bekommen als Ziel immer den Folgezustand `q[t+1]`.
Das entspricht einem Modell, das seine Trainings-Labels perfekt vorhersagt. Details, Videos und
Rohdaten liegen in [`eval_results/replay_upper_bound/`](../../eval_results/replay_upper_bound/README.md).

| Hand-Ziel im Replay | Erfolg |
|---|---|
| `q[t+1]` (erreichter Folgezustand = bisheriges Synth-Label) | **0/16** |
| `q[t+1]` × Gain 1,2 / 1,5 / 2,0 (relativ zur offenen Hand) | 0/16 / 0/16 / 0/16 |
| kommandiertes Teleop-Handziel (Pink-IK `actions[:, 14:28]`) | **10/16** |
| kommandiertes Handziel, auf 30 Hz reduziert und wie im Executor zurück auf 50 Hz interpoliert | **6/16** (meist landet der oberste, grüne Würfel ≈ 10 cm daneben) |

![Replay-Vergleich](../../eval_results/replay_upper_bound/batch01_demo_1_vergleich_frames.png)

*Oben mit `q[t+1]`: Der gelbe Würfel rutscht aus der Hand, der rote wird nur geschoben. Unten
mit kommandierten Handzielen bei identischer Armbewegung: Der Stapel steht.*

**Warum:** Beim Greifen blockiert der Würfel die Finger. Der erreichte Zustand bleibt an der
Würfeloberfläche stehen, während das Kommando weiter schließt. Meist sind das 0,05–0,1 rad,
in Spitzen bis 1,3 rad. Der PD-Antrieb erzeugt die Kraft `Kp · (Ziel − q)`. Ist das Ziel der
erreichte Zustand, entsteht keine Greifkraft. Das gilt exakt für die Datensätze
`lerobot_cubestack_groot_{abs,cotrain}` und den Synth-Anteil von `lerobot_groot_megamix`:
Dort ist `action[t] = state[t+1]` mit Abweichung 0.

**Warum ein Multiplier nicht hilft:** Der Unterschied zwischen Kommando und Zustand tritt nur in
1–7 % der Frames auf (Kontaktphasen) und vor allem an den Daumen. Das Vorzeichen ist je Gelenk
verschieden. Pro Gelenk bräuchte es Faktoren von 1,15–2,2. Ein globaler Faktor schließt die
Finger dagegen in der ganzen Episode weiter, auch beim Anfahren, und trifft die Kontaktphase
nicht. Der bisherige `--hand_action_multiplier` skaliert außerdem relativ zu 0 statt zur offenen
Hand. Die Start-Handpose der Eval-Env ist aber nicht 0 (z. B. Daumen 1,01 rad). Er verstellt also
schon die Startpose.

Mögliche Workarounds zur Inferenzzeit, falls ein Modell nicht neu trainiert werden kann:
- **Kontakt-Offset**: Wenn die Finger trotz Schließkommando stehen bleiben (Ziel ≈ Zustand,
  Geschwindigkeit ≈ 0, Schließgrad über einer Schwelle), wird ein fester Offset in
  Schließrichtung addiert. Ein Offset Δ ergibt die Kraft ≈ `Kp·Δ`. Das ist explizite
  Greifkraftregelung.
- **Greif-Synergie**: Das Modell liefert nur noch einen Öffnungsgrad, eine feste Handsynergie
  inklusive Schließ-Offset setzt ihn in Gelenkziele um.

Beides ist Handarbeit für einen Datenfehler. Die saubere Lösung sind korrigierte Labels.

## 2. Die Hebel der Folie, gemessen

Gemessen mit GR00T megamix (`checkpoint-324000`) in der korrigierten Eval-Env
(Teleop-Aktuatoren, Würfel 0,05 kg mit Reibung 3,0/2,5, neue Kameras), je 5 Episoden à 600
Schritte. Ergebnisse liegen in [`eval_results/groot_cubestack/validation_v5_executor/`](../../eval_results/groot_cubestack/validation_v5_executor/).
Jerk = RMS der dritten Ableitung der Arm-Gelenkpositionen. Bei den Demos liegt er bei ≈ 490.

| Konfiguration | Hebel | Erfolg | Arm-Jerk RMS |
|---|---|---|---|
| A: Chunk 16, ohne Resampling (bisher) | -- | 0/5 | ≈ 5000 (Arm 0,76 rad/s, 1,5× zu schnell) |
| B: Chunk 16, `--policy_fps 30` | Frequenz | 0/5 | ≈ 2300 |
| C: Chunk 8, `--policy_fps 30` | Chunk-Länge | 0/5 | ≈ 2700 |
| D: Chunk 8, `--policy_fps 30`, `--temporal_ensemble_m 0.01` | Glättung | 0/5 | ≈ 1900 |
| E: wie B, Prompt „stack three block“ (Real-Datensatz-Prompt) | Konditionierung | 0/5 | ≈ 1950 |

Einordnung der vier Hebel:
0. **Resampling** (A → B): Erst damit stimmt das Tempo (0,76 → 0,53 rad/s, Demos 0,52), und der
   Jerk halbiert sich. Das ist der wichtigste Ausführungs-Hebel.
1. **Chunk-Länge 16 → 8**: Häufigeres Neuplanen bringt mehr Chunk-Grenzen und damit mehr Sprünge
   (C ruckelt mehr als B). Allein sinnvoll ist das nur zusammen mit Ensembling.
2. **Frequenz**: Die Ursache ist hier kein Inferenz-Takt, sondern die **Zeitskala der Daten**.
   Ohne Resampling spielt die 50-Hz-Env einen 30-Hz-Chunk 1,67× zu schnell ab. Der Executor
   ([`cubestack_chunk_executor.py`](../../Simulation/IsaacLab/scripts/tools/cubestack_chunk_executor.py))
   interpoliert deshalb mit `--policy_fps` auf den Env-Takt. Mit 30 Hz passt die
   Arm-Geschwindigkeit (0,52–0,55 rad/s) zu den Demos (0,52 rad/s).
3. **Glättung / Temporal Ensembling** (ACT): Das senkt den Jerk um rund 30 % ohne die
   Verzögerung eines EMA. Empfohlen für alle weiteren Evals: Chunk 8 + `m = 0.01`.
   Mit dem Real-Prompt („stack three block“, E) wird megamix ähnlich glatt, ohne Ensembling.
4. **Δ-Skalierung mit k**: Das betrifft nur Modelle mit relativen Arm-Actions (`*_rel`). Ein
   k ≠ 1 kompensiert eine falsche Zeitskala und wird nach dem Resampling auf 30 Hz überflüssig.
   Nicht getestet.

Die Hebel 1–4 beeinflussen, **wie** eine Trajektorie ausgeführt wird. Den Griff retten sie
nicht, solange die Trainings-Labels keine Greifkraft enthalten.

## 3. Raten zusammenführen (30 Hz vs. 50 Hz)

Die realen Unitree-Daten haben 30 Hz, die Synth-Teleop-Aufnahme 50 Hz. In
`lerobot_cubestack_groot_cotrain` und `lerobot_groot_megamix` liegen beide gemischt, obwohl
`info.json` überall `fps: 50` angibt. Die Timestamps der Real-Episoden laufen in 1/30 s.
GR00T sampelt Action-Chunks über Frame-Indizes, nicht über Zeit
(`delta_indices = range(16)`, Videos per `get_frames_by_indices`). Dasselbe Modell lernt also für
Synth eine 0,32-s- und für Real eine 0,53-s-Vorausschau, ohne sie unterscheiden zu können.
Unterscheiden lassen sich die Quellen nur indirekt über den Prompt: Synth nutzt „Pick up the
cubes and stack them.“, Real „stack three block“.

Möglichkeiten:

| Ansatz | Bewertung |
|---|---|
| Nur zur Inferenzzeit resamplen (`--policy_fps`) | Reicht bei Modellen mit **einer** Datenrate. Bei gemischten Datensätzen bleibt die Zeitskala mehrdeutig. |
| **Synth-Daten auf 30 Hz umrechnen** (gewählt) | Alle Trainingsdaten haben 30 Hz, wie der reale Roboter. Die Umrechnung ist offline möglich, ohne neue Teleop-Aufnahme. |
| Real-Daten auf 50 Hz hochrechnen | Erfindet Zwischenframes in den Bildern. Verworfen. |
| Eval-Env auf 30 Hz Regeltakt (`sim.dt = 1/180`, `decimation = 6`) | Spart das Resampling in der Eval. Optional; mit `--policy_fps 30` gleichwertig. |

**Umrechnung** ([`resample_lerobot_synth_fps.py`](../../Simulation/IsaacLab/scripts/tools/resample_lerobot_synth_fps.py)),
mit s = 50/30:
- `state[k]` wird bei Frame k·s interpoliert.
- Arm-Action `action[k]` = State bei (k+1)·s, also weiterhin der Folgezustand, jetzt im 30-Hz-Raster.
- Hand-Action = kommandiertes Ziel bei (k+1)·s − 1. So bleibt die Kopplung „Kommando führt zum
  nächsten Zustand“ erhalten.
- Bilder: nächstliegender 50-Hz-Frame. Der Versatz beträgt höchstens 6,7 ms; jeder dritte Frame
  trifft exakt.
- Index-Spalten, `episodes.jsonl` und `info.json` werden neu geschrieben. Die Stats erzeugt GR00T
  selbst mit `gr00t/data/stats.py`.

Real-Episoden bleiben unverändert (Hardlinks).

## 4. Korrigierte Datensätze (lokal, nicht hochgeladen)

Unter `<DATA_ROOT>/` (lokal, nicht im Repo; Übersicht in [`Data/README.md`](../../Data/README.md)):

| Datensatz | Inhalt | Episoden / Frames |
|---|---|---|
| `lerobot_cubestack_groot_abs_handcmd` | Synth, kommandierte Hände, neue Kameras, 50 Hz | 16 / 5325 |
| `lerobot_cubestack_groot_abs_handcmd_30hz` | dasselbe auf 30 Hz | 16 / 3195 |
| `lerobot_cubestack_groot_cotrain_handcmd_30hz` | 16 Synth (korrigiert, 30 Hz) + 50 Real (unverändert), Stats neu | 66 / 52499 |
| `lerobot_groot_megamix_handcmd_30hz` | Megamix mit korrigiertem Synth-Anteil, alles 30 Hz (nur `cam_left_high` als Video, wie das Original) | 3168 / 2590710 |

Quelle der kommandierten Handziele sind die Teleop-HDF5-Dateien `batch01/…_successful_28dim_v2.hdf5`
und `batch02/…_28dim_v2.hdf5`. Daraus wurden nur Actions und States als
`cubestack_synth_handcmd_src/*.hdf5` exportiert. Die Zuordnung erfolgt über exakten Abgleich von
`observation.state`, nicht über Episodennummern. In `meta/relabel_info.json` und
`meta/resample_info.json` steht, was pro Episode geändert wurde.

Für HDF5-basierte Pipelines (z. B. UnifoLM-VLA) erzeugt
[`shift_state_to_action.py`](../../Simulation/IsaacLab/scripts/tools/shift_state_to_action.py)
dieselben korrigierten Joint-Space-Actions direkt aus der Teleop-HDF5 (Default
`--hand_source recorded_action`).

## Weiteres Vorgehen

> Stand der Umsetzung: Schritt 1 ist erledigt (S1 im Experiment-Log, 0/5). Schritt 2 ist trainiert
> (Co-Training Hand-Kommandos, intern Run 0 / T0), die Closed-Loop-Eval steht aus. Alle validierten Schritte und Ergebnisse stehen in
> [`experiments.md`](experiments.md).

1. **Synth-abs neu finetunen** auf `lerobot_cubestack_groot_abs_handcmd_30hz`. Die Einstellungen
   bleiben wie beim bisherigen `cubestack_abs`: Basis `nvidia/GR00T-N1.7-3B`, 3000 Schritte,
   Batch 8, lr 1e-4, rund 25 min auf der L40S. Eval mit `--policy_fps 30 --action_horizon 8
   --temporal_ensemble_m 0.01`. Das ist der direkte Test der Datenkorrektur gegenüber dem alten
   synth-abs (0/5).
2. **Cotrain neu finetunen** auf `lerobot_cubestack_groot_cotrain_handcmd_30hz`, 6000 Schritte, rund 50 min.
3. **Multitask-Megamix 324k**: Statt neu zu trainieren (38 h) wird `megamix_full/checkpoint-324000` auf dem
   korrigierten Cotrain-Datensatz weitertrainiert, einige tausend Schritte. Ein volles Retraining
   auf `lerobot_groot_megamix_handcmd_30hz` lohnt erst, wenn 1./2. greifen.
4. **UnifoLM-VLA mix**: Der Synth-Anteil wird mit `shift_state_to_action.py` aus der HDF5 neu
   erzeugt und dann auf 30 Hz gebracht. Erst danach wird erneut trainiert.
5. Erfolgsmaß jeweils gegen die Replay-Obergrenze von 10/16 lesen.

## Werkzeuge

| Skript | Zweck |
|---|---|
| [`replay_demos_in_eval_env.py`](../../Simulation/IsaacLab/scripts/tools/replay_demos_in_eval_env.py) | Replay-Obergrenze. `--hand_source {next_state,recorded_action}`, `--hand_gain`, `--label_fps`, `--video_dir` |
| [`cubestack_chunk_executor.py`](../../Simulation/IsaacLab/scripts/tools/cubestack_chunk_executor.py) | Chunk-Ausführung für beide Eval-Skripte: `--policy_fps`, `--action_horizon`, `--temporal_ensemble_m`, `--action_smoothing_alpha`. Bewegungsmetriken (Jerk, Zielsprünge) im `results.json` |
| [`eval_cubestack_groot.py`](../../Simulation/IsaacLab/scripts/tools/eval_cubestack_groot.py), [`eval_cubestack_unifolm_vla.py`](../../Simulation/IsaacLab/scripts/tools/eval_cubestack_unifolm_vla.py) | Closed-Loop-Eval. Prüfen nach jedem Reset die Startpose (`reset_max_dev_rad`, typisch 0,075 rad durch Einschwingen unter Schwerkraft) |
| [`relabel_lerobot_hand_actions.py`](../../Simulation/IsaacLab/scripts/tools/relabel_lerobot_hand_actions.py) | Hand-Actions der Synth-Episoden in GR00T-LeRobot-Datensätzen → kommandierte Ziele, optional neue Videos |
| [`resample_lerobot_synth_fps.py`](../../Simulation/IsaacLab/scripts/tools/resample_lerobot_synth_fps.py) | Synth-Episoden 50 → 30 Hz, Stats mit GR00T neu |
| [`shift_state_to_action.py`](../../Simulation/IsaacLab/scripts/tools/shift_state_to_action.py) | Joint-Space-Actions aus Teleop-HDF5 (Hände kommandiert) |

Aktuatoren der Eval-Env: `CUBESTACK_ACTUATORS=teleop` (Default; Arme 750/10, Hände 60/4, Solver
8/1 wie in der Teleop-Env) oder `soft` (alter Stand: Arme 100/0,3, Hände 100/4,47, mit
`GROOT_ARM_DAMPING` und `GROOT_VEL_LIMIT_SCALE`).
