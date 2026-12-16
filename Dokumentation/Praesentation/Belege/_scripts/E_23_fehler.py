"""Beleg 23: Fehler in der Pipeline mit Datum, Entdeckung, Folgen und Fix. Schreibt E23_pipeline_fehler.csv und
die Tabelle in E23_pipeline_fehler.md (Belege/E_LessonsLearned/). Inhalte aus der Doku (Quelle je Zeile).
Aufruf: python E_23_fehler.py"""
import csv
import sys as _sys, os as _os2; _sys.path.insert(0, _os2.path.dirname(_os2.path.abspath(__file__)))
from belege_style import REPO, BELEGE, HOME, GROOT_OUTPUTS, UNIFOLM_OUTPUTS, DATA_ROOT, WORK_LOGS, ext  # noqa: E402

OUT = REPO + "/Dokumentation/Praesentation/Belege/E_LessonsLearned"
T = "Dokumentation/Training/"
S = "Dokumentation/Simulation/"
# Nr, Datum, Bereich, Fehler, Entdeckt durch, Folgen fuer Ergebnisse, Fix, Quelle
F = [
    ("15.08.2026", "Training UnifoLM", "Optimizer wurde vor dem Einfrieren des VLM gebaut; DeepSpeed bekam eine leere Parametergruppe",
     "Absturz beim Trainingsstart", "Nur Verzögerung, kein Ergebnisfehler",
     "Freeze vor dem Optimizer, ZeRO-Stufe 0", T + "unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md §5.3"),
    ("15.–17.08.2026", "Training UnifoLM", "Checkpoints ohne Optimizer-/Scheduler-Zustand, Platte voll bei Schritt ~26.000",
     "Trainingsabbruch", "Action-Head-Lauf endet bei 24.000 statt 30.000 Schritten; echtes Fortsetzen nicht möglich",
     "Platte erweitert; Fortsetzen nur als Neu-Initialisierung", T + "unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md §6, §6.2"),
    ("30.08.2026", "Eval-Brücke UnifoLM (DDS)", "vla_dds_client: Hand-Kommandos nie angewendet, rechte Hand in falscher Reihenfolge, Proprio falsch zusammengesetzt",
     "Code-Review der Brücke", "Ohne Fix hätte die Hand nie Befehle bekommen; SHM-Brücke hing später (RAM bis 90 GB) → Architekturwechsel",
     "Eigener Hand-Kanal, Permutation, _compose_dex3_proprio; später HTTP-Server statt SHM",
     S + "cube_stack_eval_env.md (3 reale Bugs); " + T + "unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md §8.1; git 88d74ab"),
    ("13.09.2026", "Daten (Teleop-Export)", "observation.state 57- statt 28-dimensional (alle 43 Gelenke unsortiert + EE-Pose)",
     "Kollege beim Training", "Export unbrauchbar; Neu-Rendern hätte 16 → 11 erfolgreiche Demos ergeben (Physik nicht deterministisch)",
     "Gelenkauswahl in der Env, remap_state_28dim.py für Altdaten", S + "1_cube_stack_teleop_env.md (State-Dim-Fix); git c2bb7f5"),
    ("13.09.2026", "Daten (Teleop-Export)", "Hand-Gelenkreihenfolge im State ≠ Action-Term (13 von 14 Hand-Dimensionen vertauscht)",
     "Verifikations-Check eines Kollegen", "State und Action der Hände passten nicht zusammen",
     "Neue Konstante STATE_JOINTS_ORDERED", S + "1_cube_stack_teleop_env.md (Nachtrag); git 331fb73"),
    ("13.09.2026", "Eval-Env", "Falsche Reset-Pose: Arme/Hände auf USD-Default (~0 rad), Articulation.reset() schreibt keinen Gelenkzustand",
     "Erster Closed-Loop-Lauf UnifoLM real", "Arme blieben angehoben, 0/5",
     "Startpose = DATASET_INIT_STATE + Event reset_robot_joints", S + "cube_stack_eval_env.md (2 reale Bugs, Nr. 1); git 8c12797"),
    ("13.09.2026", "Eval-Env", "Doppelter Action-Offset: use_default_offset=True addierte die Startpose zu absoluten Zielen",
     "dataset_statistics.json: action ≈ proprio, also absolute Ziele", "Alle Ziele systematisch verschoben",
     "use_default_offset=False", S + "cube_stack_eval_env.md (2 reale Bugs, Nr. 2); git 8c12797"),
    ("Sept. 2026 (≤ 13.09.)", "Eval-Brücke UnifoLM (HTTP)", "requests.post ohne Content-Type → 422 beim ersten Request",
     "Erster Request", "Keine", "Header gesetzt", T + "unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md §8.2"),
    ("09.10.2026", "Daten (Multitask-Megamix)", "> 1000 Episoden in chunk-000 und veraltete stats.json des 16-Episoden-Datensatzes",
     "FileNotFoundError im Trainer; Prüfung der Stats", "Vor dem Training behoben",
     "chunk-001 …, Stats gelöscht und neu berechnet", T + "groot_n17_megamix_finetuning.md §1, §2"),
    ("Okt. 2026 (≤ 16.10.)", "Eval-Env", "velocity_limit wird von impliziten Aktuatoren ignoriert",
     "Geschwindigkeits-Sweep ohne sichtbaren Unterschied", "Velocity-Stufen im Stability-Sweep ohne Wirkung, also nicht aussagekräftig",
     "velocity_limit_sim setzen", T + "groot_n17_megamix_finetuning.md §5.1"),
    ("Okt. 2026 (≤ 16.10.)", "Eval (Executor)", "Hand-Multiplikator skaliert relativ zu 0 statt zur offenen Hand; Rückkopplung zur Faust",
     "Videos", "Läufe mit Multiplikator 1,2 (validation_v2, Stability-Sweep) verfälscht",
     "Multiplikator weggelassen", T + "groot_n17_megamix_finetuning.md §5.3; " + T + "closed_loop_stabilitaet.md §1"),
    ("13.12.2026", "Daten", "Synth-Hand-Labels = erreichter Folgezustand q[t+1] (keine Greifkraft)",
     "Replay-Test 0/16 gegen 10/16", "Alle Synth-Anteile seit Sept. (synth, cotrain, Multitask-Megamix) lehrten einen kraftlosen Griff",
     "Relabel auf kommandierte Handziele", T + "closed_loop_stabilitaet.md §1; Belege/E_LessonsLearned/E22_replay_test.md"),
    ("13.12.2026", "Daten", "Veraltete stats.json in lerobot_cubestack_groot_cotrain (= Stats des 16-Episoden-Synth-Datensatzes)",
     "Datenprüfung", "cotrain-abs/-rel (Sept.) normierten die 50 Real-Episoden mit falschen Grenzen",
     "Stats neu erzeugt", T + "closed_loop_stabilitaet.md (Kurzfassung)"),
    ("13.12.2026", "Daten", "Synth 50 Hz und Real 30 Hz gemischt, info.json meldet überall 50 Hz",
     "Datenprüfung", "Cotrain und Multitask-Megamix lernten zwei Zeitskalen (Chunk 0,32 s bzw. 0,53 s)",
     "Synth auf 30 Hz umgerechnet", T + "closed_loop_stabilitaet.md §3"),
    ("13.12.2026", "Eval-Env", "Dynamik ≠ Aufnahme: Arme 100/0,3, Würfel 0,1 kg mit Reibung 1,0",
     "Vergleich mit der Teleop-Env", "Alle Evals bis Okt. liefen mit anderer Physik als die Demos",
     "CUBESTACK_ACTUATORS=teleop, Würfelphysik der Aufnahme", T + "closed_loop_stabilitaet.md (Kurzfassung); " + S + "cube_stack_eval_env.md (Stand 2026-12-13)"),
    ("13.12.2026", "Sim (Kameras)", "Wrist-Referenzbilder zeigten den Dex1-Parallelgreifer statt der Dex3-Hand",
     "Kamerakalibrierung", "Frühere Bildvergleiche (UnifoLM frames_comparison) als Referenz untauglich",
     "6 Frames aus dem Dex3-Datensatz als Referenz", S + "camera_calibration.md (Referenzdaten)"),
    ("13.12.2026", "Sim (Kameras)", "Stereo-Versatz der Kopfkamera auf der falschen Achse (3 cm dahinter statt daneben); Tischkante zu nah",
     "Kamerakalibrierung", "Folge für frühere Läufe nicht quantifiziert (nicht dokumentiert)",
     "Versatz (0, ±0,03, 0), Tischkante x = 0,20 m", S + "camera_calibration.md (Befund 1, 3)"),
    ("13.12.2026", "Eval-Metrik", "place_3 nie gezählt (Env setzt sich im Erfolgsschritt zurück); reach/contact trivial erfüllt",
     "Kalibrierung R3b, Review E1", "Phasenmetrik vor dem Fix zu optimistisch bzw. unvollständig",
     "mark_success(); reach/contact erst nach > 3 cm Handbewegung", T + "experiments.md (R3b, E1); " + T + "status.md (13.12.)"),
    ("13.12.2026", "Eval (Orakel)", "Orakel-Griff v1 schloss wegen veralteter Körperpositionen schon in Schritt 2–4",
     "Auswertung O3", "O3 (0/10) ungültig", "v2: kein Schließen vor Schritt 25", T + "experiments.md (O3)"),
    ("13.–14.12.2026", "Replay (Hand-Labels)", "Squeeze-Variante clippte alle Frames auf Isaac-Lab-Soft-Grenzen",
     "Gelenkgrenzen-Prüfung L2", "R6 squeeze 0,1/0,2/0,3 (je 7/16) ungültig", "Modus interval", T + "experiments.md (R6, L2)"),
    ("14.12.2026", "Experte (IK)", "URDF-Modell 4,4 cm über der Sim, IK-Ziele zu tief (Daumen schlug auf den Tisch)",
     "Nutzerbeobachtung im Video", "Läufe E1a–E1c ungültig", "Laufzeit-Kalibrierung Modell → Sim",
     T + "experiments.md (E1a/E1b/E1c); " + T + "status.md (14.12. Mittag)"),
    ("15.12.2026 (Nacht)", "Replay-Werkzeug (Experte)", "Würfel-Teleport beim Replay-Reset: überlappende Startposen, PhysX schob Würfel 7–18 cm weg",
     "Erster Replay-Lauf nur 20 %", "Gate-Replay zunächst fälschlich niedrig; kein Datenfehler",
     "Würfel parken, dann setzen, 25 Halteschritte → 10/10", T + "status.md (15.12. Nacht); " + T + "experiments.md (E4_replayfix)"),
    ("15.12.2026", "Eval-Env", "episode_length_s = 20 s in der Env: längere Evals würden nach 20 s automatisch zurückgesetzt",
     "Umstellung der Eval auf 40 s", "Kein verfälschter Lauf gefunden: Läufe davor ≤ 20 s, erster 40-s-Lauf (X1_short2) schon mit Fix",
     "Eval setzt das Zeitlimit auf Eval-Dauer + 10 s", "Simulation/IsaacLab/scripts/tools/eval_cubestack_groot.py (Zeile ~462); "
     "scratchpad/eval_v6_X1_short2_wide_A.log ('Env-Zeitlimit 50.0 s')"),
    ("15.12.2026", "Eval-Env", "Reset zwischen Eval-Episoden: Arm kehrt im 1. Schritt Richtung Endpose der Vorepisode zurück",
     "Nutzerhinweis nach X1_short", "Alle Mehr-Episoden-Evals vor dem Fix ab Episode 2 (siehe E21)",
     "hard_reset(): Startpose halten bis < 0,02 rad, dann Würfel streuen", "Belege/E_LessonsLearned/E21_reset_fehler.md"),
    ("nicht dokumentiert", "Videos", "Datensatz-Videos mit mp4v (MPEG-4 Part 2) geschrieben; Real-Videos AV1",
     "nicht dokumentiert (Real-Videos für PowerPoint nach H.264 umkodiert)", "Abspielen in PowerPoint/Browsern unsicher; Training unberührt (torchcodec/PyAV lesen beide)",
     "Präsentationsvideos nach H.264 umkodiert; Eval-Videos sind H.264",
     "ffprobe synth_expert_v1/videos: mpeg4/mp4v; Dokumentation/Praesentation/real_blockstacking_videos/README.md; "
     "Simulation/IsaacLab/scripts/tools/expert_hdf5_to_lerobot.py (fourcc mp4v)"),
    ("offen", "Eval UnifoLM", "eval_cubestack_unifolm_vla.py nutzt weiter nur env.reset() (kein hard_reset)",
     "Code-Vergleich für diesen Beleg", "Neue UnifoLM-Evals hätten denselben Reset-Fehler", "offen",
     "Simulation/IsaacLab/scripts/tools/eval_cubestack_unifolm_vla.py (run_episode)"),
]
cols = ["nr", "datum", "bereich", "fehler", "entdeckt_durch", "folgen_fuer_ergebnisse", "fix", "quelle"]
with open(f"{OUT}/E23_pipeline_fehler.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(cols)
    for i, r in enumerate(F, 1):
        w.writerow([i, *r])
lines = ["| Nr. | Datum | Bereich | Fehler | Entdeckt durch | Folgen für Ergebnisse | Fix | Quelle |",
         "|---|---|---|---|---|---|---|---|"]
for i, r in enumerate(F, 1):
    lines.append("| " + " | ".join([str(i)] + [c.replace("|", "/") for c in r]) + " |")
HEAD = """# 23. Weitere Fehler in der Pipeline

Stand: 15.12.2026, 23:50. Erzeugt mit `Belege/_scripts/E_23_fehler.py`, Rohdaten: `E23_pipeline_fehler.csv`.
Jede Zeile nennt ihre Quelle (Pfade relativ zum Repo `Masterprojekt_G1_CubeStack/`, `scratchpad/` =
`$WORK_LOGS` (Sicherung der Arbeitslogs, nicht im Repo)). Datum = Tag der Entdeckung
bzw. des Fixes laut Doku oder git; wo nur ein Zeitraum belegt ist, steht der Zeitraum.

Reset-Fehler und Replay-Test haben eigene Belege (E21, E22).

"""
TAIL = """
## Einordnung für die Folie

- **Die folgenschwersten Fehler lagen in den Daten, nicht im Modell:** Hand-Labels ohne Greifkraft (Nr. 12),
  falsche Normierung (Nr. 13) und gemischte Raten (Nr. 14) betrafen alle Synth-Anteile von Sept. bis 13.12.
- **Die Eval-Env wich lange von der Aufnahme ab** (Nr. 6, 7, 10, 15, 24): Ergebnisse vor dem 13.12. sind
  deshalb kein sauberer Modellvergleich (vgl. „0 von 222“).
- **Viele Fehler fielen erst durch Gegenproben auf:** Replay der eigenen Labels, Kontrolle von Statistiken,
  Videos ansehen (Nutzerhinweise bei Nr. 21 und 24).
- **Offen:** UnifoLM-Eval ohne `hard_reset` (Nr. 26).
"""
open(f"{OUT}/E23_pipeline_fehler.md", "w").write(HEAD + "\n".join(lines) + "\n" + TAIL)
print(len(F), "Fehler")
