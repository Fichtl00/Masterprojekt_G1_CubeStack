"""Beleg 22: Replay-Test (perfekte Policy = Trainings-Labels abspielen). Liest die Erfolgszahlen direkt aus den
Replay-JSONs und schreibt E22_replay_ergebnisse.csv/.png und E22_replay_zeitleiste.csv/.png nach
Belege/E_LessonsLearned/. Aufruf: python E_22_replay.py"""
import sys, os, json, csv, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E_F_timeline import timeline
from belege_style import *  # noqa: F401,F403

MP = REPO
ER = f"{MP}/eval_results"
OUT = f"{MP}/Dokumentation/Praesentation/Belege/E_LessonsLearned"


def count(path):
    o = json.load(open(path))
    s, n = o.get("success"), o.get("n")
    if s is None and "episodes" in o:
        n = len(o["episodes"]); s = sum(1 for e in o["episodes"] if e.get("success"))
    return int(s), int(n), datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")


# (ID, Beschreibung, Datei, Gruppe)
V = [
    ("R1", "Hand = erreichter Folgezustand q[t+1] (altes Label), 50 Hz", "replay_upper_bound/replay_hand_next_state.json", "alt"),
    ("R2", "R1 × Gain 1,2", "replay_upper_bound/replay_hand_next_state_gain_1.2.json", "alt"),
    ("R2", "R1 × Gain 1,5", "replay_upper_bound/replay_hand_next_state_gain_1.5.json", "alt"),
    ("R2", "R1 × Gain 2,0", "replay_upper_bound/replay_hand_next_state_gain_2.0.json", "alt"),
    ("R3", "Hand = kommandiertes Teleop-Ziel, 50 Hz", "replay_upper_bound/replay_hand_recorded_action.json", "fix"),
    ("R4", "R3 auf 30 Hz, linear zurück auf 50 Hz", "replay_upper_bound/replay_hand_recorded_action_30hz.json", "30hz"),
    ("R3b", "R3 wiederholt, mit Phasenmetrik", "experiments/R3b_calib/summary.json", "fix"),
    ("R5c", "30 Hz linear, Ausführung mit Hold", "experiments/R5c_linear_A/summary.json", "30hz"),
    ("R5b", "30 Hz Max-Schließen", "experiments/R5b_maxclose_A/summary.json", "30hz"),
    ("R5a", "30 Hz Hold-Abtastung (Sieger)", "experiments/R5a_hold_A/summary.json", "30hz"),
    ("R5a_rep", "R5a identisch wiederholt", "experiments/R5a_hold_A_rep/summary.json", "30hz"),
    ("R6t", "Real-Greifvorlage (starker Griff)", "experiments/R6t_template_hold_A/summary.json", "stark"),
    ("R6i", "Intervall-Squeeze δ 0,5", "experiments/R6i_squeeze0.5_A/summary.json", "stark"),
    ("D4", "Datensatz v2hold, Replay aus den Datensatz-Dateien", "experiments/V2hold_replay_A/summary.json", "30hz"),
]
rows = []
for vid, desc, rel, grp in V:
    s, n, t = count(f"{ER}/{rel}")
    rows.append(dict(id=vid, variante=desc, physik="A", erfolg=s, episoden=n, zeit=t, gruppe=grp,
                     quelle="eval_results/" + rel))
# Experten-Replay E4 (Physik A und B, je 100): aus gate.json bzw. Doku
g = json.load(open(f"{ER}/experiments/E4_gate/gate.json"))
t = datetime.datetime.fromtimestamp(os.path.getmtime(f"{ER}/experiments/E4_gate/gate.json")).strftime("%Y-%m-%d %H:%M")
for ph in ("A", "B"):
    rows.append(dict(id="E4_gate", variante=f"Experte synth_expert_v1, Labels (Physik {ph})", physik=ph,
                     erfolg=g["replay"][ph][0], episoden=g["replay"][ph][1], zeit=t, gruppe="experte",
                     quelle="eval_results/experiments/E4_gate/gate.json"))
import glob
for ph in ("A", "B"):
    fs = sorted(glob.glob(f"{ER}/experiments/E4_gate/replay_executed/replay_exec_{ph}*.json"))
    s = sum(sum(1 for e in json.load(open(f))["episodes"] if e.get("success")) for f in fs)
    n = sum(json.load(open(f))["n"] for f in fs)
    rows.append(dict(id="E4_gate_exec", variante=f"Experte, ausgeführte Aktionen (Physik {ph})", physik=ph,
                     erfolg=s, episoden=n, zeit=datetime.datetime.fromtimestamp(os.path.getmtime(fs[-1])).strftime("%Y-%m-%d %H:%M"),
                     gruppe="experte", quelle=f"eval_results/experiments/E4_gate/replay_executed/replay_exec_{ph}1-4.json"))
with open(f"{OUT}/E22_replay_ergebnisse.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---------------------------------------------------------------- Balken
col = {"alt": RED, "fix": GREEN, "30hz": BLUE, "stark": ORANGE, "experte": "#9467bd"}
fig, ax = new_fig()
y = np.arange(len(rows))[::-1]
rate = [100 * r["erfolg"] / r["episoden"] for r in rows]
ax.barh(y, rate, color=[col[r["gruppe"]] for r in rows], height=0.7)
for yi, r, p in zip(y, rows, rate):
    ax.text(p + 1, yi, f'{r["erfolg"]}/{r["episoden"]}', va="center", fontsize=8, color=RED if r["erfolg"] == 0 else TXT)
ax.set_yticks(y)
ax.set_yticklabels([f'{r["id"]}: {r["variante"]}' for r in rows], fontsize=7.5)
ax.set_xlim(0, 112); ax.set_xlabel("Erfolg im Replay (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=col[k], label=l) for k, l in
                   [("alt", "alte Hand-Labels q[t+1]"), ("fix", "kommandierte Handziele"), ("30hz", "30-Hz-Varianten"),
                    ("stark", "starker Griff aufgesetzt"), ("experte", "Skript-Experte (je 100)")]],
          fontsize=8, frameon=False, loc="upper right")
fig.subplots_adjust(left=0.42, right=0.97, bottom=0.1)
finish(fig, "Replay-Test: Trainings-Labels als perfekte Policy abgespielt",
       "16 Teleop-Demos bzw. je 100 Experten-Episoden, Physik A außer wo B steht. Quelle: eval_results/replay_upper_bound, experiments/R*, E4_gate", f"{OUT}/E22_replay_ergebnisse.png", top=0.86)

# ---------------------------------------------------------------- Zeitleiste
ev = [
    ("15.09.2026", "Synth-Datensätze erstellt", "Hand-Label = erreichter Folgezustand q[t+1]; gilt auch für Megamix-Synth (09.10.)",
     GREY, "IsaacLab/Datasets/lerobot_cubestack_groot_{abs,cotrain}/meta/info.json (mtime); closed_loop_stabilitaet.md Abschnitt 1"),
    ("13.12. 17:20", "R1: 0/16", "Perfektes Abspielen der eigenen Labels stapelt nie. Gain 1,2/1,5/2,0: je 0/16 (17:28–17:38)",
     RED, "eval_results/replay_upper_bound/replay_hand_next_state*.json"),
    ("13.12. 17:20", "R3: 10/16", "Gleiche Armbahnen, Hand = kommandiertes Teleop-Ziel: Greifkraft Kp·(Ziel − q) ist wieder da",
     GREEN, "eval_results/replay_upper_bound/replay_hand_recorded_action.json"),
    ("13.12. 17:36–17:44", "Fix Hand-Labels", "Hand-Ziele neu gelabelt (kommandiert), Synth auf 30 Hz umgerechnet, Statistik neu (Skripte siehe .md)",
     BLUE, "IsaacLab/Datasets/*_handcmd*/meta/info.json (mtime); experiments.md D1"),
    ("13.12. 17:44", "R4: 6/16", "Kommandierte Labels auf 30 Hz, linear zurück: grüner Würfel ≈ 10 cm daneben",
     ORANGE, "eval_results/replay_upper_bound/replay_hand_recorded_action_30hz.json"),
    ("14.12. 00:09", "R5a Hold: 11/16", "Hold-Abtastung der Hand; Wiederholung bitgleich. Linear+Hold 9/16, Max-Schließen 7/16",
     GREEN, "eval_results/experiments/R5a_hold_A{,_rep}/summary.json"),
    ("14.12. 00:43", "D4 v2hold: 11/16", "Datensatz für Co-Training Hand-Hold (Run 0b); starke Griffe (Vorlage, Squeeze) im Replay 0/16",
     BLUE, "eval_results/experiments/V2hold_replay_A/summary.json; experiments.md D4, S3"),
    ("15.12. Nacht", "Experte E4", "Replay-Werkzeug-Fix (Würfel parken): 20 % → 10/10. Labels A 86 / B 95, ausgeführt A 96 / B 99 von 100",
     "#9467bd", "status.md (15.12. Nacht); eval_results/experiments/E4_gate/gate.json"),
]
with open(f"{OUT}/E22_replay_zeitleiste.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["datum", "ereignis", "beschreibung", "quelle"])
    for e in ev:
        w.writerow([e[0], e[1], e[2], e[4]])
timeline([e[:4] for e in ev], "Zeitleiste Replay-Test: von 0/16 zu 11/16",
         "Protokoll: Trainings-Labels ohne Modell in der Eval-Env abspielen; Details und Quellen in E22_replay_test.md", f"{OUT}/E22_replay_zeitleiste.png", wrap=24,
         legend=[("Ursache", GREY), ("Fehlschlag", RED), ("Teilerfolg", ORANGE), ("Erfolg", GREEN), ("Fix", BLUE),
                 ("Experte", "#9467bd")])
