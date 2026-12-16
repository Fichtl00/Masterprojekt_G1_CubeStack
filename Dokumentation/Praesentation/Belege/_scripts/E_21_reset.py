"""Beleg 21: Reset-Fehler zwischen Eval-Episoden. Misst die Arm-Abweichung von der Startpose im ersten
geloggten Schritt jeder Episode (Gelenklogs episode_*.npz, Feld q = Zustand NACH dem jeweiligen env.step).
Ausgabe: E21_reset_messwerte_episoden.csv, E21_reset_messwerte.png/.csv, E21_reset_betroffene_laeufe.csv,
E21_reset_zeitleiste.png/.csv in Belege/E_LessonsLearned/.
Aufruf: python E_21_reset.py"""
import sys, re, ast, glob, os, json, csv, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from E_F_timeline import timeline
from belege_style import *  # noqa: F401,F403

MP = REPO
EXP = f"{MP}/eval_results/experiments"
OUT = f"{MP}/Dokumentation/Praesentation/Belege/E_LessonsLearned"
CFG = (f"{MP}/Simulation/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/"
       "pick_place/g1_dex3_cfg_1_cube_stack.py")
src = open(CFG).read()
m = re.search(r"DATASET_INIT_STATE = (\[.*?\])", src, re.S)
INIT = np.array(ast.literal_eval(re.sub(r"#.*", "", m.group(1))), dtype=np.float32)


FIX_TS = datetime.datetime(2026, 12, 15, 13, 0).timestamp()


def mtime(p):
    return datetime.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------- Messung je Episode
rows = []
for d in sorted(glob.glob(f"{EXP}/*/")):
    run = os.path.basename(d.rstrip("/"))
    fs = sorted(glob.glob(d + "episode_logs/episode_*.npz")) + sorted(glob.glob(d + "logs/episode_*.npz"))
    if not fs or not (os.path.exists(d + "results.json") or run.startswith("X1_s20")):
        continue  # nur Policy-Evals (eval_cubestack_groot.py); Experten-/Replay-Laeufe setzen das Gelenkziel selbst
    res = d + "results.json"
    rmd = None
    if os.path.exists(res):
        rmd = json.load(open(res))["episodes"][0].get("reset_max_dev_rad")
    tgt = np.zeros(28, np.float32) if "E3z" in run else INIT  # E3z startet aus der Nullpose
    prev = None
    for f in fs:
        q = np.load(f)["q"]
        ep = int(re.search(r"episode_(\d+)", f).group(1))
        da = np.abs(q[:, :14] - tgt[:14]).max(1)
        # Letzte Zeile = Zustand nach dem Auto-Reset der Env im Zeitlimit-Schritt -> vorletzte = Endpose
        prev_end_dev = float(np.abs(prev[-2, :14] - tgt[:14]).max()) if prev is not None else float("nan")
        rows.append(dict(lauf=run, episode=ep, schritt1_rad=round(float(da[0]), 3),
                         max_schritt1_5_rad=round(float(da[:5].max()), 3),
                         max_schritt1_10_rad=round(float(da[:10].max()), 3),
                         endpose_vorepisode_rad=round(prev_end_dev, 3),
                         reset_max_dev_rad_results_json=rmd,
                         # Fix ab 15.12. ~13 Uhr (erster Lauf mit hard_reset: X1_short2, Log 'Reset: 11 Halteschritte')
                         hard_reset=("ja" if os.path.getmtime(f) >= FIX_TS else "nein"),
                         quelle=os.path.relpath(f, MP)))
        prev = q
with open(f"{OUT}/E21_reset_messwerte_episoden.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("CSV", len(rows), "Episoden")

# ---------------------------------------------------------------- Zusammenfassung je Lauf + Abbildung
runs = []
for run in dict.fromkeys(r["lauf"] for r in rows):
    rr = [r for r in rows if r["lauf"] == run]
    e1 = [r["schritt1_rad"] for r in rr if r["episode"] == 1]
    e2 = [r["schritt1_rad"] for r in rr if r["episode"] > 1]
    e2m = [r["max_schritt1_10_rad"] for r in rr if r["episode"] > 1]
    runs.append(dict(lauf=run, hard_reset=rr[0]["hard_reset"], n_episoden=len(rr),
                     ep1_schritt1_rad=e1[0] if e1 else None,
                     ep2plus_schritt1_min_rad=min(e2) if e2 else None,
                     ep2plus_schritt1_median_rad=round(float(np.median(e2)), 3) if e2 else None,
                     ep2plus_schritt1_max_rad=max(e2) if e2 else None,
                     ep2plus_max_schritt1_10_rad=max(e2m) if e2m else None))
with open(f"{OUT}/E21_reset_messwerte.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(runs[0].keys())); w.writeheader(); w.writerows(runs)

order = [r for r in runs if r["hard_reset"] == "nein"] + [r for r in runs if r["hard_reset"] == "ja"]
fig, ax = new_fig()
x = np.arange(len(order))
ax.bar(x - 0.2, [r["ep1_schritt1_rad"] or 0 for r in order], 0.4, color=GREY, label="Episode 1 (Reset korrekt)")
med = [r["ep2plus_schritt1_median_rad"] or 0 for r in order]
lo = [m - (r["ep2plus_schritt1_min_rad"] or 0) for m, r in zip(med, order)]
hi = [(r["ep2plus_schritt1_max_rad"] or 0) - m for m, r in zip(med, order)]
cols = [RED if r["hard_reset"] == "nein" else GREEN for r in order]
ax.bar(x + 0.2, med, 0.4, color=cols, yerr=[lo, hi], capsize=3, ecolor=TXT2,
       label="Episoden 2 ff., Median (Spanne)")
ax.set_xticks(x)
ax.set_xticklabels([r["lauf"] for r in order], rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Arm-Abweichung von der Startpose\nim 1. Schritt (rad, max. über 14 Gelenke)")
nb = sum(1 for r in order if r["hard_reset"] == "nein")
ax.axvline(nb - 0.5, color=TXT2, ls="--", lw=1)
ax.text(nb - 0.6, ax.get_ylim()[1] * 0.95, "vor Fix  ", ha="right", va="top", color=RED, fontsize=9)
ax.text(nb - 0.4, ax.get_ylim()[1] * 0.95, "  nach Fix (hard_reset)", ha="left", va="top", color=GREEN, fontsize=9)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GREY, label="Episode 1 (Reset korrekt)"),
                   Patch(color=RED, label="Episoden 2 ff., vor Fix: Median (Spanne)"),
                   Patch(color=GREEN, label="Episoden 2 ff., nach Fix: Median (Spanne)")],
          fontsize=8, frameon=False, loc="upper left")
fig.subplots_adjust(bottom=0.22, left=0.1)
finish(fig, "Reset-Fehler: Arm startet ab Episode 2 nicht in der Startpose",
       "Quelle: eval_results/experiments/*/(episode_)logs/episode_*.npz, Skript _scripts/E_21_reset.py "
       "(Episode 1 weicht ab, weil im 1. Schritt schon die Policy wirkt)",
       f"{OUT}/E21_reset_messwerte.png")

# ---------------------------------------------------------------- Betroffene Laeufe (Episodenzahlen)
aff = []
# a) Sept./Okt. (Bericht 0/222): matrix.csv, Kopien nicht doppelt
mx = list(csv.DictReader(open(f"{MP}/eval_results/metrics/results/matrix.csv")))
n_files = sum(1 for r in mx if not r["identical_to"])
n_eps = sum(int(r["episodes"]) for r in mx if not r["identical_to"])
n_aff = sum(int(r["episodes"]) - 1 for r in mx if not r["identical_to"])
aff.append(dict(gruppe="Sept./Okt. 2026 (Bericht 0/222, GR00T + UnifoLM)", dateien=n_files, episoden=n_eps,
                episoden_ab_nr2=n_aff, status="wahrscheinlich betroffen, keine Gelenklogs -> nicht nachgemessen",
                quelle="eval_results/metrics/results/matrix.csv"))
# b) Multitask-Megamix v5 (13.12.), keine Gelenklogs
v5 = sorted(glob.glob(f"{MP}/eval_results/groot_cubestack/validation_v5_executor/*/results.json"))
ne = [len(json.load(open(f))["episodes"]) for f in v5]
aff.append(dict(gruppe="Multitask-Megamix validation_v5_executor (13.12.)", dateien=len(v5), episoden=sum(ne),
                episoden_ab_nr2=sum(n - 1 for n in ne), status="wahrscheinlich betroffen (gleicher Reset-Code), keine Gelenklogs",
                quelle="eval_results/groot_cubestack/validation_v5_executor/*/results.json"))
# c) experiments mit Gelenklogs
pre = [r for r in runs if r["hard_reset"] == "nein"]
aff.append(dict(gruppe="experiments 13.-15.12. vor Fix (" + ", ".join(r["lauf"] for r in pre) + ")",
                dateien=len(pre), episoden=sum(r["n_episoden"] for r in pre),
                episoden_ab_nr2=sum(r["n_episoden"] - 1 for r in pre), status="betroffen, nachgemessen",
                quelle="eval_results/experiments/<Lauf>/episode_logs/*.npz"))
post = [r for r in runs if r["hard_reset"] == "ja"]
aff.append(dict(gruppe="experiments ab 15.12. ~13 Uhr mit hard_reset (" + ", ".join(r["lauf"] for r in post) + ")",
                dateien=len(post), episoden=sum(r["n_episoden"] for r in post), episoden_ab_nr2=0,
                status="nicht betroffen (Reset 0,008 rad laut Eval-Log)",
                quelle="eval_results/experiments/<Lauf>/logs/*.npz; scratchpad/chain_x1c_h40.log"))
with open(f"{OUT}/E21_reset_betroffene_laeufe.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(aff[0].keys())); w.writeheader(); w.writerows(aff)
for a in aff:
    print(a["gruppe"][:60], a["dateien"], a["episoden"], a["episoden_ab_nr2"])

# ---------------------------------------------------------------- Zeitleiste
ev = [
    ("30.08.2026", "Eval-Skript UnifoLM", "Jede Episode startet mit env.reset(), ohne Prüfung im Physikschritt",
     GREY, "git 200be24: Simulation/IsaacLab/scripts/tools/eval_cubestack_unifolm_vla.py"),
    ("13.09.2026", "Reset-Event ergänzt", "reset_robot_joints schreibt die Startpose; Fehler 'Reset-Pose falsch' behoben",
     GREY, "git 8c12797; Dokumentation/Simulation/cube_stack_eval_env.md (Abschnitt '2 reale Bugs')"),
    ("Sept.–Okt.", "222 Eval-Episoden", "Mehrere Episoden je Lauf, keine Gelenklogs: Betroffenheit nicht nachmessbar",
     ORANGE, "eval_results/metrics/results/report.md"),
    ("13.12.2026", "Reset-Prüfung eingeführt", "reset_max_dev_rad misst VOR dem 1. Physikschritt: immer 0,0753 rad, Fehler unsichtbar",
     ORANGE, "Dokumentation/Training/experiments.md (Regeln); results.json reset_max_dev_rad"),
    ("13.–14.12.", "13 Evals der 3 Co-Training-Läufe", "Ab Episode 2 im 1. Schritt 0,15–0,48 rad (Median je Lauf 0,22–0,39), Episode 1: 0,11–0,24 rad",
     RED, "Belege/E_LessonsLearned/E21_reset_messwerte.csv"),
    ("15.12. ~12:50", "Expert-Mix 30k (3 Ep.)", "Episode 2/3: 0,89/1,07 rad im 1. Schritt, bis 1,35/1,47 rad in Schritt 1–10",
     RED, "eval_results/experiments/X1_short_wide_A/episode_logs"),
    ("15.12. vor 13:01", "Entdeckt + Fix", "Nutzerhinweis: kein Szenen-Reset. hard_reset(): Startpose halten bis < 0,02 rad, dann Würfel streuen",
     BLUE, "eval_cubestack_groot.py: hard_reset() mit Docstring 'Befund 15.12.'"),
    ("15.12. 13:13", "Verifiziert", "X1_short2: 11 Halteschritte, 0,008 rad; alle 64 Resets in den Eval-Logs bis 15.12. 23:43 gleich",
     GREEN, "scratchpad/eval_v6_X1_short2_wide_A.log; eval_v6_*.log ('Reset: 11 Halteschritte')"),
]
with open(f"{OUT}/E21_reset_zeitleiste.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["datum", "ereignis", "beschreibung", "quelle"])
    for e in ev:
        w.writerow([e[0], e[1], e[2], e[4]])
timeline([e[:4] for e in ev], "Zeitleiste Reset-Fehler zwischen Eval-Episoden",
         "Quellen: git-Historie, experiments.md, results.json, Gelenklogs, Eval-Logs; Details in E21_reset_fehler.md",
         f"{OUT}/E21_reset_zeitleiste.png",
         legend=[("Code", GREY), ("unbemerkt", ORANGE), ("gemessen betroffen", RED), ("Fix", BLUE), ("verifiziert", GREEN)])
