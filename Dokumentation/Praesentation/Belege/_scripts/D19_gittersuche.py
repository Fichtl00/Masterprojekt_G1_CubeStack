"""Punkt 19: Gittersuche (Multitask-Megamix 324k, Okt. 2026): Arm-Damping {1, 20} x Horizon {4, 16} x
Geschwindigkeit {100 %, 25 %} x Glaettung alpha {1,0; 0,3}, je 5 Episoden = 80.
Quelle: eval_results/groot_cubestack/validation_v4_grid_search/<zelle>/{results.json, README.md}.
Neu erzeugen: python <Belege>/_scripts/D19_gittersuche.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *
from D_common import *

G = f"{ROOT}/eval_results/groot_cubestack/validation_v4_grid_search"
rows = []
for d in sorted(glob.glob(f"{G}/d*_h*_v*_s*")):
    r = json.load(open(f"{d}/results.json"))
    readme = open(f"{d}/README.md").read()
    damp = float(re.search(r"Damping:\s*([\d.]+)", readme).group(1))
    vel = float(re.search(r"GROOT_VEL_LIMIT_SCALE:\s*([\d.]+)", readme).group(1))
    eps = r["episodes"]
    rows.append([os.path.basename(d), damp, r["action_horizon"], int(round(vel * 100)), r["action_smoothing_alpha"],
                 r["num_success"], len(eps), float(np.mean([e["num_steps"] for e in eps])),
                 sum(e["num_steps"] < (500 if r["action_horizon"] == 4 else 512) for e in eps), rel(f"{d}/results.json")])
write_csv(f"{OUT}/D19_gittersuche.csv", rows,
          ["Zelle", "Arm_Damping", "Horizon", "Geschwindigkeit_%", "Glaettung_alpha", "Erfolge", "Episoden",
           "Schritte_Mittel", "Episoden_vor_Zeitlimit_beendet", "Quelle"])

fig, ax = new_fig(); ax.grid(False)
R = [(1.0, 4), (1.0, 16), (20.0, 4), (20.0, 16)]
C = [(100, 1.0), (100, 0.3), (25, 1.0), (25, 0.3)]
for i, (dmp, h) in enumerate(R):
    for j, (v, a) in enumerate(C):
        row = [x for x in rows if x[1] == dmp and x[2] == h and x[3] == v and x[4] == a][0]
        ax.add_patch(matplotlib.patches.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, color="#fbe3d6" if row[5] == 0 else "#d9f0d3"))
        ax.text(j, i - 0.08, f"{row[5]}/{row[6]}", ha="center", va="center", fontsize=17, fontweight="bold", color=RED if row[5] == 0 else GREEN)
        ax.text(j, i + 0.25, f"{row[7]:.0f} Schritte (Zeitlimit)", ha="center", va="center", fontsize=8, color=TXT2)
ax.set_xlim(-0.5, 3.5); ax.set_ylim(3.5, -0.5)
ax.set_xticks(range(4)); ax.set_xticklabels([f"Geschw. {v} %\nGlättung α = {str(a).replace('.', ',')}" for v, a in C], fontsize=9)
ax.set_yticks(range(4)); ax.set_yticklabels([f"Damping {str(d).replace('.', ',')}\nHorizon {h}" for d, h in R], fontsize=9)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
tot = sum(r[5] for r in rows); n = sum(r[6] for r in rows)
finish(fig, f"Gittersuche Ausführungsparameter: {tot}/{n} Erfolge in {len(rows)} Zellen",
       "Multitask-Megamix 324k, je 5 Ep., alte Eval-Env (Okt. 2026, vor Reset-Fix). Quelle: groot_cubestack/validation_v4_grid_search/",
       f"{OUT}/D19_gittersuche.png")
