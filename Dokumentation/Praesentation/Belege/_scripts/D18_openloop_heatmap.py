"""Punkt 18: Open-Loop-Heatmap 15 Checkpoints x 3 Sets (Expert, Real gesehen, Real ungesehen), MSE Arm und Hand.
Quelle: eval_results/experiments/OL_all/<run>/<set>/open_loop.json (Schluessel per_traj: mse_arm, mse_hand;
Format wie O4_run0b_openloop/open_loop.json, erzeugt von Simulation/IsaacLab/scripts/tools/groot_open_loop_split.py).
Fehlende Zellen bleiben grau 'ausstehend'. Wert = Mittel ueber alle Trajektorien des Sets.
Neu erzeugen: python <Belege>/_scripts/D18_openloop_heatmap.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *
from D_common import *
from matplotlib.colors import Normalize

OL = f"{EXP}/OL_all"
RUNS = ["megamix_324000", "run0_6000", "run0b_6000", "run0c_6000", "x1_27500", "x1_30000"] + \
       [f"x1c_{k}" for k in range(10000, 60001, 10000)] + [f"x1h40_{k}" for k in (10000, 20000, 30000)]
SETS = [("expert", "Expert (Training)"), ("real_seen", "Real gesehen"), ("real_unseen", "Real ungesehen")]
LAB = {"megamix_324000": "Multitask-Megamix 324k ¹", "run0_6000": "Co-Training Hand-Kommandos",
       "run0b_6000": "Co-Training Hand-Hold", "run0c_6000": "Co-Training Hand-Hold Synth×3"}  # noqa
_FAM = {"x1": "X1", "x1c": "X1c", "x1c2": "X1c2", "x1h40": "X1h40", "x1h40c": "X1h40c"}
lab = lambda r: LAB.get(r) or klar(_FAM[r.rsplit("_", 1)[0]], int(r.rsplit("_", 1)[1]))

M = {"mse_arm": np.full((len(RUNS), len(SETS)), np.nan), "mse_hand": np.full((len(RUNS), len(SETS)), np.nan)}
rows = []
for i, r in enumerate(RUNS):
    for j, (s, sl) in enumerate(SETS):
        p = f"{OL}/{r}/{s}/open_loop.json"
        if os.path.exists(p):
            pt = json.load(open(p))["per_traj"]
            for k in M:
                M[k][i, j] = float(np.mean([t[k] for t in pt]))
            rows.append([lab(r).replace(" ¹", ""), r, s, len(pt), M["mse_arm"][i, j], M["mse_hand"][i, j], (M["mse_arm"][i, j] + M["mse_hand"][i, j]) / 2, rel(p)])
        else:
            rows.append([lab(r).replace(" ¹", ""), r, s, "", "ausstehend", "ausstehend", "ausstehend", rel(p)])
write_csv(f"{OUT}/D18_openloop_heatmap.csv", rows,
          ["Modell", "Checkpoint_ID", "Set", "n_Trajektorien", "MSE_Arm", "MSE_Hand", "MSE_gesamt_(Arm+Hand)/2", "Quelle"])

fig, axs = new_fig(1, 2)
vals = np.concatenate([M[k][np.isfinite(M[k])] for k in M])
norm = Normalize(vmin=vals.min(), vmax=vals.max()) if len(vals) and vals.max() > vals.min() else None  # gemeinsame Skala Arm/Hand
for ax, (k, t) in zip(axs, [("mse_arm", "MSE Arme (14 Gelenke)"), ("mse_hand", "MSE Hände (14 Gelenke)")]):
    ax.grid(False)
    A = np.ma.masked_invalid(M[k])
    cmap = matplotlib.colormaps["viridis_r"].copy(); cmap.set_bad("#e6e6e6")
    im = ax.imshow(A, cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(RUNS)):
        for j in range(len(SETS)):
            v = M[k][i, j]
            ax.text(j, i, "ausstehend" if np.isnan(v) else f"{v:.4f}", ha="center", va="center", fontsize=7,
                    color=GREY if np.isnan(v) else ("white" if norm and norm(v) > 0.55 else TXT))
    ax.set_xticks(range(len(SETS))); ax.set_xticklabels([s[1].replace(" ", "\n", 1) for s in SETS], fontsize=8.5)
    ax.set_yticks(range(len(RUNS))); ax.set_yticklabels([lab(r) for r in RUNS], fontsize=7.6)
    ax.set_title(t, fontsize=10.5, color=TXT)
    if norm is not None:
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=7); cb.formatter.set_powerlimits((0, 0)); cb.update_ticks()
n_done = int(np.isfinite(M["mse_arm"]).sum())
fig.subplots_adjust(wspace=0.72, left=0.2, right=0.95, bottom=0.1)
finish(fig, "Open Loop: Vorhersagefehler je Checkpoint und Datensatz",
       f"Mittel je Set ({n_done}/{len(RUNS) * len(SETS)} Zellen). Quelle: OL_all/<lauf>/<set>/open_loop.json. ¹ Megamix sah alle 301 Real-Ep. (auch „ungesehen“)", f"{OUT}/D18_openloop_heatmap.png")
