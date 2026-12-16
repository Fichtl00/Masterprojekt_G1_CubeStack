"""Beleg C11b: Loss Expert-Mix 30k -> 90k -> 150k (interne IDs X1 -> X1c -> X1c2) auf durchgehender Achse (150k Schritte), mit Lernrate und Closed-Loop-Erfolg.
Aufruf: python C11b_loss_x1_bis_x1c2.py"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *
import pandas as pd

OUT = REPO + "/Dokumentation/Praesentation/Belege/C_Training"
G = GROOT_OUTPUTS
EV = REPO + "/eval_results/experiments"
EMA_A = 0.98


def gr(path):
    lh = json.load(open(path))["log_history"]; t = [x for x in lh if "loss" in x]
    return (np.array([x["step"] for x in t]), np.array([x["loss"] for x in t]),
            np.array([x.get("learning_rate", np.nan) for x in t]))


def ema(y, a):
    o = np.empty_like(y, dtype=float); m = y[0]
    for i, v in enumerate(y): m = a * m + (1 - a) * v; o[i] = m
    return o


runs = [("Expert-Mix bis 30k", f"{G}/cubestack_x1/cubestack_x1/checkpoint-30000/trainer_state.json", 0),
        ("Expert-Mix 30k–90k", f"{G}/cubestack_x1c/cubestack_x1c/checkpoint-60000/trainer_state.json", 30000),
        ("Expert-Mix 90k–150k", f"{G}/cubestack_x1c2/cubestack_x1c2/checkpoint-60000/trainer_state.json", 90000)]
parts = []
for name, p, off in runs:
    x, y, l = gr(p); parts.append(pd.DataFrame(dict(Lauf=name, Schritt_lauf=x, Schritt_gesamt=x + off, Loss_roh=y, Lernrate=l)))
df = pd.concat(parts, ignore_index=True); df["Loss_EMA_098"] = np.round(ema(df.Loss_roh.values, EMA_A), 6)

# Closed-Loop-Erfolg (Physik B, wide, 40 s, 10 Ep.)
cl = []
for name, off in (("X1c", 30000), ("X1c2", 90000)):  # Ordnernamen der Evals
    for k in range(10000, 60001, 10000):
        f = f"{EV}/{name}_{k}_wide_B/results.json"
        if os.path.exists(f):
            d = json.load(open(f)); cl.append(dict(Modell=f"Expert-Mix {(k + off) // 1000}k", Lauf_ID=name, Checkpoint=k, Schritt_gesamt=k + off,
                                                    Erfolg=d["num_success"], Episoden=len(d["episodes"]), Quelle=ext(f)))
cl = pd.DataFrame(cl)
df.to_csv(f"{OUT}/C11b_loss_x1_bis_x1c2.csv", index=False)
cl.to_csv(f"{OUT}/C11b_erfolg_x1c_x1c2.csv", index=False)

fig, ax = new_fig()
X = df.Schritt_gesamt.values / 1000
ax.plot(X, df.Loss_roh, color=BLUE, alpha=0.15, lw=0.8, label="Loss roh")
ax.plot(X, df.Loss_EMA_098, color=BLUE, lw=2, label="Loss geglättet (EMA 0,98)")
ax.set_yscale("log"); ax.set_xlabel("Trainingsschritt gesamt (Tausend)"); ax.set_ylabel("Trainings-Loss (log. Skala)")
for s in (30, 90): ax.axvline(s, color=GREY, ls="--", lw=1)
ax2 = ax.twinx()
ax2.bar(cl.Schritt_gesamt / 1000, cl.Erfolg, width=3.5, color=GREEN, alpha=0.55, label="Closed-Loop-Erfolg (von 10)")
for _, r in cl.iterrows():
    ax2.text(r.Schritt_gesamt / 1000, r.Erfolg + 0.15, f"{r.Erfolg}", ha="center", fontsize=9, color=TXT)
ax2.set_ylim(0, 10.5); ax2.set_ylabel("Erfolg (von 10 Episoden)", color=GREEN); ax2.tick_params(axis="y", colors=GREEN)
ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False); ax2.grid(False)
ymax = ax.get_ylim()[1]
for xm, t in ((15, "Expert-Mix 30k\nab Basis"), (60, "Expert-Mix 90k\n+60k, neuer Warmup"), (120, "Expert-Mix 150k\n+60k, neuer Warmup")):
    ax.text(xm, ymax * 0.8, t, ha="center", va="top", color=TXT, fontsize=9.5)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.82), fontsize=9.5)
finish(fig, "GR00T N1.7 Expert-Mix: Loss und Erfolg über 150.000 Schritte",
       "Batch 8, LR 1e-4 Cosine je Lauf. Erfolg: Physik B, wide, 40 s, 10 Ep. je Checkpoint. Quelle: trainer_state.json, results.json",
       f"{OUT}/C11b_loss_x1_bis_x1c2.png")
print(cl[["Modell", "Lauf_ID", "Checkpoint", "Schritt_gesamt", "Erfolg"]].to_string())
