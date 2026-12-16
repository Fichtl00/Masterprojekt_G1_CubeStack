"""Punkt 17: Verlauf Expert-Mix 40k–90k (interne ID X1c) je Checkpoint (10k..60k): Lift-, Gelb-auf-Rot-, Erfolgsrate und mittlerer Arm-Jerk.
Quelle je Checkpoint: eval_results/experiments/X1c_<k>_wide_B/results.json. Fehlt es, werden Erfolg und Jerk
aus dem Kette-Log genommen (falls vorhanden, Teilmetriken dann 'ausstehend'), sonst ganz 'ausstehend'.
Demo-Jerk ~490: Dokumentation/Training/closed_loop_stabilitaet.md:77 und experiments.md:33.
Neu erzeugen: python <Belege>/_scripts/D17_x1c_verlauf.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *
from D_common import *

DEMO_JERK = 490
chain, chain_src = chain_log_lines()
rows = []
for k, r in x1c_runs():
    d, p = load_results(r)
    if d is not None:
        e = d["episodes"]; n = len(e)
        j = [x["arm_jerk_rms"] for x in e]
        rows.append([k, k + 30000, n, sum(x["phase_lift"] for x in e), sum(x["phase_place_2"] for x in e),
                     sum(bool(x["success"]) for x in e), round(float(np.mean(j)), 1), round(min(j), 1), round(max(j), 1),
                     "results.json", rel(p)])
    elif r in chain:
        c = chain[r]; j = c["jerk"]
        rows.append([k, k + 30000, c["n"], "ausstehend", "ausstehend", c["succ"], round(float(np.mean(j)), 1),
                     round(min(j), 1), round(max(j), 1), "Kette-Log", chain_src])
    else:
        rows.append([k, k + 30000, "", "ausstehend", "ausstehend", "ausstehend", "", "", "", "ausstehend", ""])
write_csv(f"{OUT}/D17_x1c_verlauf.csv", rows,
          ["Checkpoint_X1c", "Schritte_gesamt", "n", "Lift", "Gelb_auf_Rot", "Erfolg", "Jerk_Mittel", "Jerk_min",
           "Jerk_max", "Quellenart", "Quelle"])

fig, ax = new_fig()
ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
x = np.arange(len(rows)); w = 0.25
series = [("Anheben (lift)", 3, ORANGE), ("Gelb auf Rot (place_2)", 4, GREEN), ("Erfolg (Kriterium)", 5, RED)]
for s, (lab, idx, col) in enumerate(series):
    for i, r in enumerate(rows):
        xi = i + (s - 1) * w
        if isinstance(r[idx], int):
            v = 100 * r[idx] / r[2]
            ax.bar(xi, v, w * 0.9, color=col, label=lab if i == 0 else None)
            ax.text(xi, v + 1.5, f"{r[idx]}/{r[2]}", ha="center", fontsize=8, color=TXT)
        else:
            ax.bar(xi, 4, w * 0.9, color="#dddddd", hatch="//", edgecolor="#bbbbbb")
            if s == 1:
                ax.text(xi, 7, "ausstehend", ha="center", fontsize=8, color=GREY)
jx = [i for i, r in enumerate(rows) if r[6] != ""]
ax2.errorbar(jx, [rows[i][6] for i in jx], yerr=[[rows[i][6] - rows[i][7] for i in jx], [rows[i][8] - rows[i][6] for i in jx]],
             color=BLUE, marker="o", lw=2, capsize=4, label="Arm-Jerk Mittel (Spanne) [rad/s³]")
ax2.axhline(DEMO_JERK, color=BLUE, ls="--", lw=1.2, alpha=0.7)
ax2.text(-0.45, DEMO_JERK - 45, "Demo-Jerk ≈ 490", color=BLUE, fontsize=8.5, ha="left")
ax2.set_ylim(0, 1300); ax2.set_ylabel("Arm-Jerk RMS [rad/s³]", color=BLUE)
ax.set_ylim(0, 100); ax.set_ylabel("Anteil der Episoden [%]")
ax.set_xticks(x); ax.set_xticklabels([f"Expert-Mix {r[1] // 1000}k" for r in rows])
ax.set_xlabel("Weitertraining ab Expert-Mix 30k: Gesamt-Trainingsschritte")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, frameon=False)
fig.subplots_adjust(bottom=0.16)
finish(fig, "Expert-Mix 40k–90k: Teilmetriken und Arm-Jerk je Checkpoint",
       "Physik B, Streuung wide, 40 s, je 10 Ep., Reset korrigiert. Quelle: results.json (Lauf X1c); Demo-Jerk: Doku (s. README)",
       f"{OUT}/D17_x1c_verlauf.png")
