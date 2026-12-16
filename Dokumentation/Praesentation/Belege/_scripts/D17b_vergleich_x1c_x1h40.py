"""Punkt 17b: Vergleich Expert-Mix (Chunk 16, interne IDs X1c/X1c2) und Expert-Mix Chunk-40 (X1h40, X1h40c) über die Gesamt-Trainingsschritte (Erfolg und Lift je Checkpoint).
Quelle: eval_results/experiments/<Lauf>/results.json (Physik B, wide, 40 s, 10 Episoden, h4, Reset korrigiert).
Fehlende Checkpoints werden übersprungen; erneut ausführen, wenn X1h40c-Evals vorliegen."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *
from D_common import *

FAM = [  # (Präfix, Label, Offset Gesamtschritte, Checkpoints, Farbe, Marker)
    ("X1c", "Expert-Mix 40k–90k (Chunk 16, ab 30k)", 30000, range(10000, 60001, 10000), BLUE, "o"),
    ("X1c2", "Expert-Mix 100k–150k (Chunk 16, ab 90k)", 90000, range(10000, 60001, 10000), GREY, "s"),
    ("X1h40", "Expert-Mix Chunk-40 10k–30k (ab Basis)", 0, (10000, 20000, 30000), ORANGE, "D"),
    ("X1h40c", "Expert-Mix Chunk-40 40k–90k (ab 30k)", 30000, range(10000, 60001, 10000), "#b5520f", "^"),
]
rows = []
for pre, lab, off, ks, col, mk in FAM:
    for k in ks:
        d, p = load_results(f"{pre}_{k}_wide_B")
        if d is None:
            continue
        e = d["episodes"]; n = len(e)
        rows.append([klar(pre, k), pre, k, off + k, n, sum(bool(x["success"]) for x in e), sum(bool(x["phase_lift"]) for x in e),
                     sum(bool(x["phase_place_2"]) for x in e), round(float(np.mean([x["arm_jerk_rms"] for x in e])), 1), rel(p)])
write_csv(f"{OUT}/D17b_vergleich_x1c_x1h40.csv", rows,
          ["Modell", "Lauf_ID", "Checkpoint", "Schritte_gesamt", "n", "Erfolg", "Lift", "Gelb_auf_Rot", "Jerk_Mittel", "Quelle"])

fig, (a1, a2) = new_fig(1, 2)
for pre, lab, off, ks, col, mk in FAM:
    r = [x[1:] for x in rows if x[1] == pre]
    if not r:
        continue
    xs = [x[2] / 1000 for x in r]
    a1.plot(xs, [100 * x[4] / x[3] for x in r], marker=mk, color=col, lw=2, label=lab)
    a2.plot(xs, [100 * x[5] / x[3] for x in r], marker=mk, color=col, lw=2, label=lab)
    for x in r:
        a1.annotate(f"{x[4]}/{x[3]}", (x[2] / 1000, 100 * x[4] / x[3]), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=7.5, color=col)
for a, t in ((a1, "Erfolg (Kriterium) [%]"), (a2, "Lift [%]")):
    a.set_xlabel("Trainingsschritte gesamt (Tausend)"); a.set_ylabel(t); a.set_ylim(-3, 100)
a1.axvline(30, color="#cccccc", ls=":", lw=1); a1.axvline(90, color="#cccccc", ls=":", lw=1)
a1.legend(frameon=False, fontsize=8, loc="upper left")
fig.subplots_adjust(wspace=0.28, bottom=0.12)
finish(fig, "Mehr Training oder längere Action-Chunks?",
       "Physik B, wide, 40 s, je 10 Ep., h4, Reset korrigiert. Gepunktet: neuer Warmup bei 30k und 90k. Quelle: results.json",
       f"{OUT}/D17b_vergleich_x1c_x1h40.png")
