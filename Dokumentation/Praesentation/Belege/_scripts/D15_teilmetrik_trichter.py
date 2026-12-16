"""Punkt 15: Teilmetrik-Trichter (reach .. place_3 + Erfolg) je sauberem Lauf (nach Reset-Fix).
Quellen: eval_results/experiments/<Lauf>/results.json (Felder phase_*, success);
X1_s20_wide_B hat kein results.json -> Phasen aus logs/episode_*.npz (phase_first), Erfolg aus dem Eval-Log.
Erneut ausfuehren, sobald weitere X1c-Checkpoints vorliegen:
  python <Belege>/_scripts/D15_teilmetrik_trichter.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *
from D_common import *

runs = []  # (Label, Lauf, eps, Quelle)
for r in CLEAN_FIXED:
    d, p = load_results(r)
    if d is not None:
        runs.append((klar_eval(r) + f" (A)\n{len(d['episodes'])} Ep.", r, d["episodes"], rel(p)))
    else:
        eps = phases_from_npz(r)
        logs = glob.glob(f"{EXP}/{r}/logs/*.log")
        succ = success_from_log(logs[0]) if logs else {}
        for i, e in enumerate(eps):
            e["success"] = succ.get(i + 1, None)
        runs.append((klar_eval(r) + " (B)\n6 Ep.\n(npz)", r, eps, rel(f"{EXP}/{r}/logs/episode_*.npz") + (" + " + rel(logs[0]) if logs else "")))
pending = []
for k, r in x1c_runs():
    d, p = load_results(r)
    if d is None:
        pending.append(r)
        continue
    runs.append((klar_eval(r) + " (B)", r, d["episodes"], rel(p)))
for fam, ks in (("X1h40", (10000, 20000, 30000)), ("X1c2", range(10000, 60001, 10000))):
    for k in ks:
        d, p = load_results(f"{fam}_{k}_wide_B")
        if d is not None:
            runs.append((klar_eval(f"{fam}_{k}_wide_B").replace("Expert-Mix Chunk-40 ", "Expert-Mix\nChunk-40 ") + " (B)", f"{fam}_{k}_wide_B", d["episodes"], rel(p)))

keys = list(PHASES) + ["success"]
rows = []
for lab, r, eps, src in runs:
    n = len(eps)
    for k in keys:
        fld = "success" if k == "success" else f"phase_{k}"
        vals = [e.get(fld) for e in eps]
        known = [v for v in vals if v is not None]
        cnt = sum(bool(v) for v in known)
        rows.append([lab, r, k, cnt, len(known), round(cnt / len(known), 3) if known else "", src])
for r in pending:
    for k in keys:
        rows.append([r, r, k, "", "", "ausstehend", "noch kein results.json auf dem Host"])
write_csv(f"{OUT}/D15_teilmetrik_trichter.csv", rows, ["Modell", "Ordner", "Teilmetrik", "Anzahl", "n", "Anteil", "Quelle"])

fig, ax = new_fig()
labs = [r[0] for r in runs] + [klar_eval(p) + " (B)" for p in pending]
nL, nK = len(labs), len(keys)
w = 0.8 / nK
cols = [BLUE, "#5aa0e8", GREY, ORANGE, GREEN, "#9467bd", RED]
for j, k in enumerate(keys):
    for i, (lab, r, eps, src) in enumerate(runs):
        row = [x for x in rows if x[0] == lab and x[2] == k][0]
        v = row[5] if row[5] != "" else 0
        x = i + (j - nK / 2 + 0.5) * w
        ax.bar(x, v * 100, w * 0.92, color=cols[j], label=PHASE_DE[k] if i == 0 else None)
        ax.text(x, v * 100 + 1.5, f"{row[3]}/{row[4]}", ha="center", va="bottom", fontsize=6.3, rotation=90, color=TXT)
for i in range(len(runs), nL):
    ax.text(i, 50, "ausstehend", ha="center", va="center", color=GREY, fontsize=10, rotation=90)
    ax.axvspan(i - 0.42, i + 0.42, color="#eeeeee", zorder=0)
tick = [l.replace("Expert-Mix\nChunk-40 ", "Ch.-40\n").replace("Expert-Mix ", "").replace(" (B)", "") for l in labs]
ax.set_xticks(range(nL)); ax.set_xticklabels(tick, fontsize=6.6)
ax.set_ylim(0, 140); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Anteil der Episoden [%]")
ax.legend(ncol=4, fontsize=7.8, loc="upper left", frameon=False)
finish(fig, "Teilmetriken Expert-Mix je Gesamtschritte (nach Reset-Fix 15.12.)",
       "Episoden mit Phase / n. Physik B (A = Physik A), wide, 40 s, h4. Ch.-40 = Action-Chunk 40. Quelle: results.json, Episoden-Logs",
       f"{OUT}/D15_teilmetrik_trichter.png")
