"""Beleg 26: GPU-Warteschlange mit Zeitplan (Stand 15.12.2026, 23:40, Angaben des Orchestrators; erledigte Schritte
aus scratchpad/chain_x1c_h40.log). Schreibt F26_warteschlange.csv und F26_warteschlange.png (Gantt).
Aufruf: python F_26_warteschlange.py"""
import sys, os, csv, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *  # noqa: F401,F403
import matplotlib.dates as mdates

OUT = REPO + "/Dokumentation/Praesentation/Belege/F_Fazit"
D = dt.datetime
LOG = "scratchpad/chain_x1c_h40.log"
# (Aufgabe, Start, Ende, Status, Ergebnis/Inhalt, Quelle)
Q = [
    ("Training Expert-Mix bis 90k (+60k)", D(2026, 12, 15, 13, 46), D(2026, 12, 15, 20, 41), "erledigt", "exit 0, Checkpoints 10k–60k", LOG),
    ("Eval Expert-Mix 40k", D(2026, 12, 15, 20, 46), D(2026, 12, 15, 21, 19), "erledigt", "0/10", LOG),
    ("Eval Expert-Mix 50k", D(2026, 12, 15, 21, 19), D(2026, 12, 15, 21, 54), "erledigt", "0/10", LOG),
    ("Eval Expert-Mix 60k", D(2026, 12, 15, 21, 54), D(2026, 12, 15, 22, 26), "erledigt", "1/10", LOG),
    ("Eval Expert-Mix 70k", D(2026, 12, 15, 22, 26), D(2026, 12, 15, 23, 1), "erledigt", "1/10", LOG),
    ("Eval Expert-Mix 80k", D(2026, 12, 15, 23, 1), D(2026, 12, 15, 23, 34), "erledigt", "1/10", LOG),
    ("Eval Expert-Mix 90k", D(2026, 12, 15, 23, 34), D(2026, 12, 16, 0, 15), "läuft", "offen (Ende ca. 00:15)", LOG + "; Orchestrator"),
    ("Training Expert-Mix Chunk-40 30k (neu ab Basis)", D(2026, 12, 16, 0, 15), D(2026, 12, 16, 3, 50), "geplant",
     "~3,5 h", "scratchpad/chain_x1c_h40.sh; Orchestrator"),
    ("Evals Expert-Mix Chunk-40 10k/20k/30k (je ~33 min)", D(2026, 12, 16, 3, 50), D(2026, 12, 16, 5, 30), "geplant", "Ende ca. 05:30",
     "scratchpad/chain_x1c_h40.sh; Orchestrator"),
    ("OL_all: Open Loop 15 Checkpoints × 3 Sets", D(2026, 12, 16, 5, 30), D(2026, 12, 16, 7, 0), "geplant",
     "Expert, Real gesehen, Real ungesehen; Ende ca. 07:00", "scratchpad/openloop_all.sh; Orchestrator"),
    ("Training Expert-Mix bis 150k (+60k ab 90k)", D(2026, 12, 16, 7, 0), D(2026, 12, 16, 14, 0), "geplant", "~7 h",
     "scratchpad/chain_x1c2.sh; Orchestrator"),
    ("Evals Expert-Mix 100k–150k (6 × ~35 min)", D(2026, 12, 16, 14, 0), D(2026, 12, 16, 17, 30), "geplant", "Ende ca. 17:30",
     "scratchpad/chain_x1c2.sh; Orchestrator"),
]
with open(f"{OUT}/F26_warteschlange.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["aufgabe", "start", "ende", "dauer_h", "status", "ergebnis_inhalt", "quelle"])
    for a, s, e, st, r, q in Q:
        w.writerow([a, s.strftime("%Y-%m-%d %H:%M"), e.strftime("%Y-%m-%d %H:%M"), round((e - s).total_seconds() / 3600, 2), st, r, q])
    w.writerow(["Multitask-Megamix-Weitertraining auf Expert-Mix-Daten", "", "", "", "nicht eingeplant", "nur Ausblick", "Nutzerentscheid (Orchestrator)"])

SC = {"erledigt": GREY, "läuft": ORANGE, "geplant": BLUE}
fig, ax = new_fig()
n = len(Q)
for i, (a, s, e, st, r, q) in enumerate(Q):
    y = n - 1 - i
    ax.barh(y, (e - s).total_seconds() / 86400, left=mdates.date2num(s), height=0.6, color=SC[st],
            hatch="//" if st == "geplant" else None, edgecolor="white")
    ax.text(mdates.date2num(e) + 0.01, y, r if st != "geplant" else e.strftime("bis %H:%M"), va="center", fontsize=7.5, color=TXT)
now = D(2026, 12, 15, 23, 40)
ax.axvline(mdates.date2num(now), color=RED, lw=1.2, ls="--")
ax.text(mdates.date2num(now), n - 0.3, " Stand 15.12. 23:40", color=RED, fontsize=8, va="bottom")
ax.set_yticks(range(n)); ax.set_yticklabels([q[0] for q in Q][::-1], fontsize=8)
ax.set_xlim(mdates.date2num(D(2026, 12, 15, 13)), mdates.date2num(D(2026, 12, 16, 19, 30)))
ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.\n%H:%M"))
ax.tick_params(axis="x", labelsize=8)
ax.set_ylim(-0.7, n + 0.3)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=l) for l, c in SC.items()] +
          [Patch(color="white", label="Multitask-Megamix-Weitertraining: nicht eingeplant (Ausblick)")],
          fontsize=8, frameon=False, loc="lower left")
fig.subplots_adjust(left=0.33, right=0.97, bottom=0.12)
finish(fig, "GPU-Warteschlange (1× L40S): Zeitplan bis 16.12. ca. 17:30",
       "Erledigt laut scratchpad/chain_x1c_h40.log; Planzeiten Stand 15.12. 23:40 (Orchestrator), Schätzungen ± 30 min",
       f"{OUT}/F26_warteschlange.png", top=0.86)
