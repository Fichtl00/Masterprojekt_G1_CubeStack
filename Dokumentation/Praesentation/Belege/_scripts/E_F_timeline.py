"""Zeitleisten-Helfer fuer die Belege E (Lessons Learned) und F (Fazit).
Ereignisse werden gleichmaessig auf einer Linie verteilt (Datum steht am Punkt), Texte abwechselnd oben/unten.
Nutzung: timeline(events, titel, untertitel, png) mit events = [(datum, kopf, text, farbe), ...]."""
import sys, textwrap
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *  # noqa: F401,F403


def timeline(events, title, sub, path, wrap=24, fs=8.6, legend=None):
    fig, ax = new_fig()
    ax.grid(False)
    n = len(events)
    xs = np.arange(n)
    ax.plot([-0.5, n - 0.5], [0, 0], color="#bbbbbb", lw=2, zorder=1)
    for i, (date, head, text, col) in enumerate(events):
        up = (i % 2 == 0)
        ax.scatter([i], [0], s=70, color=col, zorder=3, edgecolor="white", linewidth=1.2)
        ax.text(i, -0.07 if up else 0.07, date, ha="center", va="top" if up else "bottom", fontsize=8.6,
                color=TXT2, fontweight="bold")
        body = textwrap.fill(head, wrap) + "\n" + textwrap.fill(text, wrap)
        y = 0.16 if up else -0.16
        ax.plot([i, i], [0.03 if up else -0.03, y * 0.92], color=col, lw=1, zorder=2)
        ax.text(i, y, body, ha="center", va="bottom" if up else "top", fontsize=fs, color=TXT,
                linespacing=1.15, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=col, lw=1))
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-0.62, 0.62)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    if legend:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c, label=l) for l, c in legend], loc="lower right", fontsize=8,
                  frameon=False, ncol=len(legend), bbox_to_anchor=(1.0, -0.06))
    fig.subplots_adjust(left=0.03, right=0.99, bottom=0.04)
    finish(fig, title, sub, path, top=0.86)
