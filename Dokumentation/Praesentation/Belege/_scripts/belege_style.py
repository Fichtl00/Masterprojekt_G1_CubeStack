"""Gemeinsamer Plot-Stil fuer alle Belege-Abbildungen (wie die Loss-Plots in ../plots/).
PNG 1500x780 (figsize 10x5.2 @ 150 dpi), deutsch beschriftet. Nutzung:
    import sys; sys.path.insert(0, "<Belege>/_scripts"); from belege_style import *
    fig, ax = new_fig(); ...; finish(fig, "Titel", "Untertitel/Quelle", "<pfad>.png")
Jede Abbildung bekommt eine CSV mit den Rohdaten daneben (gleicher Dateiname, .csv)."""
import numpy as np, matplotlib

# --- Pfade (repo-relativ; externe Quellen ueber Umgebungsvariablen, liegen nicht im Repo) ---
import os as _os
HOME = _os.path.expanduser("~")
REPO = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", ".."))
BELEGE = _os.path.join(REPO, "Dokumentation", "Praesentation", "Belege")
GROOT_OUTPUTS = _os.environ.get("GROOT_OUTPUTS", _os.path.join(HOME, "Groot", "outputs"))
UNIFOLM_OUTPUTS = _os.environ.get("UNIFOLM_OUTPUTS", _os.path.join(HOME, "Groot", "outputs_unifolm_vla"))
DATA_ROOT = _os.environ.get("DATA_ROOT", _os.path.join(HOME, "IsaacLab", "Datasets"))
def ext(p):
    """Pfad fuer CSV/Markdown: repo-relativ bzw. Platzhalter fuer externe Quellen (nicht im Repo)."""
    p = str(p)
    for k, v in ((REPO + "/", ""), (GROOT_OUTPUTS, "<GROOT_OUTPUTS>"), (UNIFOLM_OUTPUTS, "<UNIFOLM_OUTPUTS>"),
                 (DATA_ROOT, "<DATA_ROOT>"), (WORK_LOGS, "$WORK_LOGS"), (HOME, "~")):
        p = p.replace(k, v)
    return p


WORK_LOGS = _os.environ.get("WORK_LOGS", _os.path.join(HOME, "Groot", "run_scripts_backup_masterprojekt", "logs"))
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, GREEN, RED, GREY = "#257de0", "#f47230", "#2ca02c", "#d62728", "#999999"
PALETTE = [BLUE, ORANGE, GREEN, "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", RED, GREY]
TXT, TXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.prop_cycle": matplotlib.cycler(color=PALETTE)})
def ema(y, a):
    o = np.empty(len(y)); m = y[0]
    for i, v in enumerate(y): m = a * m + (1 - a) * v; o[i] = m
    return o
def new_fig(nrows=1, ncols=1, **kw):
    fig, ax = plt.subplots(nrows, ncols, figsize=(10, 5.2), dpi=150, **kw)
    for a in np.atleast_1d(ax).ravel():
        a.grid(True, color="#eeeeee", lw=0.8); a.set_axisbelow(True)
    return fig, ax
def finish(fig, title, sub, path, top=0.85):
    fig.text(0.125, 0.945, title, color=TXT, fontsize=13, fontweight="bold")
    fig.text(0.125, 0.9, sub, color=TXT2, fontsize=9.5)
    fig.subplots_adjust(top=top); fig.savefig(path); plt.close(fig); print("PNG", path)
