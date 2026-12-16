"""Beleg 25: Meilensteine Aug.–Dez. 2026 mit Datum (aus Doku, git, Log- und Datei-Zeitstempeln).
Schreibt F25_meilensteine.csv und F25_meilensteine.png (zweigeteilte Zeitachse: Aug.–Okt. | 13.–16.12.).
Aufruf: python F_25_meilensteine.py"""
import sys, os, csv, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *  # noqa: F401,F403
import matplotlib.dates as mdates

OUT = REPO + "/Dokumentation/Praesentation/Belege/F_Fazit"
D = dt.datetime
# (Start, Ende, Phase, Meilenstein, Quelle)
M = [
    (D(2026, 8, 14), None, "Daten", "Real-Datensatz G1_Dex3_BlockStacking lokal (301 Ep.)",
     "IsaacLab/Datasets/G1_Dex3_BlockStacking_Dataset_v21 (Änderungsdatum)"),
    (D(2026, 8, 15, 18), D(2026, 8, 15, 21), "Training", "UnifoLM nur Action-Head (1× L40S)",
     "Groot/outputs_unifolm_vla/g1_dex3_blockstacking_scratch/tensorboard"),
    (D(2026, 8, 30), D(2026, 9, 6), "Infrastruktur", "Git-Repo angelegt, KISSKI-Deployment (SIF, SLURM)",
     "git 200be24 … 5b94db1"),
    (D(2026, 9, 9, 21), D(2026, 9, 10, 7), "Training", "UnifoLM real (4× A100, KISSKI)", "HF Fichtl00/Unifolm-VLA_real tensorboard"),
    (D(2026, 9, 13), None, "Eval", "Erster Closed-Loop-Lauf, Env-Fehler behoben (Reset-Pose, Offset)", "git 8c12797"),
    (D(2026, 9, 15), None, "Training", "GR00T synth/cotrain × abs/rel (4 Läufe)", "Groot/outputs/finetune_cubestack_{abs,rel,cotrain_*}.log"),
    (D(2026, 9, 18, 11), D(2026, 9, 18, 21), "Training", "UnifoLM mix (4× A100)", "HF Fichtl00/Unifolm-VLA_mix tensorboard"),
    (D(2026, 10, 9, 15), D(2026, 10, 11, 5), "Training", "GR00T Multitask-Megamix 324k (38,2 h)", "Groot/outputs/finetune_megamix_full.log"),
    (D(2026, 10, 12), None, "Eval", "Multitask-Megamix: Open Loop, Sweeps, Gittersuche (0/5)",
     "Groot/outputs/megamix_openloop_eval.png, server_megamix_sweep.log (12.10.)"),
    (D(2026, 10, 16), None, "Doku", "Doku und Modelle auf GitHub/HF veröffentlicht", "git d259863, 23e7144; Groot/outputs/hf_upload_megamix.log"),
    (D(2026, 12, 4), None, "Eval", "Eval-Framework mit Metriken (Gruppe 2)", "git a49c6b1 (04.12.), Merge 8a3956d (13.12.)"),
    (D(2026, 12, 13, 17), None, "Diagnose", "Replay-Test 0/16 → 10/16, Daten korrigiert, Eval-Env angeglichen",
     "eval_results/replay_upper_bound; experiments.md R1–R4, D1"),
    (D(2026, 12, 13, 17, 30), D(2026, 12, 14, 3), "Training", "Synth-abs und 3× Co-Training Hand-Kommandos/-Hold (je 0/10)", "Groot/outputs/finetune_*handcmd*/v2hold*.log; experiments.md"),
    (D(2026, 12, 14, 4), D(2026, 12, 15, 5), "Daten", "Skript-Experte: Gates E1–E3, Aufnahme E4 (541 Ep.)", "status.md (14.12.), experiments.md E1–E4"),
    (D(2026, 12, 15, 5, 30), None, "Daten", "Gate E4 (Nutzerentscheid), synth_expert_v1 auf HF", "status.md (15.12. Morgen)"),
    (D(2026, 12, 15, 8, 44), D(2026, 12, 15, 12, 15), "Training", "Expert-Mix 30k (3,5 h)", "Groot/outputs/finetune_cubestack_x1.log"),
    (D(2026, 12, 15, 13), None, "Diagnose", "Reset-Fehler entdeckt und behoben", "Belege/E_LessonsLearned/E21_reset_fehler.md"),
    (D(2026, 12, 15, 13, 46), D(2026, 12, 15, 20, 41), "Training", "Expert-Mix bis 90k (+60k, 6,9 h)", "$WORK_LOGS/chain_x1c_h40.log"),
    (D(2026, 12, 15, 22, 25), None, "Eval", "Erfolgskriterium erstmals erfüllt (Expert-Mix 60k, 1/10)", "eval_results/experiments/X1c_30000_wide_B/results.json"),
    (D(2026, 12, 16, 0, 7), D(2026, 12, 16, 3, 36), "Training", "Expert-Mix Chunk-40 30k (3,5 h): 3/10", "$WORK_LOGS/chain_x1c_h40.log; experiments.md X1h40"),
    (D(2026, 12, 16, 6, 7), D(2026, 12, 16, 13, 1), "Training", "Expert-Mix bis 150k (+60k, 6,9 h)", "$WORK_LOGS/chain_x1c2.log"),
    (D(2026, 12, 16, 16, 15), None, "Eval", "Abgabemodell Expert-Mix 150k: 5/10", "eval_results/experiments/X1c2_60000_wide_B/results.json"),
    (D(2026, 12, 16, 17, 33), None, "geplant", "Expert-Mix Chunk-40 bis 90k (läuft)", "experiments.md X1h40c"),
]
with open(f"{OUT}/F25_meilensteine.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["start", "ende", "phase", "meilenstein", "quelle"])
    for s, e, p, m, q in M:
        w.writerow([s.strftime("%Y-%m-%d %H:%M"), e.strftime("%Y-%m-%d %H:%M") if e else "", p, m, q])

PC = {"Daten": GREEN, "Training": BLUE, "Infrastruktur": GREY, "Eval": ORANGE, "Doku": "#8c564b",
      "Diagnose": RED, "geplant": "#bbbbbb"}
fig, (a1, a3, a2) = new_fig(1, 3, sharey=True, gridspec_kw=dict(width_ratios=[1.25, 0.2, 1]))
n = len(M)
for i, (s, e, p, m, q) in enumerate(M):
    y = n - 1 - i
    for ax in (a1, a3, a2):
        if e:
            ax.barh(y, (e - s).total_seconds() / 86400, left=mdates.date2num(s), height=0.55, color=PC[p],
                    hatch="//" if p == "geplant" else None, edgecolor="white" if p != "geplant" else TXT2)
        ax.scatter([mdates.date2num(s)], [y], s=28, color=PC[p], zorder=3, edgecolor="white")
a1.set_xlim(mdates.date2num(D(2026, 8, 10)), mdates.date2num(D(2026, 10, 20)))
a3.set_xlim(mdates.date2num(D(2026, 12, 3)), mdates.date2num(D(2026, 12, 5)))
a2.set_xlim(mdates.date2num(D(2026, 12, 13)), mdates.date2num(D(2026, 12, 16, 20)))
a1.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
a1.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
a3.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[4]))
a3.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
a2.xaxis.set_major_locator(mdates.DayLocator())
a2.xaxis.set_minor_locator(mdates.HourLocator(byhour=[12]))
a2.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
a2.grid(True, which="minor", color="#f4f4f4", lw=0.6)
a1.set_yticks(range(n)); a1.set_yticklabels([m[3] for m in M][::-1], fontsize=7.8)
for ax in (a1, a3):
    ax.spines["right"].set_visible(True); ax.spines["right"].set_linestyle((0, (2, 2)))
for ax in (a3, a2):
    ax.spines["left"].set_linestyle((0, (2, 2))); ax.tick_params(axis="y", length=0)
a1.set_title("August – Oktober 2026", fontsize=9.5, color=TXT2)
a2.set_title("13.–16. Dezember 2026", fontsize=9.5, color=TXT2)
for ax in (a1, a3, a2):
    ax.tick_params(axis="x", labelsize=8)
from matplotlib.patches import Patch
a2.legend(handles=[Patch(color=c, label=l) for l, c in PC.items()], fontsize=7.5, frameon=False, loc="upper left", ncol=2)
fig.subplots_adjust(left=0.37, right=0.98, wspace=0.09, bottom=0.08)
finish(fig, "Meilensteine des Projekts (Aug.–Dez. 2026)",
       "Quellen: git-Historie, Trainings-Logs, TensorBoard, status.md/experiments.md, Datei-Zeitstempel; Tabelle F25_meilensteine.csv",
       f"{OUT}/F25_meilensteine.png", top=0.84)
