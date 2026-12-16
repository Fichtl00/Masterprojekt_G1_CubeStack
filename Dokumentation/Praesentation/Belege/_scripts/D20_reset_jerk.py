"""Punkt 20: Verfaelscht der Reset-Fehler (bis 15.12.) den Arm-Jerk?
Je Episode aus den Episoden-Logs (q = erreichte Gelenkpositionen nach jedem Env-Schritt):
- Startabweichung = max |q[0, Arme] - Startpose| (Startpose: DATASET_INIT_STATE bzw. 0 bei start_pose=zero).
  Hinweis: reset_max_dev_rad in results.json wurde VOR dem ersten Physikschritt gemessen und zeigt den Fehler nicht.
- Jerk wie im Eval-Skript (cubestack_chunk_executor.py:214 motion_metrics: RMS der 3. Differenz * fps^3, Arme 0:14),
  einmal voll, einmal ohne die erste Sekunde, sowie Anteil der ersten Sekunde an der Jerk-Energie (Summe Quadrate).
Neu erzeugen: python <Belege>/_scripts/D20_reset_jerk.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *
from D_common import *

PRE = ["E1_run0", "E2_run0", "E2_run0b", "E2_run0c", "E2r_run0_h4", "E2r_timing", "E3_run0", "E3z_run0", "O3_oracle_run0",
       "O3v2_run0b", "O3v2_run0c", "TE_h2_m001", "TE_h2_m01", "X1_short_wide_A"]
POST = CLEAN_FIXED + [r for _, r in x1c_runs() if episode_npz(r)]


def jerk(q, fps):
    j = np.diff(q[:, :14], n=3, axis=0) * fps ** 3
    return j


rows, excluded = [], []
for status, runs in (("vor Fix", PRE), ("nach Fix", POST)):
    for r in runs:
        d, _ = load_results(r)
        zero = d is not None and d.get("start_pose") == "zero"
        ref = np.zeros(14) if zero else DATASET_INIT_ARMS
        for f in episode_npz(r):
            z = np.load(f); q = z["q"]; fps = float(z["env_fps"]); n1 = int(round(fps))
            j = jerk(q, fps); e = (j ** 2).sum(1)
            ep = int(re.search(r"episode_(\d+)", f).group(1))
            if len(q) < 2 * n1:  # abgebrochene Episode (z. B. O3v2_run0b Ep. 10: 20 Schritte)
                excluded.append([status, r, ep, round(fps), len(q), "", "", "", "", "", rel(f) + " (ausgeschlossen: < 2 s)"])
                continue
            rows.append([status, r, ep, round(fps), len(q), round(float(np.abs(q[0, :14] - ref).max()), 3),
                         round(float(np.sqrt((j ** 2).mean())), 1), round(float(np.sqrt((j[n1:] ** 2).mean())), 1),
                         round(float(e[:n1].sum() / e.sum()), 4), round(n1 / len(j), 4), rel(f)])
H = ["Reset", "Lauf", "Episode", "fps", "Schritte", "Startabweichung_Arm_rad", "Jerk_voll", "Jerk_ohne_1s",
     "Anteil_Jerk_Energie_1s", "Anteil_Zeit_1s", "Quelle"]
write_csv(f"{OUT}/D20_reset_jerk_episoden.csv", rows + excluded, H)

# Zusammenfassung je Lauf
summ = []
for r in PRE + POST:
    R = [x for x in rows if x[1] == r]
    if not R:
        continue
    e1 = [x for x in R if x[2] == 1][0]; rest = [x for x in R if x[2] > 1]
    summ.append([R[0][0], r, len(R), e1[5], round(float(np.mean([x[5] for x in rest])), 3) if rest else "",
                 round(float(max(x[5] for x in rest)), 3) if rest else "", e1[6],
                 round(float(np.mean([x[6] for x in rest])), 1) if rest else "",
                 round(float(np.mean([x[7] for x in rest])), 1) if rest else "",
                 round(float(np.mean([x[8] for x in R])), 4), round(float(np.mean([x[9] for x in R])), 4)])
HS = ["Reset", "Lauf", "Episoden", "Startabw_Ep1", "Startabw_Ep2plus_Mittel", "Startabw_Ep2plus_max", "Jerk_Ep1",
      "Jerk_Ep2plus_Mittel", "Jerk_Ep2plus_ohne_1s", "Anteil_Energie_1s_Mittel", "Anteil_Zeit_1s"]

# Korrelation innerhalb der Laeufe vor dem Fix: Startabweichung vs. Jerk relativ zum Laufmedian
xs, ys = [], []
for r in PRE:
    R = [x for x in rows if x[1] == r]
    med = np.median([x[6] for x in R])
    for x in R:
        xs.append(x[5]); ys.append(100 * (x[6] / med - 1))
xs, ys = np.array(xs), np.array(ys)
corr = float(np.corrcoef(xs, ys)[0, 1])

# X1_short (Bug) gegen X1_short2 (Fix), gleiche Laenge: nur die ersten 600 Schritte von X1_short2
x2 = [np.load(f) for f in episode_npz("X1_short2_wide_A")]
j600 = [float(np.sqrt((jerk(z["q"][:600], float(z["env_fps"])) ** 2).mean())) for z in x2]
extra = [["X1_short2_wide_A, erste 600 Schritte (wie X1_short)", "", "", "", "", "", round(j600[0], 1),
          round(float(np.mean(j600[1:])), 1), "", "", ""]]
write_csv(f"{OUT}/D20_reset_jerk_laeufe.csv", summ + extra, HS)
json.dump({"korrelation_startabw_vs_jerk_rel_vor_fix": round(corr, 3), "n_episoden": int(len(xs))},
          open(f"{OUT}/D20_reset_jerk_korrelation.json", "w"), indent=1)
print("r =", corr, "n =", len(xs))

fig, (a1, a2) = new_fig(1, 2)
a1.scatter(xs, ys, s=18, color=ORANGE, alpha=0.8)
ep1 = np.array([x[2] == 1 for r in PRE for x in rows if x[1] == r])
a1.scatter(xs[ep1], ys[ep1], s=26, color=BLUE, label="Episode 1 (Reset korrekt)")
a1.axhline(0, color=GREY, lw=0.8)
a1.set_xlabel("Startabweichung Arme nach erstem Schritt [rad]"); a1.set_ylabel("Jerk relativ zum Laufmedian [%]")
a1.set_title(f"Vor dem Fix: {len(PRE)} Läufe, {len(xs)} Episoden, r = {corr:.2f}".replace(".", ","), fontsize=10, color=TXT)
a1.legend(fontsize=8, frameon=False, loc="lower right")
lab = [klar_eval(s[1]) + (" (kurz)" if s[1].startswith("X1_short_") else "") if klar_eval(s[1]) != s[1]
       else s[1].replace("_wide_A", "").replace("_wide_B", "").replace("_run0", " R0").replace("_oracle", "") for s in summ]
xx = np.arange(len(summ))
a2.bar(xx - 0.2, [s[9] * 100 for s in summ], 0.4, color=ORANGE, label="Anteil 1. Sekunde an Jerk-Energie")
a2.bar(xx + 0.2, [s[10] * 100 for s in summ], 0.4, color=GREY, label="Anteil 1. Sekunde an Episodendauer")
a2.set_xticks(xx); a2.set_xticklabels(lab, rotation=70, fontsize=6.5)
a2.axvline(len(PRE) - 0.5, color=TXT2, ls=":", lw=1)
a2.set_ylim(0, 10)
a2.text(len(PRE) - 0.5, 9.5, "vor Fix  |  nach Fix", ha="center", fontsize=8, color=TXT2)
a2.set_ylabel("Anteil [%]"); a2.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92))
a2.set_title("Jerk in der ersten Sekunde je Lauf (Mittel der Episoden)", fontsize=10, color=TXT)
fig.subplots_adjust(bottom=0.3, wspace=0.3)
a2.set_xlabel("R0 = Co-Training Hand-Kommandos, R0b = Hand-Hold, R0c = Hand-Hold Synth×3", fontsize=7.5, color=TXT2)
finish(fig, "Verfälscht der Reset-Fehler den Arm-Jerk? Kaum messbar",
       "Startabweichung = q nach dem 1. Schritt gegen die Startpose (Episoden-Logs); Jerk wie motion_metrics (RMS 3. Ableitung, Arme)",
       f"{OUT}/D20_reset_jerk.png", top=0.8)
