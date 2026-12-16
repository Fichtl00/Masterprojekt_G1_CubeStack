"""Greifversuche pro Episode eines Closed-Loop-Laufs (Bericht nach Co-Training Hand-Hold, intern Run 0b, Plan Schritt 6).

Liest ``episode_logs/episode_XXX.npz`` (``a`` = Kommando, ``q`` = Zustand, ``dist`` = Abstand
Handglied <-> Wuerfel, ``cube_pos``) und ``hand_poses.json``.

Greifversuch einer Hand = Zeitpunkt des hoechsten Kommando-Schliessgrads in einem zusammenhaengenden
Abschnitt, in dem die Hand naeher als ``--near_d`` an einem Wuerfel ist und das Kommando steigt
(Abschnitt beginnt, sobald das Kommando > ``--start_th`` ist). Pro Versuch:

* ``cmd_closure``: Kommando-Schliessgrad am Versuch (Maximum im Abschnitt)
* ``state_closure``: erreichter Schliessgrad dort
* ``dist_m``: kleinster Abstand Handglied <-> Wuerfel im Abschnitt
* ``cmd_jitter``: Std. der Schritt-zu-Schritt-Aenderung des Kommando-Schliessgrads im Abschnitt
  (Regel „1-D-Griff nur bei starker Streuung > 0,2“)

Pro Episode: erster Versuch, Median ueber alle Versuche und ``lift`` (echte Phasenmetrik aus dem Lauf).

    python cubestack_grasp_attempts.py eval_results/experiments/E2_run0b --hand_poses eval_results/data_diff/hand_poses.json
"""
import argparse
import glob
import json
import os

import numpy as np

SL = {"left": slice(14, 21), "right": slice(21, 28)}


def clo(x, p):
    o, g = np.asarray(p["open"]), np.asarray(p["grasp"])
    d = g - o
    return (x - o) @ d / (d @ d)


def attempts(cmd, state, dist, near_d, start_th):
    near = dist.min(1) < near_d
    out, t, T = [], 0, len(cmd)
    while t < T:
        if near[t] and cmd[t] > start_th:
            s = t
            while t < T and near[t]:
                t += 1
            seg = slice(s, t)
            k = s + int(np.argmax(cmd[seg]))
            out.append({"t_s": round(k / 50.0, 2), "cmd_closure": round(float(cmd[k]), 3),
                        "state_closure": round(float(state[k]), 3), "dist_m": round(float(dist[seg].min()), 4),
                        "cmd_jitter": round(float(np.std(np.diff(cmd[seg]))) if t - s > 2 else 0.0, 3)})
        t += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--hand_poses", required=True)
    ap.add_argument("--near_d", type=float, default=0.08)
    ap.add_argument("--start_th", type=float, default=0.25)
    args = ap.parse_args()
    poses = json.load(open(args.hand_poses))
    for run in args.runs:
        res = json.load(open(os.path.join(run, "results.json")))
        lift = {e["episode"]: bool(e.get("phase_lift")) for e in res["episodes"]}
        rows = []
        for f in sorted(glob.glob(os.path.join(run, "episode_logs", "episode_*.npz"))):
            z = np.load(f)
            ep = int(os.path.basename(f)[8:11])
            n = min(len(z["a"]), len(z["q"]), len(z["dist"]))
            row = {"episode": ep, "lift": lift.get(ep)}
            allv = []
            for h, side in enumerate(("left", "right")):
                cmd = clo(z["a"][:n, SL[side]], poses[side])
                st = clo(z["q"][:n, SL[side]], poses[side])
                at = attempts(cmd, st, z["dist"][:n, h], args.near_d, args.start_th)
                row[side] = at
                allv += at
            first = min(allv, key=lambda x: x["t_s"]) if allv else None
            row["first_attempt"] = first
            row["n_attempts"] = len(allv)
            row["median_cmd_closure"] = round(float(np.median([x["cmd_closure"] for x in allv])), 3) if allv else None
            row["median_dist_m"] = round(float(np.median([x["dist_m"] for x in allv])), 4) if allv else None
            row["median_cmd_jitter"] = round(float(np.median([x["cmd_jitter"] for x in allv])), 3) if allv else None
            rows.append(row)
        json.dump(rows, open(os.path.join(run, "grasp_attempts.json"), "w"), indent=1)
        print(f"### {os.path.basename(os.path.normpath(run))}\n")
        print("| Ep. | echter Lift | Versuche | 1. Versuch: Kommando | Zustand | Abstand (cm) | Median Kommando | Median Abstand (cm) | Kommando-Streuung |")
        print("|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            f = r["first_attempt"] or {}
            md = r["median_dist_m"]
            print(f"| {r['episode']} | {'ja' if r['lift'] else 'nein'} | {r['n_attempts']} | {f.get('cmd_closure', '–')} | "
                  f"{f.get('state_closure', '–')} | {round(100 * f['dist_m'], 1) if f else '–'} | {r['median_cmd_closure']} | "
                  f"{round(100 * md, 1) if md is not None else '–'} | {r['median_cmd_jitter']} |")
        cc = [r["median_cmd_closure"] for r in rows if r["median_cmd_closure"] is not None]
        print(f"\nMedian ueber Episoden: Kommando-Schliessgrad am Versuch {np.median(cc):.2f}, "
              f"echter Lift {sum(bool(r['lift']) for r in rows)}/{len(rows)}\n")


if __name__ == "__main__":
    main()
