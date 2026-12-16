"""Pro Episode: Kommando- vs. Zustands-Schliessgrad der Haende (Review-Frage nach E1).

Liest ``episode_logs/episode_XXX.npz`` eines Eval-Laufs (``raw`` = Modellvorhersage, ``a`` = an die Sim
kommandiert, ``q`` = erreicht) und ``hand_poses.json`` (Schliessgrad gegen die Real-Greifpose). Fuer jede
Hand: Maximum und p90 des Schliessgrads von Vorhersage, Kommando und Zustand, sowie dieselben Werte nur
in Schritten, in denen die Hand naeher als 6,5 cm an einem Wuerfel ist. Real-Griff zum Vergleich:
Kommando ~0,9-1,0.

    python cubestack_hand_cmd_report.py <lauf> [<lauf> ...] --hand_poses eval_results/data_diff/hand_poses.json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--hand_poses", required=True)
    ap.add_argument("--near_d", type=float, default=0.065)
    args = ap.parse_args()
    P = json.load(open(args.hand_poses))
    for run in args.runs:
        rows = []
        for f in sorted(glob.glob(os.path.join(run, "episode_logs", "episode_*.npz"))):
            z = np.load(f)
            n = len(z["q"]) - 1
            r = {"episode": int(os.path.basename(f)[8:11])}
            for h, (side, sl) in enumerate(SL.items()):
                near = z["dist"][:n, h].min(1) < args.near_d
                for key, lab in (("raw", "pred"), ("a", "cmd"), ("q", "state")):
                    c = clo(z[key][:n, sl], P[side])
                    r[f"{side}_{lab}_max"] = round(float(c.max()), 2)
                    r[f"{side}_{lab}_near_p90"] = round(float(np.percentile(c[near], 90)), 2) if near.any() else None
                r[f"{side}_near_frac"] = round(float(near.mean()), 2)
            rows.append(r)
        json.dump(rows, open(os.path.join(run, "hand_cmd_report.json"), "w"), indent=1)
        print(f"\n### {os.path.basename(run.rstrip('/'))}\n")
        print("| Ep. | L Vorhersage max | L Kommando max | L Zustand max | L Kommando p90 nah | L Zustand p90 nah | R Vorhersage max | R Kommando max | R Zustand max | R Kommando p90 nah | R Zustand p90 nah |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            cells = [r["episode"]]
            for s in SL:
                cells += [r[f"{s}_pred_max"], r[f"{s}_cmd_max"], r[f"{s}_state_max"], r[f"{s}_cmd_near_p90"], r[f"{s}_state_near_p90"]]
            print("| " + " | ".join("–" if c is None else str(c) for c in cells) + " |")


if __name__ == "__main__":
    main()
