"""Gate E4, Schliessgrad beim Halten (nur CPU): aus den Experten-Logs (``--log_dir`` von
cubestack_scripted_expert.py) und dessen ``expert.json``.

Pro Griff wird in den Phasen lift, carry und place der gemessene Hand-Zustand gegen die Schliesspose der
jeweiligen Strategie verglichen: ``1 - |q_hand - h_close| / |h_pre - h_close|`` (1 = Schliesspose erreicht,
0 = Vorform), Median je Griff. Wie ``closure_vs_close_pose_hold`` im Einzelgriff (E1).

    python e4_gate_closure.py --runs /pfad/E4_rec_A1 /pfad/E4_rec_B1 --out closure.json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubestack_expert_lib import HAND, STRATEGIES, hand_pose  # noqa: E402

LIM = {"right": (np.array([-1.047, -1.047, -1.745, 0, 0, 0, 0]), np.array([1.047, 0.724, 0, 1.571, 1.745, 1.571, 1.745])),
       "left": (np.array([-1.047, -0.724, 0, -1.571, -1.745, -1.571, -1.745]), np.array([1.047, 1.047, 1.745, 0, 0, 0, 0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="Experten-Laufordner mit expert.json und logs/")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for run in args.runs:
        res = json.load(open(os.path.join(run, "expert.json")))
        for ep in res["episodes"]:
            if not ep["success"]:
                continue
            f = os.path.join(run, "logs", f"episode_{ep['episode']:03d}.npz")
            if not os.path.exists(f):
                continue
            d = np.load(f, allow_pickle=True)
            q, ph, pk = d["q"], d["phase"], d["pick"]
            for i, p in enumerate(ep["picks"]):
                st, side = STRATEGIES[p["strategy"]], p["side"]
                lo, hi = LIM[side]
                h_close = hand_pose(st["close"], side)
                h_pre = np.clip(hand_pose(np.asarray(st["close"]) + np.asarray(st["pre"]), side), lo, hi)
                sel = (pk == i) & np.isin(ph, ["lift", "carry", "place"])
                if not sel.any():
                    continue
                c = 1.0 - np.linalg.norm(q[sel][:, HAND[side]] - h_close, axis=1) / max(np.linalg.norm(h_pre - h_close), 1e-6)
                rows.append({"run": os.path.basename(run), "episode": ep["episode"], "cube": p["cube"], "side": side,
                             "strategy": p["strategy"], "closure_hold_median": round(float(np.median(c)), 3),
                             "closure_hold_min": round(float(np.min(c)), 3)})
    med = np.array([r["closure_hold_median"] for r in rows])
    out = {"n_grasps": len(rows), "closure_hold_median_min": float(med.min()) if len(med) else None,
           "frac_ge_0.8": float(np.mean(med >= 0.8)) if len(med) else None,
           "by_strategy_side": {f"{s}/{sd}": float(np.median([r["closure_hold_median"] for r in rows
                                                              if r["strategy"] == s and r["side"] == sd] or [np.nan]))
                                for s in STRATEGIES for sd in ("left", "right")},
           "grasps": rows}
    json.dump(out, open(args.out, "w"), indent=1)
    print({k: v for k, v in out.items() if k != "grasps"})


if __name__ == "__main__":
    main()
