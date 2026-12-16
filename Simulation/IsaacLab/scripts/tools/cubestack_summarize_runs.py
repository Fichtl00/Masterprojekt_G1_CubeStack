"""Closed-Loop-/Replay-Laeufe einheitlich auswerten: Phasen aus den Episoden-Logs neu berechnen
(``cubestack_phase_metrics.recompute``), Tabelle als Markdown ausgeben und ``summary.json`` je Lauf
schreiben. So sind Laeufe vergleichbar, auch wenn sich die Metrik nach dem Lauf geaendert hat.

    python cubestack_summarize_runs.py eval_results/experiments/E1_run0 eval_results/experiments/E2_run0 ...

Erwartet je Lauf ``results.json`` (Eval) oder ``replay.json`` (Replay) und ``episode_logs/`` bzw. ``logs/``.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubestack_phase_metrics import PHASES, phase_rates, recompute  # noqa: E402


def summarize(run: str) -> dict:
    if os.path.exists(os.path.join(run, "results.json")):
        res = json.load(open(os.path.join(run, "results.json")))
        eps = []
        for e in res["episodes"]:
            f = os.path.join(run, "episode_logs", f"episode_{e['episode']:03d}.npz")
            ph = recompute(f, e["success_step"] if e["success"] else None) if os.path.exists(f) else {}
            eps.append({**e, **ph})
        kind = "eval"
    else:
        res = json.load(open(os.path.join(run, "replay.json")))
        eps = []
        for e in res["episodes"]:
            f = os.path.join(run, "logs", f"{e['file'].split('.')[0]}_{e['episode']}.npz")
            ph = recompute(f, e["steps"] - 1 if e["success"] else None) if os.path.exists(f) else {}
            eps.append({**e, **ph})
        kind = "replay"
    out = {
        "run": os.path.basename(run.rstrip("/")),
        "kind": kind,
        "n": len(eps),
        "success": int(sum(bool(e["success"]) for e in eps)),
        "phase_rates": phase_rates(eps),
        "max_hold_s_median": float(np.median([e.get("max_hold_s", 0) for e in eps])) if eps else 0,
        "max_lift_m_median": float(np.median([e.get("max_lift_m", 0) for e in eps])) if eps else 0,
        "max_closure_median": [float(np.median([e["max_closure"][h] for e in eps if "max_closure" in e])) for h in range(2)]
        if any("max_closure" in e for e in eps) else None,
        "reset_max_dev_rad": [e.get("reset_max_dev_rad") for e in eps] if kind == "eval" else None,
        "arm_jerk_rms_median": float(np.median([e["arm_jerk_rms"] for e in eps if "arm_jerk_rms" in e])) if kind == "eval" else None,
        "executor": res.get("executor"),
        "episodes": eps,
    }
    json.dump(out, open(os.path.join(run, "summary.json"), "w"), indent=1, default=float)
    return out


def main():
    rows = [summarize(r) for r in sys.argv[1:]]
    head = "| Lauf | n | Erfolg | " + " | ".join(PHASES) + " | Haltedauer max (Median, s) | Hubhöhe max (Median, cm) | max. Schließgrad L/R (Median) | Jerk (Median) |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for r in rows:
        pr = r["phase_rates"]
        mc = "/".join(f"{x:.2f}" for x in r["max_closure_median"]) if r["max_closure_median"] else "–"
        jerk = f"{r['arm_jerk_rms_median']:.0f}" if r["arm_jerk_rms_median"] else "–"
        print(f"| {r['run']} | {r['n']} | {r['success']}/{r['n']} | " + " | ".join(f"{pr[p]:.0%}" for p in PHASES)
              + f" | {r['max_hold_s_median']:.2f} | {100 * r['max_lift_m_median']:.1f} | {mc} | {jerk} |")
        if r["reset_max_dev_rad"]:
            bad = [x for x in r["reset_max_dev_rad"] if x is not None and x > 0.08]
            if bad:
                print(f"  WARNUNG {r['run']}: Reset-Abweichung > 0,08 rad in {len(bad)} Episoden")


if __name__ == "__main__":
    main()
