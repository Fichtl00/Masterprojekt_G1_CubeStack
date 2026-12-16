"""Arm-Zittern im Closed Loop (Diagnose J1): Kommando- vs. Zustands-Jerk und Spruenge an Chunk-Grenzen.

Liest ``episode_logs/episode_XXX.npz`` eines Eval-Laufs (``raw`` = Vorhersage, ``a`` = Kommando,
``q`` = Zustand, je 50 Hz) und berechnet pro Episode fuer die 14 Armgelenke:

* ``jerk_cmd`` / ``jerk_state`` / ``jerk_raw``: RMS der dritten Ableitung (rad/s^3)
* ``jump_boundary`` / ``jump_inside``: Median des groessten Gelenksprungs pro Schritt an den
  Chunk-Grenzen (alle ``--replan`` Env-Schritte) bzw. innerhalb eines Chunks
* ``track_err``: mittlerer Abstand Kommando(t) <-> Zustand(t+1)

``--replan`` = Env-Schritte pro Chunk-Anfrage: 13 bei h8 und 30 Hz, 7 bei h4 (round(h * 50 / 30)).
Optional ein Plot (rechter Arm, erste Episode) mit markierten Chunk-Grenzen.

    python cubestack_arm_jitter.py eval_results/experiments/E2_run0 --replan 13 --out_dir eval_results/experiments/J1_arm_jitter
"""
import argparse
import glob
import json
import os

import numpy as np

FPS = 50


def jerk(x):
    return float(np.sqrt(((np.diff(x, n=3, axis=0) * FPS ** 3) ** 2).mean()))


def analyse(npz, replan):
    z = np.load(npz)
    n = len(z["q"]) - 1
    a, q, raw = z["a"][:n, :14], z["q"][:n, :14], z["raw"][:n, :14]
    da = np.abs(np.diff(a, axis=0)).max(1)
    bd = np.arange(replan, n - 1, replan) - 1
    inside = np.setdiff1d(np.arange(n - 1), bd)
    return dict(jerk_cmd=jerk(a), jerk_state=jerk(q), jerk_raw=jerk(raw),
                jump_boundary=float(np.median(da[bd])), jump_inside=float(np.median(da[inside])),
                track_err=float(np.abs(a[:-1] - q[1:]).mean()))


def plot(npz, replan, title, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(npz)
    n = len(z["q"]) - 1
    t = np.arange(n) / FPS
    fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for k, (j, name) in enumerate(((7, "R_sh_pitch"), (8, "R_sh_roll"), (10, "R_elbow"))):
        ax[k].plot(t, z["raw"][:n, j], ":", lw=1, label="Vorhersage (neuester Chunk)")
        ax[k].plot(t, z["a"][:n, j], lw=1, label="Kommando")
        ax[k].plot(t, z["q"][:n, j], lw=1, label="Zustand")
        for b in np.arange(0, n, replan):
            ax[k].axvline(b / FPS, color="0.85", lw=0.5, zorder=0)
        ax[k].set_ylabel(name)
    ax[0].legend(fontsize=7)
    ax[0].set_xlim(0, 6)
    ax[2].set_xlabel(f"t (s); graue Linien = neue Chunk-Anfrage (alle {replan} Schritte)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=85)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--replan", type=int, required=True)
    ap.add_argument("--out_dir", default=None, help="Ziel fuer <lauf>_jitter.json und den Plot (Standard: Laufordner)")
    args = ap.parse_args()
    name = os.path.basename(os.path.normpath(args.run))
    out = args.out_dir or args.run
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.run, "episode_logs", "episode_*.npz")))
    rows = [dict(run=name, ep=os.path.basename(f)[8:11], **analyse(f, args.replan)) for f in files]
    json.dump(rows, open(os.path.join(out, f"{name}_jitter.json"), "w"), indent=1)
    med = {k: round(float(np.median([r[k] for r in rows])), 4) for k in rows[0] if k not in ("run", "ep")}
    print(name, f"n={len(rows)}", med)
    plot(files[0], args.replan, f"{name} Episode 001: rechter Arm, Kommando vs. Zustand",
         os.path.join(out, f"{name}_ep001_arm.png"))


if __name__ == "__main__":
    main()
