# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Per-Episode-Logs der CubeStack-Closed-Loop-Evals: Was hat das Modell vorhergesagt, was ging an die
Sim, was wurde erreicht?

``save_episode_log`` schreibt pro Episode nach ``<dir>/episode_XXX.npz``:

* ``q``: erreichter Gelenkzustand (T, 28), Env-Reihenfolge
* ``a``: an die Sim kommandiertes Ziel (T, 28), nach Executor (TE/EMA/Hold/Thresholding)
* ``raw``: neuester Chunk-Wert (T, 28), nur resampelt -- Vorhersage des Modells
* ``dist``, ``cube_pos``, ``closure``: aus ``PhaseTracker.arrays()``

und ``episode_XXX_hands.png``: oben der Schliessgrad je Hand (Vorhersage, Kommando, Zustand) mit den
Phasen als senkrechte Linien, darunter die 14 Handgelenke einzeln. Daran sieht man direkt, ob die
Vorhersage die Sim unveraendert erreicht (Ebene 4) und ob die Hand dem Kommando folgt.
"""

from __future__ import annotations

import os

import numpy as np

HAND_JOINTS_ENV = {
    "left": ["thumb0", "thumb1", "thumb2", "middle0", "middle1", "index0", "index1"],
    "right": ["thumb0", "thumb1", "thumb2", "index0", "index1", "middle0", "middle1"],
}


def _closure_series(x: np.ndarray, poses: dict, side: str, sl: slice) -> np.ndarray:
    from cubestack_chunk_executor import hand_closure

    return np.array([hand_closure(v[sl], poses[side]["open"], poses[side]["grasp"]) for v in x])


def save_episode_log(out_dir: str, episode: int, q: np.ndarray, a: np.ndarray, raw: np.ndarray, phases, env_fps: float):
    from cubestack_chunk_executor import HAND_SLICES

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"episode_{episode:03d}")
    arrays = phases.arrays()
    np.savez_compressed(base + ".npz", q=q, a=a, raw=raw, env_fps=env_fps,
                        phase_first=np.array([phases.first[p] for p in phases.first]),
                        phase_names=np.array(list(phases.first)), **arrays)
    if len(q) < 2:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    t = np.arange(len(q)) / env_fps
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(3, 7, height_ratios=[1.4, 1, 1])
    for h, side in enumerate(("left", "right")):
        sl = HAND_SLICES[side]
        if phases.hand_poses is not None:
            ax = fig.add_subplot(gs[0, h * 4:(h * 4 + 3)])
            for x, lab, st in ((raw, "Vorhersage", ":"), (a, "Kommando", "-"), (q, "Zustand", "-")):
                ax.plot(t, _closure_series(x, phases.hand_poses, side, sl), st, label=lab, lw=1.2)
            for p, s0 in phases.first.items():
                if s0 >= 0:
                    ax.axvline(s0 / env_fps, color="k", lw=0.6, alpha=0.5)
                    ax.text(s0 / env_fps, ax.get_ylim()[1], p, rotation=90, va="top", fontsize=7)
            ax.set_title(f"{side}: Schliessgrad (0 offen, 1 Greifpose)")
            ax.set_xlabel("t (s)")
            ax.legend(fontsize=7, loc="lower right")
        for j in range(7):
            ax = fig.add_subplot(gs[1 + h, j])
            d = sl.start + j
            ax.plot(t, raw[:, d], ":", lw=1, label="Vorhersage")
            ax.plot(t, a[:, d], lw=1, label="Kommando")
            ax.plot(t, q[:, d], lw=1, label="Zustand")
            ax.set_title(f"{side[0].upper()}_{HAND_JOINTS_ENV[side][j]}", fontsize=8)
            ax.tick_params(labelsize=6)
            if j == 0 and h == 0:
                ax.legend(fontsize=6)
    fig.suptitle(f"Episode {episode}: Hand-Kommando vs. Zustand")
    fig.tight_layout()
    fig.savefig(base + "_hands.png", dpi=80)
    plt.close(fig)
