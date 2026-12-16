"""Schritt 0 des SFT-Plans: Real- vs. Synth-Daten im Cube-Stacking-Datensatz vergleichen (nur CPU).

Eingabe ist ein GR00T-LeRobot-Datensatz mit beiden Quellen bei gleichem Takt, z. B.
``lerobot_cubestack_groot_cotrain_handcmd_30hz``. Die Quelle wird über den Prompt erkannt:
„Pick up the cubes and stack them.“ = Synth, „stack three block“ = real (G1_Dex3_BlockStacking).
Alle Gelenkwerte werden in die Env-Reihenfolge (``DEX3_ARM_HAND_JOINT_NAMES_ORDERED``) umsortiert.

Ausgabe in ``--out``:
  * ``hand_poses.json``: Offen- und Greifpose je Hand in Env-Reihenfolge, aus den **Real**-Commands
    abgeleitet. Offen = Median der ersten 0,3 s jeder Episode, Greifen = Median der 15 % Frames, die
    am weitesten von der Offen-Pose entfernt liegen. Wird von ``cubestack_chunk_executor.py``
    (Thresholding) und ``cubestack_phase_metrics.py`` (grip_closed) genutzt.
  * ``data_diff_report.md``: Kennzahlen, Top-10-Unterschiede und Plots.
  * ``*.png``: Schließgrad-Verläufe um den Greifmoment, Gelenk-Histogramme, Bild-Vergleich.

    python cubestack_data_diff.py --dataset <DATA_ROOT>/lerobot_cubestack_groot_cotrain_handcmd_30hz \
        --out eval_results/data_diff
"""

import argparse
import glob
import json
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

# Env-Reihenfolge <-> GR00T-Registry-Reihenfolge (identisch zu eval_cubestack_groot.py)
LEFT_HAND_NEW_FROM_OLD = [5, 6, 3, 4, 0, 1, 2]
RIGHT_HAND_NEW_FROM_OLD = [3, 4, 5, 6, 0, 1, 2]
ENV_TO_GROOT_PERM = list(range(14)) + [14 + i for i in LEFT_HAND_NEW_FROM_OLD] + [21 + i for i in RIGHT_HAND_NEW_FROM_OLD]
GROOT_TO_ENV_PERM = list(np.argsort(ENV_TO_GROOT_PERM))
JOINTS = [
    "L_sh_pitch", "L_sh_roll", "L_sh_yaw", "L_elbow", "L_wr_roll", "L_wr_pitch", "L_wr_yaw",
    "R_sh_pitch", "R_sh_roll", "R_sh_yaw", "R_elbow", "R_wr_roll", "R_wr_pitch", "R_wr_yaw",
    "L_thumb0", "L_thumb1", "L_thumb2", "L_middle0", "L_middle1", "L_index0", "L_index1",
    "R_thumb0", "R_thumb1", "R_thumb2", "R_index0", "R_index1", "R_middle0", "R_middle1",
]
HAND = {"left": slice(14, 21), "right": slice(21, 28)}
SYNTH_PROMPT, REAL_PROMPT = "Pick up the cubes and stack them.", "stack three block"


def load(ds, all_as=None):
    """all_as: alle Episoden unabhaengig vom Prompt dieser Quelle zuordnen ("synth"), z.B. synth_expert_v1."""
    info = json.load(open(os.path.join(ds, "meta/info.json")))
    fps = info["fps"]
    eps = {"synth": [], "real": []}
    for line in open(os.path.join(ds, "meta/episodes.jsonl")):
        ep = json.loads(line)
        src = all_as or ("synth" if SYNTH_PROMPT in ep["tasks"] else "real" if REAL_PROMPT in ep["tasks"] else None)
        if src is None:
            continue
        e = ep["episode_index"]
        f = os.path.join(ds, info["data_path"].format(episode_chunk=e // info["chunks_size"], episode_index=e))
        t = pq.read_table(f)
        s = np.stack(t.column("observation.state").to_numpy(zero_copy_only=False))[:, GROOT_TO_ENV_PERM]
        a = np.stack(t.column("action").to_numpy(zero_copy_only=False))[:, GROOT_TO_ENV_PERM]
        cols = t.column_names
        valid = t.column("annotation.human.validity").to_numpy() if "annotation.human.validity" in cols else None
        eps[src].append({"idx": e, "s": s.astype(np.float64), "a": a.astype(np.float64), "valid": valid})
    return eps, fps, info


def closure(h, p):
    o, g = np.asarray(p["open"]), np.asarray(p["grasp"])
    d = g - o
    return (h - o) @ d / max(d @ d, 1e-9)


def hand_poses_from(eps, fps):
    n0 = max(1, int(0.3 * fps))
    out = {}
    for side, sl in HAND.items():
        opens = np.stack([np.median(e["a"][:n0, sl], axis=0) for e in eps])
        open_pose = np.median(opens, axis=0)
        allc = np.concatenate([e["a"][:, sl] for e in eps])
        d = np.linalg.norm(allc - open_pose, axis=1)
        grasp_pose = np.median(allc[d >= np.quantile(d, 0.85)], axis=0)
        out[side] = {"open": open_pose.tolist(), "grasp": grasp_pose.tolist()}
    return out


def read_frames(path, idxs):
    """Frames per Index; PyAV (dav1d) dekodiert auch die AV1-Videos der Real-Daten, cv2 nicht."""
    want, out = set(idxs), {}
    try:
        import av

        with av.open(path) as c:
            for i, fr in enumerate(c.decode(video=0)):
                if i in want:
                    out[i] = cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR)
                if len(out) == len(want) or i > max(want):
                    break
    except Exception as ex:  # noqa: BLE001
        print(f"  Video nicht lesbar ({path}): {ex}")
    return [out.get(i) for i in idxs]


def events(e, poses, fps, side, v_th=0.05):
    """Ereignis-Segmentierung (Schritt 0.1) aus Command-Schliessgrad und Arm-Geschwindigkeit.

    motion_start: erste Arm-Geschwindigkeit (Norm, rad/s) > v_th; grasp: erster Schliessgrad > 0,5;
    arrival: Minimum der Arm-Geschwindigkeit dieser Seite in den 1,5 s vor grasp; release: erster
    Schliessgrad < 0,5 nach grasp. Zeiten in s, NaN = nicht gefunden."""
    c = closure(e["a"][:, HAND[side]], poses[side])
    arm = slice(0, 7) if side == "left" else slice(7, 14)
    v = np.r_[0.0, np.linalg.norm(np.diff(e["s"][:, arm], axis=0), axis=1) * fps]
    vall = np.r_[0.0, np.linalg.norm(np.diff(e["s"][:, :14], axis=0), axis=1) * fps]
    out = {"motion_start": np.nan, "arrival": np.nan, "grasp": np.nan, "release": np.nan}
    ms = np.where(vall > v_th)[0]
    if len(ms):
        out["motion_start"] = ms[0] / fps
    g = np.where(c > 0.5)[0]
    if len(g):
        g0 = int(g[0])
        out["grasp"] = g0 / fps
        lo = max(0, g0 - int(1.5 * fps))
        if g0 > lo:
            out["arrival"] = (lo + int(np.argmin(v[lo:g0]))) / fps
        r = np.where(c[g0:] < 0.5)[0]
        if len(r):
            out["release"] = (g0 + int(r[0])) / fps
    return out


def w1(x, y):
    """1-D-Wasserstein-Distanz über Quantile."""
    q = np.linspace(0, 1, 201)
    return float(np.mean(np.abs(np.quantile(x, q) - np.quantile(y, q))))


def grip_events(e, poses, fps, side):
    c = closure(e["a"][:, HAND[side]], poses[side])
    cross = np.where((c[1:] > 0.5) & (c[:-1] <= 0.5))[0]
    ev = []
    for k in cross:
        lo = k
        while lo > 0 and c[lo] > 0.1:
            lo -= 1
        hi = k
        while hi < len(c) - 1 and c[hi] < 0.9:
            hi += 1
        ev.append({"t": int(k + 1), "close_time_s": (hi - lo) / fps if c[hi] >= 0.9 else np.nan})
    return c, ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--synth_dataset", default=None,
                    help="Synth-Episoden aus diesem Datensatz (alle Episoden, z.B. synth_expert_v1) statt aus --dataset; "
                         "Real-Episoden weiter aus --dataset (gleicher Takt noetig)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    eps, fps, info = load(args.dataset)
    if args.synth_dataset:
        eps_s, fps_s, _ = load(args.synth_dataset, all_as="synth")
        assert abs(fps_s - fps) < 1e-6, f"Takt {fps_s} != {fps}"
        eps["synth"] = eps_s["synth"]
    R, S = eps["real"], eps["synth"]
    print(f"real {len(R)} / synth {len(S)} Episoden, {fps} Hz")

    poses = hand_poses_from(R, fps)
    # Real-Greifvorlage (Schritt 3, 2b): mittleres Real-Kommando bei Schliessgrad 0,85..0,95
    for side, sl in HAND.items():
        A = np.concatenate([e["a"][:, sl] for e in R])
        c = closure(A, poses[side])
        sel = (c > 0.85) & (c < 0.95)
        poses[side]["template"] = A[sel].mean(0).tolist()
        poses[side]["template_n_frames"] = int(sel.sum())
    json.dump({**poses, "source": os.path.abspath(args.dataset), "joint_order": "env (DEX3_ARM_HAND_JOINT_NAMES_ORDERED), 14:21 links, 21:28 rechts",
               "method": "open = Median erste 0,3 s der Real-Commands; grasp = Median der 15 % Frames am weitesten von open; "
               "template = Mittel der Real-Commands mit Schliessgrad 0,85..0,95"},
              open(os.path.join(args.out, "hand_poses.json"), "w"), indent=1)

    rows, metrics = [], {}
    # --- Hand / Griff
    for side in HAND:
        for name, E in (("real", R), ("synth", S)):
            gaps, frac, closed_lvl, ctimes, n_ev = [], [], [], [], 0
            for e in E:
                c, ev = grip_events(e, poses, fps, side)
                n_ev += len(ev)
                ctimes += [x["close_time_s"] for x in ev]
                closed = c[:-1] > 0.5
                g = np.abs(e["a"][:-1, HAND[side]] - e["s"][1:, HAND[side]]).max(axis=1)
                if closed.any():
                    gaps.append(g[closed])
                    closed_lvl.append(np.median(c[:-1][closed]))
                frac.append((g > 0.1).mean())
            gaps = np.concatenate(gaps) if gaps else np.array([np.nan])
            metrics[(side, name)] = {
                "grip_events_per_episode": n_ev / max(len(E), 1),
                "gap_closed_mean_rad": float(np.nanmean(gaps)), "gap_closed_p90_rad": float(np.nanpercentile(gaps, 90)),
                "frac_frames_gap_gt_0.1": float(np.mean(frac)),
                "closure_level_closed": float(np.nanmedian(closed_lvl)) if closed_lvl else np.nan,
                "close_time_s_median": float(np.nanmedian(ctimes)) if ctimes else np.nan,
            }
    # --- Arm / Bewegung
    for name, E in (("real", R), ("synth", S)):
        lens = [len(e["s"]) / fps for e in E]
        vel = [np.sqrt((np.diff(e["s"][:, :14], axis=0) * fps) ** 2).mean() for e in E]
        jerk = [np.sqrt(((np.diff(e["s"][:, :14], n=3, axis=0) * fps**3) ** 2).mean()) for e in E]
        start = np.stack([e["s"][0, :14] for e in E])
        metrics[("arm", name)] = {"episode_len_s_median": float(np.median(lens)), "arm_vel_mean_abs": float(np.mean(vel)),
                                  "arm_jerk_rms_median": float(np.median(jerk)), "start_pose_norm_mean": float(np.linalg.norm(start, axis=1).mean())}
    # --- Ereignisse / Phasendauern (0.1)
    ev_rows = {}
    for name, E in (("real", R), ("synth", S)):
        for side in HAND:
            evs = [events(e, poses, fps, side) for e in E]
            k = lambda key: np.array([x[key] for x in evs], dtype=float)  # noqa: E731
            ev_rows[(name, side)] = {
                "n": len(evs), "grasp_found": float(np.mean(~np.isnan(k("grasp")))),
                "motion_start_s": float(np.nanmedian(k("motion_start"))) if np.any(~np.isnan(k("motion_start"))) else np.nan,
                "first_grasp_s": float(np.nanmedian(k("grasp"))) if np.any(~np.isnan(k("grasp"))) else np.nan,
                "arrival_to_grasp_s": float(np.nanmedian(k("grasp") - k("arrival"))) if np.any(~np.isnan(k("arrival"))) else np.nan,
                "hold_s": float(np.nanmedian(k("release") - k("grasp"))) if np.any(~np.isnan(k("release"))) else np.nan,
            }
    # --- Normierung (0.4): Trainings-Stats vs. Real/Synth
    stats_rows = []
    sp = os.path.join(args.dataset, "meta/stats.json")
    if os.path.exists(sp):
        st = json.load(open(sp))
        for key, col, rv, sv in (("state", "observation.state", None, None), ("action", "action", None, None)):
            if col not in st:
                continue
            smin = np.asarray(st[col]["min"])[GROOT_TO_ENV_PERM]
            smax = np.asarray(st[col]["max"])[GROOT_TO_ENV_PERM]
            Rv = np.concatenate([e["s" if key == "state" else "a"] for e in R])
            Sv = np.concatenate([e["s" if key == "state" else "a"] for e in S])
            for d in range(28):
                rmin, rmax = Rv[:, d].min(), Rv[:, d].max()
                out = float(((Sv[:, d] < rmin) | (Sv[:, d] > rmax)).mean())
                stats_rows.append({"dim": JOINTS[d], "key": key, "stats_min": float(smin[d]), "stats_max": float(smax[d]),
                                   "real_min": float(rmin), "real_max": float(rmax), "synth_min": float(Sv[:, d].min()),
                                   "synth_max": float(Sv[:, d].max()), "synth_outside_real_minmax": out})
        stats_rows.sort(key=lambda r: -r["synth_outside_real_minmax"])
    start_gap = float(np.abs(np.stack([e["s"][0, :14] for e in R]).mean(0) - np.stack([e["s"][0, :14] for e in S]).mean(0)).max())

    # --- Verteilungen pro Dimension, Ranking
    def cat(E, key):
        return np.concatenate([e[key] for e in E])
    rs, ss, ra, sa = cat(R, "s"), cat(S, "s"), cat(R, "a"), cat(S, "a")
    for d in range(28):
        for key, rv, sv in (("state", rs[:, d], ss[:, d]), ("action", ra[:, d], sa[:, d])):
            std = rv.std() + 1e-6
            q01, q99 = np.quantile(rv, [0.01, 0.99])
            out_frac = float(((sv < q01) | (sv > q99)).mean())
            rows.append({"dim": JOINTS[d], "key": key, "w1_norm": w1(rv, sv) / std, "synth_outside_real_q01_q99": out_frac,
                         "real_mean": float(rv.mean()), "synth_mean": float(sv.mean()), "real_std": float(std), "synth_std": float(sv.std())})
    rows.sort(key=lambda r: -r["w1_norm"])

    # --- Plots: Schließgrad um den Greifmoment
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    win = int(1.0 * fps), int(2.0 * fps)
    for ax, side in zip(axes, HAND):
        for name, E, col in (("real", R, "tab:blue"), ("synth", S, "tab:orange")):
            curves = []
            for e in E:
                c, ev = grip_events(e, poses, fps, side)
                for x in ev[:1]:
                    lo, hi = x["t"] - win[0], x["t"] + win[1]
                    if lo >= 0 and hi <= len(c):
                        curves.append(c[lo:hi])
            if curves:
                C = np.stack(curves)
                t = (np.arange(C.shape[1]) - win[0]) / fps
                ax.plot(t, C.mean(0), color=col, label=f"{name} (n={len(C)})")
                ax.fill_between(t, C.mean(0) - C.std(0), C.mean(0) + C.std(0), color=col, alpha=0.2)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_title(f"{side} hand: Schließgrad des Commands um den ersten Griff")
        ax.set_xlabel("t relativ zum Schließen (s)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "closure_aligned.png"), dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(4, 7, figsize=(22, 11))
    for d, ax in zip(range(28), axes.ravel()):
        ax.hist(ra[:, d], bins=50, alpha=0.5, density=True, label="real")
        ax.hist(sa[:, d], bins=50, alpha=0.5, density=True, label="synth")
        ax.set_title(JOINTS[d], fontsize=9)
    axes[0, 0].legend()
    fig.suptitle("Action-Verteilung je Gelenk (Env-Reihenfolge): real vs. synth")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "action_histograms.png"), dpi=80)
    plt.close(fig)

    # --- PCA der Hand-Commands
    pca = {}
    for side, sl in HAND.items():
        X = ra[:, sl] - ra[:, sl].mean(0)
        _, sv_, vt = np.linalg.svd(X, full_matrices=False)
        Y = sa[:, sl] - ra[:, sl].mean(0)
        var_real = (sv_**2) / (sv_**2).sum()
        proj = Y @ vt.T
        var_synth = proj.var(0) / max(Y.var(0).sum(), 1e-9)
        Xs = sa[:, sl] - sa[:, sl].mean(0)
        _, _, vts = np.linalg.svd(Xs, full_matrices=False)
        pca[side] = {"real_pc_var": var_real[:3].round(3).tolist(), "synth_var_on_real_pcs": var_synth[:3].round(3).tolist(),
                     "cos_pc1_real_synth": float(abs(vt[0] @ vts[0]))}

    # --- Bilder: erster Frame + Greif-Frame
    vk = "observation.images.cam_left_high"
    tiles = []
    for name, E in (("real", R[:2]), ("synth", S[:2])):
        for e in E:
            c, ev = grip_events(e, poses, fps, "right")
            tg = ev[0]["t"] if ev else len(e["s"]) // 2
            vp = os.path.join(args.dataset, info["video_path"].format(episode_chunk=e["idx"] // info["chunks_size"], video_key=vk, episode_index=e["idx"]))
            fr = []
            ims = read_frames(vp, [0, tg])
            for ti, im in zip((0, tg), ims):
                shape = f"{im.shape[1]}x{im.shape[0]}" if im is not None else "?"
                im = cv2.resize(im if im is not None else np.zeros((480, 640, 3), np.uint8), (320, 240))
                cv2.putText(im, f"{name} ep{e['idx']} t={ti / fps:.1f}s {shape}", (5, 230), 0, 0.5, (0, 255, 255), 1)
                fr.append(im)
            tiles.append(np.hstack(fr))
    cv2.imwrite(os.path.join(args.out, "images_first_grasp.png"), np.vstack(tiles))

    # --- Validity, Prompts
    validity = {name: sorted({str(v) for e in E if e["valid"] is not None for v in np.unique(e["valid"])}) for name, E in (("real", R), ("synth", S))}
    tasks = [json.loads(l) for l in open(os.path.join(args.dataset, "meta/tasks.jsonl"))]

    # --- Report
    L = [f"# Real vs. Synth: Datenvergleich (Schritt 0)\n", f"Datensatz: `{args.dataset}` ({fps} Hz), real {len(R)} / synth {len(S)} Episoden.\n",
         "Gelenke in Env-Reihenfolge. Hand-Schließgrad: Projektion zwischen Offen- und Greifpose aus den Real-Commands (`hand_poses.json`).\n",
         "## Hand / Griff\n", "| Hand | Quelle | Griffe/Episode | Gap im Griff Ø (rad) | Gap p90 | Frames mit Gap > 0,1 | Schließgrad im Griff | Schließzeit 10→90 % (s) |", "|---|---|---|---|---|---|---|---|"]
    for side in HAND:
        for name in ("real", "synth"):
            m = metrics[(side, name)]
            L.append(f"| {side} | {name} | {m['grip_events_per_episode']:.1f} | {m['gap_closed_mean_rad']:.3f} | {m['gap_closed_p90_rad']:.3f} | {m['frac_frames_gap_gt_0.1']:.1%} | {m['closure_level_closed']:.2f} | {m['close_time_s_median']:.2f} |")
    L += ["", "![Schließgrad](closure_aligned.png)", "", "PCA der Hand-Commands (Varianzanteile der ersten 3 Real-Komponenten; wie viel Synth-Varianz auf diesen Achsen liegt; |cos| der ersten Komponenten):", ""]
    for side, p in pca.items():
        L.append(f"- {side}: real {p['real_pc_var']}, synth auf Real-PCs {p['synth_var_on_real_pcs']}, cos(PC1) = {p['cos_pc1_real_synth']:.2f}")
    L += ["", "## Arm / Bewegung\n", "| Quelle | Episodenlänge (Median, s) | Ø |Arm-Geschw.| (rad/s) | Arm-Jerk RMS (Median) | Norm Startpose |", "|---|---|---|---|---|"]
    for name in ("real", "synth"):
        m = metrics[("arm", name)]
        L.append(f"| {name} | {m['episode_len_s_median']:.1f} | {m['arm_vel_mean_abs']:.3f} | {m['arm_jerk_rms_median']:.0f} | {m['start_pose_norm_mean']:.2f} |")
    L += ["", "## Ereignisse (Median, s; aus Command-Schließgrad und Arm-Geschwindigkeit)\n",
          "| Quelle | Hand | Episoden mit Griff | Bewegungsbeginn | erster Griff | Ankunft → Griff | Haltedauer |", "|---|---|---|---|---|---|---|"]
    for (name, side), m in ev_rows.items():
        L.append(f"| {name} | {side} | {m['grasp_found']:.0%} | {m['motion_start_s']:.2f} | {m['first_grasp_s']:.2f} | {m['arrival_to_grasp_s']:.2f} | {m['hold_s']:.2f} |")
    L += [f"\nMax. Unterschied der mittleren Arm-Startpose real vs. synth: {start_gap:.2f} rad.\n", "## Top-10-Unterschiede (Wasserstein-1, normiert auf Real-Std)\n",
          "| # | Gelenk | State/Action | W1/std | Synth außerhalb Real-q01..q99 | Real Ø ± std | Synth Ø ± std |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows[:10]):
        L.append(f"| {i + 1} | {r['dim']} | {r['key']} | {r['w1_norm']:.2f} | {r['synth_outside_real_q01_q99']:.0%} | {r['real_mean']:.2f} ± {r['real_std']:.2f} | {r['synth_mean']:.2f} ± {r['synth_std']:.2f} |")
    if stats_rows:
        L += ["", "## Normierung: Synth außerhalb des Real-Wertebereichs (Top 8)\n",
              "Trainings-Stats = `meta/stats.json` des Datensatzes (gemeinsam für real + synth).\n",
              "| Gelenk | State/Action | Synth außerhalb Real-min..max | Real min..max | Synth min..max | Stats min..max |", "|---|---|---|---|---|---|"]
        for r in stats_rows[:8]:
            L.append(f"| {r['dim']} | {r['key']} | {r['synth_outside_real_minmax']:.0%} | {r['real_min']:.2f}..{r['real_max']:.2f} | {r['synth_min']:.2f}..{r['synth_max']:.2f} | {r['stats_min']:.2f}..{r['stats_max']:.2f} |")
    L += ["", "![Histogramme](action_histograms.png)", "", "## Bilder und Prompts\n", "![Erster Frame und Greif-Frame](images_first_grasp.png)", "",
          f"Prompts im Datensatz: {[t['task'] for t in tasks]}", "", f"`annotation.human.validity`-Werte: {validity}", ""]
    open(os.path.join(args.out, "data_diff_report.md"), "w").write("\n".join(L))
    json.dump({"metrics": {f"{k[0]}/{k[1]}": v for k, v in metrics.items()}, "pca": pca, "ranking": rows, "validity": validity,
               "events": {f"{k[0]}/{k[1]}": v for k, v in ev_rows.items()}, "stats_ranges": stats_rows},
              open(os.path.join(args.out, "data_diff.json"), "w"), indent=1, default=float)
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
