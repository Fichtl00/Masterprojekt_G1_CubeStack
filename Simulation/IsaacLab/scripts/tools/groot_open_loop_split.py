"""Open-Loop-Check eines GR00T-CubeStack-Checkpoints, getrennt nach Real/Synth und Arm/Hand
(SFT-Plan v3, Schritt 0.5 / 2 und Open-Loop-Gate von Schritt 5).

Laeuft in der GR00T-uv-Umgebung (nicht im Isaac-Container), nutzt dieselbe Vorhersage-Schleife wie
``gr00t/eval/open_loop_eval.py``: alle ``action_horizon`` Schritte ein Chunk aus dem echten
Beobachtungsverlauf, Chunks aneinandergehaengt.

Kennzahlen pro Trajektorie (Aktionen in Env-Reihenfolge, Schliessgrad aus ``hand_poses.json``):

* MSE Arme / Haende
* Streuung: RMS der Schritt-zu-Schritt-Aenderung der Hand-Vorhersage minus der des Labels
  (rad pro Policy-Schritt). Misst das "±0,3 rad"-Zittern.
* Greif-Timing: erster Schritt mit Schliessgrad > 0,5 in Vorhersage vs. Label (s). Gate: ±0,3 s.

    cd <GROOT_ROOT>
    .venv/bin/python <mp>/Simulation/IsaacLab/scripts/tools/groot_open_loop_split.py \
        --model-path <ckpt> --dataset-path <lerobot> --traj-ids 0 5 16 30 50 --out <dir> \
        --hand-poses <mp>/eval_results/data_diff/hand_poses.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from copy import deepcopy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LEFT_HAND_NEW_FROM_OLD = [5, 6, 3, 4, 0, 1, 2]
RIGHT_HAND_NEW_FROM_OLD = [3, 4, 5, 6, 0, 1, 2]
ENV_TO_GROOT_PERM = list(range(14)) + [14 + i for i in LEFT_HAND_NEW_FROM_OLD] + [21 + i for i in RIGHT_HAND_NEW_FROM_OLD]
GROOT_TO_ENV_PERM = list(np.argsort(ENV_TO_GROOT_PERM))
HAND = {"left": slice(14, 21), "right": slice(21, 28)}


def closure(h, p):
    o, g = np.asarray(p["open"]), np.asarray(p["grasp"])
    d = g - o
    return (h - o) @ d / max(d @ d, 1e-9)


def predict(policy, loader, traj_id, embodiment_tag, steps, horizon):
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.eval.open_loop_eval import parse_action_gr00t, parse_observation_gr00t

    traj = loader[traj_id]
    n = min(steps, len(traj))
    action_keys = loader.modality_configs["action"].modality_keys
    mc = deepcopy(loader.modality_configs)
    mc.pop("action")
    preds = []
    for t0 in range(0, n, horizon):
        dp = extract_step_data(traj, t0, mc, embodiment_tag)
        obs = {f"state.{k}": v for k, v in dp.states.items()}
        obs.update({f"video.{k}": np.array(v) for k, v in dp.images.items()})
        for lk in loader.modality_configs["language"].modality_keys:
            obs[lk] = dp.text
        chunk, _ = policy.get_action(parse_observation_gr00t(obs, loader.modality_configs))
        chunk = parse_action_gr00t(chunk)
        for j in range(horizon):
            preds.append(np.concatenate([np.atleast_1d(np.atleast_1d(chunk[f"action.{k}"])[j]) for k in action_keys]))
    gt = np.concatenate([np.vstack(traj[f"action.{k}"]) for k in action_keys], axis=-1)[:n]
    pred = np.asarray(preds)[:n]
    return gt[:, GROOT_TO_ENV_PERM], pred[:, GROOT_TO_ENV_PERM], dp.text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--dataset-path", required=True)
    ap.add_argument("--traj-ids", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hand-poses", required=True)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--action-horizon", type=int, default=16)
    ap.add_argument("--embodiment-tag", default="new_embodiment")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    import torch
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    tag = EmbodimentTag.resolve(args.embodiment_tag)
    policy = Gr00tPolicy(embodiment_tag=tag, model_path=args.model_path, device="cuda" if torch.cuda.is_available() else "cpu")
    loader = LeRobotEpisodeLoader(dataset_path=args.dataset_path, modality_configs=policy.get_modality_config(),
                                  video_backend="torchcodec", video_backend_kwargs=None)
    poses = json.load(open(args.hand_poses))
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for tid in args.traj_ids:
        gt, pred, text = predict(policy, loader, tid, tag, args.steps, args.action_horizon)
        src = "real" if "stack three block" in str(text) else "synth"
        r = {"traj": tid, "source": src, "steps": len(gt),
             "mse_arm": float(((gt[:, :14] - pred[:, :14]) ** 2).mean()),
             "mse_hand": float(((gt[:, 14:] - pred[:, 14:]) ** 2).mean())}
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
        for ax, (side, sl) in zip(axes, HAND.items()):
            cg, cp = closure(gt[:, sl], poses[side]), closure(pred[:, sl], poses[side])
            jit = np.sqrt((np.diff(pred[:, sl], axis=0) ** 2).mean()) - np.sqrt((np.diff(gt[:, sl], axis=0) ** 2).mean())
            r[f"{side}_hand_jitter_excess_rad"] = float(jit)
            r[f"{side}_closure_pred_std_resid"] = float(np.std(cp - cg))
            g_gt, g_pr = np.where(cg > 0.5)[0], np.where(cp > 0.5)[0]
            r[f"{side}_grasp_t_gt_s"] = float(g_gt[0] / args.fps) if len(g_gt) else None
            r[f"{side}_grasp_t_pred_s"] = float(g_pr[0] / args.fps) if len(g_pr) else None
            if len(g_gt) and len(g_pr):
                r[f"{side}_grasp_timing_err_s"] = float((g_pr[0] - g_gt[0]) / args.fps)
            t = np.arange(len(cg)) / args.fps
            ax.plot(t, cg, label="Label (Kommando)")
            ax.plot(t, cp, label="Vorhersage", alpha=0.8)
            for k in range(0, len(cg), args.action_horizon):
                ax.axvline(k / args.fps, color="0.85", lw=0.5, zorder=0)
            ax.set_title(f"traj {tid} ({src}) {side}: Schliessgrad")
            ax.set_xlabel("t (s)")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"traj_{tid:03d}_closure.png"), dpi=90)
        plt.close(fig)
        np.savez_compressed(os.path.join(args.out, f"traj_{tid:03d}.npz"), gt=gt, pred=pred)
        rows.append(r)
        print(json.dumps(r), flush=True)
    agg = {}
    for src in ("real", "synth"):
        R = [r for r in rows if r["source"] == src]
        if R:
            agg[src] = {k: float(np.mean([r[k] for r in R])) for k in ("mse_arm", "mse_hand", "left_hand_jitter_excess_rad", "right_hand_jitter_excess_rad")}
            agg[src]["n"] = len(R)
    json.dump({"model": args.model_path, "dataset": args.dataset_path, "action_horizon": args.action_horizon,
               "per_traj": rows, "aggregate": agg}, open(os.path.join(args.out, "open_loop.json"), "w"), indent=1)
    print("AGG", json.dumps(agg))


if __name__ == "__main__":
    main()
