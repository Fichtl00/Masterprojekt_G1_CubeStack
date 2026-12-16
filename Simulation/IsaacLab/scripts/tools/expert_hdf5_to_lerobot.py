# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Experten-Aufnahme (HDF5 aus cubestack_scripted_expert.py --hdf5_out) direkt in einen GR00T-LeRobot-v2-Datensatz.

Kombiniert rerender_cameras_hdf5.py (State-Replay: aufgezeichneten Szenenzustand setzen, nur rendern,
keine Physik) und convert_hdf5_to_Lerobot.py (Parquet + Meta, gleiches Schema), schreibt die Kamerabilder
aber direkt als MP4 statt als float32-HDF5 (4 Episoden waren dort 2,4 GB). Episoden werden fortlaufend
angehaengt; bereits vorhandene Episoden (Parquet + alle Videos) werden uebersprungen, ein Abbruch kann
also mit demselben Aufruf fortgesetzt werden.

Zuordnung wie im Re-Render: Frame t zeigt den Zustand vor Action t (t = 0: initial_state, sonst states[t-1]).
state = obs/robot_joint_pos, action = actions (Experten-Kommando, auch fuer die Haende). Die HDF5 liegt in
Env-Reihenfolge (DEX3_ARM_HAND_JOINT_NAMES_ORDERED); geschrieben wird in GR00T-Reihenfolge
(env[ENV_TO_GROOT_PERM], Haende umsortiert) wie die Real-Daten. stats.json wird hier nicht erzeugt.

    ./isaaclab.sh -p scripts/tools/expert_hdf5_to_lerobot.py --input_files a.hdf5 b.hdf5 \\
        --output_dir datasets/synth_expert_v1 --enable_pinocchio --enable_cameras --headless
"""

import argparse
import json
import os
import sys

sys.stdout.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2")
parser.add_argument("--input_files", nargs="+", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--language_instruction", default="Pick up the cubes and stack them.")
parser.add_argument("--static_assets", nargs="*", default=["table", "stack_band"])
parser.add_argument("--renders_per_step", type=int, default=2, help="wie rerender_cameras_hdf5.py")
parser.add_argument("--max_episodes", type=int, default=None)
parser.add_argument("--enable_pinocchio", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401
simulation_app = AppLauncher(args_cli).app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.locomanipulation.pick_place  # noqa: F401,E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

CAMERAS = ["cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist"]
# Datensatz-Reihenfolge = GR00T-Registry-Reihenfolge (wie Real-Daten und eval_cubestack_groot.py):
# Arme identisch, Haende umsortiert (idx, idx, mid, mid, thumb, thumb, thumb). groot = env[ENV_TO_GROOT_PERM].
LEFT_HAND_NEW_FROM_OLD = [5, 6, 3, 4, 0, 1, 2]
RIGHT_HAND_NEW_FROM_OLD = [3, 4, 5, 6, 0, 1, 2]
ENV_TO_GROOT_PERM = list(range(14)) + [14 + i for i in LEFT_HAND_NEW_FROM_OLD] + [21 + i for i in RIGHT_HAND_NEW_FROM_OLD]
RANGES = {"left_arm": {"start": 0, "end": 7}, "right_arm": {"start": 7, "end": 14},
          "left_hand": {"start": 14, "end": 21}, "right_hand": {"start": 21, "end": 28}}


def nested(group, static):
    out = {}
    for at in group:
        out[at] = {nm: {k: np.asarray(group[at][nm][k]) for k in group[at][nm]}
                   for nm in group[at] if nm not in static}
    return out


def write_meta(out_dir, episodes_meta, fps):
    meta = os.path.join(out_dir, "meta")
    with open(os.path.join(meta, "episodes.jsonl"), "w") as f:
        for e in episodes_meta:
            f.write(json.dumps({k: e[k] for k in ("episode_index", "tasks", "length")}) + "\n")
    with open(os.path.join(meta, "tasks.jsonl"), "w") as f:
        f.write(json.dumps({"task_index": 0, "task": args_cli.language_instruction}) + "\n")
        f.write(json.dumps({"task_index": 1, "task": "valid"}) + "\n")
    modality = {"state": RANGES, "action": RANGES,
                "video": {c: {"original_key": f"observation.images.{c}"} for c in CAMERAS},
                "annotation": {"human.action.task_description": {}, "human.validity": {}}}
    json.dump(modality, open(os.path.join(meta, "modality.json"), "w"), indent=2)
    total = sum(e["length"] for e in episodes_meta)
    info = {
        "codebase_version": "v2.0", "robot_type": "unitree_g1", "total_episodes": len(episodes_meta),
        "total_frames": total, "total_tasks": 1, "total_chunks": 1, "chunks_size": 1000, "fps": fps,
        "splits": {"train": f"0:{len(episodes_meta)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [28], "names": list(RANGES)},
            "action": {"dtype": "float32", "shape": [28], "names": list(RANGES)},
            **{f"observation.images.{c}": {"dtype": "video", "shape": [3, 480, 640],
                                          "names": ["channel", "height", "width"],
                                          "video_info": {"video.fps": fps, "video.codec": "mp4v"}}
               for c in CAMERAS},
        },
    }
    json.dump(info, open(os.path.join(meta, "info.json"), "w"), indent=2)
    json.dump(episodes_meta, open(os.path.join(meta, "expert_source.json"), "w"), indent=1)


def main():
    out = args_cli.output_dir
    os.makedirs(os.path.join(out, "meta"), exist_ok=True)
    os.makedirs(os.path.join(out, "data", "chunk-000"), exist_ok=True)
    for c in CAMERAS:
        os.makedirs(os.path.join(out, "videos", "chunk-000", f"observation.images.{c}"), exist_ok=True)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.terminations = None
    env_cfg.recorders = None
    for key in CAMERAS:
        getattr(env_cfg.scene, key).update_period = 0.0
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()
    scene, sim = env.scene, env.sim
    fps = round(1.0 / env.step_dt, 3)
    dt = sim.get_physics_dt()
    base_state = scene.get_state(is_relative=True)

    src_meta = os.path.join(out, "meta", "expert_source.json")
    episodes_meta = json.load(open(src_meta)) if os.path.exists(src_meta) else []
    done_src = {(e["source_file"], e["source_demo"]) for e in episodes_meta}
    ep_idx = len(episodes_meta)
    frame_index = sum(e["length"] for e in episodes_meta)
    for path in args_cli.input_files:
        with h5py.File(path, "r") as f:
            src_fps = float(f["data"].attrs.get("env_fps", fps))
            if abs(src_fps - fps) > 1e-3:
                raise ValueError(f"{path}: Aufnahme {src_fps} Hz, Env {fps} Hz")
            for demo in sorted(f["data"], key=lambda k: int(k.split("_")[1])):
                if args_cli.max_episodes is not None and ep_idx >= args_cli.max_episodes:
                    break
                if (os.path.abspath(path), demo) in done_src:
                    continue
                g = f["data"][demo]
                if not bool(g.attrs.get("success", True)):
                    continue
                actions = np.asarray(g["actions"], dtype=np.float32)[:, ENV_TO_GROOT_PERM]
                states_q = np.asarray(g["obs/robot_joint_pos"], dtype=np.float32)[:, ENV_TO_GROOT_PERM]
                T = len(actions)
                init, sts = nested(g["initial_state"], args_cli.static_assets), nested(g["states"], args_cli.static_assets)
                writers = {}
                with torch.inference_mode():
                    for t in range(T):
                        src, i = (init, 0) if t == 0 else (sts, t - 1)
                        state = {at: dict(assets) for at, assets in base_state.items()}
                        for at, assets in src.items():
                            for nm, vals in assets.items():
                                state[at][nm] = {k: torch.from_numpy(v[i:i + 1]).to(env.device) for k, v in vals.items()}
                        scene.reset_to(state, env_ids=None, is_relative=True)
                        sim.forward()
                        for _ in range(args_cli.renders_per_step):
                            sim.render()
                        scene.update(dt)
                        for c in CAMERAS:
                            rgb = scene[c].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
                            if c not in writers:
                                vp = os.path.join(out, "videos", "chunk-000", f"observation.images.{c}",
                                                  f"episode_{ep_idx:06d}.mp4")
                                writers[c] = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                             (rgb.shape[1], rgb.shape[0]))
                            writers[c].write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                for w in writers.values():
                    w.release()
                rows = [{"observation.state": states_q[t].tolist(), "action": actions[t].tolist(),
                         "timestamp": t / fps, "annotation.human.action.task_description": 0, "task_index": 0,
                         "annotation.human.validity": 1, "episode_index": ep_idx, "index": frame_index + t,
                         "next.reward": 0.0, "next.done": t == T - 1} for t in range(T)]
                pd.DataFrame(rows).to_parquet(os.path.join(out, "data", "chunk-000", f"episode_{ep_idx:06d}.parquet"),
                                              index=False)
                episodes_meta.append({"episode_index": ep_idx, "tasks": [args_cli.language_instruction], "length": T,
                                      "source_file": os.path.abspath(path), "source_demo": demo,
                                      **{k: (v.item() if hasattr(v, "item") else v) for k, v in g.attrs.items()}})
                write_meta(out, episodes_meta, fps)  # nach jeder Episode: Abbruch-fest
                print(f"[to_lerobot] episode {ep_idx}: {path}:{demo}, {T} frames", flush=True)
                ep_idx += 1
                frame_index += T
    write_meta(out, episodes_meta, fps)
    print(f"[to_lerobot] done: {len(episodes_meta)} Episoden, {frame_index} Frames -> {out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
