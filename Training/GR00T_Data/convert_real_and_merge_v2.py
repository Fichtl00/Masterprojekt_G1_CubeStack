"""Merge der echten unitreerobotics/G1_Dex3_BlockStacking_Dataset-Episoden (Hand-Gelenke in die
GR00T-LEAPP-unitree_g1-Konvention umsortiert) mit den eigenen Synth-Episoden zu
lerobot_cubestack_groot_cotrain (Basis der Modelle cotrain-abs/-rel). Aufruf: DATA_ROOT=<DATA_ROOT> python convert_real_and_merge_v2.py

Fast version: lerobot materializes per-episode mp4 files locally
(videos/chunk-000/observation.images.<cam>/episode_XXXXXX.mp4) -- identical path
pattern to our own converter's output. State/action come straight from the
arrow-backed hf_dataset table (no video decode needed at all). Just copy the
video files directly and remap+write state/action.
"""

import json
import os
import shutil

import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset

NUM_REAL_EPISODES = 50
DATA_ROOT = os.environ.get("DATA_ROOT", "./Datasets")  # Ablage der LeRobot-Datensaetze
SYNTH_SRC = os.path.join(DATA_ROOT, "lerobot_cubestack_groot_abs")
OUT_DIR = os.path.join(DATA_ROOT, "lerobot_cubestack_groot_cotrain")
CAMERAS = ["cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist"]

LEFT_HAND_NEW_FROM_OLD = [5, 6, 3, 4, 0, 1, 2]
RIGHT_HAND_NEW_FROM_OLD = [3, 4, 5, 6, 0, 1, 2]
ENV_TO_GROOT_PERM = (
    list(range(14)) + [14 + i for i in LEFT_HAND_NEW_FROM_OLD] + [21 + i for i in RIGHT_HAND_NEW_FROM_OLD]
)

REAL_FPS = 30


def main():
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    shutil.copytree(SYNTH_SRC, OUT_DIR)

    with open(os.path.join(OUT_DIR, "meta", "info.json")) as f:
        info = json.load(f)
    with open(os.path.join(OUT_DIR, "meta", "episodes.jsonl")) as f:
        episodes_meta = [json.loads(line) for line in f]
    with open(os.path.join(OUT_DIR, "meta", "tasks.jsonl")) as f:
        tasks_meta = [json.loads(line) for line in f]

    next_episode_index = info["total_episodes"]
    global_frame_index = info["total_frames"]
    real_task_index = max(t["task_index"] for t in tasks_meta) + 1
    tasks_meta.append({"task_index": real_task_index, "task": "stack three block"})

    print(f"Loading {NUM_REAL_EPISODES} real episodes metadata from HF...")
    ds = LeRobotDataset(
        "unitreerobotics/G1_Dex3_BlockStacking_Dataset",
        episodes=list(range(NUM_REAL_EPISODES)),
    )
    print(f"Loaded. Total frames across {NUM_REAL_EPISODES} episodes: {len(ds)}")

    hf = ds.hf_dataset
    ep_idx_arr = np.array(hf["episode_index"])
    state_arr = np.stack([np.asarray(x) for x in hf["observation.state"]])
    action_arr = np.stack([np.asarray(x) for x in hf["action"]])

    for real_ep_idx in range(NUM_REAL_EPISODES):
        mask = ep_idx_arr == real_ep_idx
        states = state_arr[mask].astype(np.float32)
        actions = action_arr[mask].astype(np.float32)
        T = states.shape[0]

        states = states[:, ENV_TO_GROOT_PERM]
        actions = actions[:, ENV_TO_GROOT_PERM]

        out_ep_idx = next_episode_index
        for cam in CAMERAS:
            src_video = ds.root / ds.meta.get_video_file_path(real_ep_idx, f"observation.images.{cam}")
            dst_video = os.path.join(
                OUT_DIR, "videos", "chunk-000", f"observation.images.{cam}", f"episode_{out_ep_idx:06d}.mp4"
            )
            os.makedirs(os.path.dirname(dst_video), exist_ok=True)
            shutil.copyfile(src_video, dst_video)

        rows = []
        for t in range(T):
            rows.append(
                {
                    "observation.state": states[t].tolist(),
                    "action": actions[t].tolist(),
                    "timestamp": t / REAL_FPS,
                    "annotation.human.action.task_description": real_task_index,
                    "task_index": real_task_index,
                    "annotation.human.validity": 1,
                    "episode_index": out_ep_idx,
                    "index": global_frame_index + t,
                    "next.reward": 0.0,
                    "next.done": t == T - 1,
                }
            )
        df = pd.DataFrame(rows)
        parquet_path = os.path.join(OUT_DIR, "data", "chunk-000", f"episode_{out_ep_idx:06d}.parquet")
        df.to_parquet(parquet_path, index=False)

        episodes_meta.append({"episode_index": out_ep_idx, "tasks": ["stack three block"], "length": T})
        global_frame_index += T
        next_episode_index += 1
        print(f"  real episode {real_ep_idx} -> out episode {out_ep_idx}: {T} frames")

    info["total_episodes"] = next_episode_index
    info["total_frames"] = global_frame_index
    info["total_tasks"] = len(tasks_meta)
    info["splits"] = {"train": f"0:{next_episode_index}"}
    with open(os.path.join(OUT_DIR, "meta", "info.json"), "w") as f:
        json.dump(info, f, indent=2)
    with open(os.path.join(OUT_DIR, "meta", "episodes.jsonl"), "w") as f:
        for ep in episodes_meta:
            f.write(json.dumps(ep) + "\n")
    with open(os.path.join(OUT_DIR, "meta", "tasks.jsonl"), "w") as f:
        for task in tasks_meta:
            f.write(json.dumps(task) + "\n")

    print(f"\nDone. Combined dataset at {OUT_DIR}")
    print(f"Total episodes: {next_episode_index}, total frames: {global_frame_index}")


if __name__ == "__main__":
    main()
