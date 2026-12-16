"""Convert all 13 unitreerobotics G1_Dex3_* datasets + our own synth Cube Stacking episodes into
one combined GR00T-schema LeRobot dataset, LEFT HEAD CAMERA ONLY (cam_left_high), for a multi-task
GR00T N1.7 finetune. Joint-order remap (DEX3_ARM_HAND real-dataset convention -> GR00T-LEAPP
unitree_g1 registry convention) is identical to convert_real_and_merge_v2.py -- verified against
all 13 datasets' meta/info.json (same observation.state joint-name order everywhere).

Run in the `unifolm-vla` conda env (lerobot>=0.3 native v3.0 support):
    conda activate unifolm-vla
    DATA_ROOT=<DATA_ROOT> python convert_megamix.py
"""

import json
import os
import shutil
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset

DATA_ROOT = os.environ.get("DATA_ROOT", "./Datasets")  # Ablage der LeRobot-Datensaetze
SYNTH_SRC = os.path.join(DATA_ROOT, "lerobot_cubestack_groot_abs")
OUT_DIR = os.path.join(DATA_ROOT, "lerobot_groot_megamix")
CAM = "cam_left_high"

LEFT_HAND_NEW_FROM_OLD = [5, 6, 3, 4, 0, 1, 2]
RIGHT_HAND_NEW_FROM_OLD = [3, 4, 5, 6, 0, 1, 2]
ENV_TO_GROOT_PERM = (
    list(range(14)) + [14 + i for i in LEFT_HAND_NEW_FROM_OLD] + [21 + i for i in RIGHT_HAND_NEW_FROM_OLD]
)

REAL_FPS = 30

# (repo_id, task text override -- None = use the dataset's own tasks.parquet text)
REAL_DATASETS = [
    "G1_Dex3_BlockStacking_Dataset",
    "G1_Dex3_CameraPackaging_Dataset",
    "G1_Dex3_GraspSquare_Dataset",
    "G1_Dex3_ObjectPlacement_Dataset",
    "G1_Dex3_Pouring_Dataset",
    "G1_Dex3_ToastedBread_Dataset",
    "G1_Dex3_PickApple_Dataset",
    "G1_Dex3_PickBottle_Dataset",
    "G1_Dex3_PickCharger_Dataset",
    "G1_Dex3_PickGum_Dataset",
    "G1_Dex3_PickSnack_Dataset",
    "G1_Dex3_PickTissue_Dataset",
    "G1_Dex3_PickDoll_Dataset",
]


def get_task_text(repo_id: str) -> str:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(f"unitreerobotics/{repo_id}", "meta/tasks.parquet", repo_type="dataset")
    df = pd.read_parquet(p)
    return df.index[0]


def load_dataset_with_retry(repo_id: str, max_retries: int = 15):
    for attempt in range(max_retries):
        try:
            return LeRobotDataset(f"unitreerobotics/{repo_id}")
        except Exception as e:
            # Retry on rate limits AND transient network errors (ChunkedEncodingError /
            # IncompleteRead / ConnectionError all show up as generic exceptions here since they
            # bubble up through a ThreadPoolExecutor inside snapshot_download).
            msg = str(e)
            transient = any(
                s in msg
                for s in ["429", "Too Many Requests", "ChunkedEncodingError", "IncompleteRead", "Connection broken", "ConnectionError", "Timeout"]
            )
            if transient and attempt < max_retries - 1:
                wait = min(30 * (attempt + 1), 300)
                print(f"  transient error ({msg[:120]}), waiting {wait}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Failed to load {repo_id} after {max_retries} retries")


def convert_one_dataset(repo_id, out_dir, next_episode_index, global_frame_index, tasks_meta, episodes_meta):
    task_text = get_task_text(repo_id)
    task_index = next((t["task_index"] for t in tasks_meta if t["task"] == task_text), None)
    if task_index is None:
        task_index = max((t["task_index"] for t in tasks_meta), default=-1) + 1
        tasks_meta.append({"task_index": task_index, "task": task_text})

    print(f"Loading unitreerobotics/{repo_id} ...")
    ds = load_dataset_with_retry(repo_id)
    num_episodes = ds.meta.total_episodes
    print(f"  {num_episodes} episodes, task='{task_text}' (task_index={task_index})")

    hf = ds.hf_dataset
    ep_idx_arr = np.array(hf["episode_index"])
    state_arr = np.stack([np.asarray(x) for x in hf["observation.state"]])
    action_arr = np.stack([np.asarray(x) for x in hf["action"]])

    for ep_idx in range(num_episodes):
        mask = ep_idx_arr == ep_idx
        states = state_arr[mask].astype(np.float32)[:, ENV_TO_GROOT_PERM]
        actions = action_arr[mask].astype(np.float32)[:, ENV_TO_GROOT_PERM]
        T = states.shape[0]

        out_ep_idx = next_episode_index
        src_video = ds.root / ds.meta.get_video_file_path(ep_idx, f"observation.images.{CAM}")
        dst_video = os.path.join(
            out_dir, "videos", "chunk-000", f"observation.images.{CAM}", f"episode_{out_ep_idx:06d}.mp4"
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
                    "annotation.human.action.task_description": task_index,
                    "task_index": task_index,
                    "annotation.human.validity": 1,
                    "episode_index": out_ep_idx,
                    "index": global_frame_index + t,
                    "next.reward": 0.0,
                    "next.done": t == T - 1,
                }
            )
        df = pd.DataFrame(rows)
        parquet_path = os.path.join(out_dir, "data", "chunk-000", f"episode_{out_ep_idx:06d}.parquet")
        df.to_parquet(parquet_path, index=False)

        episodes_meta.append({"episode_index": out_ep_idx, "tasks": [task_text], "length": T})
        global_frame_index += T
        next_episode_index += 1

    print(f"  done: {repo_id} -> episodes {next_episode_index - num_episodes}..{next_episode_index - 1}")
    return next_episode_index, global_frame_index


def main():
    if not os.path.exists(OUT_DIR):
        # Fresh start: seed from the synth dataset.
        shutil.copytree(SYNTH_SRC, OUT_DIR)

        # The synth source dataset has 4 cameras (cam_left_high/right_high/left_wrist/right_wrist)
        # -- since we are going LEFT-CAM-ONLY for this run, drop the other 3 video dirs and remove
        # them from modality.json (parquet rows never held inline video data, nothing to strip
        # there).
        for cam in ["cam_right_high", "cam_left_wrist", "cam_right_wrist"]:
            d = os.path.join(OUT_DIR, "videos", "chunk-000", f"observation.images.{cam}")
            if os.path.exists(d):
                shutil.rmtree(d)

        modality_path = os.path.join(OUT_DIR, "meta", "modality.json")
        with open(modality_path) as f:
            modality = json.load(f)
        modality["video"] = {CAM: modality["video"][CAM]}
        with open(modality_path, "w") as f:
            json.dump(modality, f, indent=2)
    else:
        print(f"[resume] {OUT_DIR} already exists, continuing from its current state")

    with open(os.path.join(OUT_DIR, "meta", "info.json")) as f:
        info = json.load(f)
    with open(os.path.join(OUT_DIR, "meta", "episodes.jsonl")) as f:
        episodes_meta = [json.loads(line) for line in f]
    with open(os.path.join(OUT_DIR, "meta", "tasks.jsonl")) as f:
        tasks_meta = [json.loads(line) for line in f]

    next_episode_index = info["total_episodes"]
    global_frame_index = info["total_frames"]

    done_path = os.path.join(OUT_DIR, "meta", "converted_datasets.json")
    done = set(json.load(open(done_path))) if os.path.exists(done_path) else set()

    for repo_id in REAL_DATASETS:
        if repo_id in done:
            print(f"[skip] {repo_id} already converted")
            continue
        next_episode_index, global_frame_index = convert_one_dataset(
            repo_id, OUT_DIR, next_episode_index, global_frame_index, tasks_meta, episodes_meta
        )
        # persist meta incrementally so a crash/restart doesn't lose earlier-converted datasets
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
        done.add(repo_id)
        with open(done_path, "w") as f:
            json.dump(sorted(done), f, indent=2)
        print(f"[checkpoint] total_episodes={next_episode_index} total_frames={global_frame_index}")

    print(f"\nDone. Combined dataset at {OUT_DIR}")
    print(f"Total episodes: {next_episode_index}, total frames: {global_frame_index}")


if __name__ == "__main__":
    main()
