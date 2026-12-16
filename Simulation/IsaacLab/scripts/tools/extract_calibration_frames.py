"""Extrahiert Referenz-Frames (4 Kamerabilder + Gelenkstellung) aus dem realen LeRobot-Datensatz
``unitreerobotics/G1_Dex3_BlockStacking_Dataset`` fuer ``calibrate_cameras_to_real.py``.

Laeuft ausserhalb von Isaac Sim (pandas + ffmpeg).

    python scripts/tools/extract_calibration_frames.py \
        --dataset /pfad/G1_Dex3_BlockStacking_Dataset --out_dir cam_calib \
        --frames 0:240 0:600 3:300 10:450 25:200 50:700 --path_prefix /workspace/cam_calib
"""

import argparse
import json
import os
import re
import subprocess

import numpy as np
import pandas as pd

CAMERAS = ["left_wrist", "right_wrist", "left_high", "right_high"]


def isaac_joint_name(dataset_name: str) -> str:
    """kLeftHandThumb0 -> left_hand_thumb_0_joint, kLeftShoulderPitch -> left_shoulder_pitch_joint"""
    name = re.sub(r"(Hand)(Thumb|Index|Middle)(\d)", r"\1_\2_\3", dataset_name[1:])
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower().replace("__", "_") + "_joint"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--frames", nargs="+", required=True, help="episode:frame")
    parser.add_argument("--path_prefix", default=None, help="Bildpfade im JSON relativ zu diesem Prefix (Container)")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.out_dir, "real"), exist_ok=True)
    with open(os.path.join(args.dataset, "meta", "info.json")) as f:
        names = json.load(f)["features"]["observation.state"]["names"][0]

    frames = []
    for spec in args.frames:
        ep, fi = (int(v) for v in spec.split(":"))
        data = pd.read_parquet(os.path.join(args.dataset, f"data/chunk-000/episode_{ep:06d}.parquet"))
        fi = min(fi, len(data) - 1)
        state = np.asarray(data["observation.state"].iloc[fi])
        tag = f"ep{ep}_f{fi}"
        frame = {"tag": tag, "state": {isaac_joint_name(n): float(v) for n, v in zip(names, state)}}
        for cam in CAMERAS:
            rel = os.path.join("real", f"{tag}_{cam}.png")
            video = os.path.join(args.dataset, f"videos/chunk-000/observation.images.cam_{cam}/episode_{ep:06d}.mp4")
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", video, "-vf", f"select=eq(n\\,{fi})", "-frames:v", "1",
                 os.path.join(args.out_dir, rel)],
                check=True,
            )
            frame[f"{cam}_img"] = os.path.join(args.path_prefix or args.out_dir, rel)
        frames.append(frame)

    with open(os.path.join(args.out_dir, "frames.json"), "w") as f:
        json.dump(frames, f, indent=1)
    print("frames:", [fr["tag"] for fr in frames])


if __name__ == "__main__":
    main()
