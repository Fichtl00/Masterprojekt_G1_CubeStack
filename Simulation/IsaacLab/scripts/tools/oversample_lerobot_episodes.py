"""Episoden eines LeRobot-Datensatzes (GR00T, v2.0) vervielfachen, z.B. Synth-Episoden x3 (Co-Training Hand-Hold Synth×3, intern Run 0c).

Kopiert den Quell-Datensatz (Parquets und Videos per Hardlink) und haengt fuer jede Episode, deren
Task-Text ``--task_match`` enthaelt, ``--factor - 1`` Kopien als neue Episoden an (neue
``episode_index``, fortlaufender globaler ``index``). Inhalt bitgleich, nur die Indizes aendern sich.
Danach werden ``info.json``/``episodes.jsonl`` angepasst und die Stats mit GR00T neu erzeugt (wie
``resample_lerobot_synth_fps.py --gr00t_dir``).

    python oversample_lerobot_episodes.py --src <ds> --dst <ds>_synthx3 --task_match "Pick up the cubes" \\
        --factor 3 --gr00t_dir <GROOT_ROOT>
"""
import argparse
import json
import os
import shutil
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--task_match", required=True)
    ap.add_argument("--factor", type=int, default=3)
    ap.add_argument("--gr00t_dir", default=None)
    ap.add_argument("--modality_config", default="examples/CubeStack/cubestack_config_rel.py")
    ap.add_argument("--embodiment_tag", default="NEW_EMBODIMENT")
    args = ap.parse_args()
    assert not os.path.exists(args.dst), f"{args.dst} existiert bereits"
    info = json.load(open(os.path.join(args.src, "meta/info.json")))
    episodes = [json.loads(line) for line in open(os.path.join(args.src, "meta/episodes.jsonl"))]
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    cs = info["chunks_size"]

    for fn in os.listdir(os.path.join(args.src, "meta")):
        if fn not in ("stats.json", "relative_stats.json", "info.json", "episodes.jsonl"):
            link_or_copy(os.path.join(args.src, "meta", fn), os.path.join(args.dst, "meta", fn))
    for ep in episodes:
        e = ep["episode_index"]
        rel = info["data_path"].format(episode_chunk=e // cs, episode_index=e)
        link_or_copy(os.path.join(args.src, rel), os.path.join(args.dst, rel))
        for vk in video_keys:
            v = info["video_path"].format(episode_chunk=e // cs, video_key=vk, episode_index=e)
            if os.path.exists(os.path.join(args.src, v)):
                link_or_copy(os.path.join(args.src, v), os.path.join(args.dst, v))

    sel = [ep for ep in episodes if any(args.task_match in t for t in ep["tasks"])]
    next_ep = max(ep["episode_index"] for ep in episodes) + 1
    next_idx = int(info["total_frames"])
    new_eps, log = [], []
    for rep in range(args.factor - 1):
        for ep in sel:
            e = ep["episode_index"]
            tab = pq.read_table(os.path.join(args.src, info["data_path"].format(episode_chunk=e // cs, episode_index=e)))
            n = tab.num_rows
            for col, val in (("episode_index", np.full(n, next_ep)), ("index", next_idx + np.arange(n))):
                i = tab.schema.get_field_index(col)
                tab = tab.set_column(i, tab.schema.field(col), pa.array(val, type=tab.schema.field(col).type))
            dst_rel = info["data_path"].format(episode_chunk=next_ep // cs, episode_index=next_ep)
            os.makedirs(os.path.dirname(os.path.join(args.dst, dst_rel)), exist_ok=True)
            pq.write_table(tab, os.path.join(args.dst, dst_rel))
            for vk in video_keys:
                v = info["video_path"].format(episode_chunk=e // cs, video_key=vk, episode_index=e)
                if os.path.exists(os.path.join(args.src, v)):
                    link_or_copy(os.path.join(args.src, v), os.path.join(args.dst, info["video_path"].format(
                        episode_chunk=next_ep // cs, video_key=vk, episode_index=next_ep)))
            new_eps.append({**ep, "episode_index": next_ep})
            log.append({"copy_of": e, "episode_index": next_ep})
            next_ep += 1
            next_idx += n
    with open(os.path.join(args.dst, "meta/episodes.jsonl"), "w") as f:
        for ep in episodes + new_eps:
            f.write(json.dumps(ep) + "\n")
    info["total_episodes"] = len(episodes) + len(new_eps)
    info["total_frames"] = int(next_idx)
    info["total_chunks"] = (next_ep - 1) // cs + 1
    info["splits"] = {"train": f"0:{info['total_episodes']}"}
    if "total_videos" in info:
        info["total_videos"] = info["total_episodes"] * len(video_keys)
    json.dump(info, open(os.path.join(args.dst, "meta/info.json"), "w"), indent=4)
    json.dump({"source": os.path.abspath(args.src), "task_match": args.task_match, "factor": args.factor,
               "copies": log}, open(os.path.join(args.dst, "meta/oversample_info.json"), "w"), indent=1)
    print(f"{len(sel)} Episoden x{args.factor}: {len(episodes)} -> {info['total_episodes']} Episoden, "
          f"{info['total_frames']} Frames -> {args.dst}")
    if args.gr00t_dir:
        py = os.path.join(args.gr00t_dir, ".venv/bin/python")
        subprocess.run([py, "gr00t/data/stats.py", "--dataset-path", os.path.abspath(args.dst),
                        "--embodiment-tag", args.embodiment_tag, "--modality-config-path", args.modality_config],
                       cwd=args.gr00t_dir, check=True)


if __name__ == "__main__":
    main()
