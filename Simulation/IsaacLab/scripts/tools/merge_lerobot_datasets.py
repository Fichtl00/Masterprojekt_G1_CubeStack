"""Mehrere GR00T-LeRobot-v2.0-Datensaetze (gleicher Takt, gleiches Schema) zu einem zusammenfuehren (Datensatz der Expert-Mix-Modelle, intern Run X1).

Je Quelle ``pfad[:task_substring]``: optional nur Episoden, deren Task-Text den Teilstring enthaelt. Real-Episoden
werden nur uebernommen, wenn alle Frames gueltig sind (``annotation.human.validity`` zeigt auf den Task "valid").
Parquets werden mit neuem ``episode_index``/``index`` und auf die gemeinsame ``tasks.jsonl`` umgeschluesselten
Task-Indizes neu geschrieben, Videos per Hardlink uebernommen. Danach Stats mit GR00T (``--gr00t_dir``).

    python merge_lerobot_datasets.py --out <ds> --gr00t_dir <GROOT_ROOT> \\
        --sources /pfad/synth_expert_v1 "/pfad/lerobot_..._v2hold:stack three block"
"""
import argparse
import json
import os
import shutil
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq

TASK_COLS = ("annotation.human.action.task_description", "task_index", "annotation.human.validity")


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gr00t_dir", default=None)
    ap.add_argument("--modality_config", default="examples/CubeStack/cubestack_config_rel.py")
    ap.add_argument("--embodiment_tag", default="NEW_EMBODIMENT")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} existiert bereits")
    tasks, info0, modality, log = [], None, None, []
    eps_out, ep_idx, frame_idx = [], 0, 0
    for spec in args.sources:
        path, _, match = spec.partition(":")
        info = json.load(open(os.path.join(path, "meta/info.json")))
        if info0 is None:
            info0, modality = info, json.load(open(os.path.join(path, "meta/modality.json")))
        assert abs(info["fps"] - info0["fps"]) < 1e-6, f"{path}: fps {info['fps']} != {info0['fps']}"
        src_tasks = {json.loads(l)["task_index"]: json.loads(l)["task"] for l in open(os.path.join(path, "meta/tasks.jsonl"))}
        for t in src_tasks.values():
            if t not in tasks:
                tasks.append(t)
        remap = {i: tasks.index(t) for i, t in src_tasks.items()}
        valid_src = [i for i, t in src_tasks.items() if t == "valid"]
        n_src = n_skip = 0
        for line in open(os.path.join(path, "meta/episodes.jsonl")):
            ep = json.loads(line)
            if match and not any(match in t for t in ep["tasks"]):
                continue
            e = ep["episode_index"]
            chunk = e // info["chunks_size"]
            tab = pq.read_table(os.path.join(path, info["data_path"].format(episode_chunk=chunk, episode_index=e)))
            if valid_src and "annotation.human.validity" in tab.column_names:
                if not all(v in valid_src for v in tab.column("annotation.human.validity").to_pylist()):
                    n_skip += 1
                    continue
            T = tab.num_rows
            cols = {c: tab.column(c) for c in tab.column_names}
            cols["episode_index"] = pa.array([ep_idx] * T, type=tab.schema.field("episode_index").type)
            cols["index"] = pa.array(list(range(frame_idx, frame_idx + T)), type=tab.schema.field("index").type)
            for c in TASK_COLS:
                if c in cols:
                    cols[c] = pa.array([remap[v] for v in cols[c].to_pylist()], type=tab.schema.field(c).type)
            new = pa.table([cols[c] for c in tab.column_names], schema=tab.schema)
            dst = os.path.join(args.out, info0["data_path"].format(episode_chunk=ep_idx // info0["chunks_size"], episode_index=ep_idx))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            pq.write_table(new, dst)
            for key, feat in info["features"].items():
                if feat.get("dtype") != "video":
                    continue
                link_or_copy(os.path.join(path, info["video_path"].format(episode_chunk=chunk, video_key=key, episode_index=e)),
                             os.path.join(args.out, info0["video_path"].format(episode_chunk=ep_idx // info0["chunks_size"],
                                                                                video_key=key, episode_index=ep_idx)))
            eps_out.append({"episode_index": ep_idx, "tasks": ep["tasks"], "length": T})
            log.append({"episode_index": ep_idx, "source": os.path.abspath(path), "source_episode": e})
            ep_idx += 1
            frame_idx += T
            n_src += 1
        print(f"{path}: {n_src} Episoden uebernommen, {n_skip} wegen Validitaet verworfen")
    os.makedirs(os.path.join(args.out, "meta"), exist_ok=True)
    with open(os.path.join(args.out, "meta/episodes.jsonl"), "w") as f:
        for e in eps_out:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(args.out, "meta/tasks.jsonl"), "w") as f:
        for i, t in enumerate(tasks):
            f.write(json.dumps({"task_index": i, "task": t}) + "\n")
    json.dump(modality, open(os.path.join(args.out, "meta/modality.json"), "w"), indent=2)
    info = dict(info0, total_episodes=len(eps_out), total_frames=frame_idx, total_tasks=len(tasks),
                total_chunks=(len(eps_out) - 1) // info0["chunks_size"] + 1, splits={"train": f"0:{len(eps_out)}"})
    json.dump(info, open(os.path.join(args.out, "meta/info.json"), "w"), indent=4)
    json.dump({"sources": args.sources, "episodes": log}, open(os.path.join(args.out, "meta/merge_info.json"), "w"), indent=1)
    print(f"{len(eps_out)} Episoden, {frame_idx} Frames -> {args.out}")
    if args.gr00t_dir:
        py = os.path.join(args.gr00t_dir, ".venv/bin/python")
        subprocess.run([py, "gr00t/data/stats.py", "--dataset-path", os.path.abspath(args.out),
                        "--embodiment-tag", args.embodiment_tag, "--modality-config-path", args.modality_config],
                       cwd=args.gr00t_dir, check=True)


if __name__ == "__main__":
    main()
