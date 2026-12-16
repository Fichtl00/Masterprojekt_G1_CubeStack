"""Synth-Episoden (50 Hz) eines GR00T-LeRobot-Datensatzes auf 30 Hz umrechnen.

Warum: Die reale Unitree-Aufnahme (``G1_Dex3_BlockStacking``) läuft mit 30 Hz, die Synth-Teleop-Aufnahme
mit 50 Hz. In ``lerobot_cubestack_groot_cotrain`` und ``lerobot_groot_megamix`` liegen beide gemischt.
GR00T sampelt Action-Chunks über Frame-Indizes, nicht über Zeit. Ein Chunk von 16 Schritten heißt
deshalb 0,32 s bei Synth- und 0,53 s bei Real-Episoden. Das Modell kann diese Zeitskalen nicht
unterscheiden. Nach der Umrechnung haben alle Episoden 30 Hz.

Welche Episoden umgerechnet werden, entscheidet der ``timestamp``-Abstand: Episoden mit 1/``--src_fps``
werden umgerechnet, alle anderen bleiben unverändert (Videos per Hardlink).

Umrechnung pro Synth-Episode mit 50-Hz-Frames j und 30-Hz-Schritten k, s = 50/30:
  * ``observation.state[k]`` = linear interpoliert bei j = k·s
  * ``action[k]``, Arme (0:14) = State bei j = (k+1)·s. Das entspricht weiter ``action = state[t+1]``,
    jetzt eben mit dem 30-Hz-Folgezustand.
  * ``action[k]``, Hände (14:28) = 50-Hz-Action bei j = (k+1)·s − 1. Damit bleibt die Beziehung erhalten,
    dass die Handaction den Zustand des nächsten Schritts kommandiert. Das funktioniert für
    kommandierte Handziele (``relabel_lerobot_hand_actions.py``) genauso wie für ``state[t+1]``-Labels.
  * Bilder: nächstliegender 50-Hz-Frame round(k·s). Der Versatz beträgt höchstens 1/3 Frame = 6,7 ms;
    jeder dritte 30-Hz-Frame trifft genau.
  * Index-Spalten (``timestamp``, ``frame_index``, globaler ``index``), ``episodes.jsonl`` und
    ``info.json`` werden neu geschrieben. Die Stats erzeugt danach GR00T selbst
    (``gr00t/data/stats.py``, siehe ``--gr00t_python``).

Arm-Actions im Relativformat werden nicht unterstützt. Das ist auch nicht nötig: GR00T rechnet
relative Actions beim Laden aus den absoluten Daten.

    python resample_lerobot_synth_fps.py --src lerobot_cubestack_groot_abs_handcmd \
        --dst lerobot_cubestack_groot_abs_handcmd_30hz \
        --gr00t_dir <GROOT_ROOT> \
        --modality_config examples/CubeStack/cubestack_config_rel.py
"""

import argparse
import glob
import json
import os
import shutil
import subprocess

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def interp(x, pos):
    """x: (T, D), pos: (K,) fraktionale Frame-Indizes, an [0, T-1] geklemmt."""
    pos = np.clip(pos, 0, len(x) - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (pos - i0)[:, None]
    return ((1 - w) * x[i0] + w * x[i1]).astype(x.dtype)


def resample_video(src, dst, frame_idx, fps):
    cap = cv2.VideoCapture(src)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    assert frames and max(frame_idx) < len(frames), (src, len(frames), max(frame_idx))
    h, w = frames[0].shape[:2]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for j in frame_idx:
        out.write(frames[j])
    out.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--src_fps", type=float, default=50.0)
    ap.add_argument("--dst_fps", type=float, default=30.0)
    ap.add_argument("--gr00t_dir", default=None, help="Isaac-GR00T-Checkout; wenn gesetzt, werden die Stats mit dessen stats.py erzeugt")
    ap.add_argument("--modality_config", default="examples/CubeStack/cubestack_config_rel.py")
    ap.add_argument("--embodiment_tag", default="NEW_EMBODIMENT")
    ap.add_argument("--hand_variant", choices=["linear", "hold", "maxclose"], default="linear",
                    help="Hand-Actions 50->30 Hz: linear (bisher), hold (letzter 50-Hz-Frame vor der Label-Zeit) oder "
                    "maxclose (Frame mit dem groessten Schliessgrad im Label-Fenster), siehe cubestack_hand_labels.py")
    ap.add_argument("--hand_poses", default=None, help="hand_poses.json (Env-Reihenfolge), noetig fuer maxclose")
    args = ap.parse_args()
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cubestack_hand_labels import downsample_hands, load_poses

    poses = load_poses(args.hand_poses) if args.hand_poses else None
    # GR00T-Registry <-> Env-Reihenfolge (wie eval_cubestack_groot.py)
    env_to_groot = list(range(14)) + [14 + i for i in [5, 6, 3, 4, 0, 1, 2]] + [21 + i for i in [3, 4, 5, 6, 0, 1, 2]]
    groot_to_env = list(np.argsort(env_to_groot))
    assert not os.path.exists(args.dst), f"{args.dst} existiert bereits"
    s = args.src_fps / args.dst_fps

    info = json.load(open(os.path.join(args.src, "meta/info.json")))
    episodes = [json.loads(l) for l in open(os.path.join(args.src, "meta/episodes.jsonl"))]
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]

    # Meta außer Stats/Info/Episoden verlinken
    for fn in os.listdir(os.path.join(args.src, "meta")):
        if fn not in ("stats.json", "relative_stats.json", "info.json", "episodes.jsonl"):
            link_or_copy(os.path.join(args.src, "meta", fn), os.path.join(args.dst, "meta", fn))

    global_index, n_resampled, log = 0, 0, []
    for ep in episodes:
        e = ep["episode_index"]
        chunk = e // info["chunks_size"]
        rel = info["data_path"].format(episode_chunk=chunk, episode_index=e)
        tab = pq.read_table(os.path.join(args.src, rel))
        ts = tab.column("timestamp").to_numpy()
        T = len(ts)
        is_synth = T > 1 and abs((ts[1] - ts[0]) - 1.0 / args.src_fps) < 1e-4

        if is_synth:
            K = int(np.floor((T - 1) / s)) + 1
            k = np.arange(K)
            state = np.stack(tab.column("observation.state").to_numpy(zero_copy_only=False))
            action = np.stack(tab.column("action").to_numpy(zero_copy_only=False))
            new_state = interp(state, k * s)
            new_action = np.empty((K, action.shape[1]), dtype=action.dtype)
            new_action[:, :14] = interp(state, (k + 1) * s)[:, :14]
            if args.hand_variant == "linear":
                new_action[:, 14:] = interp(action, (k + 1) * s - 1)[:, 14:]
            else:
                pos = np.clip((k + 1) * s - 1, 0, T - 1)
                hands_env = action[:, groot_to_env][:, 14:]
                ds = downsample_hands(hands_env, pos, s, args.hand_variant, poses)
                full = np.zeros((K, 28), dtype=np.float64)
                full[:, 14:] = ds
                new_action[:, 14:] = full[:, env_to_groot][:, 14:]
            nearest = np.minimum(np.round(k * s).astype(int), T - 1)
            cols = {}
            for name in tab.column_names:
                field = tab.schema.field(name)
                if name == "observation.state":
                    cols[name] = pa.array(list(new_state), type=field.type)
                elif name == "action":
                    cols[name] = pa.array(list(new_action), type=field.type)
                elif name == "timestamp":
                    cols[name] = pa.array((k / args.dst_fps).astype(ts.dtype), type=field.type)
                elif name == "frame_index":
                    cols[name] = pa.array(k, type=field.type)
                elif name == "index":
                    cols[name] = pa.array(global_index + k, type=field.type)
                else:
                    cols[name] = tab.column(name).take(pa.array(nearest))
            new_tab = pa.table(cols, schema=tab.schema)
            for vk in video_keys:
                vrel = info["video_path"].format(episode_chunk=chunk, video_key=vk, episode_index=e)
                if not os.path.exists(os.path.join(args.src, vrel)):
                    continue  # z.B. lerobot_groot_megamix: nur cam_left_high als Video vorhanden
                resample_video(os.path.join(args.src, vrel), os.path.join(args.dst, vrel), nearest, args.dst_fps)
            n_resampled += 1
            log.append({"episode_index": e, "len_src": T, "len_dst": K})
        else:
            K = T
            idx_col = tab.schema.get_field_index("index")
            new_tab = tab.set_column(idx_col, tab.schema.field("index"),
                                     pa.array(global_index + np.arange(K), type=tab.schema.field("index").type))
            for vk in video_keys:
                vrel = info["video_path"].format(episode_chunk=chunk, video_key=vk, episode_index=e)
                if not os.path.exists(os.path.join(args.src, vrel)):
                    continue
                link_or_copy(os.path.join(args.src, vrel), os.path.join(args.dst, vrel))
        os.makedirs(os.path.dirname(os.path.join(args.dst, rel)), exist_ok=True)
        pq.write_table(new_tab, os.path.join(args.dst, rel))
        ep["length"] = int(K)
        global_index += K

    with open(os.path.join(args.dst, "meta/episodes.jsonl"), "w") as f:
        for ep in episodes:
            f.write(json.dumps(ep) + "\n")
    info["fps"] = args.dst_fps
    info["total_frames"] = int(global_index)
    for vk in video_keys:
        info["features"][vk].setdefault("video_info", {})["video.fps"] = args.dst_fps
    json.dump(info, open(os.path.join(args.dst, "meta/info.json"), "w"), indent=4)
    json.dump({"source": os.path.abspath(args.src), "src_fps": args.src_fps, "dst_fps": args.dst_fps, "hand_variant": args.hand_variant, "hand_poses": args.hand_poses,
               "resampled_episodes": log}, open(os.path.join(args.dst, "meta/resample_info.json"), "w"), indent=1)
    print(f"{n_resampled} Episoden {args.src_fps:g}->{args.dst_fps:g} Hz, {len(episodes) - n_resampled} unverändert, "
          f"{global_index} Frames -> {args.dst}")

    if args.gr00t_dir:
        py = os.path.join(args.gr00t_dir, ".venv/bin/python")
        subprocess.run([py, "gr00t/data/stats.py", "--dataset-path", os.path.abspath(args.dst),
                        "--embodiment-tag", args.embodiment_tag, "--modality-config-path", args.modality_config],
                       cwd=args.gr00t_dir, check=True)


if __name__ == "__main__":
    main()
