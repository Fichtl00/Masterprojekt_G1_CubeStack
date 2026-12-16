"""Hand-Actions der Synth-Episoden in GR00T-LeRobot-Datensätzen durch die kommandierten Handziele ersetzen.

Hintergrund: In ``lerobot_cubestack_groot_{abs,rel,cotrain}`` und ``lerobot_groot_megamix`` gilt für die
Synth-Episoden ``action[t] = state[t+1]``, auch für die 14 Handgelenke (erzeugt mit
``remap_to_groot_convention.py``). Dieser erreichte Zustand enthält keine Greifkraft: Im Replay
in der Eval-Env 0/16 Erfolge, mit den kommandierten Teleop-Handzielen 10/16
(``eval_results/replay_upper_bound/``, ``Dokumentation/Training/closed_loop_stabilitaet.md``).

Das Skript
  * findet die Synth-Episoden eines LeRobot-Datensatzes über exakten Abgleich von ``observation.state``
    mit den Teleop-HDF5-Dateien (GR00T-Registry-Handreihenfolge). Episoden ohne Treffer (reale
    Unitree-Daten) bleiben unverändert;
  * ersetzt ``action[:, 14:28]`` durch das kommandierte Pink-IK-Handziel ``actions[:, 14:28]`` der
    HDF5-Aufnahme, umsortiert in die Registry-Reihenfolge. Arme und alle anderen Spalten bleiben
    bitgleich;
  * optional (``--video_source``): ersetzt die Videos der Synth-Episoden durch die neu gerenderten
    (``lerobot_28dim_v2_rerender``, kalibrierte Kameras), Abgleich ebenfalls über den State;
  * berechnet ``meta/stats.json`` für State und Action neu (mean/std/min/max/q01/q99) und meldet,
    wenn die Original-State-Stats nicht zu den Daten passen (veraltete Datei).
    ``relative_stats.json`` betrifft nur die Arme und bleibt. Für GR00T-Trainings empfiehlt es sich,
    die Stats ohnehin mit ``gr00t/data/stats.py`` neu zu erzeugen (das macht
    ``resample_lerobot_synth_fps.py --gr00t_dir``);
  * verlinkt unveränderte Dateien per Hardlink, wenn möglich, sonst Kopie. Die Quelle wird nicht
    verändert.

    python relabel_lerobot_hand_actions.py --src lerobot_cubestack_groot_abs --dst lerobot_cubestack_groot_abs_handcmd \
        --hdf5 batch01_successful_28dim_v2.hdf5 batch02_28dim_v2.hdf5 [--video_source lerobot_28dim_v2_rerender]

``--hdf5`` braucht nur ``data/<ep>/actions`` und ``data/<ep>/obs/robot_joint_pos`` (28dim_v2-Schema:
Arme + Hände in ``HAND_JOINTS_ACTION_ORDER``).
"""

import argparse
import glob
import json
import os
import shutil

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# GR00T-LEAPP unitree_g1 Registry-Handreihenfolge <- HAND_JOINTS_ACTION_ORDER (identisch zu remap_to_groot_convention.py)
HAND_NEW_FROM_OLD = [0, 6, 1, 7, 2, 8, 12, 3, 9, 4, 10, 5, 11, 13]
PERM = list(range(14)) + [14 + i for i in HAND_NEW_FROM_OLD]
VIDEO_KEYS = ["observation.images.cam_left_high", "observation.images.cam_right_high",
              "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"]


def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_synth(paths):
    eps = []
    for p in paths:
        with h5py.File(p, "r") as f:
            for name in f["data"]:
                g = f["data"][name]
                state = np.asarray(g["obs/robot_joint_pos"], dtype=np.float32)
                act = np.asarray(g["actions"], dtype=np.float32)
                assert state.shape == act.shape and state.shape[1] == 28, (p, name, state.shape, act.shape)
                eps.append({"id": f"{os.path.basename(p)}:{name}", "state": state, "state_groot": state[:, PERM],
                            "hand_cmd_groot": act[:, 14:28][:, HAND_NEW_FROM_OLD]})
    return eps


def match(state, eps, key):
    for e in eps:
        if e[key].shape == state.shape and np.allclose(e[key], state, atol=1e-6):
            return e
    return None


def stats(x):
    return {"mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "min": x.min(0).tolist(), "max": x.max(0).tolist(),
            "q01": np.quantile(x, 0.01, axis=0).tolist(), "q99": np.quantile(x, 0.99, axis=0).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--hdf5", nargs="+", required=True)
    ap.add_argument("--video_source", default=None, help="LeRobot-Datensatz mit neu gerenderten Synth-Videos")
    args = ap.parse_args()
    assert not os.path.exists(args.dst), f"{args.dst} existiert bereits"

    synth = load_synth(args.hdf5)
    vid_src = {}
    if args.video_source:
        for f in sorted(glob.glob(os.path.join(args.video_source, "data/chunk-*/*.parquet"))):
            st = np.stack(pq.read_table(f, columns=["observation.state"]).column(0).to_numpy(zero_copy_only=False)).astype(np.float32)
            e = match(st, synth, "state")
            if e is not None:
                vid_src[e["id"]] = (os.path.basename(os.path.dirname(f)), os.path.basename(f).replace(".parquet", ".mp4"))
        assert len(vid_src) == len(synth), f"Video-Quelle: nur {len(vid_src)}/{len(synth)} Synth-Episoden gefunden"

    # Alles außer Parquets/Stats verlinken
    for root, _, files in os.walk(args.src):
        for fn in files:
            rel = os.path.relpath(os.path.join(root, fn), args.src)
            if rel.endswith(".parquet") or rel == os.path.join("meta", "stats.json"):
                continue
            link_or_copy(os.path.join(args.src, rel), os.path.join(args.dst, rel))

    states, actions, log = [], [], []
    for f in sorted(glob.glob(os.path.join(args.src, "data/chunk-*/*.parquet"))):
        rel = os.path.relpath(f, args.src)
        tab = pq.read_table(f)
        st = np.stack(tab.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32)
        ac = np.stack(tab.column("action").to_numpy(zero_copy_only=False)).astype(np.float32)
        e = match(st, synth, "state_groot")
        if e is not None:
            ac_new = ac.copy()
            ac_new[:, 14:28] = e["hand_cmd_groot"]
            col = tab.schema.get_field_index("action")
            arr = pa.array(list(ac_new), type=tab.schema.field("action").type)
            tab = tab.set_column(col, tab.schema.field("action"), arr)
            log.append({"episode_file": rel, "synth_source": e["id"],
                        "max_abs_hand_change_rad": round(float(np.abs(ac_new[:, 14:28] - ac[:, 14:28]).max()), 4)})
            ac = ac_new
            if args.video_source:
                chunk, mp4 = vid_src[e["id"]]
                ep_mp4 = os.path.basename(f).replace(".parquet", ".mp4")
                for key in VIDEO_KEYS:
                    dst_v = os.path.join(args.dst, "videos", os.path.basename(os.path.dirname(f)), key, ep_mp4)
                    if os.path.exists(dst_v):
                        os.remove(dst_v)
                    link_or_copy(os.path.join(args.video_source, "videos", chunk, key, mp4), dst_v)
        os.makedirs(os.path.dirname(os.path.join(args.dst, rel)), exist_ok=True)
        pq.write_table(tab, os.path.join(args.dst, rel))
        states.append(st)
        actions.append(ac)
    assert len(log) == len(synth), f"nur {len(log)}/{len(synth)} Synth-Episoden im Datensatz gefunden"

    old = json.load(open(os.path.join(args.src, "meta/stats.json")))
    new_state = stats(np.concatenate(states))
    check = max(float(np.abs(np.asarray(new_state[k]) - np.asarray(old["observation.state"][k])).max()) for k in new_state)
    print(f"State-Stats neu vs. Original: max Abweichung {check:.2e}")
    if check > 1e-3:
        # Kommt vor: lerobot_cubestack_groot_cotrain trug die stats.json des 16-Episoden-Synth-Datensatzes
        # (GR00T prüft bei vorhandener Datei nur die Struktur). Deshalb werden State- UND Action-Stats neu
        # geschrieben. Die Methode ist an lerobot_cubestack_groot_abs geprüft (Abweichung 0).
        print("WARNUNG: Original-stats.json passt nicht zu den Daten (veraltet) -- State-Stats werden neu geschrieben")
    new = dict(old)
    new["observation.state"] = new_state
    new["action"] = stats(np.concatenate(actions))
    json.dump(new, open(os.path.join(args.dst, "meta/stats.json"), "w"), indent=4)
    json.dump({"source": os.path.abspath(args.src), "hdf5": args.hdf5, "video_source": args.video_source,
               "hand_action": "kommandiertes Teleop-Handziel (Pink-IK actions[:, 14:28]) statt state[t+1]",
               "relabeled_episodes": log}, open(os.path.join(args.dst, "meta/relabel_info.json"), "w"), indent=1)
    print(f"{len(log)} Synth-Episoden umgelabelt, {len(states) - len(log)} unverändert -> {args.dst}")


if __name__ == "__main__":
    main()
