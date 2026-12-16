"""Hand-Label-Variante der Synth-Teleop-Quelldaten schreiben (SFT-Plan v3, Schritt 3.4).

Liest die leichten Quell-HDF5 (``data/<ep>/actions``, ``obs/robot_joint_pos``,
``states/rigid_object/<cube>/root_pose``), wendet dieselben 50-Hz-Transformationen an wie das
Replay (``replay_demos_in_eval_env.py`` mit ``--hand_grip_template`` / ``--hand_squeeze_label``,
Implementierung in ``cubestack_hand_labels.py``) und schreibt die Hand-Kommandos
``actions[:, 14:28]`` (``HAND_JOINTS_ACTION_ORDER``) neu. Alles andere bleibt bitgleich, auch
``obs/robot_joint_pos`` -- so findet ``relabel_lerobot_hand_actions.py`` die Episoden weiter per
State-Abgleich. Danach:

    relabel_lerobot_hand_actions.py --src lerobot_cubestack_groot_cotrain --dst <..>_v2_50hz --hdf5 <variante>.hdf5 ...
    resample_lerobot_synth_fps.py --src <..>_v2_50hz --dst <..>_v2 --hand_variant <hold|maxclose> --gr00t_dir ...

    python make_hand_label_variant_hdf5.py --src a.hdf5 b.hdf5 --dst_dir <dir> --suffix template \\
        --hand_poses eval_results/data_diff/hand_poses.json --hand_grip_template
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubestack_hand_labels import add_label_args, load_hand_dist, load_poses, transform_hand_labels  # noqa: E402

# Quell-HDF5 der Light-Exporte -> Dateiname im Replay-Log (replay_demos_in_eval_env.py)
REPLAY_NAME = {"batch01_successful_28dim_v2": "dataset_g1_1_cube_stack_successful_28dim_v2",
               "batch02_28dim_v2": "dataset_g1_1_cube_stack_28dim_v2"}

# Namen wie in g1_dex3_cfg_1_cube_stack.HAND_JOINTS_ACTION_ORDER bzw.
# fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.DEX3_ARM_HAND_JOINT_NAMES_ORDERED (Haende)
HAND_JOINTS_ACTION_ORDER = [
    "left_hand_index_0_joint", "left_hand_middle_0_joint", "left_hand_thumb_0_joint",
    "right_hand_index_0_joint", "right_hand_middle_0_joint", "right_hand_thumb_0_joint",
    "left_hand_index_1_joint", "left_hand_middle_1_joint", "left_hand_thumb_1_joint",
    "right_hand_index_1_joint", "right_hand_middle_1_joint", "right_hand_thumb_1_joint",
    "left_hand_thumb_2_joint", "right_hand_thumb_2_joint",
]
ENV_HAND_ORDER = [f"left_hand_{j}_joint" for j in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")] + \
                 [f"right_hand_{j}_joint" for j in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
ACT_TO_ENV = [HAND_JOINTS_ACTION_ORDER.index(n) for n in ENV_HAND_ORDER]  # env[j] = act[ACT_TO_ENV[j]]
CUBES = ("cube_red", "cube_yellow", "cube_green")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--dst_dir", required=True)
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--hand_poses", required=True)
    ap.add_argument("--hand_limits_json", default=None,
                    help="replay.json eines Replays (Feld hand_joint_limits_hard_env_order) zum Begrenzen des Squeeze")
    ap.add_argument("--fps", type=float, default=50.0)
    add_label_args(ap)
    args = ap.parse_args()
    poses = load_poses(args.hand_poses)
    limits = None
    if args.hand_limits_json:
        rj = json.load(open(args.hand_limits_json))
        # Harte PhysX-Grenzen wie im Replay (L2); die Soft-Grenzen (Faktor 0,9) nur als Rueckfall
        assert "hand_joint_limits_hard_env_order" in rj, "replay.json ohne harte Grenzen (aelteres Replay)"
        limits = np.asarray(rj["hand_joint_limits_hard_env_order"])
    os.makedirs(args.dst_dir, exist_ok=True)
    log = []
    for src in args.src:
        dst = os.path.join(args.dst_dir, os.path.basename(src).replace(".hdf5", f"_{args.suffix}.hdf5"))
        assert not os.path.exists(dst), dst
        with h5py.File(src, "r") as f, h5py.File(dst, "w") as o:
            for k, v in f.attrs.items():
                o.attrs[k] = v
            for ep in f["data"]:
                g = f["data"][ep]
                og = o.create_group(f"data/{ep}")
                act = g["actions"][()].astype(np.float64)
                hands_env = act[:, 14:28][:, ACT_TO_ENV]
                cube = np.stack([g[f"states/rigid_object/{c}/root_pose"][()][:, :3] for c in CUBES], 1)
                rname = REPLAY_NAME.get(os.path.basename(src).split("_actions_states")[0], "") + f"_{ep}"
                hd = load_hand_dist(args.hand_dist_logs, rname, len(act))
                new_env, info = transform_hand_labels(hands_env, cube, poses, args.fps, args, limits, hd)
                act[:, 14 + np.asarray(ACT_TO_ENV)] = new_env
                og.create_dataset("actions", data=act.astype(g["actions"].dtype))
                og.create_dataset("obs/robot_joint_pos", data=g["obs/robot_joint_pos"][()])
                for c in CUBES:
                    og.create_dataset(f"states/rigid_object/{c}/root_pose", data=g[f"states/rigid_object/{c}/root_pose"][()])
                log.append({"file": os.path.basename(src), "episode": ep,
                            "max_abs_hand_change_rad": round(float(np.abs(new_env - hands_env).max()), 4), **info})
            o.attrs["hand_label_variant"] = json.dumps({"grip_template": args.hand_grip_template,
                                                        "squeeze_delta": args.hand_squeeze_label,
                                                        "squeeze_th": args.hand_squeeze_th,
                                                        "squeeze_mode": args.hand_squeeze_mode,
                                                        "template_pre_s": args.hand_template_pre_s,
                                                        "hand_poses": args.hand_poses})
        print("geschrieben:", dst)
    json.dump(log, open(os.path.join(args.dst_dir, f"variant_{args.suffix}_log.json"), "w"), indent=1)
    for r in log:
        print(r["episode"], r["max_abs_hand_change_rad"], [(i["cube"], i["side"], i.get("start", "skip"), i.get("end", "")) for i in r.get("template_intervals", [])])


if __name__ == "__main__":
    main()
