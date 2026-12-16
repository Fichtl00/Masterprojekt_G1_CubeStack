"""Synth-Labels eines LeRobot-Datensatzes als npz pro Demo exportieren (Validierung v2, Schritt 4).

Liest die Synth-Episoden (Zuordnung ueber ``meta/relabel_info.json`` der Relabel-Quelle) und schreibt
``<out>/<replay_name>_<demo>.npz`` mit ``action`` (K, 28) in Env-Reihenfolge und ``fps``.
``replay_demos_in_eval_env.py --label_npz_dir <out>`` spielt dann genau diese Datensatz-Labels ab.

    python export_lerobot_synth_labels.py --dataset <lerobot_ds_30hz> --out <dir>
"""
import argparse
import json
import os

import numpy as np
import pyarrow.parquet as pq

LEFT_HAND_NEW_FROM_OLD = [5, 6, 3, 4, 0, 1, 2]
RIGHT_HAND_NEW_FROM_OLD = [3, 4, 5, 6, 0, 1, 2]
ENV_TO_GROOT_PERM = list(range(14)) + [14 + i for i in LEFT_HAND_NEW_FROM_OLD] + [21 + i for i in RIGHT_HAND_NEW_FROM_OLD]
GROOT_TO_ENV_PERM = list(np.argsort(ENV_TO_GROOT_PERM))
REPLAY_NAME = {"batch01_successful_28dim_v2": "dataset_g1_1_cube_stack_successful_28dim_v2",
               "batch02_28dim_v2": "dataset_g1_1_cube_stack_28dim_v2"}


def relabel_info(ds):
    """relabel_info.json im Datensatz oder in seiner Resample-Quelle."""
    p = os.path.join(ds, "meta/relabel_info.json")
    if os.path.exists(p):
        return json.load(open(p))
    src = json.load(open(os.path.join(ds, "meta/resample_info.json")))["source"]
    return relabel_info(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    info = json.load(open(os.path.join(args.dataset, "meta/info.json")))
    os.makedirs(args.out, exist_ok=True)
    n = 0
    for r in relabel_info(args.dataset)["relabeled_episodes"]:
        f = os.path.join(args.dataset, r["episode_file"])
        src, demo = r["synth_source"].split(":")
        name = REPLAY_NAME[src.split("_actions_states")[0]] + "_" + demo
        a = np.stack(pq.read_table(f).column("action").to_numpy(zero_copy_only=False))[:, GROOT_TO_ENV_PERM]
        np.savez(os.path.join(args.out, name + ".npz"), action=a.astype(np.float64), fps=info["fps"])
        n += 1
    print(f"{n} Synth-Episoden exportiert nach {args.out} ({info['fps']} Hz)")


if __name__ == "__main__":
    main()
