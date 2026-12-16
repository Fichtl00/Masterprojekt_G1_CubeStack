"""Joint-Space-Actions aus einer Pink-IK-Teleop-Aufnahme erzeugen (28dim_v2 → jointspace_action).

Die aufgezeichnete Action der 1_cube_stack-Teleop-Env ist ``[Arm-Posen links/rechts (14), Handziele (14)]``,
die Handziele in ``HAND_JOINTS_ACTION_ORDER`` -- dieselbe Reihenfolge wie ``obs/robot_joint_pos[:, 14:28]``
(``STATE_JOINTS_ORDERED``). Die neue Action hat das Schema des realen Unitree-Datensatzes (28 Gelenkziele):

    Arme  (0:14):  new_action[t] = robot_joint_pos[t+1]   (erreichter Folgezustand; letzter Schritt wiederholt)
    Hände (14:28): --hand_source recorded_action (Default): kommandiertes Handziel actions[t, 14:28]
                   --hand_source next_state:               robot_joint_pos[t+1] (bisheriges Verhalten)

Warum die Hände nicht ``q[t+1]`` sein duerfen: Beim Greifen blockiert der Wuerfel die Finger, der erreichte
Zustand bleibt an der Wuerfeloberflaeche stehen, waehrend das Kommando weiter schliesst (bis 1,3 rad
Unterschied). Die Greifkraft entsteht erst aus ``Kp * (Ziel - q)``. Mit ``q[t+1]`` als Ziel ist diese
Differenz ~0 -- im Replay in der Eval-Env 0/16 Erfolge, mit kommandierten Handzielen 10/16
(siehe ``Dokumentation/Training/closed_loop_stabilitaet.md``). Bei den Armen ist der Unterschied
unkritisch (kein Kontakt, Tracking-Fehler ~0,003 rad).

Reine Array-Umrechnung, keine Resimulation:

    python shift_state_to_action.py <input.hdf5> <output.hdf5> [--hand_source recorded_action|next_state]
"""

import argparse
import shutil

import h5py
import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("src")
parser.add_argument("dst")
parser.add_argument("--hand_source", choices=["recorded_action", "next_state"], default="recorded_action")
args = parser.parse_args()

shutil.copyfile(args.src, args.dst)

with h5py.File(args.dst, "r+") as f:
    for ep_name in f["data"].keys():
        ep = f["data"][ep_name]
        state = np.asarray(ep["obs"]["robot_joint_pos"])  # (T, 28), STATE_JOINTS_ORDERED
        old_action = np.asarray(ep["actions"])  # (T, 28): 14 Arm-Posen + 14 Handziele
        assert old_action.shape == state.shape == (state.shape[0], 28), (old_action.shape, state.shape)

        new_action = np.empty_like(state)
        new_action[:-1] = state[1:]
        new_action[-1] = state[-1]
        if args.hand_source == "recorded_action":
            new_action[:, 14:28] = old_action[:, 14:28]

        attrs = dict(ep["actions"].attrs)
        del ep["actions"]
        ds = ep.create_dataset("actions", data=new_action)
        for k, v in attrs.items():
            ds.attrs[k] = v
        ds.attrs["action_semantics"] = f"arms: next_state, hands: {args.hand_source}"
        hand_gap = np.abs(old_action[:, 14:28] - state[:, 14:28]).max()
        print(f"{ep_name}: {state.shape[0]} Schritte, Hände = {args.hand_source} (max |Kommando - Zustand| {hand_gap:.2f} rad)")

print(f"Fertig: {args.dst}")
