# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Obergrenzen-Test fuer die Closed-Loop-Eval: spielt die Teleop-Demos als Gelenkziele in der
Eval-Env (Joint-Space-Actions) ab.

Pro Episode wird der aufgezeichnete Startzustand gesetzt (Roboter-Gelenke, Wuerfel; Tisch und
Stapel-Band aus der Env-Config) und dann pro Schritt der aufgezeichnete Folgezustand ``q[t+1]``
als Gelenkziel kommandiert -- genau das, was ein Modell mit perfekter Vorhersage ausgeben wuerde
(die Joint-Space-Trainingsactions sind ``action[t] = q[t+1]``). Gemessen werden Erfolg
(``success``-Termination) und der Tracking-Fehler zwischen Sim- und aufgezeichnetem Zustand.

Scheitert schon dieses Replay, kann kein Modell in dieser Env erfolgreich sein -- dann passt die
Dynamik der Eval-Env nicht zu der der Aufnahme.

    ./isaaclab.sh -p scripts/tools/replay_demos_in_eval_env.py \
        --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2 \
        --input_file datasets/1_cube_stack/batch02/dataset_g1_1_cube_stack_28dim_v2.hdf5 \
        --results_file replay_results.json --enable_pinocchio --headless
"""

import argparse
import json
import os
import sys

sys.stdout.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Replay teleop demos as joint targets in the eval env.")
parser.add_argument("--task", type=str, default="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2")
parser.add_argument("--input_file", type=str, nargs="+", required=True)
parser.add_argument("--episodes", type=str, nargs="*", default=None)
parser.add_argument("--settle_steps", type=int, default=50, help="Schritte nach Demo-Ende mit letztem Ziel")
parser.add_argument("--results_file", type=str, default="replay_results.json")
parser.add_argument(
    "--hand_source", choices=["next_state", "recorded_action"], default="next_state",
    help="Handziele: erreichter Folgezustand q[t+1] (= Joint-Space-Trainingslabel) oder die in der Aufnahme "
    "kommandierten Pink-IK-Handziele actions[:, 14:28] (HAND_JOINTS_ACTION_ORDER)",
)
parser.add_argument(
    "--hand_gain", type=float, default=1.0,
    help="Inferenz-Workaround-Test: Handziel = q_offen + g * (Handziel - q_offen), q_offen = Hand-Startpose der Demo. "
    "Zeigt, ob ein Multiplier fehlende Greifkraft in q[t+1]-Labels ersetzen kann.",
)
parser.add_argument(
    "--label_fps", type=float, default=None,
    help="Labels zuerst wie resample_lerobot_synth_fps.py auf diesen Takt bringen (z.B. 30) und dann wie "
    "cubestack_chunk_executor.py linear auf den Env-Takt zurueckinterpolieren. Prueft, ob 30-Hz-Labels reichen.",
)
parser.add_argument(
    "--label_phase", choices=["dataset", "aligned"], default="dataset",
    help="dataset: wie resample_lerobot_synth_fps.py (Label k = Ziel bei (k+1)*r-1, im Executor ~0,67 Env-Schritte "
    "Vorlauf); aligned: Label k = Ziel bei k*r (nur Interpolationsverlust, kein Vorlauf). Diagnose fuer --label_fps.",
)
parser.add_argument(
    "--label_npz_dir", default=None,
    help="Labels direkt aus einem Datensatz abspielen (export_lerobot_synth_labels.py: <name>_<demo>.npz mit "
    "action (K, 28) Env-Reihenfolge, fps). Ersetzt Hand-Quelle, Varianten und --label_fps; Ausfuehrung wie "
    "der Executor (linear, Haende mit --exec_hand_resample).",
)
parser.add_argument("--video_dir", type=str, default=None,
                    help="Wenn gesetzt: Video pro Episode (Kopf links | Handgelenk links | Handgelenk rechts); "
                    "braucht --enable_cameras")
parser.add_argument("--video_fps", type=int, default=50)
parser.add_argument("--enable_pinocchio", action="store_true", default=False)
parser.add_argument("--hand_poses_json", type=str, default=None,
                    help="Offen-/Greifpose je Hand (Env-Reihenfolge) fuer Phasenmetrik und Hand-Label-Varianten")
parser.add_argument("--log_dir", type=str, default=None,
                    help="npz pro Episode (Ziele, Zustand, Phasen-Arrays) zur Kalibrierung der Phasenschwellen")
parser.add_argument("--contact_sensors", action="store_true", default=False,
                    help="Finger-Wuerfel-Kontaktsensoren fuer grip_closed (cubestack_contacts.py, nur Messung)")
parser.add_argument("--diag_cube_friction", type=float, default=None,
                    help="NUR Diagnose (Schritt 2c): statische+dynamische Wuerfelreibung ueberschreiben (Default Env: 3,0/2,5)")
parser.add_argument("--diag_finger_friction", type=float, default=None,
                    help="NUR Diagnose: Fingerreibung (Startup-Event, Default 1,5/1,2) ueberschreiben")
parser.add_argument("--diag_cube_mass", type=float, default=None, help="NUR Diagnose: Wuerfelmasse in kg (Default 0,05)")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubestack_hand_labels import add_label_args, load_hand_dist, transform_hand_labels  # noqa: E402

add_label_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import h5py
import numpy as np
import torch

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.locomanipulation.pick_place  # noqa: F401
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.manager_based.locomanipulation.pick_place.fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2 import (
    DEX3_ARM_HAND_JOINT_NAMES_ORDERED,
)
from isaaclab_tasks.manager_based.locomanipulation.pick_place.g1_dex3_cfg_1_cube_stack import (
    HAND_JOINTS_ACTION_ORDER,
)
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

from cubestack_hand_labels import downsample_hands, label_positions, load_poses  # noqa: E402
from cubestack_phase_metrics import PhaseTracker, phase_rates  # noqa: E402

DYNAMIC_OBJECTS = ("cube_red", "cube_yellow", "cube_green")
VIDEO_CAMS = ("cam_left_high", "cam_left_wrist", "cam_right_wrist")


def video_frame(scene) -> np.ndarray:
    imgs = [scene[k].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8) for k in VIDEO_CAMS]
    return np.concatenate(imgs, axis=1)


def read(group):
    return {k: np.asarray(v) for k, v in group.items()}


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.recorders = None
    # Ohne Video kein Rendering noetig: Kameras und Kamera-Beobachtungen entfernen.
    for key in ("cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist", "cam_top_down"):
        if args_cli.video_dir and key in VIDEO_CAMS:
            continue
        if hasattr(env_cfg.scene, key):
            setattr(env_cfg.scene, key, None)
        if hasattr(env_cfg.observations.policy, key):
            setattr(env_cfg.observations.policy, key, None)
    for name in DYNAMIC_OBJECTS:
        spawn = getattr(env_cfg.scene, name).spawn
        if args_cli.diag_cube_friction is not None:
            spawn.physics_material.static_friction = args_cli.diag_cube_friction
            spawn.physics_material.dynamic_friction = args_cli.diag_cube_friction
        if args_cli.diag_cube_mass is not None:
            spawn.mass_props.mass = args_cli.diag_cube_mass
    if args_cli.diag_finger_friction is not None:
        ev = env_cfg.events.increase_gripper_friction.params
        ev["static_friction_range"] = ev["dynamic_friction_range"] = (args_cli.diag_finger_friction,) * 2
    if args_cli.contact_sensors:
        from cubestack_contacts import add_finger_contact_sensors

        add_finger_contact_sensors(env_cfg)
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()
    scene, robot = env.scene, env.scene["robot"]
    idx = [robot.joint_names.index(n) for n in DEX3_ARM_HAND_JOINT_NAMES_ORDERED]
    arm, hand = slice(0, 14), slice(14, 28)
    poses = load_poses(args_cli.hand_poses_json) if args_cli.hand_poses_json else None
    contacts = None
    if args_cli.contact_sensors:
        from cubestack_contacts import FingerContacts

        contacts = FingerContacts(env)
    phases = PhaseTracker(env, hand_poses=poses, contacts=contacts)
    hand_limits = robot.data.soft_joint_pos_limits[0, idx].cpu().numpy()[hand]
    hand_limits_hard = robot.data.joint_pos_limits[0, idx].cpu().numpy()[hand]  # PhysX-Grenzen (L2)
    print("[replay] actuators:", {k: (v.stiffness, v.damping) for k, v in env_cfg.scene.robot.actuators.items()})

    results = []
    for path in args_cli.input_file:
        with h5py.File(path, "r") as f:
            for ep in f["data"]:
                if args_cli.episodes and ep not in args_cli.episodes:
                    continue
                g = f["data"][ep]
                init_robot = read(g["initial_state/articulation/robot"])
                q_rec = np.asarray(g["states/articulation/robot/joint_position"])  # q[t+1]
                assert q_rec.shape[1] == len(robot.joint_names), (q_rec.shape, len(robot.joint_names))

                env.reset()
                state = scene.get_state(is_relative=True)
                state["articulation"]["robot"] = {
                    k: torch.from_numpy(v[:1]).to(env.device) for k, v in init_robot.items()
                }
                for name in DYNAMIC_OBJECTS:
                    state["rigid_object"][name] = {
                        k: torch.from_numpy(v[:1]).to(env.device)
                        for k, v in read(g[f"initial_state/rigid_object/{name}"]).items()
                    }
                scene.reset_to(state, env_ids=None, is_relative=True)
                robot.set_joint_position_target(torch.from_numpy(init_robot["joint_position"][:1]).to(env.device))

                T = q_rec.shape[0]
                targets = q_rec[:, idx].copy()
                if args_cli.hand_source == "recorded_action":
                    # Kommandierte Handziele der Aufnahme (Pink-IK-Action: 14 Arm-Pose-Werte, dann 14 Handziele).
                    a_rec = np.asarray(g["actions"])
                    assert a_rec.shape == (T, 28), a_rec.shape
                    for j, name in enumerate(HAND_JOINTS_ACTION_ORDER):
                        targets[:, DEX3_ARM_HAND_JOINT_NAMES_ORDERED.index(name)] = a_rec[:, 14 + j]
                cube_rec = np.stack([np.asarray(g[f"states/rigid_object/{n}/root_pose"])[:, :3] for n in DYNAMIC_OBJECTS], 1)
                hd = load_hand_dist(args_cli.hand_dist_logs, f"{path.split('/')[-1].split('.')[0]}_{ep}", T)
                targets[:, hand], label_info = transform_hand_labels(
                    targets[:, hand], cube_rec, poses, 1.0 / env.step_dt, args_cli, hand_limits_hard, hd)
                if args_cli.label_npz_dir:
                    z = np.load(os.path.join(args_cli.label_npz_dir, f"{path.split('/')[-1].split('.')[0]}_{ep}.npz"))
                    lab, r = z["action"], (1.0 / env.step_dt) / float(z["fps"])
                    K = len(lab)
                    t_pos = np.clip(np.arange(T) / r, 0, K - 1)
                    targets = np.stack([np.interp(t_pos, np.arange(K), lab[:, d]) for d in range(lab.shape[1])], 1)
                    if args_cli.exec_hand_resample == "hold":
                        targets[:, hand] = lab[np.minimum(np.floor(np.arange(T) / r + 1e-9).astype(int), K - 1)][:, hand]
                    label_info = {"label_npz": True, "label_frames": int(K)}
                elif args_cli.label_fps:
                    # Wie resample_lerobot_synth_fps.py: label[k] = Ziel bei 50-Hz-Index (k+1)*r - 1 (Arme
                    # = Folgezustand, Haende = Kommando), danach wie ChunkExecutor.resample: Env-Schritt t
                    # bekommt label bei k = t / r.
                    r = (1.0 / env.step_dt) / args_cli.label_fps
                    pos = label_positions(T, r, args_cli.label_phase)
                    K = len(pos)
                    lab = np.stack([np.interp(pos, np.arange(T), targets[:, d]) for d in range(targets.shape[1])], 1)
                    lab[:, hand] = downsample_hands(targets[:, hand], pos, r, args_cli.hand_label_resample, poses)
                    t_pos = np.clip(np.arange(T) / r, 0, K - 1)
                    targets = np.stack([np.interp(t_pos, np.arange(K), lab[:, d]) for d in range(lab.shape[1])], 1)
                    if args_cli.exec_hand_resample == "hold":
                        targets[:, hand] = lab[np.minimum(np.floor(np.arange(T) / r + 1e-9).astype(int), K - 1)][:, hand]
                if args_cli.hand_gain != 1.0:
                    q_open = q_rec[0, idx][hand]
                    targets[:, hand] = q_open + args_cli.hand_gain * (targets[:, hand] - q_open)
                err_arm, err_hand, success, steps, frames, q_log = [], [], False, 0, [], []
                for t in range(T + args_cli.settle_steps):
                    target = targets[min(t, T - 1)]
                    _, _, terminated, truncated, _ = env.step(torch.from_numpy(target).float().unsqueeze(0).to(env.device))
                    steps = t + 1
                    if t == 0:
                        phases.reset()  # Wuerfel-Starthoehe nach dem ersten Physik-Schritt (reset_to puffert)
                    q_now = robot.data.joint_pos[0, idx].cpu().numpy()
                    phases.update(t, q_now, target)
                    q_log.append(q_now)
                    if args_cli.video_dir:
                        frames.append(video_frame(scene))
                    if t < T:
                        q_sim = robot.data.joint_pos[0, idx].cpu().numpy()
                        err_arm.append(np.abs(q_sim[arm] - target[arm]).mean())
                        # Tracking immer gegen den aufgezeichneten Zustand (nicht gegen das Kommando).
                        err_hand.append(np.abs(q_sim[hand] - q_rec[t][idx][hand]).mean())
                    if env.termination_manager.get_term("success")[0].item():
                        success = True
                        phases.mark_success(t)
                        break
                    if terminated.any() or truncated.any():
                        break
                cube_err = {}
                for name in DYNAMIC_OBJECTS:
                    rec_final = np.asarray(g[f"states/rigid_object/{name}/root_pose"][-1, :3])
                    sim_final = (scene[name].data.root_pos_w[0] - scene.env_origins[0]).cpu().numpy()
                    cube_err[name] = round(float(np.linalg.norm(sim_final - rec_final)), 4)
                r = {
                    "file": path.split("/")[-1],
                    "episode": ep,
                    "demo_steps": T,
                    "steps": steps,
                    "success": success,
                    "arm_tracking_mae_rad": float(np.mean(err_arm)),
                    "arm_tracking_max_rad": float(np.max(err_arm)),
                    "hand_tracking_mae_rad": float(np.mean(err_hand)),
                    "hand_tracking_max_rad": float(np.max(err_hand)),
                    "cube_final_pos_err_m": cube_err,
                    **phases.summary(),
                    **label_info,
                }
                if args_cli.log_dir:
                    os.makedirs(args_cli.log_dir, exist_ok=True)
                    np.savez_compressed(os.path.join(args_cli.log_dir, f"{path.split('/')[-1].split('.')[0]}_{ep}.npz"),
                                        targets=targets, q=np.asarray(q_log), q_rec=q_rec[:, idx], cube_rec=cube_rec,
                                        success=success, **phases.arrays())
                if args_cli.video_dir:
                    import imageio

                    os.makedirs(args_cli.video_dir, exist_ok=True)
                    tag = "success" if success else "fail"
                    vpath = os.path.join(args_cli.video_dir, f"{path.split('/')[-1].split('.')[0]}_{ep}_{args_cli.hand_source}_g{args_cli.hand_gain}_{tag}.mp4")
                    imageio.mimwrite(vpath, frames, fps=args_cli.video_fps, quality=8)
                    r["video"] = vpath
                results.append(r)
                print(f"[replay] {r}")

    summary = {
        "task": args_cli.task,
        "hand_source": args_cli.hand_source,
        "hand_gain": args_cli.hand_gain,
        "label_fps": args_cli.label_fps,
        "label_phase": args_cli.label_phase,
        "hand_label_resample": args_cli.hand_label_resample,
        "exec_hand_resample": args_cli.exec_hand_resample,
        "hand_squeeze_label": args_cli.hand_squeeze_label,
        "hand_grip_template": args_cli.hand_grip_template,
        "hand_squeeze_mode": args_cli.hand_squeeze_mode,
        "label_npz_dir": args_cli.label_npz_dir,
        "hand_template_pre_s": args_cli.hand_template_pre_s,
        "hand_poses_json": args_cli.hand_poses_json,
        "diag": {"cube_friction": args_cli.diag_cube_friction, "finger_friction": args_cli.diag_finger_friction,
                 "cube_mass": args_cli.diag_cube_mass},
        "hand_joint_limits_env_order": hand_limits.tolist(),  # Soft-Grenzen (Faktor 0,9)
        "hand_joint_limits_hard_env_order": hand_limits_hard.tolist(),
        "num_episodes": len(results),
        "num_success": sum(r["success"] for r in results),
        "arm_tracking_mae_rad": float(np.mean([r["arm_tracking_mae_rad"] for r in results])),
        "hand_tracking_mae_rad": float(np.mean([r["hand_tracking_mae_rad"] for r in results])),
        "phase_rates": phase_rates(results),
        "episodes": results,
    }
    with open(args_cli.results_file, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"[replay] SUMMARY {summary['num_success']}/{summary['num_episodes']} success, "
          f"arm MAE {summary['arm_tracking_mae_rad']:.4f} rad, hand MAE {summary['hand_tracking_mae_rad']:.4f} rad, "
          f"phases {summary['phase_rates']}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
