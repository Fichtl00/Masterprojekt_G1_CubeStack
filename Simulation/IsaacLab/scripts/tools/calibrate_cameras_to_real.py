# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Kalibrierung der Policy-Kameras (Wrist- oder Kopfkameras) gegen reale Dataset-Frames.

Der Roboter wird in die Gelenkstellung realer Frames aus ``unitreerobotics/G1_Dex3_BlockStacking_Dataset``
gesetzt und die Kameras werden gerendert. Kamera-Offsets werden als lokale USD-Pose relativ zum
Montage-Link gesetzt (identisch zu ``CameraCfg.OffsetCfg``, ROS-Konvention), die Brennweite ueber das
``focalLength``-Attribut des Kamera-Prims -- viele Varianten in einem einzigen Isaac-Sim-Start.

Zielfunktion: IoU zwischen der Roboter-Instanzmaske der Sim (Kopfkamera: nur Hand-Prims) und der
dunklen Silhouette der schwarzen Dex3-Hand im realen Bild, minus Strafe fuer Roboterpixel naeher
als ``--min_depth`` (Kamera steckt in der Geometrie).

Modi:
  * ``--candidates_json``: rendert jede Kandidaten-Pose fuer jeden realen Frame (PNG + Overlay).
  * ``--optimize``: Koordinatensuche ueber (x, y, z, roll, pitch, yaw[, focal]) je Seite.

frames_json: [{"tag": "ep0_f240", "state": {"<isaac joint name>": rad, ...},
               "left_wrist_img": ..., "right_wrist_img": ..., "left_high_img": ..., "right_high_img": ...}]
candidates_json: [{"tag": "v1", "left": {"pos": [...], "rot": [w, x, y, z], "focal_length": f}, "right": {...}}]

Vorgehen und Ergebnisse: Dokumentation/Simulation/camera_calibration.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.stdout.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Camera extrinsics/focal calibration against real dataset frames")
parser.add_argument("--cam_group", choices=["wrist", "high"], default="wrist")
parser.add_argument("--task", type=str, default="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack")
parser.add_argument("--out_dir", type=str, default="cam_calib/out")
parser.add_argument("--frames_json", type=str, required=True)
parser.add_argument("--candidates_json", type=str, default=None)
parser.add_argument("--optimize", action="store_true", default=False)
parser.add_argument(
    "--grid_json",
    type=str,
    default=None,
    help='Rastersuche vor --optimize: {"<delta-index 0..6>": [werte]}, Index 1=dy, 2=dz, 3=Neigung, 6=Brennweite',
)
parser.add_argument("--opt_steps", type=float, nargs=7, default=[0.02, 0.02, 0.02, 8.0, 8.0, 8.0, 2.0])
parser.add_argument("--opt_iters", type=int, default=40)
parser.add_argument("--dark_threshold", type=int, default=75, help="max(R,G,B) darunter gilt als Hand (real)")
parser.add_argument("--min_depth_weight", type=float, default=5.0)
parser.add_argument("--aperture", type=float, default=None, help="horizontal_aperture der kalibrierten Kameras")
parser.add_argument("--near_clip", type=float, default=None, help="Near-Clip der kalibrierten Kameras in m")
parser.add_argument("--optimize_focal", action="store_true", default=False)
parser.add_argument("--start_tag", type=str, default=None, help="Kandidat als Startpose der Optimierung")
parser.add_argument("--min_depth", type=float, default=0.012, help="Roboterpixel naeher als das gelten als 'Kamera steckt in der Hand'")
parser.add_argument(
    "--sim_mask",
    choices=["seg", "dark"],
    default="seg",
    help="seg: Roboter-Instanzmaske (Kopfkamera: nur Hand-Prims); dark: Roboterpixel mit max(RGB) < dark_threshold",
)
parser.add_argument(
    "--blur",
    type=int,
    default=0,
    help="Box-Blur-Radius (Pixel nach Downsampling) fuer Soft-IoU; >0 glaettet die Zielfunktion fuer grosse Abweichungen",
)
parser.add_argument(
    "--ignore_bottom",
    type=float,
    default=0.0,
    help="Anteil der unteren Bildzeilen, die im IoU ignoriert werden (Kopfkamera: realer Boden unter der Tischkante ist ebenfalls dunkel)",
)
parser.add_argument("--render_steps", type=int, default=3)
parser.add_argument("--enable_pinocchio", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import imageio
import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.locomanipulation.pick_place  # noqa: F401
import isaaclab_tasks  # noqa: F401

CAM_KEYS = {side: f"cam_{side}_{args_cli.cam_group}" for side in ("left", "right")}
SEG = "instance_id_segmentation_fast"
DEPTH = "distance_to_image_plane"
DS = 4  # Downsampling fuer den IoU


def to_uint8(img: torch.Tensor) -> np.ndarray:
    img = img[0, ..., :3].cpu().numpy()
    if img.dtype != np.uint8:
        img = (img * 255).clip(0, 255).astype(np.uint8) if img.max() <= 1.5 else img.astype(np.uint8)
    return img


def box_blur(mask: np.ndarray, r: int) -> np.ndarray:
    """Separabler Box-Blur (Radius r) einer Binaermaske -> Werte in [0, 1]."""
    out = mask.astype(np.float32)
    if r <= 0:
        return out
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        hi = np.take(c, range(2 * r + 1, c.shape[axis]), axis=axis)
        lo = np.take(c, range(0, c.shape[axis] - 2 * r - 1), axis=axis)
        out = (hi - lo) / (2 * r + 1)
    return out


def soft_iou(a: np.ndarray, b: np.ndarray, r: int) -> float:
    a, b = box_blur(a, r), box_blur(b, r)
    return float(np.minimum(a, b).sum() / max(np.maximum(a, b).sum(), 1e-6))


def main():
    os.makedirs(args_cli.out_dir, exist_ok=True)
    with open(args_cli.frames_json) as f:
        frames = json.load(f)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    for key in ["cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist"]:
        getattr(env_cfg.scene, key).update_period = 0.0
    for key in CAM_KEYS.values():
        cam_cfg = getattr(env_cfg.scene, key)
        cam_cfg.update_period = 0.0
        cam_cfg.data_types = ["rgb", SEG, DEPTH]
        cam_cfg.colorize_instance_id_segmentation = False
        if args_cli.aperture is not None:
            cam_cfg.spawn.horizontal_aperture = args_cli.aperture
        if args_cli.near_clip is not None:
            cam_cfg.spawn.clipping_range = (args_cli.near_clip, cam_cfg.spawn.clipping_range[1])
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()

    scene, sim, robot = env.scene, env.sim, env.scene["robot"]
    dt = sim.get_physics_dt()
    robot_prefix = robot.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace(".*", "0")

    base = {side: getattr(env_cfg.scene, key).offset for side, key in CAM_KEYS.items()}
    focal0 = getattr(env_cfg.scene, CAM_KEYS["left"]).spawn.focal_length
    print("[calib] spawn:", getattr(env_cfg.scene, CAM_KEYS["left"]).spawn)
    print("[calib] envcfg offsets:", {s: (o.pos, o.rot, o.convention) for s, o in base.items()})

    real_masks = {}
    for fr in frames:
        for side in CAM_KEYS:
            img = imageio.imread(fr[f"{side}_{args_cli.cam_group}_img"])[..., :3]
            real_masks[(fr["tag"], side)] = img.max(axis=-1)[::DS, ::DS] < args_cli.dark_threshold

    def joint_vector(state):
        q = robot.data.default_joint_pos.clone()
        for name, val in state.items():
            q[0, robot.joint_names.index(name)] = val
        return q

    def set_focal(side, focal):
        scene[CAM_KEYS[side]]._sensor_prims[0].GetFocalLengthAttr().Set(float(focal))

    def set_offset(side, pos, rot):
        off_pos = torch.tensor([pos], dtype=torch.float32, device=env.device)
        off_rot = torch.tensor([rot], dtype=torch.float32, device=env.device)
        off_rot_gl = math_utils.convert_camera_frame_orientation_convention(off_rot, origin="ros", target="opengl")
        scene[CAM_KEYS[side]]._view.set_local_poses(off_pos, off_rot_gl)

    def render_frame(fr):
        q = joint_vector(fr["state"])
        qd = torch.zeros_like(q)
        for _ in range(args_cli.render_steps):
            robot.write_joint_state_to_sim(q, qd)
            robot.set_joint_position_target(q)
            scene.write_data_to_sim()
            sim.step(render=True)
            scene.update(dt)

    def robot_mask(side):
        cam = scene[CAM_KEYS[side]]
        ids = cam.data.output[SEG][0, ..., 0].cpu().numpy()
        id_to_labels = cam.data.info[0][SEG]["idToLabels"] if isinstance(cam.data.info, list) else cam.data.info[SEG]["idToLabels"]
        # Kopfkamera: real sind nur die Haende schwarz (Arme silbern) -> nur Hand-Prims zaehlen.
        robot_ids = [
            int(k)
            for k, v in id_to_labels.items()
            if str(v).startswith(robot_prefix)
            and (args_cli.cam_group == "wrist" or args_cli.sim_mask == "dark" or "_hand_" in str(v))
        ]
        mask = np.isin(ids, robot_ids)
        if args_cli.sim_mask == "dark":
            # Symmetrisch zum realen Bild: nur dunkle Roboterpixel (schwarze Haende/Unterarmteile),
            # gleiche Schwelle wie fuer die reale Maske.
            mask &= to_uint8(cam.data.output["rgb"]).max(axis=-1) < args_cli.dark_threshold
        depth = cam.data.output[DEPTH][0, ..., 0].cpu().numpy()
        inside = float((mask & (depth < args_cli.min_depth)).sum()) / mask.size
        return mask[::DS, ::DS], inside

    def evaluate(poses, save_tag=None):
        """poses: {side: (pos, rot[, focal])} -> {side: mittlerer IoU ueber alle Frames, minus Penalty}"""
        for side, pose in poses.items():
            set_offset(side, pose[0], pose[1])
            set_focal(side, pose[2] if len(pose) > 2 else focal0)
        scores = {side: [] for side in poses}
        for fr in frames:
            render_frame(fr)
            if save_tag:
                for key in ("cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist"):
                    rgb = to_uint8(scene[key].data.output["rgb"])
                    imageio.imwrite(os.path.join(args_cli.out_dir, f"{save_tag}_{fr['tag']}_{key}.png"), rgb)
            for side in poses:
                (sim_m, inside), real_m = robot_mask(side), real_masks[(fr["tag"], side)]
                rows = int(round(sim_m.shape[0] * (1.0 - args_cli.ignore_bottom)))
                iou = soft_iou(sim_m[:rows], real_m[:rows], args_cli.blur)
                scores[side].append(iou - args_cli.min_depth_weight * inside)
                if save_tag:
                    real = imageio.imread(fr[f"{side}_{args_cli.cam_group}_img"])[..., :3].copy()
                    full = np.repeat(np.repeat(sim_m, DS, 0), DS, 1)[: real.shape[0], : real.shape[1]]
                    real[full] = (0.5 * real[full] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
                    imageio.imwrite(os.path.join(args_cli.out_dir, f"{save_tag}_{fr['tag']}_overlay_{side}_{args_cli.cam_group}.png"), real)
        return {side: float(np.mean(v)) for side, v in scores.items()}

    start = {side: (list(o.pos), list(o.rot)) for side, o in base.items()}
    print("[calib] IoU envcfg:", evaluate(start, save_tag="envcfg"))

    if args_cli.candidates_json:
        with open(args_cli.candidates_json) as f:
            for cand in json.load(f):
                poses = {s: (cand[s]["pos"], cand[s]["rot"], cand[s].get("focal_length", focal0)) for s in CAM_KEYS if s in cand}
                print(f"[calib] IoU {cand['tag']}:", evaluate(poses, save_tag=cand["tag"]))
                if cand["tag"] == args_cli.start_tag:
                    start = {sd: (list(cand[sd]["pos"]), list(cand[sd]["rot"])) for sd in CAM_KEYS}
                    focal0 = cand["left"].get("focal_length", focal0)

    def apply(p0, r0, d):
        """Delta d = (dx, dy, dz [m], droll, dpitch, dyaw [deg] im Kameraframe, dfocal [mm])."""
        pos = [p0[i] + d[i] for i in range(3)]
        dq = math_utils.quat_from_euler_xyz(*(torch.tensor([math.radians(a)]) for a in d[3:6]))[0]
        rot = math_utils.quat_mul(torch.tensor([r0]), dq.unsqueeze(0))[0].tolist()
        return pos, rot, focal0 + d[6]

    delta = {side: [0.0] * 7 for side in CAM_KEYS}
    if args_cli.grid_json:
        # Grobe Rastersuche (z.B. Brennweite x Hoehe x Neigung), um aus lokalen Optima der
        # Koordinatensuche herauszukommen; bestes Delta je Seite ist Startpunkt fuer --optimize.
        import itertools

        with open(args_cli.grid_json) as f:
            grid = json.load(f)  # {"<index 0..6>": [werte, ...], ...}
        axes = sorted((int(k), v) for k, v in grid.items())
        best_grid = {s: (-1e9, None) for s in CAM_KEYS}
        for combo in itertools.product(*(v for _, v in axes)):
            d = [0.0] * 7
            for (i, _), val in zip(axes, combo):
                d[i] = val
            score = evaluate({s: apply(*start[s], d) for s in CAM_KEYS})
            print(f"[calib] grid {combo} IoU={score}")
            for s in CAM_KEYS:
                if score[s] > best_grid[s][0]:
                    best_grid[s] = (score[s], d)
        delta = {s: list(best_grid[s][1]) for s in CAM_KEYS}
        print("[calib] grid best:", {s: (round(best_grid[s][0], 4), best_grid[s][1]) for s in CAM_KEYS})

    if args_cli.optimize:
        n_par = 7 if args_cli.optimize_focal else 6
        steps = list(args_cli.opt_steps)
        best = evaluate({s: apply(*start[s], delta[s]) for s in CAM_KEYS})
        for it in range(args_cli.opt_iters):
            improved = False
            for i in range(n_par):
                for sign in (1, -1):
                    trial = {s: list(delta[s]) for s in CAM_KEYS}
                    for s in CAM_KEYS:
                        trial[s][i] += sign * steps[i]
                    score = evaluate({s: apply(*start[s], trial[s]) for s in CAM_KEYS})
                    for s in CAM_KEYS:
                        if score[s] > best[s] + 1e-4:
                            best[s], delta[s] = score[s], trial[s]
                            improved = True
            print(f"[calib] iter {it} steps={[round(v, 4) for v in steps]} IoU={best} delta={delta}")
            if not improved:
                steps = [v / 2 for v in steps]
                if steps[0] < 0.002:
                    break
        result = {s: dict(zip(("pos", "rot", "focal_length"), apply(*start[s], delta[s]))) for s in CAM_KEYS}
        print("[calib] RESULT", json.dumps(result))
        print("[calib] IoU best:", evaluate({s: tuple(result[s].values()) for s in CAM_KEYS}, save_tag="best"))
        with open(os.path.join(args_cli.out_dir, "best_offsets.json"), "w") as f:
            json.dump({"iou": best, **result}, f, indent=1)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
