"""Skript-Experte, Einzelgriff (SFT-Plan, Schritt 6b.1): ein Arm, ein Wuerfel, Real-Greifvorlage.

Ablauf pro Versuch in der Eval-Env (JointSpaceV2, Gelenkziele):

1. Reset, Wuerfel-Pose zufaellig verschieben (``--xy_range``), 0,5 s Settle.
2. Vorgreifposition: Handgelenk ueber der Greifpose (``--pre_dz``), Min-Jerk in ``--t_pre`` s.
3. Absenken auf die Greifpose (``--t_descend`` s, Real-Daten: Ankunft -> Griff ~0,6 s).
4. Schliessen auf die Handpose ``--hand`` (Default ``template`` = Real-Greifvorlage) in ``--t_close`` s.
5. Anheben um ``--lift_dz`` (Default 10 cm) in ``--t_lift`` s, dann ``--t_hold`` s halten.

Greifpose (seit E1.2): Ein IK-Punkt (``--tcp``, Default ``thumb_middle``) = Mitte zwischen Daumen- und
Zeige-/Mittelfingerspitze bei geschlossener Handpose wird auf die Wuerfelmitte (+ ``--grasp_offset``)
gefahren. Orientierung = Demo-Orientierung (Median aus den Synth-Replays, ``--grasp_rel``), gedreht um
``--grasp_rot`` (Grad, Welt-Achsen) und mit der Wuerfel-Gier (``--yaw_range``, modulo 90 Grad).
``--tcp wrist`` ist das alte Verhalten (Handgelenk mit Demo-Relativpose). Waehrend der Anfahrt oeffnet
die Hand ueber die Startpose hinaus (``--open_extra``). Die IK ist ein gedaempftes Least-Squares-Verfahren
(pinocchio) auf den 7 Gelenken des aktiven Arms; der andere Arm und die Hueftgelenke bleiben stehen.
``--contact_diag`` loggt Kontaktkraft, Reibung und Kontaktpunkt je Handglied (E1.1).

Erfolg (``lift``): Wuerfel am Ende der Haltephase >= ``--success_dz`` ueber der Starthoehe.
Gate laut Plan: >= 90 % ueber 50 zufaellige Posen, Physik A und B (``--diag_*`` wie im Replay).

    ./isaaclab.sh -p cubestack_scripted_grasp.py --enable_pinocchio --headless --num_trials 50 \\
        --hand_poses_json hand_poses.json --grasp_rel grasp_rel.npy --results_file out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2")
parser.add_argument("--num_trials", type=int, default=50)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--cube", default="cube_red", choices=["cube_red", "cube_yellow", "cube_green"])
parser.add_argument("--side", default="auto", choices=["auto", "left", "right"],
                    help="auto: Wuerfel bei y < 0 -> rechte Hand, sonst linke")
parser.add_argument("--xy_range", type=float, default=0.03, help="Wuerfel-Verschiebung je Achse, gleichverteilt +-")
parser.add_argument("--hand", default="template", choices=["template", "grasp", "sim_grasp"])
parser.add_argument("--hand_poses_json", required=True)
parser.add_argument("--grasp_rel", required=True, help="grasp_rel.npy: Handgelenk relativ zum Wuerfel (Synth-Demos)")
parser.add_argument("--grasp_offset", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    help="Korrektur der Greifposition (m, Roboter-Rahmen), z.B. 0 0 -0.01")
parser.add_argument("--tcp", default="thumb_middle", choices=["wrist", "thumb_index", "thumb_middle", "thumb_fingers"],
                    help="IK-Punkt, der auf die Wuerfelmitte (+ --grasp_offset) gefahren wird: Mitte zwischen "
                         "Daumen- und Zeige-/Mittelfingerspitze (bei geschlossener Handpose --hand) oder das "
                         "Handgelenk mit der Demo-Relativpose (alt)")
parser.add_argument("--open_extra", type=float, default=0.5,
                    help="Vorform: Hand waehrend der Anfahrt ueber die Startpose hinaus oeffnen, "
                         "q_open + a*(q_open - q_close), auf die Gelenkgrenzen begrenzt (0 = Startpose)")
parser.add_argument("--hand_close_pose", type=float, nargs=7, default=None,
                    help="Schliesspose der aktiven Hand (7 Gelenke, Env-Reihenfolge thumb_0..2, index_0..1, middle_0..1) "
                         "statt --hand, z.B. Pad-Pinch -0.349 -0.26 0 0.307 0.208 1.571 0")
parser.add_argument("--preshape", default="extrapolate", choices=["extrapolate", "flex"],
                    help="extrapolate: q_open + a*(q_open - q_close) (spreizt den Daumen ueber thumb_0); "
                         "flex: Schliesspose mit gestreckten Beugegelenken (thumb_1 + --thumb_open, "
                         "middle_0 - --finger_open), thumb_0 bleibt auf dem Schliesswert")
parser.add_argument("--strategy", default="random", choices=["cli", "pad_middle", "pad_index", "random"],
                    help="Greifstrategie: cli = --tcp/--hand_close_pose/--grasp_rot/--preshape wie angegeben; "
                         "pad_middle/pad_index = Pad-Pinch Daumen-Mittel- bzw. Daumen-Zeigefinger aus STRATEGIES "
                         "(ueberschreibt tcp, Schliesspose, Drehung, Vorform); random = je Versuch zufaellig")
parser.add_argument("--thumb_open", type=float, default=0.6)
parser.add_argument("--finger_open", type=float, default=1.2)
parser.add_argument("--close_squeeze", type=float, default=0.0,
                    help="Schliessziel ueber die Handpose --hand hinaus: q_close + d*(q_close - q_open), auf die "
                         "Gelenkgrenzen begrenzt; der PD-Fehler gegen den Wuerfel erzeugt Greifkraft. Der IK-Punkt "
                         "bleibt aus der unveraenderten Handpose (0 = aus)")
parser.add_argument("--thumb_open_extra", type=float, default=0.0,
                    help="zusaetzliche Oeffnung nur der Daumengelenke in der Vorform (wie --open_extra, addiert)")
parser.add_argument("--approach_back", type=float, default=0.0,
                    help="Absenken mit waagerechtem Versatz (m) zur Daumenseite, damit der Daumen vor der "
                         "Wuerfelseite bleibt; danach waagerecht in --t_approach s an die Greifpose (0 = senkrecht)")
parser.add_argument("--t_approach", type=float, default=0.5)
parser.add_argument("--wrist_fb", type=float, default=0.0,
                    help="Rueckfuehrung der Handgelenkposition beim Heben/Halten: IK-Ziel += k * integrierter Fehler "
                         "(Soll - FK des gemessenen Arms) je Schritt; 0 = aus")
parser.add_argument("--grasp_rot", type=float, nargs=3, default=[-30.0, -15.0, -15.0],
                    help="Drehung der Greiforientierung (Grad, Welt-Achsen x y z) gegenueber der Demo-Orientierung")
parser.add_argument("--yaw_range", type=float, default=0.0,
                    help="Wuerfel-Gier zufaellig +- Grad; die Greiforientierung dreht mit (modulo 90 Grad)")
parser.add_argument("--pre_dz", type=float, default=0.08)
parser.add_argument("--lift_dz", type=float, default=0.10)
parser.add_argument("--success_dz", type=float, default=0.08)
parser.add_argument("--t_pre", type=float, default=1.5)
parser.add_argument("--t_descend", type=float, default=0.6)
parser.add_argument("--t_close", type=float, default=0.5)
parser.add_argument("--t_lift", type=float, default=1.0)
parser.add_argument("--t_hold", type=float, default=2.0)
parser.add_argument("--urdf", default="/tmp/g1_29dof_with_hand_only_kinematics.urdf")
parser.add_argument("--diag_cube_friction", type=float, default=None)
parser.add_argument("--diag_finger_friction", type=float, default=None)
parser.add_argument("--diag_cube_mass", type=float, default=None)
parser.add_argument("--results_file", required=True)
parser.add_argument("--log_dir", default=None, help="npz je Versuch (Wuerfel, Gelenke, Ziele)")
parser.add_argument("--video_dir", default=None,
                    help="MP4 je Versuch (2x2-Raster Kopf-/Handgelenkkameras wie im Eval); braucht --enable_cameras")
parser.add_argument("--contact_diag", action="store_true", default=False,
                    help="Kontaktsensoren an allen Handgliedern gegen Wuerfel und Tisch (Kraft, Reibung, "
                         "Kontaktpunkt) loggen und Materialwerte ausgeben (nur Messung)")
parser.add_argument("--enable_pinocchio", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401  (vor dem AppLauncher importieren, wie im Replay)
app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pinocchio as pin  # noqa: E402
import torch  # noqa: E402

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.locomanipulation.pick_place  # noqa: F401,E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.manager_based.locomanipulation.pick_place.fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2 import (  # noqa: E402
    DEX3_ARM_HAND_JOINT_NAMES_ORDERED,
)
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubestack_hand_labels import closure, load_poses  # noqa: E402

ARM = {"left": slice(0, 7), "right": slice(7, 14)}
HAND = {"left": slice(14, 21), "right": slice(21, 28)}
# Pad-Pinch-Strategien (rechte Hand, Env-Reihenfolge thumb_0..2, index_0..1, middle_0..1).
# close: Schliesspose (Pads gegenueber, Spalt ~4 cm), pre: Vorform-Delta auf close (flex, thumb_0 fest),
# rot: Zusatzdrehung rpy [Grad] auf die Demo-Orientierung. Herleitung: pad_search*.py / orient_search*.py (E1.2).
STRATEGIES = {
    "pad_middle": dict(tcp="thumb_middle", close=[-0.349, -0.26, 0.0, 0.307, 0.208, 1.571, 0.0],
                       pre=[0.0, 0.6, 0.0, 0.0, 0.0, -1.2, 0.0], rot=[-30.0, -15.0, 15.0]),
    "pad_index": dict(tcp="thumb_index", close=[-0.947, -0.654, 0.0, 0.873, 0.776, 0.0, 0.0],
                      pre=[0.0, 0.6, 0.0, -0.9, 0.0, 0.0, 0.0], rot=[-60.0, -15.0, 15.0]),
}
PREFIX = "g1_29dof_with_hand_rev_1_0_"
BASE_POS = np.array([0.0, 0.0, 0.85])  # Roboter-Root (Becken) in der Env, ohne Rotation
# Kontaktpunkte der Fingerspitzen im jeweiligen Gliedrahmen (m). Aus den Sim-Kontaktpunkten der
# E1.1-Diagnose bestimmt (rechte Hand, Streuung <= 4 mm); index_1 wie middle_1 (gleiche Bauform).
# Linke Hand nicht kalibriert.
TIP_OFFSET = {"thumb_2": np.array([-0.0033, 0.0363, -0.0110]),
              "index_1": np.array([0.0473, 0.0029, 0.0011]),
              "middle_1": np.array([0.0473, 0.0029, 0.0011])}


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class ArmIK:
    """Gedaempfte Least-Squares-IK fuer ein Handgelenk; Ziel im Becken-Rahmen (= Modell-Ursprung)."""

    def __init__(self, urdf: str):
        self.m = pin.buildModelFromUrdf(urdf)
        self.d = self.m.createData()
        self.qi = [self.m.joints[self.m.getJointId(n)].idx_q for n in DEX3_ARM_HAND_JOINT_NAMES_ORDERED[:14]]
        self.vi = [self.m.joints[self.m.getJointId(n)].idx_v for n in DEX3_ARM_HAND_JOINT_NAMES_ORDERED[:14]]
        self.frame = {s: self.m.getFrameId(f"{PREFIX}{s}_wrist_yaw_link") for s in ("left", "right")}
        self.lo = self.m.lowerPositionLimit[self.qi]
        self.hi = self.m.upperPositionLimit[self.qi]
        self.qh = [self.m.joints[self.m.getJointId(n)].idx_q for n in DEX3_ARM_HAND_JOINT_NAMES_ORDERED[14:]]

    def tips_in_wrist(self, hand_q: np.ndarray, side: str) -> dict:
        """Fingerspitzen (Kontaktpunkte, TIP_OFFSET) im Handgelenkrahmen fuer eine Handpose (7 Gelenke)."""
        q = pin.neutral(self.m)
        q[self.qh[HAND[side].start - 14:HAND[side].stop - 14]] = hand_q
        pin.framesForwardKinematics(self.m, self.d, q)
        W = self.d.oMf[self.frame[side]]
        return {k: W.actInv(self.d.oMf[self.m.getFrameId(f"{PREFIX}{side}_hand_{k}_link")].act(t))
                for k, t in TIP_OFFSET.items()}

    def tcp_in_wrist(self, hand_q: np.ndarray, side: str, mode: str) -> np.ndarray:
        t = self.tips_in_wrist(hand_q, side)
        other = {"thumb_index": t["index_1"], "thumb_middle": t["middle_1"],
                 "thumb_fingers": 0.5 * (t["index_1"] + t["middle_1"])}[mode]
        return 0.5 * (t["thumb_2"] + other)

    def fk(self, arm_q: np.ndarray, side: str) -> pin.SE3:
        q = pin.neutral(self.m)
        q[self.qi] = arm_q
        pin.framesForwardKinematics(self.m, self.d, q)
        return self.d.oMf[self.frame[side]].copy()

    def solve(self, arm_q: np.ndarray, side: str, target: pin.SE3, iters: int = 5, damp: float = 1e-3,
              w_rot: float = 0.5) -> tuple[np.ndarray, float]:
        q = pin.neutral(self.m)
        q[self.qi] = arm_q
        cols = [self.vi[i] for i in range(14)][ARM[side]]
        err = np.inf
        for _ in range(iters):
            pin.framesForwardKinematics(self.m, self.d, q)
            cur = self.d.oMf[self.frame[side]]
            e = pin.log6(cur.actInv(target)).vector  # lokaler Fehler (v, w)
            e[3:] *= w_rot
            err = float(np.linalg.norm(target.translation - cur.translation))
            J = pin.computeFrameJacobian(self.m, self.d, q, self.frame[side], pin.LOCAL)[:, cols]
            J[3:] *= w_rot
            dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), e)
            idx = [self.qi[i] for i in range(14)][ARM[side]]
            q[idx] = np.clip(q[idx] + dq, self.lo[ARM[side]], self.hi[ARM[side]])
        return q[self.qi].copy(), err


def grid_frame(env) -> np.ndarray:
    """2x2-Raster aus Kopf- und Handgelenkkameras (wie eval_cubestack_groot.make_grid_frame)."""
    ob = env.obs_buf["policy"]

    def img(k):
        x = ob[k][0].cpu().numpy()
        if x.shape[0] in (3, 4):  # CHW -> HWC
            x = np.transpose(x[:3], (1, 2, 0))
        if x.dtype != np.uint8:
            x = (x * 255 if x.max() <= 1.0 else x).clip(0, 255).astype(np.uint8)
        return x[..., :3]

    top = np.concatenate([img("cam_left_high"), img("cam_right_high")], axis=1)
    bot = np.concatenate([img("cam_left_wrist"), img("cam_right_wrist")], axis=1)
    return np.concatenate([top, bot], axis=0)


def main():
    rng = np.random.default_rng(args_cli.seed)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.recorders = None
    for key in ("cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist", "cam_top_down"):
        if args_cli.video_dir and key != "cam_top_down":
            continue  # Kameras fuer das Video behalten
        if hasattr(env_cfg.scene, key):
            setattr(env_cfg.scene, key, None)
        if hasattr(env_cfg.observations.policy, key):
            setattr(env_cfg.observations.policy, key, None)
    for name in ("cube_red", "cube_yellow", "cube_green"):
        spawn = getattr(env_cfg.scene, name).spawn
        if args_cli.diag_cube_friction is not None:
            spawn.physics_material.static_friction = args_cli.diag_cube_friction
            spawn.physics_material.dynamic_friction = args_cli.diag_cube_friction
        if args_cli.diag_cube_mass is not None:
            spawn.mass_props.mass = args_cli.diag_cube_mass
    if args_cli.diag_finger_friction is not None:
        ev = env_cfg.events.increase_gripper_friction.params
        ev["static_friction_range"] = ev["dynamic_friction_range"] = (args_cli.diag_finger_friction,) * 2
    cube_prim = {"cube_red": "CubeRed", "cube_yellow": "CubeYellow", "cube_green": "CubeGreen"}[args_cli.cube]
    if args_cli.contact_diag:
        from isaaclab.sensors import ContactSensorCfg

        env_cfg.scene.robot.spawn.activate_contact_sensors = True
        for sd in ("left", "right"):
            setattr(env_cfg.scene, f"diag_contact_{sd}", ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + sd + "_hand/" + sd + "_hand_.*_link",
                filter_prim_paths_expr=["{ENV_REGEX_NS}/" + cube_prim, "{ENV_REGEX_NS}/Table"],
                track_contact_points=True, track_friction_forces=True, max_contact_data_count_per_prim=8,
                update_period=0.0, history_length=1,
            ))
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    dt = env.step_dt
    robot, cube = env.scene["robot"], env.scene[args_cli.cube]
    diag_info = {}
    if args_cli.contact_diag:
        rob_mat = robot.root_physx_view.get_material_properties()[0].cpu().numpy()  # (Shapes, 3)
        cube_mat = cube.root_physx_view.get_material_properties()[0].cpu().numpy()
        ap = env_cfg.scene.robot.spawn.articulation_props
        diag_info = {
            "robot_shape_materials_unique": np.unique(rob_mat.round(3), axis=0).tolist(),
            "cube_shape_materials": np.unique(cube_mat.round(3), axis=0).tolist(),
            "cube_friction_combine_mode": getattr(env_cfg.scene, args_cli.cube).spawn.physics_material.friction_combine_mode,
            "cube_contact_offset": getattr(env_cfg.scene, args_cli.cube).spawn.collision_props.contact_offset,
            "cube_rest_offset": getattr(env_cfg.scene, args_cli.cube).spawn.collision_props.rest_offset,
            "cube_mass": float(cube.root_physx_view.get_masses()[0].sum()),
            "robot_solver_position_iterations": ap.solver_position_iteration_count,
            "robot_solver_velocity_iterations": ap.solver_velocity_iteration_count,
            "finger_friction_event": {k: env_cfg.events.increase_gripper_friction.params[k]
                                      for k in ("static_friction_range", "dynamic_friction_range")},
            "physics_dt": env_cfg.sim.dt, "decimation": env_cfg.decimation,
        }
        print(f"[grasp] DIAG {diag_info}", flush=True)
        diag_sensors = {sd: env.scene[f"diag_contact_{sd}"] for sd in ("left", "right")}
    poses = load_poses(args_cli.hand_poses_json)
    rel = np.load(args_cli.grasp_rel, allow_pickle=True).item()
    grasp_rel = {}
    for s, v in rel.items():
        v = np.asarray(v)
        qx = np.median(v[:, 3:], 0)
        qx /= np.linalg.norm(qx)
        grasp_rel[s] = (np.median(v[:, :3], 0), pin.Quaternion(qx[3], qx[0], qx[1], qx[2]).toRotationMatrix())
    ik = ArmIK(args_cli.urdf)
    jids = [robot.joint_names.index(nm) for nm in DEX3_ARM_HAND_JOINT_NAMES_ORDERED]
    lim = robot.data.joint_pos_limits[0, jids].cpu().numpy()  # (28, 2) harte Grenzen, Env-Reihenfolge
    n = lambda t: max(1, int(round(t / dt)))  # noqa: E731
    phases = [("pre", n(args_cli.t_pre)), ("descend", n(args_cli.t_descend))]
    if args_cli.approach_back > 0:
        phases.append(("approach", n(args_cli.t_approach)))
    phases += [("close", n(args_cli.t_close)), ("lift", n(args_cli.t_lift)), ("hold", n(args_cli.t_hold))]
    i_close_end = sum(st for nm, st in phases if nm != "lift" and nm != "hold") - 1
    trials = []
    for trial in range(args_cli.num_trials):
        env.reset()
        shift = rng.uniform(-args_cli.xy_range, args_cli.xy_range, 2)
        pose = cube.data.root_state_w[:, :7].clone()
        pose[0, 0] += float(shift[0])
        pose[0, 1] += float(shift[1])
        yaw = float(rng.uniform(-args_cli.yaw_range, args_cli.yaw_range)) if args_cli.yaw_range > 0 else 0.0
        if yaw:
            qy = torch.tensor([np.cos(np.radians(yaw) / 2), 0, 0, np.sin(np.radians(yaw) / 2)],
                              dtype=pose.dtype, device=pose.device)
            w0, v0 = pose[0, 3], pose[0, 4:7]
            w1, v1 = qy[0], qy[1:]
            pose[0, 3] = w1 * w0 - torch.dot(v1, v0)
            pose[0, 4:7] = w1 * v0 + w0 * v1 + torch.cross(v1, v0, dim=0)
        cube.write_root_pose_to_sim(pose)
        cube.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
        q0 = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy().copy()
        a = q0.copy()
        for _ in range(25):  # Settle
            env.step(torch.tensor(a, dtype=torch.float32, device=env.device).unsqueeze(0))
        c0 = cube.data.root_pos_w[0].cpu().numpy() - env.scene.env_origins[0].cpu().numpy()
        side = args_cli.side if args_cli.side != "auto" else ("right" if c0[1] < 0 else "left")
        off, R = grasp_rel[side]
        # Wuerfel-Gier (modulo 90 Grad, Wuerfel symmetrisch) dreht die Greifpose um die Hochachse mit
        qc = cube.data.root_quat_w[0].cpu().numpy()  # wxyz
        cyaw = np.arctan2(2 * (qc[0] * qc[3] + qc[1] * qc[2]), 1 - 2 * (qc[2] ** 2 + qc[3] ** 2))
        cyaw = (cyaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        R_yaw = pin.rpy.rpyToMatrix(0.0, 0.0, cyaw)
        strat = (args_cli.strategy if args_cli.strategy != "random"
                 else str(rng.choice(sorted(STRATEGIES))))
        if strat == "cli":
            tcp_mode, rot = args_cli.tcp, args_cli.grasp_rot
            h_close = (np.asarray(args_cli.hand_close_pose, dtype=float) if args_cli.hand_close_pose is not None
                       else np.asarray(poses[side][args_cli.hand]))
        else:
            st_ = STRATEGIES[strat]
            tcp_mode, rot, h_close = st_["tcp"], st_["rot"], np.asarray(st_["close"], dtype=float)
        R = R_yaw @ pin.rpy.rpyToMatrix(*np.radians(rot)) @ R
        # Kalibrierung Modell -> Sim: Handgelenkpose aus der Sim gegen die FK (pinocchio) des gemessenen Arms.
        # Das URDF-Modell liegt gegenueber der Sim um ~4,4 cm versetzt (E1.2-Befund); Weltziele werden
        # deshalb mit T_corr ins Modell umgerechnet. (Die alte Handgelenk-Relativpose stammt aus derselben
        # FK und braucht keine Korrektur.)
        q_cal = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy().copy()
        bi = robot.body_names.index(f"{side}_wrist_yaw_link")
        p_sim = (robot.data.body_pos_w[0, bi] - env.scene.env_origins[0]).cpu().numpy().astype(np.float64)
        qs = robot.data.body_quat_w[0, bi].cpu().numpy().astype(np.float64)  # wxyz
        T_sim = pin.SE3(pin.Quaternion(*[float(x) for x in qs]).toRotationMatrix(), p_sim)
        T_corr = T_sim * ik.fk(q_cal[:14], side).inverse()  # Modell-Rahmen -> Welt
        calib = {"calib_offset_cm": np.round(100 * T_corr.translation, 2).tolist(),
                 "calib_rot_deg": round(float(np.degrees(np.linalg.norm(pin.log3(T_corr.rotation)))), 2)}
        if tcp_mode == "wrist":
            T_w_tcp = pin.SE3.Identity()
            tcp_goal = c0 - BASE_POS + R_yaw @ off + np.asarray(args_cli.grasp_offset)
            to_wrist = lambda p: pin.SE3(R, p) * T_w_tcp.inverse()  # noqa: E731
        else:
            T_w_tcp = pin.SE3(np.eye(3), ik.tcp_in_wrist(h_close, side, tcp_mode))
            tcp_goal = c0 + np.asarray(args_cli.grasp_offset)  # Welt: Wuerfelmitte
            # Orientierung R ist im Modell-Rahmen definiert (Demo-Orientierung aus der FK)
            R_w = T_corr.rotation @ R
            to_wrist = lambda p: T_corr.inverse() * (pin.SE3(R_w, p) * T_w_tcp.inverse())  # noqa: E731
        h_open = q0[HAND[side]].copy()
        lo_h, hi_h = lim[HAND[side], 0], lim[HAND[side], 1]
        ex = np.full(7, args_cli.open_extra)
        ex[:3] += args_cli.thumb_open_extra  # Daumengelenke thumb_0..2 (Env-Reihenfolge)
        if strat != "cli":
            h_pre = np.clip(h_close + np.asarray(STRATEGIES[strat]["pre"]), lo_h, hi_h)
        elif args_cli.preshape == "flex":
            h_pre = np.clip(h_close + np.array([0, args_cli.thumb_open, 0, 0, 0, -args_cli.finger_open, 0]), lo_h, hi_h)
        else:
            h_pre = np.clip(h_open + ex * (h_open - h_close), lo_h, hi_h)
        h_cmd = np.clip(h_close + args_cli.close_squeeze * (h_close - h_pre), lo_h, hi_h)  # Schliessziel
        back = np.zeros(3)
        if args_cli.approach_back > 0:
            tips_pre = ik.tips_in_wrist(h_pre, side)
            v = (T_corr.rotation @ R) @ (tips_pre["thumb_2"] - T_w_tcp.translation)
            v[2] = 0.0
            back = args_cli.approach_back * v / max(np.linalg.norm(v), 1e-6)
        T_grasp = to_wrist(tcp_goal)
        T_back = to_wrist(tcp_goal + back)
        T_pre = to_wrist(tcp_goal + back + np.array([0, 0, args_cli.pre_dz]))
        T_lift = to_wrist(tcp_goal + np.array([0, 0, args_cli.lift_dz]))
        q_now = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy().copy()
        T_start = ik.fk(q_now[:14], side)
        arm_cmd = q_now[:14].copy()
        log = {k: [] for k in ("cube", "q", "a", "ik_err", "phase")}
        dlog = {k: [] for k in ("force", "fric", "cpos", "link_pos", "cube_quat")}
        frames = []
        fb = np.zeros(3)
        for name, steps in phases:
            src = {"pre": T_start, "descend": T_pre, "approach": T_back, "close": T_grasp, "lift": T_grasp,
                   "hold": T_lift}[name]
            dst = {"pre": T_pre, "descend": T_back, "approach": T_grasp, "close": T_grasp, "lift": T_lift,
                   "hold": T_lift}[name]
            for k in range(steps):
                s = min_jerk((k + 1) / steps)
                tgt = pin.SE3(_slerp(src.rotation, dst.rotation, s), (1 - s) * src.translation + s * dst.translation)
                if args_cli.wrist_fb > 0 and name in ("lift", "hold"):
                    q_meas = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy()
                    fb += args_cli.wrist_fb * (tgt.translation - ik.fk(q_meas[:14], side).translation)
                    tgt = pin.SE3(tgt.rotation, tgt.translation + fb)
                arm_cmd, err = ik.solve(arm_cmd, side, tgt)
                a = q0.copy()  # anderer Arm und andere Hand bleiben in der Startpose
                a[ARM[side]] = arm_cmd[ARM[side]]
                if name == "pre":
                    a[HAND[side]] = (1 - s) * h_open + s * h_pre
                elif name in ("descend", "approach"):
                    a[HAND[side]] = h_pre
                elif name == "close":
                    a[HAND[side]] = (1 - s) * h_pre + s * h_cmd
                else:
                    a[HAND[side]] = h_cmd
                env.step(torch.tensor(a, dtype=torch.float32, device=env.device).unsqueeze(0))
                cp = cube.data.root_pos_w[0].cpu().numpy() - env.scene.env_origins[0].cpu().numpy()
                q = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy()
                log["cube"].append(cp)
                log["q"].append(q.copy())
                log["a"].append(a.copy())
                log["ik_err"].append(err)
                log["phase"].append(name)
                if args_cli.video_dir:
                    frames.append(grid_frame(env))
                if args_cli.contact_diag:
                    sen = diag_sensors[side]
                    dlog["force"].append(sen.data.force_matrix_w[0].cpu().numpy())  # (Glieder, [Wuerfel, Tisch], 3)
                    dlog["fric"].append(torch.nan_to_num(sen.data.friction_forces_w[0]).cpu().numpy())
                    dlog["cpos"].append(sen.data.contact_pos_w[0].cpu().numpy() - env.scene.env_origins[0].cpu().numpy())
                    bids = [robot.body_names.index(n) for n in sen.body_names]
                    dlog["link_pos"].append(robot.data.body_pos_w[0, bids].cpu().numpy() - env.scene.env_origins[0].cpu().numpy())
                    dlog["cube_quat"].append(cube.data.root_quat_w[0].cpu().numpy())
        cz = np.array(log["cube"])[:, 2]
        hold_n = phases[-1][1]
        dz_end = float(cz[-1] - c0[2])
        q_arr = np.array(log["q"])
        # Rutschen: Wuerfelhoehe relativ zum Handgelenk (FK des gemessenen Arms) waehrend Heben + Halten
        ph_arr = np.array(log["phase"])
        lh = np.where((ph_arr == "lift") | (ph_arr == "hold"))[0]
        rel_z = np.array([cz[i] - ik.fk(q_arr[i, :14], side).translation[2] for i in lh])
        slip = float(np.max(np.abs(rel_z - rel_z[0])))
        held = bool(cz[-1] - c0[2] >= 0.02)
        # Pruefung in der Sim (ueber T_corr): IK-Punkt und tiefste Fingerspitze vor dem Schliessen
        i_pre_close = int(np.where(ph_arr == "close")[0][0]) - 1
        T_wr = T_corr * ik.fk(q_arr[i_pre_close, :14], side)
        tcp_w = T_wr.act(T_w_tcp.translation)
        tips_w = [T_wr.act(v) for v in ik.tips_in_wrist(q_arr[i_pre_close, HAND[side]], side).values()]
        table_z = c0[2] - 0.02
        check = {"tcp_vs_cube_center_cm_before_close": np.round(100 * (tcp_w - c0), 2).tolist(),
                 "tip_min_above_table_cm_before_close": round(float(100 * (min(t[2] for t in tips_w) - table_z)), 2)}
        res = {
            "trial": trial, "side": side, "shift_xy": shift.round(4).tolist(), "yaw_deg": round(yaw, 1), "strategy": strat,
            "slip_m": round(slip, 4) if held else None, **calib, **check,
            "lift": bool(dz_end >= args_cli.success_dz),
            "dz_end_m": round(dz_end, 4), "dz_max_m": round(float(cz.max() - c0[2]), 4),
            "dz_min_hold_m": round(float(cz[-hold_n:].min() - c0[2]), 4),
            "ik_err_max_m": round(float(np.max(log["ik_err"])), 4),
            "closure_state_hold": round(float(np.median(closure(q_arr[-hold_n:, HAND[side]], poses[side]))), 3),
            # Schliessgrad gegen die eigene Schliesspose: Anteil des Wegs Vorform -> Schliesspose (1 = erreicht)
            "closure_vs_close_pose_hold": round(float(np.median(1.0 - np.linalg.norm(q_arr[-hold_n:, HAND[side]] - h_close, axis=1)
                                                               / max(np.linalg.norm(h_pre - h_close), 1e-6))), 3),
            "cube_xy_push_before_lift_m": round(float(np.linalg.norm(np.array(log["cube"])[
                i_close_end, :2] - c0[:2])), 4),
        }
        trials.append(res)
        if args_cli.video_dir and frames:
            import imageio

            os.makedirs(args_cli.video_dir, exist_ok=True)
            vp = os.path.join(args_cli.video_dir, f"trial_{trial:03d}_{'lift' if res['lift'] else 'fail'}.mp4")
            imageio.mimwrite(vp, frames, fps=int(round(1.0 / dt)), quality=8)
            print(f"[grasp] Video: {vp}", flush=True)
        print(f"[grasp] {res}", flush=True)
        if args_cli.log_dir:
            os.makedirs(args_cli.log_dir, exist_ok=True)
            extra = {}
            if args_cli.contact_diag:
                extra = {k: np.array(v) for k, v in dlog.items()}
                extra["link_names"] = np.array(diag_sensors[side].body_names)
                extra["filter_names"] = np.array([cube_prim, "Table"])
            np.savez(os.path.join(args_cli.log_dir, f"trial_{trial:03d}.npz"), cube=np.array(log["cube"]),
                     q=q_arr, a=np.array(log["a"]), ik_err=np.array(log["ik_err"]), phase=np.array(log["phase"]),
                     **extra)
    rate = float(np.mean([t["lift"] for t in trials]))
    out = {"task": args_cli.task, "args": {k: v for k, v in vars(args_cli).items() if isinstance(v, (int, float, str, list, type(None)))},
           "lift_rate": rate, "num_trials": len(trials), "trials": trials, "diag": diag_info}
    os.makedirs(os.path.dirname(args_cli.results_file) or ".", exist_ok=True)
    json.dump(out, open(args_cli.results_file, "w"), indent=1)
    print(f"[grasp] SUMMARY lift {sum(t['lift'] for t in trials)}/{len(trials)} ({100 * rate:.0f} %)", flush=True)
    env.close()


def _slerp(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    return R0 @ pin.exp3(s * pin.log3(R0.T @ R1))


if __name__ == "__main__":
    main()
    app.close()
