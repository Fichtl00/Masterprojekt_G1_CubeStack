"""Skript-Experte, Gesamtaufgabe (Expertenphase E2/E3): drei Wuerfel stapeln, Rot -> Gelb -> Gruen.

Ablauf pro Episode in der Eval-Env (JointSpaceV2, Gelenkziele):

1. Reset (Wuerfel-Randomisierung ueber ``--cube_dr``, Default ``wide`` = CUBESTACK_CUBE_DR=wide), Settle.
2. Je Wuerfel in fester Reihenfolge Rot, Gelb, Gruen (``--num_cubes`` begrenzt, 1 = nur Rot, E2):
   Arm-Wahl nach IK-Erreichbarkeit (bevorzugt die Tischseite des Wuerfels), Greifstrategie je Griff
   zufaellig (``--strategy random``: Pad-Pinch Daumen-Mittel- oder Daumen-Zeigefinger, siehe
   cubestack_expert_lib.STRATEGIES), dann die Phasen
   pre -> descend -> close -> lift -> carry -> place -> release -> retreat.
   Rot wird auf das Stapel-Band gesetzt, Gelb auf Rot, Gruen auf Gelb (Ziel = gemessene Lage des
   unteren Wuerfels). Der Versatz Wuerfel <-> IK-Punkt wird nach dem Anheben gemessen und beim
   Absetzen ausgeglichen. Der freie Arm faehrt waehrenddessen in die Startpose zurueck.
3. Erfolg: Stapelbedingung wie ``cubes_stacked_trihand`` (xy < 3 cm, Hoehe 4 cm +- 1 cm), am Ende
   nach dem Zurueckziehen gemessen (bzw. Abbruch der Env durch den Erfolgs-Term).

Greifpose wie cubestack_scripted_grasp.py (E1): IK-Punkt zwischen den Pads auf die Wuerfelmitte,
Orientierung = Demo-Orientierung * Strategie-Drehung * Wuerfel-Gier, Modell->Sim-Kalibrierung T_corr.
Linke Hand und linker Arm: exakte Spiegelung der rechten Seite (Gelenkvorzeichen/-reihenfolge in
cubestack_expert_lib), Orientierung R_l = M R_r M mit M = diag(1, -1, 1).

    CUBESTACK_ACTUATORS=teleop ./isaaclab.sh -p cubestack_scripted_expert.py --enable_pinocchio --headless \\
        --num_episodes 20 --grasp_rel grasp_rel.npy --urdf g1_29dof_with_hand_only_kinematics.urdf \\
        --results_file out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2")
parser.add_argument("--num_episodes", type=int, default=20)
parser.add_argument("--num_cubes", type=int, default=3, choices=[1, 2, 3], help="1 = nur Rot auf das Band (E2)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--cube_dr", default="wide", choices=["default", "wide"],
                    help="Wuerfel-Randomisierung der Env (CUBESTACK_CUBE_DR)")
parser.add_argument("--control_hz", type=int, default=None, choices=[50, 30],
                    help="Regeltakt ueberschreiben (Default: Env, seit 2026-12-14 30 Hz = Real-Datentakt; "
                         "50 = alter Takt dt 1/200, Dezimierung 4)")
parser.add_argument("--strategy", default="random", choices=["pad_middle", "pad_index", "random"])
parser.add_argument("--grasp_rel", required=True, help="grasp_rel.npy: Demo-Orientierung (rechte Hand)")
parser.add_argument("--urdf", required=True)
parser.add_argument("--pre_dz", type=float, default=0.08)
parser.add_argument("--carry_dz", type=float, default=0.07, help="Hoehe ueber dem Absetzziel beim Transport")
parser.add_argument("--release_dz", type=float, default=0.004, help="Absetzhoehe ueber der Sollhoehe")
parser.add_argument("--retreat_dz", type=float, default=0.08)
parser.add_argument("--t_pre", type=float, default=1.2)
parser.add_argument("--t_descend", type=float, default=0.6)
parser.add_argument("--t_close", type=float, default=0.5)
parser.add_argument("--t_lift", type=float, default=0.6)
parser.add_argument("--t_carry", type=float, default=1.2)
parser.add_argument("--t_place", type=float, default=0.7)
parser.add_argument("--t_release", type=float, default=0.4)
parser.add_argument("--t_retreat", type=float, default=0.5)
parser.add_argument("--t_return", type=float, default=1.0, help="Rueckfahrt des freien Arms in die Startpose")
parser.add_argument("--t_settle_end", type=float, default=0.6)
parser.add_argument("--close_squeeze", type=float, default=0.0)
parser.add_argument("--diag_cube_friction", type=float, default=None)
parser.add_argument("--diag_finger_friction", type=float, default=None)
parser.add_argument("--diag_cube_mass", type=float, default=None)
parser.add_argument("--results_file", required=True)
parser.add_argument("--hdf5_out", default=None,
                    help="Aufnahme im Isaac-Lab-HDF5-Schema (data/demo_i: actions, obs/robot_joint_pos, initial_state, "
                         "states) fuer rerender_cameras_hdf5.py + convert_hdf5_to_Lerobot.py; Terminierungen der Env aus")
parser.add_argument("--record_failed", action="store_true", default=False, help="auch Fehlschlaege speichern")
parser.add_argument("--speed_range", type=float, default=0.0,
                    help="Tempo je Episode: alle Phasendauern * U(1 - r, 1 + r) (E4: 0.2)")
parser.add_argument("--dart_sigma", type=float, default=0.0,
                    help="DART: glattes Rauschen [rad, Std je Gelenk] auf die ausgefuehrten Armziele, Label bleibt das "
                         "Expertenziel (E4). Stuetzwerte alle --dart_knot_s, dazwischen Min-Jerk-Interpolation "
                         "(Schritt-Rauschen machte den Zustand ruckig: Jerk 268 statt 9-24 der Labels)")
parser.add_argument("--dart_knot_s", type=float, default=0.5, help="DART: Abstand der Stuetzwerte in s")
parser.add_argument("--log_dir", default=None, help="npz je Episode (Wuerfel, Gelenke, Ziele, Phasen)")
parser.add_argument("--video_dir", default=None, help="MP4 je Episode (2x2-Kameraraster, --enable_cameras)")
parser.add_argument("--enable_pinocchio", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401
os.environ["CUBESTACK_CUBE_DR"] = args_cli.cube_dr
app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pinocchio as pin  # noqa: E402
import torch  # noqa: E402

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.locomanipulation.pick_place  # noqa: F401,E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.manager_based.locomanipulation.pick_place.fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2 import (  # noqa: E402
    CUBE_SIZE,
    DEX3_ARM_HAND_JOINT_NAMES_ORDERED,
    STACK_BAND_POS,
)
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubestack_expert_lib import (  # noqa: E402
    ARM, HAND, MIRROR, STRATEGIES, ArmIK, grid_frame, hand_pose, min_jerk, slerp,
)

ORDER = ("cube_red", "cube_yellow", "cube_green")
TABLE_Z = 0.82


def main():
    rng = np.random.default_rng(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.recorders = None
    if args_cli.control_hz == 30:
        env_cfg.sim.dt, env_cfg.decimation, env_cfg.sim.render_interval = 1 / 210, 7, 7
    elif args_cli.control_hz == 50:
        env_cfg.sim.dt, env_cfg.decimation, env_cfg.sim.render_interval = 1 / 200, 4, 2
    for key in ("cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist", "cam_top_down"):
        if args_cli.video_dir and key != "cam_top_down":
            continue
        if hasattr(env_cfg.scene, key):
            setattr(env_cfg.scene, key, None)
        if hasattr(env_cfg.observations.policy, key):
            setattr(env_cfg.observations.policy, key, None)
    for name in ORDER:
        spawn = getattr(env_cfg.scene, name).spawn
        if args_cli.diag_cube_friction is not None:
            spawn.physics_material.static_friction = args_cli.diag_cube_friction
            spawn.physics_material.dynamic_friction = args_cli.diag_cube_friction
        if args_cli.diag_cube_mass is not None:
            spawn.mass_props.mass = args_cli.diag_cube_mass
    if args_cli.diag_finger_friction is not None:
        ev = env_cfg.events.increase_gripper_friction.params
        ev["static_friction_range"] = ev["dynamic_friction_range"] = (args_cli.diag_finger_friction,) * 2
    if args_cli.hdf5_out:
        # Kein Auto-Reset mitten in der Aufnahme (Erfolg, Zeitlimit): Erfolg wird am Ende selbst geprueft
        for t_name in ("success", "time_out", "cube_dropping"):
            if hasattr(env_cfg.terminations, t_name):
                setattr(env_cfg.terminations, t_name, None)
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    dt = env.step_dt
    robot = env.scene["robot"]
    cubes = {nm: env.scene[nm] for nm in ORDER}
    origin = lambda: env.scene.env_origins[0].cpu().numpy()  # noqa: E731
    cube_pos = lambda nm: cubes[nm].data.root_pos_w[0].cpu().numpy() - origin()  # noqa: E731

    rel = np.load(args_cli.grasp_rel, allow_pickle=True).item()
    v = np.asarray(rel["right"])
    qx = np.median(v[:, 3:], 0)
    qx /= np.linalg.norm(qx)
    R_demo = pin.Quaternion(qx[3], qx[0], qx[1], qx[2]).toRotationMatrix()  # rechte Hand, Modellrahmen
    ik = ArmIK(args_cli.urdf, DEX3_ARM_HAND_JOINT_NAMES_ORDERED)
    jids = [robot.joint_names.index(nm) for nm in DEX3_ARM_HAND_JOINT_NAMES_ORDERED]
    lim = robot.data.joint_pos_limits[0, jids].cpu().numpy()
    speed = {"f": 1.0}  # Tempofaktor der Episode (--speed_range)
    n = lambda t: max(1, int(round(t * speed["f"] / dt)))  # noqa: E731
    h5 = None
    if args_cli.hdf5_out:
        import h5py

        os.makedirs(os.path.dirname(args_cli.hdf5_out) or ".", exist_ok=True)
        h5 = h5py.File(args_cli.hdf5_out, "w")
        h5.create_group("data")
        h5["data"].attrs["joint_order"] = "DEX3_ARM_HAND_JOINT_NAMES_ORDERED (= Real-Datensatz-Reihenfolge)"
        h5["data"].attrs["env_fps"] = 1.0 / dt
        h5["data"].attrs["source"] = "cubestack_scripted_expert.py"
    n_saved = 0

    def flat_state():
        st_ = env.scene.get_state(is_relative=True)
        return {f"{at}/{nm}/{k}": v[0].cpu().numpy().copy()
                for at, assets in st_.items() for nm, vals in assets.items() for k, v in vals.items()}
    stack_xy = np.asarray(STACK_BAND_POS[:2])

    episodes = []
    for ep in range(args_cli.num_episodes):
        env.reset()
        speed["f"] = float(rng.uniform(1 - args_cli.speed_range, 1 + args_cli.speed_range)) if args_cli.speed_range else 1.0
        noise = {"k": 0, "prev": np.zeros(14), "next": np.zeros(14)}
        q0 = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy().copy()
        for _ in range(25):
            env.step(torch.tensor(q0, dtype=torch.float32, device=env.device).unsqueeze(0))
        init = {nm: cube_pos(nm).round(4).tolist() for nm in ORDER}
        # Kalibrierung Modell -> Sim je Seite (Arme in der Startpose)
        q_cal = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy().copy()
        T_corr = {}
        for sd in ("left", "right"):
            bi = robot.body_names.index(f"{sd}_wrist_yaw_link")
            p_sim = (robot.data.body_pos_w[0, bi].cpu().numpy() - origin()).astype(np.float64)
            qs = robot.data.body_quat_w[0, bi].cpu().numpy().astype(np.float64)
            T_sim = pin.SE3(pin.Quaternion(*[float(x) for x in qs]).toRotationMatrix(), p_sim)
            T_corr[sd] = T_sim * ik.fk(q_cal[:14], sd).inverse()

        a = q0.copy()  # aktueller Befehl (28) = Label
        rec = {"actions": [], "obs": [], "states": [], "a_exec": []}
        init_state = flat_state() if h5 is not None else None
        log = {k: [] for k in ("cubes", "q", "a", "phase", "pick", "side", "ik_err")}
        frames = []
        picks = []
        state = {"done": False, "success_term": False}
        idle_ret = {}  # Seite -> (Startbefehl Arm, Startbefehl Hand, Schritt)

        def step(phase, pick_i, side, err):
            # freier Arm: Rueckfahrt in die Startpose (Arm + Hand) ueber t_return
            for sd, (a0, h0, k0) in list(idle_ret.items()):
                if sd == side:
                    continue
                s = min_jerk((k0 + 1) / n(args_cli.t_return))
                a[ARM[sd]] = (1 - s) * a0 + s * q0[ARM[sd]]
                a[HAND[sd]] = (1 - s) * h0 + s * q0[HAND[sd]]
                idle_ret[sd] = (a0, h0, k0 + 1)
            a_exec = a.copy()
            if args_cli.dart_sigma > 0:
                nk = max(1, int(round(args_cli.dart_knot_s / dt)))
                if noise["k"] % nk == 0:
                    noise["prev"], noise["next"] = noise["next"], args_cli.dart_sigma * rng.standard_normal(14)
                s_n = min_jerk((noise["k"] % nk + 1) / nk)
                noise["k"] += 1
                a_exec[:14] = np.clip(a[:14] + (1 - s_n) * noise["prev"] + s_n * noise["next"], lim[:14, 0], lim[:14, 1])
            if h5 is not None:
                rec["obs"].append(env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy().copy())
                rec["actions"].append(a.copy())
                rec["a_exec"].append(a_exec.copy())
            _, _, term, trunc, _ = env.step(torch.tensor(a_exec, dtype=torch.float32, device=env.device).unsqueeze(0))
            if h5 is not None:
                rec["states"].append(flat_state())
            log["cubes"].append(np.stack([cube_pos(nm) for nm in ORDER]))
            log["q"].append(env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy().copy())
            log["a"].append(a.copy())
            log["phase"].append(phase)
            log["pick"].append(pick_i)
            log["side"].append(side)
            log["ik_err"].append(err)
            if args_cli.video_dir:
                frames.append(grid_frame(env))
            if bool(term[0]) or bool(trunc[0]):
                state["done"] = True
                try:
                    state["success_term"] = bool(env.termination_manager.get_term("success")[0])
                except Exception:
                    pass
                state["reason"] = [nm for nm in env.termination_manager.active_terms
                                   if bool(env.termination_manager.get_term(nm)[0])]

        for pick_i, nm in enumerate(ORDER[:args_cli.num_cubes]):
            if state["done"]:
                break
            c0 = cube_pos(nm)
            qc = cubes[nm].data.root_quat_w[0].cpu().numpy()
            cyaw = np.arctan2(2 * (qc[0] * qc[3] + qc[1] * qc[2]), 1 - 2 * (qc[2] ** 2 + qc[3] ** 2))
            cyaw = float((cyaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
            strat = args_cli.strategy if args_cli.strategy != "random" else str(rng.choice(sorted(STRATEGIES)))
            st = STRATEGIES[strat]
            # Absetzziel (Wuerfelmitte, Welt): Band fuer Rot, sonst auf den zuletzt gesetzten Wuerfel
            if pick_i == 0:
                tgt = np.array([stack_xy[0], stack_xy[1], TABLE_Z + CUBE_SIZE / 2])
            else:
                tgt = cube_pos(ORDER[pick_i - 1]) + np.array([0, 0, CUBE_SIZE])

            def plan(side):
                h_close = hand_pose(st["close"], side)
                h_pre = np.clip(hand_pose(np.asarray(st["close"]) + np.asarray(st["pre"]), side),
                                lim[HAND[side], 0], lim[HAND[side], 1])
                h_cmd = np.clip(h_close + args_cli.close_squeeze * (h_close - h_pre),
                                lim[HAND[side], 0], lim[HAND[side], 1])
                tcp = ik.tcp_in_wrist(h_close, side, st["tcp"])
                T_w_tcp = pin.SE3(np.eye(3), tcp)
                # Orientierung im Modellrahmen der rechten Seite, links gespiegelt
                ysgn = 1.0 if side == "right" else -1.0
                Rr = lambda yaw: (pin.rpy.rpyToMatrix(0.0, 0.0, yaw)  # noqa: E731
                                  @ pin.rpy.rpyToMatrix(*np.radians(st["rot"])) @ R_demo)
                R_g = Rr(ysgn * cyaw) if side == "right" else MIRROR @ Rr(-cyaw) @ MIRROR
                R_p = Rr(0.0) if side == "right" else MIRROR @ Rr(0.0) @ MIRROR
                Tc = T_corr[side]

                def to_wrist(p, R):
                    return Tc.inverse() * (pin.SE3(Tc.rotation @ R, p) * T_w_tcp.inverse())

                Ts = {"grasp": to_wrist(c0, R_g), "pre": to_wrist(c0 + [0, 0, args_cli.pre_dz], R_g),
                      "lift": to_wrist(c0 + [0, 0, args_cli.pre_dz], R_g),
                      "carry": to_wrist(tgt + [0, 0, args_cli.carry_dz], R_p),
                      "place": to_wrist(tgt + [0, 0, args_cli.release_dz], R_p)}
                errs = [ik.solve(q0[:14], side, T, iters=80)[1] for T in Ts.values()]
                return dict(h_close=h_close, h_pre=h_pre, h_cmd=h_cmd, T_w_tcp=T_w_tcp, R_p=R_p,
                            to_wrist=to_wrist, Ts=Ts, ik_err=float(max(errs)))

            pref = "right" if c0[1] < 0 else "left"
            plans = {pref: plan(pref)}
            side = pref
            if plans[pref]["ik_err"] > 0.005:
                oth = "left" if pref == "right" else "right"
                plans[oth] = plan(oth)
                if plans[oth]["ik_err"] < plans[pref]["ik_err"]:
                    side = oth
            P = plans[side]
            # freier Arm faehrt zurueck, aktiver Arm wird aus der Rueckfahrt genommen
            oth = "left" if side == "right" else "right"
            if not np.allclose(a[ARM[oth]], q0[ARM[oth]]) or not np.allclose(a[HAND[oth]], q0[HAND[oth]]):
                idle_ret[oth] = (a[ARM[oth]].copy(), a[HAND[oth]].copy(), 0)
            idle_ret.pop(side, None)
            arm_cmd = a[:14].copy()
            T_start = ik.fk(arm_cmd, side)
            h_start = a[HAND[side]].copy()
            info = {"cube": nm, "side": side, "strategy": strat, "yaw_deg": round(float(np.degrees(cyaw)), 1),
                    "c0": c0.round(4).tolist(), "target": tgt.round(4).tolist(),
                    "plan_ik_err_mm": round(1000 * P["ik_err"], 1)}

            def run(phase, src, dst, steps, hand_fn):
                nonlocal arm_cmd
                for k in range(steps):
                    if state["done"]:
                        return
                    s = min_jerk((k + 1) / steps)
                    T = pin.SE3(slerp(src.rotation, dst.rotation, s),
                                (1 - s) * src.translation + s * dst.translation)
                    arm_cmd, err = ik.solve(arm_cmd, side, T)
                    a[ARM[side]] = arm_cmd[ARM[side]]
                    a[HAND[side]] = hand_fn(s)
                    step(phase, pick_i, side, err)

            Ts = P["Ts"]
            hp, hc = P["h_pre"], P["h_cmd"]
            run("pre", T_start, Ts["pre"], n(args_cli.t_pre), lambda s: (1 - s) * h_start + s * hp)
            run("descend", Ts["pre"], Ts["grasp"], n(args_cli.t_descend), lambda s: hp)
            run("close", Ts["grasp"], Ts["grasp"], n(args_cli.t_close), lambda s: (1 - s) * hp + s * hc)
            run("lift", Ts["grasp"], Ts["lift"], n(args_cli.t_lift), lambda s: hc)
            if state["done"]:
                picks.append(info)
                break
            # Versatz Wuerfel <-> IK-Punkt im Griff messen und beim Absetzen ausgleichen
            q_m = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy()
            tcp_w = (T_corr[side] * ik.fk(q_m[:14], side)).act(P["T_w_tcp"].translation)
            cz = cube_pos(nm)
            delta = cz - tcp_w
            info["lifted"] = bool(cz[2] - c0[2] >= 0.03)
            info["grip_offset_cm"] = np.round(100 * delta, 2).tolist()
            T_carry = P["to_wrist"](tgt + [0, 0, args_cli.carry_dz] - delta, P["R_p"])
            T_place = P["to_wrist"](tgt + [0, 0, args_cli.release_dz] - delta, P["R_p"])
            T_ret = P["to_wrist"](tgt + [0, 0, args_cli.retreat_dz] - delta, P["R_p"])
            run("carry", Ts["lift"], T_carry, n(args_cli.t_carry), lambda s: hc)
            run("place", T_carry, T_place, n(args_cli.t_place), lambda s: hc)
            run("release", T_place, T_place, n(args_cli.t_release), lambda s: (1 - s) * hc + s * hp)
            run("retreat", T_place, T_ret, n(args_cli.t_retreat), lambda s: hp)
            if state["done"]:
                # Env hat abgebrochen und zurueckgesetzt: Wuerfellage ist bereits die neue Episode
                info["place_err_xy_cm"] = info["place_err_z_cm"] = None
                info["placed"] = bool(state["success_term"])
            else:
                cp = cube_pos(nm)
                info["place_err_xy_cm"] = round(float(100 * np.linalg.norm(cp[:2] - tgt[:2])), 2)
                info["place_err_z_cm"] = round(float(100 * (cp[2] - tgt[2])), 2)
                info["placed"] = bool(info["place_err_xy_cm"] < 2.0 and abs(info["place_err_z_cm"]) < 1.0)
            picks.append(info)
            idle_ret[side] = (a[ARM[side]].copy(), a[HAND[side]].copy(), 0)  # zurueck, falls der andere Arm folgt
        # Ausklingen: beide Arme in die Startpose, dann Stapel pruefen
        side_last = None
        for _ in range(n(args_cli.t_settle_end)):
            if state["done"]:
                break
            step("settle", -1, side_last, 0.0)
        pos = {nm: cube_pos(nm) for nm in ORDER}

        def stacked(lo, up):
            d = pos[up] - pos[lo]
            return bool(np.linalg.norm(d[:2]) < 0.03 and abs(d[2] - CUBE_SIZE) < 0.01)

        if state["done"]:
            success = bool(state["success_term"])  # Env hat abgebrochen; Wuerfellage danach ist bereits neu
        elif args_cli.num_cubes == 3:
            success = stacked("cube_red", "cube_yellow") and stacked("cube_yellow", "cube_green")
        elif args_cli.num_cubes == 2:
            success = stacked("cube_red", "cube_yellow")
        else:
            success = bool(picks and picks[0].get("placed", False))
        if h5 is not None and (success or args_cli.record_failed):
            g = h5["data"].create_group(f"demo_{n_saved}")
            g.attrs["success"] = bool(success)
            g.attrs["num_samples"] = len(rec["actions"])
            g.attrs["expert_episode"] = ep
            g.attrs["speed_factor"] = speed["f"]
            g.attrs["dart_sigma"] = args_cli.dart_sigma
            g.attrs["strategies"] = json.dumps([p_["strategy"] for p_ in picks])
            g.attrs["sides"] = json.dumps([p_["side"] for p_ in picks])
            g.create_dataset("actions", data=np.asarray(rec["actions"], dtype=np.float32))
            g.create_dataset("actions_executed", data=np.asarray(rec["a_exec"], dtype=np.float32))
            g.create_dataset("obs/robot_joint_pos", data=np.asarray(rec["obs"], dtype=np.float32))
            for k in init_state:
                g.create_dataset(f"initial_state/{k}", data=init_state[k][None].astype(np.float32))
                g.create_dataset(f"states/{k}", data=np.stack([st_[k] for st_ in rec["states"]]).astype(np.float32),
                                 compression="gzip")
            h5.flush()
            n_saved += 1
        res = {"episode": ep, "success": success, "control_hz": round(1.0 / dt, 2), "speed": round(speed["f"], 3), "init": init, "picks": picks,
               "env_done": state["done"], "env_done_reason": state.get("reason"),
               "steps": len(log["phase"]), "duration_s": round(len(log["phase"]) * dt, 2)}
        episodes.append(res)
        print(f"[expert] {res}", flush=True)
        if args_cli.video_dir and frames:
            import imageio

            os.makedirs(args_cli.video_dir, exist_ok=True)
            vp = os.path.join(args_cli.video_dir, f"episode_{ep:03d}_{'ok' if success else 'fail'}.mp4")
            imageio.mimwrite(vp, frames, fps=int(round(1.0 / dt)), quality=8)
            print(f"[expert] Video: {vp}", flush=True)
        if args_cli.log_dir:
            os.makedirs(args_cli.log_dir, exist_ok=True)
            np.savez(os.path.join(args_cli.log_dir, f"episode_{ep:03d}.npz"),
                     cubes=np.array(log["cubes"]), q=np.array(log["q"]), a=np.array(log["a"]),
                     phase=np.array(log["phase"]), pick=np.array(log["pick"]),
                     side=np.array([s or "" for s in log["side"]]), ik_err=np.array(log["ik_err"]),
                     cube_order=np.array(ORDER), dt=dt)
    rate = float(np.mean([e["success"] for e in episodes]))
    n_p = sum(len(e["picks"]) for e in episodes)
    out = {"task": args_cli.task, "args": {k: v for k, v in vars(args_cli).items()
                                           if isinstance(v, (int, float, str, list, type(None)))},
           "success_rate": rate, "num_episodes": len(episodes),
           "pick_lift_rate": sum(p.get("lifted", False) for e in episodes for p in e["picks"]) / max(n_p, 1),
           "pick_place_rate": sum(p.get("placed", False) for e in episodes for p in e["picks"]) / max(n_p, 1),
           "episodes": episodes}
    os.makedirs(os.path.dirname(args_cli.results_file) or ".", exist_ok=True)
    json.dump(out, open(args_cli.results_file, "w"), indent=1)
    print(f"[expert] SUMMARY success {sum(e['success'] for e in episodes)}/{len(episodes)} ({100 * rate:.0f} %), "
          f"lift {100 * out['pick_lift_rate']:.0f} %, place {100 * out['pick_place_rate']:.0f} % je Griff", flush=True)
    if h5 is not None:
        h5["data"].attrs["total"] = n_saved
        h5.close()
        print(f"[expert] HDF5: {n_saved} Episoden -> {args_cli.hdf5_out}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
