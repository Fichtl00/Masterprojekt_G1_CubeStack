# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Gate E4, Replay: spielt die Labels einer Experten-Aufnahme (``actions``, ohne DART-Rauschen) offen in der
Eval-Env ab und prueft den Stapel am Ende (wie ``cubes_stacked_trihand``).

Pro Episode: Szenenzustand aus ``initial_state`` setzen (Roboter, Wuerfel; Tisch/Band aus der Env-Config),
Gelenkziele = Startpose, dann ``actions[t]`` je Schritt, danach ``--settle_s`` mit der letzten Action.
Gemessen in der Physik der Aufnahme (``--diag_*`` wie bei der Aufnahme setzen). Erfolgreich, wenn Rot-Gelb
und Gelb-Gruen gestapelt sind (xy < 3 cm, Hoehe 4 cm +- 1 cm).

    ./isaaclab.sh -p scripts/tools/replay_expert_hdf5.py --input_file expert.hdf5 --results_file replay.json \\
        --enable_pinocchio --headless
"""

import argparse
import json
import os
import sys

sys.stdout.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2")
parser.add_argument("--input_file", required=True)
parser.add_argument("--results_file", required=True)
parser.add_argument("--max_episodes", type=int, default=None)
parser.add_argument("--label", default="actions", choices=["actions", "actions_executed"])
parser.add_argument("--settle_s", type=float, default=0.6)
parser.add_argument("--static_assets", nargs="*", default=["table", "stack_band"])
parser.add_argument("--diag_cube_friction", type=float, default=None)
parser.add_argument("--diag_finger_friction", type=float, default=None)
parser.add_argument("--diag_cube_mass", type=float, default=None)
parser.add_argument("--reset_mode", default="expert", choices=["expert", "reset_to"])
parser.add_argument("--no_cube_reset_event", action="store_true", default=False)
parser.add_argument("--cube_sleep_threshold", type=float, default=None, help="Diagnose: PhysX-Schlafschwelle der Wuerfel")
parser.add_argument("--dump_dir", default=None, help="Debug: je Episode q und Wuerfelpositionen pro Schritt als npz")
parser.add_argument("--enable_pinocchio", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.locomanipulation.pick_place  # noqa: F401,E402
import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

ORDER = ("cube_red", "cube_yellow", "cube_green")


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.recorders = None
    for t_name in ("success", "time_out", "cube_dropping"):
        if hasattr(env_cfg.terminations, t_name):
            setattr(env_cfg.terminations, t_name, None)
    for key in ("cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist", "cam_top_down"):
        if hasattr(env_cfg.scene, key):
            setattr(env_cfg.scene, key, None)
        if hasattr(env_cfg.observations.policy, key):
            setattr(env_cfg.observations.policy, key, None)
    for name in ORDER:
        spawn = getattr(env_cfg.scene, name).spawn
        if args_cli.cube_sleep_threshold is not None:
            spawn.rigid_props.sleep_threshold = args_cli.cube_sleep_threshold
        if args_cli.diag_cube_friction is not None:
            spawn.physics_material.static_friction = args_cli.diag_cube_friction
            spawn.physics_material.dynamic_friction = args_cli.diag_cube_friction
        if args_cli.diag_cube_mass is not None:
            spawn.mass_props.mass = args_cli.diag_cube_mass
    if args_cli.diag_finger_friction is not None:
        ev = env_cfg.events.increase_gripper_friction.params
        ev["static_friction_range"] = ev["dynamic_friction_range"] = (args_cli.diag_finger_friction,) * 2
    # Wuerfel-Reset-Event aus: sonst schreibt reset_to die Wuerfel im selben Frame zweimal (Event, dann
    # initial_state), und ein Wuerfel sprang im ersten Schritt um ~9 cm (Replay 20 %, 15.12.).
    if args_cli.no_cube_reset_event:
        env_cfg.events.reset_cubes = None
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()
    scene = env.scene
    robot = scene["robot"]
    base_state = scene.get_state(is_relative=True)
    origin = scene.env_origins[0].cpu().numpy()
    n_settle = max(1, int(round(args_cli.settle_s / env.step_dt)))
    results = []
    with h5py.File(args_cli.input_file, "r") as f:
        demos = sorted(f["data"], key=lambda k: int(k.split("_")[1]))[:args_cli.max_episodes]
        for demo in demos:
            g = f["data"][demo]
            state = {at: dict(assets) for at, assets in base_state.items()}
            for at in g["initial_state"]:
                for nm in g["initial_state"][at]:
                    if nm in args_cli.static_assets:
                        continue
                    state[at][nm] = {k: torch.from_numpy(np.asarray(g["initial_state"][at][nm][k])).to(env.device)
                                     for k in g["initial_state"][at][nm]}
            if args_cli.reset_mode == "reset_to":
                # Achtung: Mit env.reset_to allein rutschten Wuerfel im ersten Schritt zur Position VOR dem
                # Teleport zurueck (diag_jump.py, 15.12.; Replay 20 %).
                env.reset_to(state, env_ids=None, is_relative=True)
                robot.set_joint_position_target(state["articulation"]["robot"]["joint_position"])
            else:
                # Wie bei der Aufnahme (cubestack_scripted_expert.py): env.reset() (Roboter -> Startpose), Wuerfel
                # als vollen Root-State schreiben (Pfad des Reset-Events), dann 25 Schritte Startpose halten.
                # initial_state wurde bei der Aufnahme NACH diesen 25 Schritten gespeichert.
                env.reset()
                # Erst parken (weit weg, getrennt), ein Physikschritt, dann Zielpose: Ueberlappte die Zielpose
                # eines Wuerfels mit der alten Pose eines anderen, drueckte PhysX ihn im ersten Schritt 7-18 cm
                # weg (Replay 20-40 %, 15.12.).
                for i, nm in enumerate(ORDER):
                    rs = torch.zeros(1, 13, device=env.device)
                    rs[0, :3] = scene.env_origins[0] + torch.tensor([1.5, -0.5 + 0.5 * i, 2.0], device=env.device)
                    rs[0, 3] = 1.0
                    scene[nm].write_root_state_to_sim(rs)
                env.sim.step(render=False)
                scene.update(env.physics_dt)
                for nm in ORDER:
                    rs = state["rigid_object"][nm]
                    rs = torch.cat([rs["root_pose"], torch.zeros_like(rs["root_velocity"])], dim=1).clone()
                    rs[:, :3] += scene.env_origins[0]
                    scene[nm].write_root_state_to_sim(rs)
                q0 = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].clone()
                for _ in range(25):
                    env.step(q0.unsqueeze(0))
            init_err = {nm: float(np.linalg.norm(scene[nm].data.root_pos_w[0].cpu().numpy() - origin
                                                 - state["rigid_object"][nm]["root_pose"][0, :3].cpu().numpy()))
                        for nm in ORDER}
            init_err["robot_q"] = float((robot.data.joint_pos[0] - state["articulation"]["robot"]["joint_position"][0])
                                        .abs().max())
            acts = np.asarray(g[args_cli.label], dtype=np.float32)
            dump = {"q": [], **{nm: [] for nm in ORDER}}
            for a in list(acts) + [acts[-1]] * n_settle:
                if args_cli.dump_dir:
                    dump["q"].append(robot.data.joint_pos[0].cpu().numpy().copy())
                    if len(dump["q"]) <= 3:
                        dump.setdefault("bodies", []).append(robot.data.body_pos_w[0].cpu().numpy() - origin)
                    for nm in ORDER:
                        dump[nm].append(scene[nm].data.root_pos_w[0].cpu().numpy() - origin)
                env.step(torch.from_numpy(a).to(env.device).unsqueeze(0))
            if args_cli.dump_dir:
                os.makedirs(args_cli.dump_dir, exist_ok=True)
                np.savez(os.path.join(args_cli.dump_dir, f"{demo}.npz"), body_names=np.array(robot.body_names),
                         **{k: np.asarray(v) for k, v in dump.items()})
            pos = {nm: scene[nm].data.root_pos_w[0].cpu().numpy() - origin for nm in ORDER}

            def stacked(lo, up):
                d = pos[up] - pos[lo]
                return bool(np.linalg.norm(d[:2]) < 0.03 and abs(d[2] - 0.04) < 0.01)

            ok = stacked("cube_red", "cube_yellow") and stacked("cube_yellow", "cube_green")
            results.append({"demo": demo, "success": ok, "steps": len(acts),
                            "init_err": {k: round(v, 5) for k, v in init_err.items()},
                            "final": {k: np.round(v, 4).tolist() for k, v in pos.items()}})
            print(f"[replay] {demo}: {'ok' if ok else 'FAIL'}", flush=True)
    rate = float(np.mean([r["success"] for r in results])) if results else 0.0
    out = {"input_file": args_cli.input_file, "label": args_cli.label, "control_hz": round(1 / env.step_dt, 2),
           "success_rate": rate, "n": len(results), "episodes": results,
           "physics": {k: getattr(args_cli, k) for k in ("diag_cube_friction", "diag_finger_friction", "diag_cube_mass")}}
    os.makedirs(os.path.dirname(args_cli.results_file) or ".", exist_ok=True)
    json.dump(out, open(args_cli.results_file, "w"), indent=1)
    print(f"[replay] SUMMARY {sum(r['success'] for r in results)}/{len(results)} ({100 * rate:.0f} %)", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
