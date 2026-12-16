"""Closed-loop evaluation of a GR00T N1.7 checkpoint (GR00T-LEAPP unitree_g1 registry joint
convention) against the Isaac Lab CubeStack JointSpaceV2 sim env. Head camera
(cam_left_high) only -- matches the training modality config
(Training/GR00T_Configs/cubestack_config_abs.py, or cubestack_config_abs_h40.py for
action-chunk-40 checkpoints).

Final submission model: "Expert-Mix 150k" (internal run X1c2, checkpoint-60000; 150k training
steps in total; HF: Fichtl00/GR00T-N1.7-CubeStack-X1, repo root), trained on lerobot_cubestack_x1
(541 synthetic expert + 50 real episodes). Action-chunk-40 models ("Expert-Mix Chunk-40") need
cubestack_config_abs_h40.py.

Same one-process-drives-env-and-talks-to-a-policy-server architecture as
eval_cubestack_unifolm_vla.py, but the policy server here is GR00T's own ZMQ
PolicyServer (gr00t/eval/run_gr00t_server.py, on the HOST), not a custom HTTP
server.

IMPORTANT joint-order remap: the JointSpaceV2 env's own action term and
observation (`arm_hand_joint_pos_ordered`) use DEX3_ARM_HAND_JOINT_NAMES_ORDERED
(real-dataset convention, hands grouped by side, thumb-first) -- but the GR00T
checkpoint was trained on data remapped into the GR00T-LEAPP unitree_g1 registry
hand convention (index,middle,thumb per side). State sent to GR00T and actions
received back must be permuted between these two conventions (see
ENV_TO_GROOT_PERM / its inverse below) -- arms are identical in both
conventions, only the 14 hand dims differ.

Terminal 1 - GR00T ZMQ server (on the HOST, Isaac-GR00T env):
    cd <GROOT_ROOT>
    python gr00t/eval/run_gr00t_server.py \
        --model-path <GROOT_OUTPUTS>/cubestack_x1c2/cubestack_x1c2/checkpoint-60000 \
        --embodiment-tag new_embodiment \
        --modality-config-path examples/CubeStack/cubestack_config_abs.py --port 5555

Terminal 2 - Evaluation (isaac-lab-base container, host networking; project tree synced to
/workspace/mp via eval_results/run_scripts/mp_sync.sh). Settings of the final evals:
physics B (friction 1.0, cube mass 0.1 kg), cube spawn range "wide", 40 s = 1200 steps at 30 Hz,
10 episodes, action horizon 4 with temporal ensembling:
    cd /workspace/isaaclab
    CUBESTACK_CUBE_DR=wide ./isaaclab.sh -p /workspace/mp/scripts/tools/eval_cubestack_groot.py \
        --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2 \
        --device cuda --num_episodes 10 --max_steps 1200 \
        --headless --enable_cameras --enable_pinocchio \
        --policy_fps 30 --action_horizon 4 --temporal_ensemble_m 0.01 \
        --hand_poses_json /workspace/mp/eval_results/data_diff/hand_poses.json --contact_sensors \
        --hand_mode latest --hand_resample hold \
        --diag_cube_friction 1.0 --diag_finger_friction 1.0 --diag_cube_mass 0.1 \
        --save_video --video_dir /workspace/mp/eval_v5/<NAME> --results_file /workspace/mp/eval_v5/<NAME>/results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="GR00T Closed-Loop Eval - CubeStack (JointSpaceV2)")
parser.add_argument("--task", type=str, default="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2")
parser.add_argument("--num_episodes", type=int, default=5)
parser.add_argument("--max_steps", type=int, default=None,
                    help="Schritte je Episode. Default: --max_seconds * Env-Takt")
parser.add_argument("--max_seconds", type=float, default=40.0,
                    help="Episodendauer in s (seit 2026-12-15 40 s, Experte braucht 15-24 s; vorher 10 s bzw. 20 s)")
parser.add_argument("--diag_cube_friction", type=float, default=None,
                    help="Physik B: Wuerfelreibung (statisch = dynamisch), z.B. 1.0; Default Env (A: 3,0/2,5)")
parser.add_argument("--diag_finger_friction", type=float, default=None, help="Physik B: Fingerreibung, z.B. 1.0")
parser.add_argument("--diag_cube_mass", type=float, default=None, help="Physik B: Wuerfelmasse in kg, z.B. 0.1")
parser.add_argument("--server_host", type=str, default="127.0.0.1")
parser.add_argument("--server_port", type=int, default=5555)
parser.add_argument("--action_horizon", type=int, default=16)
parser.add_argument("--instruction", type=str, default="Pick up the cubes and stack them.")
parser.add_argument("--results_file", type=str, default="/workspace/isaaclab/eval_results_groot.json")
parser.add_argument("--save_video", action="store_true", default=False)
parser.add_argument("--video_dir", type=str, default="/workspace/isaaclab/eval_videos_groot")
parser.add_argument("--video_fps", type=int, default=25)
parser.add_argument("--enable_pinocchio", action="store_true", default=False)
parser.add_argument(
    "--action_smoothing_alpha",
    type=float,
    default=1.0,
    help=(
        "Exponential smoothing factor applied to each received action, across the whole episode"
        " (persists across chunk boundaries): smoothed = alpha*raw + (1-alpha)*prev_smoothed."
        " 1.0 = no smoothing (raw action). Intended to reduce jumps at chunk boundaries and"
        " within-chunk jitter."
    ),
)
parser.add_argument("--hand_close_offset", type=float, default=0.0,
                    help="Zusatz-Schliessen (rad) fuer Zeige- und Mittelfinger beider Haende, nur wenn die Policy den Finger "
                         "schon in Schliessrichtung kommandiert (Rampe ueber --hand_close_ramp ab der Startpose)")
parser.add_argument("--hand_close_ramp", type=float, default=0.4,
                    help="rad Schliessweg ab Startpose, nach dem der volle Offset anliegt")
parser.add_argument(
    "--hand_action_multiplier",
    type=float,
    default=1.0,
    help=(
        "Scales the 14 hand-joint dims of each received action (env order, indices 14:28) by this"
        " factor before stepping the env. Hand joints are ~0 at the open pose and grow in magnitude"
        " toward closed, so >1.0 drives the fingers further closed than the model's raw prediction"
        " -- a cheap fix for 'hand stays too open, cube not grasped'."
    ),
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubestack_chunk_executor import add_executor_args, build_executor, load_hand_poses, motion_metrics  # noqa: E402
from cubestack_eval_logging import save_episode_log  # noqa: E402

add_executor_args(parser)
parser.add_argument("--hand_poses_json", type=str, default=None,
                    help="Offen-/Greifpose je Hand (Env-Reihenfolge, aus cubestack_data_diff.py) fuer die Phasenmetrik"
                    " grip_closed. Default: --hand_threshold_json, falls gesetzt.")
parser.add_argument("--start_pose", choices=["dataset", "zero"], default="dataset",
                    help="dataset: Env-Startpose (Unitree, DATASET_INIT_STATE); zero: alle Arm-/Handgelenke 0 wie in den"
                    " Synth-Teleop-Demos (Startpose-Diagnose). Bei zero werden 25 Schritte auf Null gehalten.")
parser.add_argument("--oracle_grasp", action="store_true", default=False,
                    help="Diagnose (Schritt 4): Modell steuert die Arme, Haende per Regel (cubestack_oracle_grasp.py);"
                    " braucht --hand_poses_json mit 'sim_grasp'")
parser.add_argument("--contact_sensors", action="store_true", default=False,
                    help="Finger-Wuerfel-Kontaktsensoren fuer grip_closed (cubestack_contacts.py, nur Messung)")
parser.add_argument("--no_episode_logs", action="store_true", default=False,
                    help="Keine npz-/PNG-Logs pro Episode (Hand-Command vs. Zustand, Phasen) neben results_file")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.enable_pinocchio:
    import pinocchio  # noqa: F401

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import gymnasium as gym

if args_cli.enable_pinocchio:
    import isaaclab_tasks.manager_based.locomanipulation.pick_place  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from isaaclab_tasks.manager_based.locomanipulation.pick_place.g1_dex3_cfg_1_cube_stack import DATASET_INIT_STATE

from cubestack_phase_metrics import PhaseTracker, phase_rates  # noqa: E402

INIT_STATE = np.asarray(DATASET_INIT_STATE, dtype=np.float32)
# Zeige-/Mittelfinger in Env-Reihenfolge (28) und ihre Schliessrichtung: rechts index_0/1 (24,25), middle_0/1
# (26,27) schliessen positiv; links middle_0/1 (17,18), index_0/1 (19,20) gespiegelt, schliessen negativ
# (cubestack_expert_lib.HAND_SIGN, Expertengriffe).
FINGER_IDX = np.array([17, 18, 19, 20, 24, 25, 26, 27])
FINGER_CLOSE_SIGN = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float32)


def apply_close_offset(a):
    """Zusatz-Schliessen, gewichtet mit dem schon kommandierten Schliessweg (offen: 0, ab Rampe: voll)."""
    if args_cli.hand_close_offset == 0.0:
        return a
    a = np.array(a, dtype=np.float32, copy=True)
    travel = FINGER_CLOSE_SIGN * (a[FINGER_IDX] - INIT_STATE[FINGER_IDX])
    w = np.clip(travel / args_cli.hand_close_ramp, 0.0, 1.0)
    a[FINGER_IDX] += FINGER_CLOSE_SIGN * args_cli.hand_close_offset * w
    return a
executor = None
phases = None
oracle = None
from isaaclab_tasks.manager_based.locomanipulation.pick_place.fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2 import (
    DEX3_ARM_HAND_JOINT_NAMES_ORDERED,
    reset_cubes_disjoint,
)

# ---------------------------------------------------------------------------
# Joint-order remap: env's DEX3 (real-dataset) hand convention <-> GR00T-LEAPP
# unitree_g1 registry hand convention. Arms (0:14) identical in both -- only
# the 14 hand dims (14:28) differ. Permutations verified by hand against both
# joint-name lists (see chat history).
# ---------------------------------------------------------------------------
LEFT_HAND_NEW_FROM_OLD = [5, 6, 3, 4, 0, 1, 2]   # env(thumb,thumb,thumb,mid,mid,idx,idx) -> groot(idx,idx,mid,mid,thumb,thumb,thumb)
RIGHT_HAND_NEW_FROM_OLD = [3, 4, 5, 6, 0, 1, 2]  # env(thumb,thumb,thumb,idx,idx,mid,mid) -> groot(idx,idx,mid,mid,thumb,thumb,thumb)
ENV_TO_GROOT_PERM = list(range(14)) + [14 + i for i in LEFT_HAND_NEW_FROM_OLD] + [21 + i for i in RIGHT_HAND_NEW_FROM_OLD]
GROOT_TO_ENV_PERM = list(np.argsort(ENV_TO_GROOT_PERM))

GROOT_STATE_GROUPS = ["left_arm", "right_arm", "left_hand", "right_hand"]
GROOT_STATE_RANGES = {"left_arm": (0, 7), "right_arm": (7, 14), "left_hand": (14, 21), "right_hand": (21, 28)}


# ---------------------------------------------------------------------------
# GR00T ZMQ client -- minimal reimplementation of gr00t.policy.server_client's
# wire protocol (ZMQ REQ/REP, msgpack_numpy framing), since the `gr00t` package
# itself is not installed in this container (separate uv env on the host).
# ---------------------------------------------------------------------------
class Gr00tZmqClient:
    def __init__(self, host="127.0.0.1", port=5555, timeout_ms=15000):
        import msgpack_numpy as mnp
        import zmq

        self._mnp = mnp
        self.context = zmq.Context()
        self.timeout_ms = timeout_ms
        self.url = f"tcp://{host}:{port}"
        self._init_socket()

    def _init_socket(self):
        import zmq

        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(self.url)

    def _call(self, endpoint: str, data: dict | None = None, requires_input: bool = True):
        import zmq

        request = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data
        try:
            self.socket.send(self._mnp.packb(request, default=self._mnp.encode))
            message = self.socket.recv()
        except zmq.error.Again:
            self._init_socket()
            raise
        if message == b"ERROR":
            raise RuntimeError("Server error. Make sure we are running the correct policy server.")
        response = self._mnp.unpackb(message, object_hook=self._mnp.decode, raw=False)
        if isinstance(response, dict) and "error" in response:
            raise RuntimeError(f"Server error: {response['error']}")
        return response

    def ping(self, retries=15, delay=3.0):
        for i in range(retries):
            try:
                self._call("ping", requires_input=False)
                print("Server erreichbar!")
                return True
            except Exception:
                print(f"Warte auf Server... ({i + 1}/{retries})")
                time.sleep(delay)
        return False

    def reset(self):
        try:
            self._call("reset", {"options": None})
        except Exception:
            pass

    def get_action(self, cam_img: np.ndarray, state_groot_order: np.ndarray, instruction: str) -> np.ndarray:
        """cam_img: (H,W,3) uint8. state_groot_order: (28,) float32, GR00T hand order."""
        observation = {
            "video": {"cam_left_high": cam_img[None, None, ...]},  # (B=1,T=1,H,W,C)
            "state": {},
            "language": {"annotation.human.action.task_description": [[instruction]]},
        }
        for key in GROOT_STATE_GROUPS:
            s, e = GROOT_STATE_RANGES[key]
            observation["state"][key] = state_groot_order[None, None, s:e].astype(np.float32)  # (1,1,7)

        response = self._call("get_action", {"observation": observation, "options": None})
        action_dict, _info = tuple(response)
        # action_dict[key]: (1, T=16, 7) -> concat groups in GROOT_STATE_GROUPS order -> (16, 28)
        horizon = np.asarray(action_dict[GROOT_STATE_GROUPS[0]]).shape[1]
        chunk = np.zeros((horizon, 28), dtype=np.float32)
        for key in GROOT_STATE_GROUPS:
            s, e = GROOT_STATE_RANGES[key]
            chunk[:, s:e] = np.asarray(action_dict[key])[0]
        # remap GR00T hand order -> env's actual DEX3 action-term order
        return chunk[:, GROOT_TO_ENV_PERM]


# ---------------------------------------------------------------------------
# Video / observation helpers
# ---------------------------------------------------------------------------
def cam_to_hwc_uint8(cam_tensor: torch.Tensor) -> np.ndarray:
    img = cam_tensor[0].cpu().numpy()
    img = (img * 255).clip(0, 255).astype(np.uint8)
    return np.transpose(img, (1, 2, 0))


def make_grid_frame(env) -> np.ndarray:
    obs_buf = env.obs_buf["policy"]
    top = np.concatenate(
        [cam_to_hwc_uint8(obs_buf["cam_left_high"]), cam_to_hwc_uint8(obs_buf["cam_right_high"])], axis=1
    )
    bottom = np.concatenate(
        [cam_to_hwc_uint8(obs_buf["cam_left_wrist"]), cam_to_hwc_uint8(obs_buf["cam_right_wrist"])], axis=1
    )
    return np.concatenate([top, bottom], axis=0)


def save_video(frames, episode, video_dir, fps=25, suffix=""):
    if not frames:
        return
    import imageio

    os.makedirs(video_dir, exist_ok=True)
    path = os.path.join(video_dir, f"episode_{episode:03d}{suffix}.mp4")
    imageio.mimwrite(path, frames, fps=fps, quality=8)
    print(f"  Video gespeichert: {path}")


# ---------------------------------------------------------------------------
# Episode loop
# ---------------------------------------------------------------------------
def hard_reset(env, max_settle=90, tol=0.02):
    """Szenen-Reset, der wirklich in der Physik ankommt.

    Befund 15.12.: Nach env.reset() zeigte die Beobachtung die Startpose, nach dem ersten Physikschritt stand der
    Arm aber wieder in der Endpose der vorigen Episode (bis 1,3 rad; alle Evals bis X1_short betroffen, Episode 1
    jeweils korrekt). Deshalb: Wuerfel parken, Startpose als Gelenkziel halten, bis der Roboter physisch dort
    ist, dann die Wuerfel neu streuen (Reset-Event der Env) und kurz setzen lassen (wie bei der Aufnahme).
    """
    env.reset()
    scene = env.scene
    cubes = ("cube_red", "cube_yellow", "cube_green")
    for i, nm in enumerate(cubes):
        rs = torch.zeros(1, 13, device=env.device)
        rs[0, :3] = scene.env_origins[0] + torch.tensor([1.5, -0.5 + 0.5 * i, 2.0], device=env.device)
        rs[0, 3] = 1.0
        scene[nm].write_root_state_to_sim(rs)
    target = INIT_STATE if args_cli.start_pose == "dataset" else np.zeros(28, dtype=np.float32)
    hold = torch.tensor(target, dtype=torch.float32, device=env.device).unsqueeze(0)
    dev = None
    for k in range(max_settle):
        env.step(hold)
        q_ord = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy()
        dev = float(np.abs(q_ord[:14] - target[:14]).max())  # Arme; Hand-Startpose liegt ~0,075 rad neben dem Ziel
        if k >= 10 and dev < tol:
            break
    reset_cubes_disjoint(env, torch.arange(env.num_envs, device=env.device))
    for _ in range(10):
        env.step(hold)
    env.episode_length_buf[:] = 0
    return k + 1, dev


def run_episode(env, client, episode):
    n_settle, settle_dev = hard_reset(env)
    print(f"  Reset: {n_settle} Halteschritte bis Startpose (Abw. {settle_dev:.3f} rad)", flush=True)
    client.reset()

    step = 0
    success = False
    success_step = -1
    t_start = time.perf_counter()
    frames = []

    print(f"  Episode {episode}: starte...", flush=True)
    if args_cli.save_video:
        frames.append(make_grid_frame(env))

    executor.reset()
    phases.reset()
    if oracle is not None:
        oracle.reset()
    q_log, a_log, raw_log = [], [], []
    infer_ms, overlap, chunk_len = [], [], []  # Inferenzzeit je Anfrage, TE-Ueberlappung je Schritt
    init_q = env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy()
    reset_max_dev = float(np.abs(init_q - (INIT_STATE if args_cli.start_pose == "dataset" else 0.0)).max())
    if reset_max_dev > 0.05:
        print(f"  WARNUNG: Roboter nach Reset {reset_max_dev:.3f} rad von der Startpose entfernt")

    while step < args_cli.max_steps:
        if executor.needs_query(step):
            obs_buf = env.obs_buf["policy"]
            env_state = obs_buf["arm_hand_joint_pos_ordered"][0].cpu().numpy()  # (28,) DEX3 order
            groot_state = env_state[ENV_TO_GROOT_PERM]
            cam_img = cam_to_hwc_uint8(obs_buf["cam_left_high"])
            try:
                t_q = time.perf_counter()
                action_chunk = client.get_action(cam_img, groot_state, args_cli.instruction)
                infer_ms.append(1000.0 * (time.perf_counter() - t_q))
            except Exception as e:
                print(f"  Fehler bei get_action (Step {step}): {e}")
                break
            if args_cli.hand_action_multiplier != 1.0:
                action_chunk[:, 14:28] *= args_cli.hand_action_multiplier
            executor.add_chunk(step, action_chunk)
            chunk_len.append(len(executor.chunks[-1][1]))

        a = executor.action(step)
        a = apply_close_offset(a)
        overlap.append(len(executor.chunks))
        if oracle is not None:
            a = oracle.apply(step, a)
        raw_log.append(executor.raw_action(step))
        action = torch.tensor(a, dtype=torch.float32, device=env.device).unsqueeze(0)
        _obs, _reward, terminated, truncated, _info = env.step(action)
        step += 1
        a_log.append(a)
        q_log.append(env.obs_buf["policy"]["arm_hand_joint_pos_ordered"][0].cpu().numpy())
        phases.update(step, q_log[-1], a)

        if args_cli.save_video:
            frames.append(make_grid_frame(env))

        if step % 50 == 0:
            print(f"    Step {step}/{args_cli.max_steps}...", flush=True)

        if env.termination_manager.get_term("success").any() and not success:
            success = True
            success_step = step
            phases.mark_success(step)
            print(f"  Erfolg bei Step {step}!")

        if terminated.any() or truncated.any():
            break

    duration = time.perf_counter() - t_start
    status = "ERFOLG" if success else "nicht erfolgreich"
    print(f"  Episode {episode}: {status} | {step} Steps | {duration:.1f}s")

    if args_cli.save_video:
        save_video(frames, episode, args_cli.video_dir, args_cli.video_fps, suffix="_grid")

    if not args_cli.no_episode_logs:
        save_episode_log(os.path.join(os.path.dirname(args_cli.results_file) or ".", "episode_logs"), episode,
                         np.asarray(q_log), np.asarray(a_log), np.asarray(raw_log), phases, executor.env_fps)

    return {
        "episode": episode,
        "success": success,
        "num_steps": step,
        "duration_s": round(duration, 2),
        "success_step": success_step,
        "reset_max_dev_rad": round(reset_max_dev, 4),
        **motion_metrics(np.asarray(q_log), np.asarray(a_log), executor.env_fps),
        **phases.summary(),
        # Rundlaufzeit Client -> Server -> Client (inkl. Bilduebertragung), ms
        "infer_ms_median": round(float(np.median(infer_ms)), 1) if infer_ms else None,
        "infer_ms_p95": round(float(np.percentile(infer_ms, 95)), 1) if infer_ms else None,
        "n_queries": len(infer_ms),
        "chunk_len_env_steps": int(np.median(chunk_len)) if chunk_len else None,
        # Anzahl gleichzeitig gemittelter Chunks pro Schritt (1 = kein Ensembling)
        "te_overlap_mean": round(float(np.mean(overlap)), 2) if overlap else None,
        "te_overlap_min": int(np.min(overlap)) if overlap else None,
        "te_overlap_max": int(np.max(overlap)) if overlap else None,
        **({"oracle_events": oracle.events} if oracle is not None else {}),
    }


def main():
    print("=" * 60)
    print("GR00T N1.7 - CubeStack Closed-Loop Eval (JointSpaceV2, head cam only)")
    print("=" * 60)
    print(f"  Task:        {args_cli.task}")
    print(f"  Server:      {args_cli.server_host}:{args_cli.server_port}")
    print(f"  Episoden:    {args_cli.num_episodes}")
    print(f"  Max Steps:   {args_cli.max_steps}")
    print(f"  Instruction: {args_cli.instruction!r}")
    print()

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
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
    print(f"  Wuerfel-DR:  CUBESTACK_CUBE_DR={os.environ.get('CUBESTACK_CUBE_DR', 'default')}, Physik "
          f"cube_mu={args_cli.diag_cube_friction}, finger_mu={args_cli.diag_finger_friction}, m={args_cli.diag_cube_mass}")
    if args_cli.contact_sensors:
        from cubestack_contacts import add_finger_contact_sensors

        add_finger_contact_sensors(env_cfg)
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()

    global executor, phases  # noqa: PLW0603
    env_fps = 1.0 / env.step_dt
    if args_cli.max_steps is None:
        args_cli.max_steps = int(round(args_cli.max_seconds * env_fps))
    # Env-Zeitlimit (episode_length_s = 20 s in der Env-Config) darf die Eval nicht vorzeitig abbrechen
    env.cfg.episode_length_s = args_cli.max_steps * env.step_dt + 10.0
    print(f"  Episodenlaenge: {args_cli.max_steps} Schritte = {args_cli.max_steps * env.step_dt:.1f} s "
          f"(Env-Zeitlimit {env.cfg.episode_length_s:.1f} s)")
    executor = build_executor(args_cli, env_fps)
    poses_json = args_cli.hand_poses_json or args_cli.hand_threshold_json
    contacts = None
    if args_cli.contact_sensors:
        from cubestack_contacts import FingerContacts

        contacts = FingerContacts(env)
    phases = PhaseTracker(env, hand_poses=load_hand_poses(poses_json) if poses_json else None, contacts=contacts)
    if args_cli.oracle_grasp:
        global oracle  # noqa: PLW0603
        from cubestack_hand_labels import load_poses
        from cubestack_oracle_grasp import OracleGrasp

        oracle = OracleGrasp(phases, load_poses(poses_json), INIT_STATE)
    print(f"  Env-Takt:    {env_fps:.1f} Hz, Max Steps {args_cli.max_steps} ({args_cli.max_steps / env_fps:.1f} s)")
    print(f"  Executor:    {executor.describe()}")
    print(f"  Aktuatoren:  CUBESTACK_ACTUATORS={os.environ.get('CUBESTACK_ACTUATORS', 'teleop')}")

    print(f"Verbinde mit GR00T Server {args_cli.server_host}:{args_cli.server_port}...")
    client = Gr00tZmqClient(host=args_cli.server_host, port=args_cli.server_port)

    if not client.ping():
        print("Server nicht erreichbar. Abbruch.")
        env.close()
        simulation_app.close()
        return

    print()
    results = [run_episode(env, client, ep) for ep in range(1, args_cli.num_episodes + 1)]

    n_success = sum(1 for r in results if r["success"])
    success_rate = n_success / len(results) if results else 0.0

    print()
    print("=" * 60)
    print(f"Ergebnis: {n_success}/{len(results)} Erfolge")
    print(f"Success Rate: {success_rate:.1%}")
    print(f"Phasen:       {phase_rates(results)}")
    print("=" * 60)

    summary = {
        "task": args_cli.task,
        "num_episodes": len(results),
        "num_success": n_success,
        "success_rate": success_rate,
        "hand_action_multiplier": args_cli.hand_action_multiplier,
        "hand_close_offset": args_cli.hand_close_offset,
        "hand_close_ramp": args_cli.hand_close_ramp,
        "action_smoothing_alpha": args_cli.action_smoothing_alpha,
        "action_horizon": args_cli.action_horizon,
        "executor": executor.describe(),
        "instruction": args_cli.instruction,
        "start_pose": args_cli.start_pose,
        "oracle_grasp": args_cli.oracle_grasp,
        "hand_poses_json": poses_json,
        "phase_rates": phase_rates(results),
        "actuators": os.environ.get("CUBESTACK_ACTUATORS", "teleop"),
        "cube_dr": os.environ.get("CUBESTACK_CUBE_DR", "default"),
        "env_fps": round(1.0 / env.step_dt, 2),
        "physics": {k: getattr(args_cli, k) for k in ("diag_cube_friction", "diag_finger_friction", "diag_cube_mass")},
        "episodes": results,
    }
    Path(args_cli.results_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args_cli.results_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Ergebnisse gespeichert: {args_cli.results_file}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
