"""Closed-loop evaluation of a GR00T N1.7 checkpoint (finetuned on
Fichtl00/Cube_Stacking_synth_groot_abs, GR00T-LEAPP unitree_g1 registry joint
convention) against the Isaac Lab CubeStack JointSpaceV2 sim env. Head camera
(cam_left_high) only, per user request -- matches the training modality config
(examples/CubeStack/cubestack_config_abs.py / cubestack_config_rel.py).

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

Terminal 1 - GR00T ZMQ server (on the HOST, Isaac-GR00T uv env):
    cd /home/omniverse-2/Groot/Isaac-GR00T
    uv run python gr00t/eval/run_gr00t_server.py \
        --model-path /home/omniverse-2/Groot/outputs/cubestack_abs/cubestack_abs/checkpoint-3000 \
        --embodiment-tag new_embodiment --host 0.0.0.0 --port 5555

Terminal 2 - Evaluation (in the isaac-lab-base container, host networking):
    cd /workspace/isaaclab
    ./isaaclab.sh -p scripts/tools/eval_cubestack_groot.py \
        --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2 \
        --device cuda --num_episodes 5 --max_steps 500 \
        --headless --enable_cameras --enable_pinocchio \
        --save_video --video_dir /workspace/isaaclab/eval_videos_groot_abs
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="GR00T Closed-Loop Eval - CubeStack (JointSpaceV2)")
parser.add_argument("--task", type=str, default="Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-CubeStack-JointSpaceV2")
parser.add_argument("--num_episodes", type=int, default=5)
parser.add_argument("--max_steps", type=int, default=500)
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
from isaaclab_tasks.manager_based.locomanipulation.pick_place.fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2 import (
    DEX3_ARM_HAND_JOINT_NAMES_ORDERED,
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
def run_episode(env, client, episode):
    env.reset()
    client.reset()

    step = 0
    success = False
    success_step = -1
    t_start = time.perf_counter()
    frames = []
    prev_smoothed_action = None  # EMA state, persists across chunk boundaries within the episode

    print(f"  Episode {episode}: starte...", flush=True)
    if args_cli.save_video:
        frames.append(make_grid_frame(env))

    while step < args_cli.max_steps:
        obs_buf = env.obs_buf["policy"]
        env_state = obs_buf["arm_hand_joint_pos_ordered"][0].cpu().numpy()  # (28,) DEX3 order
        groot_state = env_state[ENV_TO_GROOT_PERM]
        cam_img = cam_to_hwc_uint8(obs_buf["cam_left_high"])

        try:
            action_chunk = client.get_action(cam_img, groot_state, args_cli.instruction)
        except Exception as e:
            print(f"  Fehler bei get_action (Step {step}): {e}")
            break

        if args_cli.hand_action_multiplier != 1.0:
            action_chunk[:, 14:28] *= args_cli.hand_action_multiplier

        for t in range(min(args_cli.action_horizon, len(action_chunk))):
            raw_action = action_chunk[t]
            if args_cli.action_smoothing_alpha < 1.0:
                if prev_smoothed_action is None:
                    smoothed_action = raw_action
                else:
                    smoothed_action = (
                        args_cli.action_smoothing_alpha * raw_action
                        + (1.0 - args_cli.action_smoothing_alpha) * prev_smoothed_action
                    )
                prev_smoothed_action = smoothed_action
            else:
                smoothed_action = raw_action

            action = torch.tensor(smoothed_action, dtype=torch.float32, device=env.device).unsqueeze(0)
            _obs, _reward, terminated, truncated, _info = env.step(action)
            step += 1

            if args_cli.save_video:
                frames.append(make_grid_frame(env))

            if step % 50 == 0:
                print(f"    Step {step}/{args_cli.max_steps}...", flush=True)

            if env.termination_manager.get_term("success").any() and not success:
                success = True
                success_step = step
                print(f"  Erfolg bei Step {step}!")

            if terminated.any() or truncated.any():
                break
        else:
            continue
        break

    duration = time.perf_counter() - t_start
    status = "ERFOLG" if success else "nicht erfolgreich"
    print(f"  Episode {episode}: {status} | {step} Steps | {duration:.1f}s")

    if args_cli.save_video:
        save_video(frames, episode, args_cli.video_dir, args_cli.video_fps, suffix="_grid")

    return {
        "episode": episode,
        "success": success,
        "num_steps": step,
        "duration_s": round(duration, 2),
        "success_step": success_step,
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
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()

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
    print("=" * 60)

    summary = {
        "task": args_cli.task,
        "num_episodes": len(results),
        "num_success": n_success,
        "success_rate": success_rate,
        "hand_action_multiplier": args_cli.hand_action_multiplier,
        "action_smoothing_alpha": args_cli.action_smoothing_alpha,
        "action_horizon": args_cli.action_horizon,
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
