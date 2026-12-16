# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Rendert die Kamerabilder einer aufgezeichneten HDF5-Datei mit der aktuellen Env-Konfiguration neu.

State-Replay statt Action-Replay: pro Schritt wird der aufgezeichnete Szenenzustand gesetzt
(``scene.reset_to``) und nur gerendert, es wird keine Physik simuliert. Trajektorien, Actions,
States und Erfolgs-Flags bleiben dadurch bitgleich; ersetzt werden ausschliesslich die
Datensaetze ``obs/cam_*``. (Action-Replay mit ``replay_render_hdf5.py`` weicht wegen
nicht-deterministischer Kontaktphysik vom Original ab.)

Statische Objekte (Tisch, Stapel-Band) werden nicht aus der Aufnahme gesetzt, sondern bleiben an
ihrer Pose aus der aktuellen Env-Config -- so wirken Aenderungen an der Szene (z.B. Tischgroesse).

Bei ``--episodes`` enthaelt die Ausgabedatei nur diese Episoden. Kamerabilder werden je Episode im
Speicher gepuffert (uint8) und pro Kamera in einem Zug geschrieben (float32 [0,1], CHW, gzip,
ein Chunk je Frame).

Zuordnung: ``obs[t]`` wird vor Action ``t`` aufgezeichnet, entspricht also ``initial_state`` fuer
``t = 0`` und ``states[t - 1]`` (Zustand nach Schritt ``t - 1``) sonst.

    ./isaaclab.sh -p scripts/tools/rerender_cameras_hdf5.py \
        --task Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-1_cube_stack \
        --input_file datasets/1_cube_stack/batch02/dataset_g1_1_cube_stack_28dim_v2.hdf5 \
        --output_file datasets/1_cube_stack/batch02/dataset_g1_1_cube_stack_28dim_v2_rerender.hdf5 \
        --enable_pinocchio --enable_cameras --headless
"""

import argparse
import sys

sys.stdout.reconfigure(line_buffering=True)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Re-render camera observations of an HDF5 dataset via state replay.")
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--input_file", type=str, required=True)
parser.add_argument("--output_file", type=str, required=True)
parser.add_argument("--episodes", type=str, nargs="*", default=None, help="Nur diese Episoden (z.B. demo_0)")
parser.add_argument(
    "--static_assets",
    nargs="*",
    default=["table", "stack_band"],
    help="Statische Objekte: Pose aus der aktuellen Env-Config statt aus der Aufnahme",
)
parser.add_argument("--renders_per_step", type=int, default=2, help="Render-Aufrufe je Frame (temporales AA)")
parser.add_argument("--enable_pinocchio", action="store_true", default=False)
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
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

CAMERAS = ["cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist"]


def load_states(group: h5py.Group) -> tuple[dict, dict]:
    """Liest initial_state und states einer Episode einmalig komplett in den Speicher
    (Einzelzugriffe je Frame auf die gzip-Chunks sind sehr langsam)."""

    def read(src):
        return {
            asset_type: {
                name: {key: np.asarray(src[asset_type][name][key]) for key in src[asset_type][name]}
                for name in src[asset_type]
                if name not in args_cli.static_assets
            }
            for asset_type in src
        }

    return read(group["initial_state"]), read(group["states"])


def state_at(initial: dict, states: dict, t: int, base_state: dict, device) -> dict:
    """Szenenzustand fuer obs-Index t: base_state, ueberschrieben mit den aufgezeichneten Werten
    aller nicht-statischen Assets (siehe Modul-Docstring)."""
    src, idx = (initial, 0) if t == 0 else (states, t - 1)
    state = {asset_type: dict(assets) for asset_type, assets in base_state.items()}
    for asset_type, assets in src.items():
        for name, values in assets.items():
            state[asset_type][name] = {
                key: torch.from_numpy(arr[idx : idx + 1]).to(device) for key, arr in values.items()
            }
    return state


def copy_without_cameras(src_path: str, dst_path: str, episodes: list[str] | None) -> dict:
    """Kopiert die HDF5-Datei ohne ``obs/cam_*`` (die werden neu geschrieben; Loeschen + Neuanlegen
    in einer Kopie wuerde den alten Platz nicht freigeben). Liefert die Kamera-Kompression je Kamera."""
    cam_opts = {}
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        for k, v in src.attrs.items():
            dst.attrs[k] = v
        for top in src:
            if top != "data":
                src.copy(src[top], dst, name=top)
        data = dst.create_group("data")
        for k, v in src["data"].attrs.items():
            data.attrs[k] = v
        for ep in src["data"]:
            if episodes and ep not in episodes:
                continue
            s_ep, d_ep = src["data"][ep], data.create_group(ep)
            for k, v in s_ep.attrs.items():
                d_ep.attrs[k] = v
            for item in s_ep:
                if item != "obs":
                    s_ep.copy(s_ep[item], d_ep, name=item)
            d_obs = d_ep.create_group("obs")
            for k, v in s_ep["obs"].attrs.items():
                d_obs.attrs[k] = v
            for item in s_ep["obs"]:
                if item in CAMERAS:
                    ds = s_ep["obs"][item]
                    cam_opts[item] = (ds.shape, ds.compression, ds.compression_opts)
                else:
                    s_ep["obs"].copy(s_ep["obs"][item], d_obs, name=item)
    return cam_opts


def main():
    copy_without_cameras(args_cli.input_file, args_cli.output_file, args_cli.episodes)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.terminations = None
    env_cfg.recorders = None
    for key in CAMERAS:
        getattr(env_cfg.scene, key).update_period = 0.0
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()
    scene, sim = env.scene, env.sim
    dt = sim.get_physics_dt()
    base_state = scene.get_state(is_relative=True)

    with h5py.File(args_cli.output_file, "r+") as f, torch.inference_mode():
        episodes = args_cli.episodes or list(f["data"].keys())
        for ep in episodes:
            group = f["data"][ep]
            num_steps = group["actions"].shape[0]
            print(f"[rerender] {ep}: {num_steps} frames")
            initial, states = load_states(group)
            frames = {key: None for key in CAMERAS}
            for t in range(num_steps):
                scene.reset_to(state_at(initial, states, t, base_state, env.device), env_ids=None, is_relative=True)
                sim.forward()
                for _ in range(args_cli.renders_per_step):
                    sim.render()
                scene.update(dt)
                for key in CAMERAS:
                    rgb = scene[key].data.output["rgb"][0, ..., :3].permute(2, 0, 1).cpu().numpy()
                    if frames[key] is None:
                        frames[key] = np.empty((num_steps, *rgb.shape), dtype=np.uint8)
                    frames[key][t] = rgb
                if (t + 1) % 100 == 0:
                    print(f"[rerender] {ep}: {t + 1}/{num_steps}")
            # Pro Kamera in einem Zug schreiben (Layout wie im Original: float32 [0,1], CHW, gzip);
            # ein Chunk je Frame statt der Original-Chunks ueber 27 Frames.
            for key in CAMERAS:
                group["obs"].create_dataset(
                    key,
                    data=frames[key].astype(np.float32) / 255.0,
                    chunks=(1, *frames[key].shape[1:]),
                    compression="gzip",
                    compression_opts=4,
                )
            frames = None
            print(f"[rerender] {ep}: geschrieben")
    print(f"[rerender] done -> {args_cli.output_file}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
