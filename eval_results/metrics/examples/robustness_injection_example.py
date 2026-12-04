"""Examples for applying one robustness factor at a time.

These functions are intentionally separate from the metric engine. The evaluator
records scenario metadata; the simulator/model integration is responsible for
applying the requested perturbation.
"""
from __future__ import annotations

import time

import numpy as np

from group2_eval.types import Scenario


def apply_object_pose_noise(env, scenario: Scenario) -> None:
    """Apply deterministic XY pose noise after the normal Isaac Lab reset.

    Verify the exact root-state API against the installed Isaac Lab version.
    ``write_root_state_to_sim`` is the common current API for rigid objects.
    """
    amplitude = float(scenario.parameters.get("object_pose_noise_m", 0.0))
    if amplitude <= 0.0:
        return
    rng = np.random.default_rng(scenario.seed)
    for name in ("red_block", "yellow_block", "green_block"):
        asset = env.scene[name]
        root_state = asset.data.root_state_w.clone()
        root_state[:, 0] += float(rng.uniform(-amplitude, amplitude))
        root_state[:, 1] += float(rng.uniform(-amplitude, amplitude))
        # Clear linear and angular velocity after repositioning.
        root_state[:, 7:13] = 0.0
        asset.write_root_state_to_sim(root_state)


def add_camera_noise(image: np.ndarray, standard_deviation: float, seed: int) -> np.ndarray:
    """Apply Gaussian noise before UnifoLM image preprocessing."""
    if standard_deviation <= 0.0:
        return image
    rng = np.random.default_rng(seed)
    normalized = image.astype(np.float32) / 255.0
    noisy = np.clip(normalized + rng.normal(0.0, standard_deviation, normalized.shape), 0.0, 1.0)
    return (noisy * 255.0).astype(np.uint8)


def inject_inference_latency(milliseconds: float) -> None:
    """Call immediately before publishing the model action."""
    if milliseconds > 0.0:
        time.sleep(milliseconds / 1000.0)


# Instruction robustness should normally be evaluated in separate runs by
# passing a different --instruction to vla_dds_client.py. Keep the task state,
# seed, checkpoint, horizon, and all other conditions fixed.
