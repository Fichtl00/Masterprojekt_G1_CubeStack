from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from ..interfaces import EnvironmentAdapter
from ..types import Action, ObjectState, Observation, Scenario


class LiberoEnvironmentAdapter(EnvironmentAdapter):
    """Thin wrapper for an already-created LIBERO environment.

    LIBERO versions differ slightly in construction APIs. This adapter avoids
    coupling the core metric engine to one release: create the official LIBERO
    environment using the installed version, then pass it here.

    The Unitree block geometry metrics are not applied unless ``object_extractor``
    maps the LIBERO state into named ``ObjectState`` values. LIBERO's native
    binary success predicate remains authoritative for LIBERO results.
    """

    def __init__(
        self,
        env: Any,
        task_name: str,
        instruction: str,
        observation_converter: Callable[[dict[str, Any]], Observation],
        success_key: str = "success",
        initial_states: Any | None = None,
    ):
        self.env = env
        self.task_name = task_name
        self.instruction = instruction
        self.observation_converter = observation_converter
        self.success_key = success_key
        self.initial_states = initial_states

    def reset(self, scenario: Scenario) -> Observation:
        if hasattr(self.env, "seed"):
            self.env.seed(scenario.seed)
        raw = self.env.reset()
        if isinstance(raw, tuple):
            raw = raw[0]
        if self.initial_states is not None and hasattr(self.env, "set_init_state"):
            init_state_id = int(scenario.parameters.get("init_state_id", 0))
            raw = self.env.set_init_state(self.initial_states[init_state_id])
        observation = self.observation_converter(raw)
        observation.instruction = self.instruction
        return observation

    def step(self, action: Action) -> tuple[Observation, bool, bool, dict[str, Any]]:
        result = self.env.step(np.asarray(action.values, dtype=float))
        if len(result) == 4:
            raw, reward, done, info = result
            terminated, truncated = bool(done), False
        else:
            raw, reward, terminated, truncated, info = result
        observation = self.observation_converter(raw)
        observation.instruction = self.instruction
        info = dict(info or {})
        info.setdefault("reward", float(reward))
        return observation, bool(terminated), bool(truncated), info

    def success(self, observation: Observation, info: dict[str, Any]) -> bool:
        if self.success_key in info:
            return bool(info[self.success_key])
        if hasattr(self.env, "_check_success"):
            return bool(self.env._check_success())
        return False

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()


def common_libero_observation_converter(raw: dict[str, Any]) -> Observation:
    """Convert common LIBERO/robosuite observations into the neutral format."""
    images = {
        key: np.asarray(value)
        for key, value in raw.items()
        if "image" in key.lower() or key.lower().endswith("rgb")
    }
    state_parts = []
    for key in ("robot0_joint_pos", "robot0_joint_pos_cos", "robot0_joint_pos_sin", "robot0_gripper_qpos"):
        if key in raw:
            state_parts.append(np.asarray(raw[key], dtype=float).reshape(-1))
    state = np.concatenate(state_parts) if state_parts else None
    joint_position = np.asarray(raw.get("robot0_joint_pos"), dtype=float) if "robot0_joint_pos" in raw else None
    return Observation(
        timestamp_s=time.perf_counter(),
        state=state,
        images=images,
        objects={},
        joint_position=joint_position,
        extras={"raw_keys": sorted(raw.keys())},
    )
