from __future__ import annotations

import time

import numpy as np

from ..interfaces import EnvironmentAdapter, PolicyAdapter
from ..types import Action, ObjectState, Observation, PolicyOutput, Scenario


class MockStackEnvironment(EnvironmentAdapter):
    task_name = "mock-block-stacking"

    def __init__(self, max_steps: int = 80):
        self.max_steps = max_steps
        self.step_index = 0
        self.rng = np.random.default_rng(0)

    def reset(self, scenario: Scenario) -> Observation:
        self.step_index = 0
        self.rng = np.random.default_rng(scenario.seed)
        return self._observation()

    def _observation(self) -> Observation:
        progress = min(1.0, self.step_index / 40.0)
        base = np.asarray([-4.19, -3.945, 0.82])
        lateral = 0.08 * (1.0 - progress)
        positions = [
            base,
            base + np.asarray([lateral, 0.0, 0.05]),
            base + np.asarray([-lateral, 0.0, 0.10]),
        ]
        objects = {
            name: ObjectState.create(
                position=positions[index],
                quaternion=[1.0, 0.0, 0.0, 0.0],
                linear_velocity=[0.0, 0.0, 0.0] if progress >= 1.0 else [0.01, 0.0, 0.0],
            )
            for index, name in enumerate(("red_block", "yellow_block", "green_block"))
        }
        return Observation(
            timestamp_s=time.perf_counter(),
            instruction="stack red, yellow, and green blocks",
            state=np.zeros(10),
            objects=objects,
            joint_position=np.full(14, progress),
        )

    def step(self, action: Action):
        self.step_index += 1
        return self._observation(), False, self.step_index >= self.max_steps, {}

    def success(self, observation: Observation, info: dict) -> bool:
        return False


class MockPolicy(PolicyAdapter):
    model_name = "mock-policy"

    def predict(self, observation: Observation) -> PolicyOutput:
        start = time.perf_counter()
        action = Action.create(np.linspace(0.0, 1.0, 14))
        return PolicyOutput(action=action, inference_latency_s=time.perf_counter() - start)
