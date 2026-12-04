from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from ..config import EvaluationConfig
from ..metrics import EpisodeMetricAccumulator, ResourceMonitor
from ..storage import ResultStore
from ..success import BlockStackingSuccessDetector
from ..types import Action, EpisodeResult, ObjectState, Observation, Scenario, StepSample
from .telemetry import JsonTelemetryChannel


def _numpy(value: Any) -> np.ndarray:
    if value is None:
        return np.asarray([], dtype=float)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value, dtype=float)


def _first_env(value: Any) -> np.ndarray:
    arr = _numpy(value)
    return arr[0] if arr.ndim >= 2 else arr


@dataclass
class HookDecision:
    done: bool
    success: bool
    reason: str | None
    finished_all_episodes: bool = False
    result: EpisodeResult | None = None


class UnitreeIsaacEvaluationHook:
    """Passive evaluator for Fabian's current external UnifoLM client.

    The policy remains in ``vla_dds_client.py`` and continues to write commands
    through shared memory. This hook is called from ``sim_main.py`` after each
    controller step and reads ground-truth state directly from Isaac Lab.
    """

    def __init__(
        self,
        env: Any,
        config: EvaluationConfig,
        scenarios: Iterable[Scenario],
        telemetry_shm_name: str = "group2_vla_telemetry",
        process_pid: int | None = None,
        scenario_applier: Callable[[Any, Scenario], None] | None = None,
    ):
        self.env = env
        self.config = config
        self.scenarios = list(scenarios)
        if not self.scenarios:
            raise ValueError("At least one evaluation scenario is required.")
        self.store = ResultStore(config.output_dir, record_steps=config.record_steps)
        self.monitor = ResourceMonitor(pid=process_pid)
        self.telemetry_shm_name = telemetry_shm_name
        self.telemetry = JsonTelemetryChannel.try_attach(telemetry_shm_name)
        self.scenario_applier = scenario_applier
        self.detector = BlockStackingSuccessDetector(config.stack)
        self.accumulator = EpisodeMetricAccumulator(control_hz=config.control_hz)
        self.scenario_index = 0
        self.episode_index = 0
        self.step_index = 0
        self.active = True
        self.last_telemetry_wall_time = -1.0
        if self.scenario_applier is not None:
            self.scenario_applier(self.env, self.current_scenario)

    @property
    def current_scenario(self) -> Scenario:
        base = self.scenarios[self.scenario_index]
        return Scenario(
            name=base.name,
            seed=base.seed + self.episode_index,
            parameters=dict(base.parameters),
        )

    @property
    def finished(self) -> bool:
        return not self.active

    def _read_object(self, name: str) -> ObjectState:
        asset = self.env.scene[name]
        data = asset.data
        return ObjectState.create(
            position=_first_env(data.root_pos_w),
            quaternion=_first_env(data.root_quat_w),
            linear_velocity=_first_env(getattr(data, "root_lin_vel_w", np.zeros((1, 3)))),
            angular_velocity=_first_env(getattr(data, "root_ang_vel_w", np.zeros((1, 3)))),
        )

    def _observation(self) -> Observation:
        robot = self.env.scene["robot"]
        robot_data = robot.data
        joint_position = _first_env(getattr(robot_data, "joint_pos", None))
        joint_velocity = _first_env(getattr(robot_data, "joint_vel", None))
        objects = {name: self._read_object(name) for name in self.config.stack.block_order}
        timestamp = time.perf_counter()
        return Observation(
            timestamp_s=timestamp,
            instruction=str(self.current_scenario.parameters.get("instruction", "stack the blocks")),
            state=np.concatenate([joint_position, joint_velocity]) if joint_position.size and joint_velocity.size else None,
            objects=objects,
            joint_position=joint_position if joint_position.size else None,
            joint_velocity=joint_velocity if joint_velocity.size else None,
            extras={"scenario": dict(self.current_scenario.parameters)},
        )

    def _action(self, supplied: Any = None) -> Action | None:
        value = supplied
        if value is None:
            manager = getattr(self.env, "action_manager", None)
            value = getattr(manager, "action", None) if manager is not None else None
        arr = _first_env(value)
        return Action.create(arr) if arr.size else None

    def _latency(self) -> tuple[float | None, dict[str, Any]]:
        if self.telemetry is None:
            self.telemetry = JsonTelemetryChannel.try_attach(self.telemetry_shm_name)
            if self.telemetry is None:
                return None, {}
        data = self.telemetry.read() or {}
        wall_time = float(data.get("wall_time_s", -1.0))
        if wall_time <= self.last_telemetry_wall_time:
            return None, {}
        self.last_telemetry_wall_time = wall_time
        value = data.get("inference_latency_s")
        return (float(value) if value is not None else None), data

    def after_step(self, action: Any = None) -> HookDecision:
        if not self.active:
            return HookDecision(done=True, success=False, reason="evaluation_complete", finished_all_episodes=True)

        observation = self._observation()
        status = self.detector.update(observation.objects)
        latency, telemetry = self._latency()
        resources = (
            self.monitor.sample()
            if self.step_index % self.config.sample_resources_every_n_steps == 0
            else None
        )
        sample = StepSample(
            timestamp_s=observation.timestamp_s,
            observation=observation,
            action=self._action(action),
            inference_latency_s=latency,
            cpu_percent=resources.cpu_percent if resources else None,
            rss_mb=resources.rss_mb if resources else None,
            gpu_memory_mb=resources.gpu_memory_mb if resources else None,
            extras={"vla_telemetry": telemetry},
        )
        self.accumulator.record(sample, status)
        self.store.write_step(
            self.config.model_name,
            self.config.task_name,
            self.current_scenario.name,
            self.current_scenario.seed,
            self.episode_index,
            self.step_index,
            sample,
            status,
        )
        self.step_index += 1

        success = status.success
        reason = status.failure_reason
        if success:
            reason = "stable_stack_success"
        elif reason is None and self.step_index >= self.config.max_steps:
            reason = "max_steps"

        if reason is None:
            return HookDecision(done=False, success=False, reason=None)

        result = self._finalize_episode(success=success, reason=reason)
        return HookDecision(done=True, success=success, reason=reason, result=result)

    def _finalize_episode(self, success: bool, reason: str) -> EpisodeResult:
        metrics = self.accumulator.finalize(success=success, termination_reason=reason)
        result = EpisodeResult(
            model_name=self.config.model_name,
            task_name=self.config.task_name,
            scenario_name=self.current_scenario.name,
            seed=self.current_scenario.seed,
            episode_index=self.episode_index,
            success=success,
            termination_reason=reason,
            metrics=metrics,
            scenario_parameters=dict(self.current_scenario.parameters),
        )
        self.store.write_episode(result)
        self.store.export_csv()
        return result

    def on_environment_reset(self) -> bool:
        """Advance the benchmark after the caller resets Isaac Lab.

        Returns ``False`` when all requested episodes are complete.
        """
        self.episode_index += 1
        if self.episode_index >= self.config.episodes_per_scenario:
            self.episode_index = 0
            self.scenario_index += 1
        if self.scenario_index >= len(self.scenarios):
            self.active = False
            return False
        self.step_index = 0
        self.detector.reset()
        self.accumulator = EpisodeMetricAccumulator(control_hz=self.config.control_hz)
        self.last_telemetry_wall_time = -1.0
        if self.scenario_applier is not None:
            self.scenario_applier(self.env, self.current_scenario)
        return True

    def close(self) -> None:
        self.store.export_csv()
        self.monitor.close()
        if self.telemetry is not None:
            self.telemetry.close(unlink=False)
