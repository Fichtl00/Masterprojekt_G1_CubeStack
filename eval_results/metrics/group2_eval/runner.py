from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import EvaluationConfig
from .interfaces import EnvironmentAdapter, PolicyAdapter
from .metrics import EpisodeMetricAccumulator, ResourceMonitor
from .storage import ResultStore
from .success import BlockStackingSuccessDetector, StackStatus
from .types import EpisodeResult, Scenario, StepSample


@dataclass
class EvaluationRunner:
    env: EnvironmentAdapter
    policy: PolicyAdapter
    config: EvaluationConfig

    def run(self, scenarios: Iterable[Scenario]) -> list[EpisodeResult]:
        store = ResultStore(self.config.output_dir, record_steps=self.config.record_steps)
        monitor = ResourceMonitor()
        results: list[EpisodeResult] = []
        try:
            for scenario in scenarios:
                for episode_index in range(self.config.episodes_per_scenario):
                    episode_scenario = Scenario(
                        name=scenario.name,
                        seed=scenario.seed + episode_index,
                        parameters=dict(scenario.parameters),
                    )
                    observation = self.env.reset(episode_scenario)
                    self.policy.reset()
                    detector = BlockStackingSuccessDetector(self.config.stack)
                    accumulator = EpisodeMetricAccumulator(control_hz=self.config.control_hz)
                    termination_reason = "max_steps"
                    success = False

                    for step_index in range(self.config.max_steps):
                        start = time.perf_counter()
                        output = self.policy.predict(observation)
                        latency = output.inference_latency_s
                        if latency is None:
                            latency = time.perf_counter() - start
                        observation, terminated, truncated, info = self.env.step(output.action)
                        if all(name in observation.objects for name in self.config.stack.block_order):
                            status = detector.update(observation.objects)
                        else:
                            status = StackStatus(
                                success=False,
                                stable_candidate=False,
                                hold_count=0,
                                partial_score=float(info.get("partial_score", 1.0 if info.get("success") else 0.0)),
                                failure_reason=None,
                                xy_errors_m=[],
                                z_errors_m=[],
                                tilt_deg=[],
                                max_linear_speed_mps=float("nan"),
                                max_angular_speed_radps=float("nan"),
                                target_xy_error_m=None,
                            )
                        success = status.success or self.env.success(observation, info)
                        failure = status.failure_reason or self.env.failure_reason(observation, info)
                        resources = monitor.sample() if step_index % self.config.sample_resources_every_n_steps == 0 else None
                        sample = StepSample(
                            timestamp_s=observation.timestamp_s,
                            observation=observation,
                            action=output.action,
                            inference_latency_s=latency,
                            cpu_percent=resources.cpu_percent if resources else None,
                            rss_mb=resources.rss_mb if resources else None,
                            gpu_memory_mb=resources.gpu_memory_mb if resources else None,
                            extras=output.extras,
                        )
                        accumulator.record(sample, status)
                        store.write_step(
                            self.policy.model_name,
                            self.env.task_name,
                            episode_scenario.name,
                            episode_scenario.seed,
                            episode_index,
                            step_index,
                            sample,
                            status,
                        )
                        if success:
                            termination_reason = "stable_stack_success"
                            break
                        if failure is not None:
                            termination_reason = failure
                            break
                        if terminated:
                            termination_reason = str(info.get("termination_reason", "environment_terminated"))
                            break
                        if truncated:
                            termination_reason = str(info.get("termination_reason", "environment_truncated"))
                            break

                    metrics = accumulator.finalize(success=success, termination_reason=termination_reason)
                    result = EpisodeResult(
                        model_name=self.policy.model_name,
                        task_name=self.env.task_name,
                        scenario_name=episode_scenario.name,
                        seed=episode_scenario.seed,
                        episode_index=episode_index,
                        success=success,
                        termination_reason=termination_reason,
                        metrics=metrics,
                        scenario_parameters=dict(episode_scenario.parameters),
                    )
                    store.write_episode(result)
                    results.append(result)
        finally:
            monitor.close()
            self.policy.close()
            self.env.close()
            store.export_csv()
        return results
