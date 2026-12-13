from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..success.block_stacking import StackStatus
from ..types import StepSample


def _finite(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _stat(values: list[float], reducer: str) -> float:
    arr = _finite(values)
    if arr.size == 0:
        return float("nan")
    return float(getattr(np, reducer)(arr))


@dataclass
class EpisodeMetricAccumulator:
    control_hz: float
    samples: list[StepSample] = field(default_factory=list)
    statuses: list[StackStatus] = field(default_factory=list)

    def record(self, sample: StepSample, status: StackStatus) -> None:
        self.samples.append(sample)
        self.statuses.append(status)

    def _action_matrix(self) -> np.ndarray:
        actions = [sample.action.values for sample in self.samples if sample.action is not None]
        if not actions:
            return np.empty((0, 0))
        width = min(action.size for action in actions)
        return np.vstack([action[:width] for action in actions])

    def _joint_matrix(self, field_name: str) -> np.ndarray:
        values = []
        for sample in self.samples:
            value = getattr(sample.observation, field_name)
            if value is not None:
                values.append(np.asarray(value, dtype=float).reshape(-1))
        if not values:
            return np.empty((0, 0))
        width = min(value.size for value in values)
        return np.vstack([value[:width] for value in values])

    def finalize(self, success: bool, termination_reason: str) -> dict[str, Any]:
        if not self.samples:
            return {"success": success, "termination_reason": termination_reason, "steps": 0}

        timestamps = np.asarray([sample.timestamp_s for sample in self.samples], dtype=float)
        duration = float(max(0.0, timestamps[-1] - timestamps[0]))
        latencies_ms = [
            sample.inference_latency_s * 1000.0
            for sample in self.samples
            if sample.inference_latency_s is not None
        ]
        deadline_ms = 1000.0 / self.control_hz

        actions = self._action_matrix()
        action_delta_rms = float("nan")
        action_jerk_rms = float("nan")
        action_path_length = float("nan")
        if actions.shape[0] >= 2:
            delta = np.diff(actions, axis=0)
            action_delta_rms = float(np.sqrt(np.mean(delta * delta)))
            action_path_length = float(np.linalg.norm(delta, axis=1).sum())
            if delta.shape[0] >= 2:
                jerk = np.diff(delta, axis=0) * self.control_hz
                action_jerk_rms = float(np.sqrt(np.mean(jerk * jerk)))

        joint_positions = self._joint_matrix("joint_position")
        joint_path_length = float("nan")
        if joint_positions.shape[0] >= 2:
            joint_path_length = float(np.linalg.norm(np.diff(joint_positions, axis=0), axis=1).sum())

        xy_errors = [error for status in self.statuses for error in status.xy_errors_m]
        z_errors = [error for status in self.statuses for error in status.z_errors_m]
        tilts = [error for status in self.statuses for error in status.tilt_deg]
        target_errors = [
            status.target_xy_error_m for status in self.statuses if status.target_xy_error_m is not None
        ]
        partial_scores = [status.partial_score for status in self.statuses]
        block_speeds = [status.max_linear_speed_mps for status in self.statuses]
        angular_speeds = [status.max_angular_speed_radps for status in self.statuses]

        # Stack wobble is the standard deviation of adjacent XY alignment errors
        # during the final stable-candidate window.
        stable_xy = [
            np.mean(status.xy_errors_m)
            for status in self.statuses
            if status.stable_candidate and status.xy_errors_m
        ]

        cpu = [sample.cpu_percent for sample in self.samples if sample.cpu_percent is not None]
        rss = [sample.rss_mb for sample in self.samples if sample.rss_mb is not None]
        gpu = [sample.gpu_memory_mb for sample in self.samples if sample.gpu_memory_mb is not None]
        energy = [sample.energy_j for sample in self.samples if sample.energy_j is not None]

        success_step = next((index for index, status in enumerate(self.statuses) if status.success), None)
        time_to_success = None
        if success_step is not None:
            time_to_success = float(timestamps[success_step] - timestamps[0])

        return {
            "success": bool(success),
            "termination_reason": termination_reason,
            "steps": len(self.samples),
            "duration_s": duration,
            "time_to_success_s": time_to_success,
            "final_partial_score": float(partial_scores[-1]) if partial_scores else float("nan"),
            "best_partial_score": _stat(partial_scores, "max"),
            "placement_xy_mean_m": _stat(xy_errors, "mean"),
            "placement_xy_max_m": _stat(xy_errors, "max"),
            "placement_z_mean_m": _stat(z_errors, "mean"),
            "placement_z_max_m": _stat(z_errors, "max"),
            "final_placement_xy_mean_m": float(np.mean(self.statuses[-1].xy_errors_m)) if self.statuses[-1].xy_errors_m else float("nan"),
            "final_placement_xy_max_m": float(np.max(self.statuses[-1].xy_errors_m)) if self.statuses[-1].xy_errors_m else float("nan"),
            "final_placement_z_mean_m": float(np.mean(self.statuses[-1].z_errors_m)) if self.statuses[-1].z_errors_m else float("nan"),
            "final_placement_z_max_m": float(np.max(self.statuses[-1].z_errors_m)) if self.statuses[-1].z_errors_m else float("nan"),
            "target_xy_final_m": float(target_errors[-1]) if target_errors else float("nan"),
            "max_block_tilt_deg": _stat(tilts, "max"),
            "stack_wobble_xy_std_m": _stat(stable_xy, "std"),
            "max_block_linear_speed_mps": _stat(block_speeds, "max"),
            "max_block_angular_speed_radps": _stat(angular_speeds, "max"),
            "action_delta_rms": action_delta_rms,
            "action_jerk_rms": action_jerk_rms,
            "action_path_length": action_path_length,
            "joint_path_length_rad": joint_path_length,
            "inference_latency_mean_ms": _stat(latencies_ms, "mean"),
            "inference_latency_p50_ms": float(np.percentile(_finite(latencies_ms), 50)) if _finite(latencies_ms).size else float("nan"),
            "inference_latency_p95_ms": float(np.percentile(_finite(latencies_ms), 95)) if _finite(latencies_ms).size else float("nan"),
            "inference_latency_p99_ms": float(np.percentile(_finite(latencies_ms), 99)) if _finite(latencies_ms).size else float("nan"),
            "inference_deadline_miss_rate": float(np.mean(np.asarray(latencies_ms) > deadline_ms)) if latencies_ms else float("nan"),
            "effective_inference_hz": 1000.0 / _stat(latencies_ms, "mean") if latencies_ms and _stat(latencies_ms, "mean") > 0 else float("nan"),
            "cpu_mean_percent": _stat(cpu, "mean"),
            "rss_peak_mb": _stat(rss, "max"),
            "gpu_memory_peak_mb": _stat(gpu, "max"),
            "energy_total_j": float(max(energy) - min(energy)) if len(energy) >= 2 else float("nan"),
        }
