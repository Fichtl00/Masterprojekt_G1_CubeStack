from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees
from typing import Mapping

import numpy as np

from ..config import StackGeometryConfig
from ..types import ObjectState


@dataclass
class StackStatus:
    success: bool
    stable_candidate: bool
    hold_count: int
    partial_score: float
    failure_reason: str | None
    xy_errors_m: list[float]
    z_errors_m: list[float]
    tilt_deg: list[float]
    max_linear_speed_mps: float
    max_angular_speed_radps: float
    target_xy_error_m: float | None


class BlockStackingSuccessDetector:
    """Geometric and temporal success detector for block stacking.

    Binary success is declared only when:
      1. all blocks remain inside the workspace;
      2. adjacent block centers are aligned in XY;
      3. adjacent vertical spacing matches one block height;
      4. all blocks remain approximately upright;
      5. block velocities are low; and
      6. all conditions hold for ``hold_steps`` consecutive control steps.
    """

    def __init__(self, config: StackGeometryConfig):
        self.config = config
        self._hold_count = 0

    def reset(self) -> None:
        self._hold_count = 0

    def _quat_wxyz(self, quat: np.ndarray) -> np.ndarray:
        if self.config.quaternion_order.lower() == "wxyz":
            return quat
        if self.config.quaternion_order.lower() == "xyzw":
            return quat[[3, 0, 1, 2]]
        raise ValueError("quaternion_order must be 'wxyz' or 'xyzw'.")

    def _tilt_deg(self, quat: np.ndarray) -> float:
        w, x, y, z = self._quat_wxyz(np.asarray(quat, dtype=float))
        norm = np.linalg.norm([w, x, y, z])
        if norm <= 1e-12:
            return 180.0
        w, x, y, z = np.asarray([w, x, y, z]) / norm
        # Third column of the rotation matrix: local z-axis in world frame.
        local_z_world = np.asarray([
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ])
        cosine = float(np.clip(np.dot(local_z_world, np.asarray([0.0, 0.0, 1.0])), -1.0, 1.0))
        return degrees(acos(cosine))

    def _workspace_failure(self, objects: Mapping[str, ObjectState]) -> str | None:
        minimum = np.asarray(self.config.workspace_min_xyz, dtype=float)
        maximum = np.asarray(self.config.workspace_max_xyz, dtype=float)
        for name in self.config.block_order:
            if name not in objects:
                return f"missing_object:{name}"
            position = objects[name].position
            if np.any(position < minimum) or np.any(position > maximum):
                return f"object_out_of_workspace:{name}"
        return None

    def update(self, objects: Mapping[str, ObjectState]) -> StackStatus:
        failure_reason = self._workspace_failure(objects)
        if failure_reason is not None:
            self._hold_count = 0
            return StackStatus(
                success=False,
                stable_candidate=False,
                hold_count=0,
                partial_score=0.0,
                failure_reason=failure_reason,
                xy_errors_m=[],
                z_errors_m=[],
                tilt_deg=[],
                max_linear_speed_mps=float("nan"),
                max_angular_speed_radps=float("nan"),
                target_xy_error_m=None,
            )

        ordered = [objects[name] for name in self.config.block_order]
        xy_errors = [
            float(np.linalg.norm(ordered[index + 1].position[:2] - ordered[index].position[:2]))
            for index in range(len(ordered) - 1)
        ]
        z_errors = [
            float(abs((ordered[index + 1].position[2] - ordered[index].position[2]) - self.config.block_height_m))
            for index in range(len(ordered) - 1)
        ]
        tilt = [self._tilt_deg(obj.quaternion) for obj in ordered]
        max_linear_speed = max(float(np.linalg.norm(obj.linear_velocity)) for obj in ordered)
        max_angular_speed = max(float(np.linalg.norm(obj.angular_velocity)) for obj in ordered)

        target_error = None
        bottom_target_ok = True
        if self.config.target_xy is not None:
            target_error = float(np.linalg.norm(ordered[0].position[:2] - np.asarray(self.config.target_xy)))
            bottom_target_ok = target_error <= self.config.target_xy_tolerance_m

        pair_ok = [
            xy <= self.config.xy_tolerance_m and z <= self.config.z_tolerance_m
            for xy, z in zip(xy_errors, z_errors)
        ]
        tilt_ok = all(value <= self.config.tilt_tolerance_deg for value in tilt)
        velocity_ok = (
            max_linear_speed <= self.config.max_linear_speed_mps
            and max_angular_speed <= self.config.max_angular_speed_radps
        )

        # Partial score: bottom at target, first pair stacked, second pair stacked.
        stages = [bottom_target_ok, pair_ok[0] if pair_ok else False, pair_ok[1] if len(pair_ok) > 1 else False]
        partial_score = float(sum(bool(stage) for stage in stages) / len(stages))

        stable_candidate = bottom_target_ok and all(pair_ok) and tilt_ok and velocity_ok
        self._hold_count = self._hold_count + 1 if stable_candidate else 0
        success = self._hold_count >= self.config.hold_steps

        return StackStatus(
            success=success,
            stable_candidate=stable_candidate,
            hold_count=self._hold_count,
            partial_score=partial_score,
            failure_reason=None,
            xy_errors_m=xy_errors,
            z_errors_m=z_errors,
            tilt_deg=tilt,
            max_linear_speed_mps=max_linear_speed,
            max_angular_speed_radps=max_angular_speed,
            target_xy_error_m=target_error,
        )
