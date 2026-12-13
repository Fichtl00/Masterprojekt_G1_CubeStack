from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np


def _array(value: Sequence[float] | np.ndarray, expected: int | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if expected is not None and arr.size != expected:
        raise ValueError(f"Expected {expected} values, received {arr.size}.")
    return arr


@dataclass(frozen=True)
class ObjectState:
    """Pose and velocity of one manipulated object.

    Quaternion order is defined by the active benchmark configuration.
    Isaac Lab normally exposes root quaternions in WXYZ order.
    """

    position: np.ndarray
    quaternion: np.ndarray
    linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def create(
        cls,
        position: Sequence[float] | np.ndarray,
        quaternion: Sequence[float] | np.ndarray,
        linear_velocity: Sequence[float] | np.ndarray | None = None,
        angular_velocity: Sequence[float] | np.ndarray | None = None,
    ) -> "ObjectState":
        return cls(
            position=_array(position, 3),
            quaternion=_array(quaternion, 4),
            linear_velocity=_array(linear_velocity if linear_velocity is not None else np.zeros(3), 3),
            angular_velocity=_array(angular_velocity if angular_velocity is not None else np.zeros(3), 3),
        )


@dataclass
class Observation:
    timestamp_s: float
    instruction: str = ""
    state: np.ndarray | None = None
    images: Mapping[str, np.ndarray] = field(default_factory=dict)
    objects: Mapping[str, ObjectState] = field(default_factory=dict)
    joint_position: np.ndarray | None = None
    joint_velocity: np.ndarray | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class Action:
    values: np.ndarray
    names: tuple[str, ...] = ()
    extras: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        values: Sequence[float] | np.ndarray,
        names: Sequence[str] | None = None,
        extras: Mapping[str, Any] | None = None,
    ) -> "Action":
        return cls(
            values=_array(values),
            names=tuple(names or ()),
            extras=dict(extras or {}),
        )


@dataclass
class PolicyOutput:
    action: Action
    inference_latency_s: float | None = None
    action_chunk_size: int = 1
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: int
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class StepSample:
    timestamp_s: float
    observation: Observation
    action: Action | None
    inference_latency_s: float | None = None
    cpu_percent: float | None = None
    rss_mb: float | None = None
    gpu_memory_mb: float | None = None
    energy_j: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeResult:
    model_name: str
    task_name: str
    scenario_name: str
    seed: int
    episode_index: int
    success: bool
    termination_reason: str
    metrics: dict[str, float | int | str | bool | None]
    scenario_parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(result.pop("metrics"))
        return result
