from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .types import Action, Observation, PolicyOutput, Scenario


class PolicyAdapter(ABC):
    """Minimal model interface.

    Any VLA, diffusion policy, ACT policy, classical controller, or remote
    policy can be evaluated after implementing this interface.
    """

    model_name: str = "unnamed-policy"

    def reset(self) -> None:
        """Clear temporal state between episodes."""

    @abstractmethod
    def predict(self, observation: Observation) -> PolicyOutput:
        raise NotImplementedError

    def close(self) -> None:
        """Release optional resources."""


class EnvironmentAdapter(ABC):
    """Environment-neutral closed-loop evaluation interface."""

    task_name: str = "unnamed-task"

    @abstractmethod
    def reset(self, scenario: Scenario) -> Observation:
        raise NotImplementedError

    @abstractmethod
    def step(self, action: Action) -> tuple[Observation, bool, bool, dict[str, Any]]:
        """Return observation, terminated, truncated, info."""
        raise NotImplementedError

    @abstractmethod
    def success(self, observation: Observation, info: dict[str, Any]) -> bool:
        raise NotImplementedError

    def failure_reason(self, observation: Observation, info: dict[str, Any]) -> str | None:
        return None

    def close(self) -> None:
        """Release optional resources."""
