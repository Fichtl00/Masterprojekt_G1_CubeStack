from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..interfaces import PolicyAdapter
from ..types import Action, Observation, PolicyOutput


class CallablePolicyAdapter(PolicyAdapter):
    """Wrap any Python callable as a policy.

    Parameters
    ----------
    predict_fn:
        Function receiving ``Observation`` and returning either an action array,
        ``Action``, ``PolicyOutput``, or an action chunk with shape [T, A].
    action_selector:
        Optional conversion function for model-specific output dictionaries.
    chunk_execution:
        ``first`` matches Fabian's current client behavior. ``mean_first_k`` is
        available for diagnostic experiments but is not a temporal ensemble.
    """

    def __init__(
        self,
        predict_fn: Callable[[Observation], Any],
        model_name: str = "UnifoLM",
        action_selector: Callable[[Any], Any] | None = None,
        chunk_execution: str = "first",
        mean_first_k: int = 1,
    ):
        self.predict_fn = predict_fn
        self.model_name = model_name
        self.action_selector = action_selector
        self.chunk_execution = chunk_execution
        self.mean_first_k = max(1, int(mean_first_k))

    def predict(self, observation: Observation) -> PolicyOutput:
        start = time.perf_counter()
        raw = self.predict_fn(observation)
        latency = time.perf_counter() - start
        if isinstance(raw, PolicyOutput):
            if raw.inference_latency_s is None:
                raw.inference_latency_s = latency
            return raw
        if self.action_selector is not None:
            raw = self.action_selector(raw)
        if isinstance(raw, Action):
            return PolicyOutput(action=raw, inference_latency_s=latency)

        arr = np.asarray(raw, dtype=float)
        chunk_size = 1
        if arr.ndim == 2:
            chunk_size = int(arr.shape[0])
            if self.chunk_execution == "first":
                arr = arr[0]
            elif self.chunk_execution == "mean_first_k":
                arr = arr[: self.mean_first_k].mean(axis=0)
            else:
                raise ValueError(f"Unsupported chunk_execution: {self.chunk_execution}")
        return PolicyOutput(
            action=Action.create(arr),
            inference_latency_s=latency,
            action_chunk_size=chunk_size,
            extras={"raw_action_chunk_size": chunk_size},
        )
