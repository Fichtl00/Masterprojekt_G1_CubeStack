from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from .types import EpisodeResult, StepSample


def _json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return value.__dict__
    return str(value)


class ResultStore:
    def __init__(self, output_dir: str | Path, record_steps: bool = True):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.record_steps = record_steps
        self.episodes_jsonl = self.output_dir / "episodes.jsonl"
        self.steps_jsonl = self.output_dir / "steps.jsonl"

    def write_episode(self, result: EpisodeResult) -> None:
        with self.episodes_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result.to_dict(), default=_json_default, allow_nan=True) + "\n")

    def write_step(
        self,
        model_name: str,
        task_name: str,
        scenario_name: str,
        seed: int,
        episode_index: int,
        step_index: int,
        sample: StepSample,
        status: Any,
    ) -> None:
        if not self.record_steps:
            return
        row = {
            "model_name": model_name,
            "task_name": task_name,
            "scenario_name": scenario_name,
            "seed": seed,
            "episode_index": episode_index,
            "step_index": step_index,
            "timestamp_s": sample.timestamp_s,
            "inference_latency_s": sample.inference_latency_s,
            "cpu_percent": sample.cpu_percent,
            "rss_mb": sample.rss_mb,
            "gpu_memory_mb": sample.gpu_memory_mb,
            "action": sample.action.values.tolist() if sample.action is not None else None,
            "object_positions": {
                name: state.position.tolist() for name, state in sample.observation.objects.items()
            },
            "stack_status": status.__dict__,
        }
        with self.steps_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=_json_default, allow_nan=True) + "\n")

    def export_csv(self) -> Path:
        rows = list(load_jsonl(self.episodes_jsonl))
        output = self.output_dir / "episodes.csv"
        if not rows:
            output.write_text("", encoding="utf-8")
            return output
        fieldnames: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    fieldnames.append(key)
                    seen.add(key)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return output


def load_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
