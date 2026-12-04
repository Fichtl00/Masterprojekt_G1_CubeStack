from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class StackGeometryConfig:
    block_order: tuple[str, ...] = ("red_block", "yellow_block", "green_block")
    block_height_m: float = 0.05
    xy_tolerance_m: float = 0.025
    z_tolerance_m: float = 0.015
    tilt_tolerance_deg: float = 12.0
    max_linear_speed_mps: float = 0.025
    max_angular_speed_radps: float = 0.35
    hold_steps: int = 20
    quaternion_order: str = "wxyz"
    workspace_min_xyz: tuple[float, float, float] = (-5.4, -5.05, 0.50)
    workspace_max_xyz: tuple[float, float, float] = (-2.9, -2.8, 2.00)
    target_xy: tuple[float, float] | None = (-4.19, -3.945)
    target_xy_tolerance_m: float = 0.04


@dataclass
class EvaluationConfig:
    model_name: str = "UnifoLM-Group2"
    task_name: str = "Isaac-Stack-RgyBlock-G129-Dex1-Joint"
    control_hz: float = 20.0
    max_steps: int = 400
    episodes_per_scenario: int = 20
    record_steps: bool = True
    sample_resources_every_n_steps: int = 5
    output_dir: str = "outputs/group2_evaluation"
    stack: StackGeometryConfig = field(default_factory=StackGeometryConfig)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "EvaluationConfig":
        stack_data = data.pop("stack", {})
        if "block_order" in stack_data:
            stack_data["block_order"] = tuple(stack_data["block_order"])
        for key in ("workspace_min_xyz", "workspace_max_xyz", "target_xy"):
            if key in stack_data and stack_data[key] is not None:
                stack_data[key] = tuple(stack_data[key])
        return cls(stack=StackGeometryConfig(**stack_data), **data)

    @classmethod
    def load(cls, path: str | Path) -> "EvaluationConfig":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            return cls.from_mapping(json.loads(text))
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install PyYAML or use a JSON configuration file.") from exc
        return cls.from_mapping(yaml.safe_load(text) or {})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
