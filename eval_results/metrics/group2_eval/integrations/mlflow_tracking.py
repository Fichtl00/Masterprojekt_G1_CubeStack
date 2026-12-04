from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..report import summarize
from ..storage import load_jsonl


def _numeric_metrics(values: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for key, value in values.items():
        if isinstance(value, bool):
            metrics[key] = float(value)
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            metrics[key] = float(value)
    return metrics


def log_evaluation_to_mlflow(
    output_dir: str | Path,
    *,
    checkpoint: str,
    tracking_uri: str,
    experiment_name: str = "Group2-Unitree-VLA-Evaluation",
    run_name: str | None = None,
    extra_params: dict[str, Any] | None = None,
) -> str:
    """Log one completed simulation evaluation to MLflow.

    MLflow is imported lazily, so normal evaluation remains dependency-light.
    Returns the MLflow run id.
    """
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError(
            "MLflow is not installed. Install with: pip install -e '.[mlflow]'"
        ) from exc

    output = Path(output_dir).resolve()
    episodes_path = output / "episodes.jsonl"
    summary = summarize(episodes_path)
    rows = list(load_jsonl(episodes_path))
    if not rows:
        raise RuntimeError("No completed episodes are available for MLflow logging.")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name or checkpoint) as run:
        params = {
            "checkpoint": checkpoint,
            "model_name": rows[0].get("model_name", "unknown"),
            "task_name": rows[0].get("task_name", "unknown"),
            "scenario_name": rows[0].get("scenario_name", "unknown"),
            "episodes": len(rows),
            **(extra_params or {}),
        }
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.set_tag("evaluation.type", "isaac_sim_closed_loop")
        mlflow.set_tag("checkpoint.name", checkpoint)
        mlflow.log_metrics(_numeric_metrics(summary.get("overall", {})))

        # These step metrics create episode-by-episode plots in the MLflow UI.
        for index, row in enumerate(rows):
            mlflow.log_metric("episode_success", float(bool(row.get("success"))), step=index)
            for key in (
                "duration_s",
                "time_to_success_s",
                "best_partial_score",
                "inference_latency_mean_ms",
                "inference_latency_p95_ms",
                "final_placement_xy_mean_m",
                "action_jerk_rms",
            ):
                value = row.get(key)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    mlflow.log_metric(f"episode_{key}", float(value), step=index)

        for artifact in ("summary.json", "report.md", "episodes.csv", "episodes.jsonl", "steps.jsonl"):
            path = output / artifact
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="evaluation")
        return run.info.run_id
