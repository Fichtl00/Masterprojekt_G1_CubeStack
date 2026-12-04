from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .statistics import bootstrap_mean_ci, wilson_interval
from .storage import load_jsonl


IMPORTANT_METRICS = [
    "success",
    "duration_s",
    "time_to_success_s",
    "best_partial_score",
    "final_placement_xy_mean_m",
    "final_placement_z_mean_m",
    "max_block_tilt_deg",
    "action_jerk_rms",
    "inference_latency_mean_ms",
    "inference_latency_p95_ms",
    "inference_deadline_miss_rate",
    "rss_peak_mb",
    "gpu_memory_peak_mb",
]


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else float("nan")


def summarize(episodes_path: str | Path) -> dict[str, Any]:
    rows = list(load_jsonl(episodes_path))
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("model_name")), str(row.get("scenario_name")))].append(row)

    groups = []
    for (model, scenario), values in sorted(grouped.items()):
        successes = sum(bool(row.get("success")) for row in values)
        low, high = wilson_interval(successes, len(values))
        group: dict[str, Any] = {
            "model_name": model,
            "scenario_name": scenario,
            "episodes": len(values),
            "successes": successes,
            "success_rate": successes / len(values),
            "success_ci95_low": low,
            "success_ci95_high": high,
        }
        for metric in IMPORTANT_METRICS[1:]:
            group[f"mean_{metric}"] = _mean(values, metric)
        groups.append(group)

    overall = {}
    if rows:
        successes = sum(bool(row.get("success")) for row in rows)
        low, high = wilson_interval(successes, len(rows))
        overall = {
            "episodes": len(rows),
            "successes": successes,
            "success_rate": successes / len(rows),
            "success_ci95_low": low,
            "success_ci95_high": high,
        }
        for metric in IMPORTANT_METRICS[1:]:
            values = [row.get(metric, np.nan) for row in rows]
            overall[f"mean_{metric}"] = _mean(rows, metric)
            ci_low, ci_high = bootstrap_mean_ci(values)
            overall[f"{metric}_mean_ci95_low"] = ci_low
            overall[f"{metric}_mean_ci95_high"] = ci_high

    return {"overall": overall, "groups": groups}


def generate_markdown_report(episodes_path: str | Path, output_path: str | Path) -> Path:
    summary = summarize(episodes_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overall = summary["overall"]

    lines = [
        "# Group 2 VLA Evaluation Report",
        "",
        "## Executive summary",
        "",
    ]
    if not overall:
        lines.append("No completed episodes were found.")
    else:
        lines.extend(
            [
                f"- Episodes: **{overall['episodes']}**",
                f"- Successful episodes: **{overall['successes']}**",
                (
                    "- Task success rate: "
                    f"**{overall['success_rate'] * 100:.1f}%** "
                    f"(95% Wilson CI: {overall['success_ci95_low'] * 100:.1f}%–"
                    f"{overall['success_ci95_high'] * 100:.1f}%)"
                ),
                f"- Mean inference latency: **{overall.get('mean_inference_latency_mean_ms', float('nan')):.2f} ms**",
                f"- Mean placement XY error: **{overall.get('mean_final_placement_xy_mean_m', float('nan')) * 1000:.2f} mm**",
                "",
            ]
        )

    lines.extend(
        [
            "## Results by scenario",
            "",
            "| Model | Scenario | Episodes | Success rate | 95% CI | Mean latency | Mean XY error | Best partial score |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group in summary["groups"]:
        lines.append(
            "| {model_name} | {scenario_name} | {episodes} | {rate:.1f}% | {low:.1f}–{high:.1f}% | "
            "{latency:.2f} ms | {xy:.2f} mm | {partial:.3f} |".format(
                **group,
                rate=group["success_rate"] * 100,
                low=group["success_ci95_low"] * 100,
                high=group["success_ci95_high"] * 100,
                latency=group.get("mean_inference_latency_mean_ms", float("nan")),
                xy=group.get("mean_final_placement_xy_mean_m", float("nan")) * 1000,
                partial=group.get("mean_best_partial_score", float("nan")),
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation rules",
            "",
            "1. **Task success rate is the primary metric.** Loss alone is not an execution metric.",
            "2. Compare models on exactly the same seeds and initial states.",
            "3. A model is not better solely because its mean is larger; inspect the confidence interval and failure modes.",
            "4. Report latency together with the control deadline. A fast but unsuccessful model is not useful; a successful model that misses the deadline is not deployable.",
            "5. Use placement and stability metrics to distinguish near-success from physically stable stacking.",
            "",
            "## Stored artifacts",
            "",
            "- `episodes.jsonl`: one complete record per rollout",
            "- `episodes.csv`: spreadsheet-compatible episode results",
            "- `steps.jsonl`: optional per-step diagnostic data",
            "- `summary.json`: aggregated values used in this report",
        ]
    )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary_path = output_path.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=True), encoding="utf-8")
    return output_path
