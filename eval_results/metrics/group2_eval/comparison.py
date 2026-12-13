from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .statistics import paired_bootstrap_difference
from .storage import load_jsonl


def compare_models(
    baseline_path: str | Path,
    candidate_path: str | Path,
    metric: str = "success",
) -> dict[str, Any]:
    """Paired comparison using matching scenario name and seed."""
    baseline = {
        (str(row.get("scenario_name")), int(row.get("seed", -1))): row
        for row in load_jsonl(baseline_path)
    }
    candidate = {
        (str(row.get("scenario_name")), int(row.get("seed", -1))): row
        for row in load_jsonl(candidate_path)
    }
    keys = sorted(set(baseline).intersection(candidate))
    if not keys:
        raise ValueError("No matching scenario/seed pairs were found.")
    a = [float(bool(baseline[key].get(metric))) if metric == "success" else float(baseline[key].get(metric, np.nan)) for key in keys]
    b = [float(bool(candidate[key].get(metric))) if metric == "success" else float(candidate[key].get(metric, np.nan)) for key in keys]
    valid = [(x, y) for x, y in zip(a, b) if np.isfinite(x) and np.isfinite(y)]
    if not valid:
        raise ValueError(f"No finite paired values for metric '{metric}'.")
    a_valid, b_valid = zip(*valid)
    stats = paired_bootstrap_difference(a_valid, b_valid)
    stats.update({"metric": metric, "paired_episodes": len(valid)})
    return stats
