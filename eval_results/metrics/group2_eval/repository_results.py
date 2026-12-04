"""Generate the CubeStack run matrix from the native evaluator logs."""
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from .statistics import wilson_interval


def summarize(path, root):
    data = json.loads(path.read_text(encoding="utf-8"))
    episodes = data["episodes"]
    if not episodes or len(episodes) != data["num_episodes"]:
        raise ValueError(f"{path}: inconsistent episode count")
    ids = set()
    for episode in episodes:
        if type(episode["success"]) is not bool or episode["episode"] in ids:
            raise ValueError(f"{path}: invalid outcome or duplicate episode ID")
        ids.add(episode["episode"])
        if type(episode["num_steps"]) is not int or episode["num_steps"] < 0:
            raise ValueError(f"{path}: invalid step count")
        duration = episode["duration_s"]
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"{path}: invalid duration")
    n = len(episodes)
    wins = sum(e["success"] for e in episodes)
    if wins != data["num_success"] or not math.isclose(wins / n, data["success_rate"]):
        raise ValueError(f"{path}: summary disagrees with episode outcomes")
    low, high = wilson_interval(wins, n)
    settings = path.with_name("README.md")
    description = settings.read_text(encoding="utf-8") if settings.exists() else ""
    def setting(key):
        match = re.search(r"^- " + re.escape(key) + r":\s*([0-9.]+)", description, re.M | re.I)
        return match.group(1) if match else ""
    return dict(source=path.relative_to(root).as_posix(), task=data["task"],
                horizon=data.get("action_horizon", ""), smoothing=data.get("action_smoothing_alpha", ""),
                hand_multiplier=data.get("hand_action_multiplier", ""),
                damping=setting("Arm-Actuator Damping"), velocity_scale=setting("GROOT_VEL_LIMIT_SCALE"),
                episodes=n, successes=wins, success_pct=round(100*wins/n, 2),
                wilson_low_pct=round(100*low, 2), wilson_high_pct=round(100*high, 2),
                mean_steps=round(mean(e["num_steps"] for e in episodes), 2),
                mean_wall_seconds=round(mean(e["duration_s"] for e in episodes), 2))


def generate(root, output):
    paths = sorted(p for p in (root / "eval_results").rglob("*.json")
                   if (p.name == "results.json" or p.name.startswith("eval_results_"))
                   and "metrics" not in p.relative_to(root).parts)
    if not paths:
        raise ValueError(f"No native results found in {root}/eval_results")
    seen = {}
    rows = []
    counts = Counter()
    for path in paths:
        row = summarize(path, root)
        digest = hashlib.sha256(path.read_bytes()).digest()
        row["identical_to"] = seen.get(digest, "")
        if digest not in seen:
            seen[digest] = row["source"]
            counts["episodes"] += row["episodes"]
            counts["wins"] += row["successes"]
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# CubeStack – Auswertung der gespeicherten Rollouts", "",
             f"{len(rows)} Ergebnisdateien, {len(seen)} verschiedene Dateiinhalte. "
             f"Nach Abzug bytegleicher Kopien: {counts['wins']} Erfolge in {counts['episodes']} Episodeneinträgen.",
             "", "Die vollständigen Einstellungen, Quellen und Wilson-Intervalle stehen in matrix.csv. "
             "Eine markierte Kopie zählt in der Gesamtzahl einmal.", "",
             "| Lauf (Pfad unter eval_results) | Erfolg / Episoden | Ø Schritte | Ø Laufzeit (s) |",
             "|---|---:|---:|---:|"]
    for row in rows:
        label = row["source"].removeprefix("eval_results/")
        if row["identical_to"]:
            label += " (Kopie)"
        lines.append(f"| {label} | {row['successes']}/{row['episodes']} | {row['mean_steps']} | {row['mean_wall_seconds']} |")
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    package = Path(__file__).resolve().parents[1]
    generate(package.parents[1], package / "results")
