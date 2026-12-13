#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from group2_eval.adapters import MockPolicy, MockStackEnvironment
from group2_eval.config import EvaluationConfig
from group2_eval.report import generate_markdown_report
from group2_eval.runner import EvaluationRunner
from group2_eval.types import Scenario


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a dependency-light framework check.")
    parser.add_argument("--output", default="outputs/mock")
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()

    config = EvaluationConfig(
        model_name="mock-policy",
        task_name="mock-block-stacking",
        episodes_per_scenario=args.episodes,
        max_steps=80,
        output_dir=args.output,
        control_hz=20.0,
    )
    runner = EvaluationRunner(MockStackEnvironment(), MockPolicy(), config)
    runner.run([Scenario(name="baseline", seed=100)])
    generate_markdown_report(Path(args.output) / "episodes.jsonl", Path(args.output) / "report.md")
    print(f"Results written to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
