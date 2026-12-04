#!/usr/bin/env python3
"""Version-neutral LIBERO entry point.

The factory module must expose:
    create_bundle() -> tuple[EnvironmentAdapter, PolicyAdapter, list[Scenario], EvaluationConfig]

This keeps the metric framework stable when LIBERO or a model repository changes
its environment-construction API.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from group2_eval.report import generate_markdown_report
from group2_eval.runner import EvaluationRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LIBERO through the common evaluation runner.")
    parser.add_argument("--factory", required=True, help="Python path module:function")
    args = parser.parse_args()
    module_name, function_name = args.factory.split(":", 1)
    factory = getattr(importlib.import_module(module_name), function_name)
    env, policy, scenarios, config = factory()
    EvaluationRunner(env=env, policy=policy, config=config).run(scenarios)
    output = Path(config.output_dir)
    generate_markdown_report(output / "episodes.jsonl", output / "report.md")
    print(f"Results written to {output.resolve()}")


if __name__ == "__main__":
    main()
