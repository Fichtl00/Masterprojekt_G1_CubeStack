#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from group2_eval.report import generate_markdown_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Markdown report from episodes.jsonl.")
    parser.add_argument("episodes", help="Path to episodes.jsonl")
    parser.add_argument("--output", default=None, help="Output report path")
    args = parser.parse_args()
    episodes = Path(args.episodes)
    output = Path(args.output) if args.output else episodes.parent / "report.md"
    generate_markdown_report(episodes, output)
    print(output)


if __name__ == "__main__":
    main()
