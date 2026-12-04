#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from group2_eval.comparison import compare_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired model comparison using identical seeds.")
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--metric", default="success")
    args = parser.parse_args()
    print(json.dumps(compare_models(args.baseline, args.candidate, args.metric), indent=2))


if __name__ == "__main__":
    main()
