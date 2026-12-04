import csv
import json

import pytest

from group2_eval.repository_results import generate


def test_identical_files_and_inconsistent_summary(tmp_path):
    root = tmp_path / "eval_results"
    root.mkdir()
    data = dict(task="test", num_episodes=1, num_success=1, success_rate=1,
                episodes=[dict(episode=1, success=True, num_steps=9, duration_s=2.5)])
    for name in ("eval_results_a.json", "eval_results_b.json"):
        (root / name).write_text(json.dumps(data))
    output = root / "metrics" / "results"
    generate(tmp_path, output)
    with (output / "matrix.csv").open() as file:
        first, second = csv.DictReader(file)
    assert first["success_pct"] == "100.0"
    assert second["identical_to"] == first["source"]
    assert "1 Erfolge in 1 Episodeneinträgen" in (output / "report.md").read_text()
    data["num_success"] = 0
    (root / name).write_text(json.dumps(data))
    with pytest.raises(ValueError, match="disagrees"):
        generate(tmp_path, output)
