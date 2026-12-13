from pathlib import Path

from group2_eval.adapters import MockPolicy, MockStackEnvironment
from group2_eval.config import EvaluationConfig
from group2_eval.runner import EvaluationRunner
from group2_eval.types import Scenario


def test_mock_runner_creates_results(tmp_path: Path):
    config = EvaluationConfig(
        model_name="mock-policy",
        task_name="mock-task",
        episodes_per_scenario=1,
        max_steps=80,
        output_dir=str(tmp_path),
    )
    results = EvaluationRunner(MockStackEnvironment(), MockPolicy(), config).run(
        [Scenario(name="baseline", seed=1)]
    )
    assert len(results) == 1
    assert results[0].success is True
    assert (tmp_path / "episodes.jsonl").exists()
    assert (tmp_path / "episodes.csv").exists()
