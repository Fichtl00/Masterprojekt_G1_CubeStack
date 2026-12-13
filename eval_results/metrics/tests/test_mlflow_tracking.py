import math

from group2_eval.integrations.mlflow_tracking import _numeric_metrics


def test_numeric_metrics_ignores_text_none_and_non_finite():
    result = _numeric_metrics({"episodes": 3, "rate": 0.5, "ok": True, "bad": math.nan, "name": "x", "none": None})
    assert result == {"episodes": 3.0, "rate": 0.5, "ok": 1.0}
