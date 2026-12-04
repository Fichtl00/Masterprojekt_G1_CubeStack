from group2_eval.statistics import paired_bootstrap_difference, wilson_interval


def test_wilson_interval_contains_rate():
    low, high = wilson_interval(8, 10)
    assert low < 0.8 < high


def test_paired_difference_positive():
    result = paired_bootstrap_difference([0, 0, 1, 0], [1, 0, 1, 1], samples=1000)
    assert result["mean_difference"] > 0
