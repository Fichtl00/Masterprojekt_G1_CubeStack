import numpy as np

from group2_eval.config import StackGeometryConfig
from group2_eval.success import BlockStackingSuccessDetector
from group2_eval.types import ObjectState


def _objects(xy_offset=0.0, speed=0.0):
    base = np.array([-4.19, -3.945, 0.82])
    return {
        "red_block": ObjectState.create(base, [1, 0, 0, 0], [speed, 0, 0]),
        "yellow_block": ObjectState.create(base + [xy_offset, 0, 0.05], [1, 0, 0, 0], [speed, 0, 0]),
        "green_block": ObjectState.create(base + [-xy_offset, 0, 0.10], [1, 0, 0, 0], [speed, 0, 0]),
    }


def test_success_requires_hold_interval():
    cfg = StackGeometryConfig(hold_steps=3)
    detector = BlockStackingSuccessDetector(cfg)
    assert detector.update(_objects()).success is False
    assert detector.update(_objects()).success is False
    status = detector.update(_objects())
    assert status.success is True
    assert status.partial_score == 1.0


def test_alignment_error_prevents_success():
    cfg = StackGeometryConfig(hold_steps=1, xy_tolerance_m=0.02)
    status = BlockStackingSuccessDetector(cfg).update(_objects(xy_offset=0.04))
    assert status.success is False
    assert status.partial_score < 1.0


def test_motion_prevents_success():
    cfg = StackGeometryConfig(hold_steps=1, max_linear_speed_mps=0.02)
    status = BlockStackingSuccessDetector(cfg).update(_objects(speed=0.1))
    assert status.success is False
    assert status.stable_candidate is False
