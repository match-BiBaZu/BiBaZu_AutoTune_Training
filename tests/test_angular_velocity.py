"""Ensure speed estimates use the observed motion, timestamps and continuity."""

import itertools

import pytest

from bibazu_autotune_training.angular_velocity import MAX_FIELD, MEAN_FIELD, angular_velocity
from bibazu_autotune_training.classification import evaluate
from bibazu_autotune_training.models import ClassificationConfig


def passage(angle_at, *, cadence=(0.01,), end=1.4):
    times = itertools.accumulate(itertools.cycle(cadence), initial=0.0)
    return [
        {
            "timestamp": stamp,
            "frame_id": index,
            "angle_deg": (angle_at(stamp) + 90) % 180 - 90,
            "present": True,
        }
        for index, stamp in enumerate(itertools.takewhile(lambda time: time < end, times))
    ]


def estimate(rows):
    evaluation, samples = evaluate(rows, ClassificationConfig(180, observable_confirmed=True))
    return evaluation, angular_velocity(evaluation, samples)


@pytest.mark.parametrize("cadence", [(0.01,), (0.005, 0.013, 0.008, 0.015)])
@pytest.mark.parametrize("direction", [-1, 1])
def test_constant_speed_across_wrapped_camera_angles(cadence, direction):
    rows = passage(lambda time: direction * 600 * min(0.3, max(0, time - 0.4)), cadence=cadence)
    evaluation, speeds = estimate(rows)
    assert evaluation["rotation_deg"] == pytest.approx(direction * 180)
    assert speeds[MAX_FIELD] == pytest.approx(600)
    assert speeds[MEAN_FIELD] == pytest.approx(600, rel=0.03)


def test_returning_to_start_counts_both_directions_and_ignores_waiting():
    def motion(time):
        return max(0.0, min(500 * (time - 0.4), 250 * (1 - time)))

    evaluation, speeds = estimate(passage(motion, end=3))
    assert evaluation["rotation_deg"] == pytest.approx(0)
    assert speeds[MAX_FIELD] == pytest.approx(500)
    assert 280 < speeds[MEAN_FIELD] < 370
    assert estimate(passage(motion, end=1.4))[1] == speeds


def test_single_angle_outlier_cannot_define_the_peak():
    rows = passage(lambda time: 400 * min(0.3, max(0, time - 0.4)))
    rows[55]["angle_deg"] += 25
    evaluation, speeds = estimate(rows)
    assert evaluation["quality"] == "valid"
    assert speeds[MAX_FIELD] < 480
    assert speeds[MEAN_FIELD] == pytest.approx(400, rel=0.04)


@pytest.mark.parametrize("fault", ["frame_gap", "time_gap", "poor_tracking", "too_short", "still"])
def test_speed_is_optional_when_motion_coverage_is_insufficient(fault):
    duration = 0.04 if fault == "too_short" else 0.3
    rate = 0 if fault == "still" else 400
    rows = passage(lambda time: rate * min(duration, max(0, time - 0.4)))
    if fault == "frame_gap":
        rows.pop(55)
    if fault == "time_gap":
        for row in rows[55:]:
            row["timestamp"] += 0.02
    if fault == "poor_tracking":
        rows[55]["angle_deg"] = None
    evaluation, speeds = estimate(rows)
    assert speeds == {}
    if fault in {"time_gap", "too_short", "still"}:
        assert evaluation["quality"] == "valid"


def test_unusable_prefix_and_suffix_do_not_hide_valid_motion():
    rows = passage(lambda time: 500 * min(0.3, max(0, time - 0.4)))
    for row in rows[:15] + rows[-15:]:
        row["angle_deg"] = None
    evaluation, speeds = estimate(rows)
    assert evaluation["quality"] == "valid"
    assert speeds[MAX_FIELD] == pytest.approx(500)
