"""The optional measurement must never turn missing coverage into belt contact."""

from types import SimpleNamespace

import pytest

from bibazu_autotune_training.belt_lift import evaluate_lift
from bibazu_autotune_training.models import ClassificationConfig


def plan(enabled=True):
    return SimpleNamespace(
        measure_belt_lift=enabled, belt_lift_threshold_px=3, classification=ClassificationConfig(90)
    )


def passage():
    angles = [0] * 6 + [12, 25, 50, 80] + [90] * 10
    rows = [
        {
            "timestamp": index * 0.02,
            "frame_id": index,
            "present": True,
            "touching_border": False,
            "angle_deg": value,
            "belt_support_px": -120,
        }
        for index, value in enumerate(angles)
    ]
    rows.extend(
        [
            {"timestamp": 0.4, "frame_id": 20, "present": True, "touching_border": True},
            {"timestamp": 0.42, "frame_id": 21, "present": False},
        ]
    )
    return rows


def test_confirmed_lift_uses_peak_of_consecutive_episode():
    rows = passage()
    for index, gap in enumerate([5, 12, 6, 0, 26, 0], 6):
        rows[index]["belt_support_px"] += gap
    result, gaps = evaluate_lift(rows, plan(), completed=True)
    assert result["status"] == "lifted"
    assert result["height_px"] == gaps[result["peak_frame"]] == 12
    assert result["peak_frame"] == 7
    assert result["reference_px"] == -120
    assert gaps[-2:] == [None, None]


def test_rolling_in_contact_and_isolated_noise_have_no_confirmed_lift():
    rows = passage()
    rows[8]["belt_support_px"] += 10
    result, _ = evaluate_lift(rows, plan(), completed=True)
    assert result["status"] == "contact"
    assert result["height_px"] == 0


@pytest.mark.parametrize("failure", ["partial", "gap", "cropped", "unstable_end", "missing_tail"])
def test_no_contact_result_without_complete_observation(failure):
    rows = passage()
    if failure == "gap":
        rows.pop(8)
    elif failure == "cropped":
        rows[8]["touching_border"] = True
    elif failure == "unstable_end":
        rows[18]["angle_deg"] = 55
    elif failure == "missing_tail":
        rows[18]["belt_support_px"] = rows[19]["belt_support_px"] = None
    result, _ = evaluate_lift(rows, plan(), completed=failure != "partial")
    assert result["status"] == "unknown"
    assert result.get("height_px") is None


def test_motion_at_entry_cannot_use_a_later_rest_as_reference():
    rows = passage()[6:]
    for row in rows[4:-2]:
        row["angle_deg"] = 0
    result, gaps = evaluate_lift(rows, plan(), completed=True)
    assert result["reason"] == "no_reference"
    assert all(gap is None for gap in gaps)


def test_starting_reference_requires_stable_support_and_five_observations():
    rows = passage()
    rows[1]["belt_support_px"] += 4
    for data in (rows, passage()[2:]):
        result, _ = evaluate_lift(data, plan(), completed=True)
        assert result["reason"] == "no_reference"


def test_disabled_and_missing_measurement_have_no_height():
    assert evaluate_lift(passage(), plan(False), completed=True) == ({"status": "disabled"}, [])
    result, gaps = evaluate_lift([], plan(), completed=False)
    assert result["status"] == "unknown"
    assert result.get("height_px") is None
    assert gaps == []
