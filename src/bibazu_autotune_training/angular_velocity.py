"""Estimate angular speed over the observed motion between two resting poses."""

from bisect import bisect_left
from itertools import combinations
from statistics import median

from .classification_v2 import number

MAX_FIELD = "max_angular_velocity_deg_s"
MEAN_FIELD = "mean_angular_velocity_deg_s"

MOTION_DEGREES = 5.0
MAX_FRAME_SECONDS = 0.025
WINDOW_SECONDS = 0.05
EPSILON = 1e-9


def adjoining(left, right):
    before, after = left.get("timestamp"), right.get("timestamp")
    return (
        number(left.get("continuous_angle_deg"))
        and number(right.get("continuous_angle_deg"))
        and number(before)
        and number(after)
        and 0 < after - before <= MAX_FRAME_SECONDS + EPSILON
        and left["segment"] == right["segment"]
        and not right["gap"]
    )


def departure(angles, links, reference, direction):
    starts = range(len(angles) - 2) if direction == 1 else range(len(angles) - 1, 1, -1)
    for start in starts:
        first = min(start, start + 2 * direction)
        if all(links[first : first + 2]) and all(
            abs(value - reference) >= MOTION_DEGREES - EPSILON
            for value in angles[first : first + 3]
        ):
            return start
    return None


def window_speeds(times, angles):
    for start, stamp in enumerate(times):
        end = max(start + 4, bisect_left(times, stamp + WINDOW_SECONDS - EPSILON, start))
        if end >= len(times):
            break
        points = zip(times[start : end + 1], angles[start : end + 1], strict=True)
        # The median of the pairwise slopes limits the impact of a single bad frame.
        slope = median(
            (after - before) / (right - left)
            for (left, before), (right, after) in combinations(points, 2)
        )
        yield stamp + (times[end] - stamp) / 2, abs(slope)


def angular_velocity(evaluation, samples):
    """Return optional outcomes. A flip label or isolated angles cannot supply speed."""
    if evaluation.get("quality") != "valid":
        return {}
    initial, final = evaluation.get("initial_angle_deg"), evaluation.get("final_angle_deg")
    start_time = evaluation.get("analysis_start_timestamp")
    end_time = evaluation.get("analysis_end_timestamp")
    if not all(number(value) for value in (initial, final, start_time, end_time)):
        return {}
    first = next((i for i, row in enumerate(samples) if row["timestamp"] == start_time), None)
    last = next(
        (i for i in range(len(samples) - 1, -1, -1) if samples[i]["timestamp"] == end_time), None
    )
    if first is None or last is None or last - first < 4:
        return {}
    rows = samples[first : last + 1]
    links = [adjoining(left, right) for left, right in zip(rows, rows[1:], strict=False)]
    raw = [row["continuous_angle_deg"] for row in rows]
    # Smooth the motion boundaries. Fit slopes to the raw angles so an outlier
    # affects a single sample and cannot spread to its neighbors in the fit.
    angles = list(raw)
    for index in range(1, len(raw) - 1):
        if links[index - 1] and links[index]:
            angles[index] = median(raw[index - 1 : index + 2])
    start = departure(angles, links, initial, 1)
    end = departure(angles, links, final, -1)
    if start is None or end is None or start > end:
        return {}
    start, end = max(0, start - 1), min(len(rows) - 1, end + 1)
    if not all(links[start:end]):
        return {}
    speeds = list(
        window_speeds([row["timestamp"] for row in rows[start : end + 1]], raw[start : end + 1])
    )
    if not speeds:
        return {}
    maximum = max(value for _, value in speeds)
    if len(speeds) == 1:
        return {MAX_FIELD: maximum, MEAN_FIELD: maximum}
    area = sum(
        (right - left) * (before + after) / 2
        for (left, before), (right, after) in zip(speeds, speeds[1:], strict=False)
    )
    return {MAX_FIELD: maximum, MEAN_FIELD: area / (speeds[-1][0] - speeds[0][0])}
