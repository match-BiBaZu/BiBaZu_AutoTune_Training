"""Estimate belt clearance from the lowest point of the visible part contour."""

from statistics import median

from .classification_v2 import delta, number
from .classification_v2 import valid as valid_angle

STATUS_LABELS = {
    "disabled": "Deaktiviert",
    "not_recorded": "Nicht aufgezeichnet",
    "unknown": "Unklar",
    "contact": "Bandkontakt",
    "lifted": "Abgehoben",
}

REASON_LABELS = {
    "no_reference": "Keine stabile, vollständig sichtbare Ausgangslage gefunden.",
    "incomplete_observation": "Bandabstand oder stabile Endlage nicht durchgehend messbar.",
}


def support(row):
    value = row.get("belt_support_px")
    if row.get("present") and not row.get("touching_border") and number(value):
        return value
    return None


def angle(row):
    return row["angle_deg"] if valid_angle(row) else None


def consecutive(previous, current, max_gap):
    before, after = previous.get("timestamp"), current.get("timestamp")
    if not (number(before) and number(after) and 0 < after - before <= max_gap):
        return False
    before, after = previous.get("frame_id"), current.get("frame_id")
    return not (type(before) is int and type(after) is int) or after == before + 1


def initial_reference(rows, supports, config, threshold):
    first = None
    reference_angle = None
    lowest = highest = None
    for index, (row, value) in enumerate(zip(rows, supports, strict=True)):
        observed = angle(row)
        if observed is not None and abs(delta(0, observed)) > config.stable_span_deg:
            break
        if first is None:
            if value is None or not number(row.get("timestamp")):
                continue
            if observed is None:
                break
            first, reference_angle = index, observed
            lowest = highest = value
        elif (
            value is None
            or observed is None
            or abs(delta(reference_angle, observed)) > config.stable_span_deg
            or not consecutive(rows[index - 1], row, config.max_gap_seconds)
        ):
            break
        lowest, highest = min(lowest, value), max(highest, value)
        if highest - lowest > threshold:
            break
        if index - first >= 4 and row["timestamp"] - rows[first]["timestamp"] >= 0.05 - 1e-9:
            return first, index, float(median(supports[first : index + 1]))
    return None


def stable_ending(rows, first, last, config):
    reference = angle(rows[last])
    if reference is None:
        return False
    lowest = highest = 0.0
    for index in range(last - 1, first - 1, -1):
        observed = angle(rows[index])
        if observed is None:
            break
        offset = delta(reference, observed)
        lowest, highest = min(lowest, offset), max(highest, offset)
        if highest - lowest > config.stable_span_deg:
            break
        if last - index >= 4 and rows[last]["timestamp"] - rows[index]["timestamp"] >= (
            max(0.1, config.stable_seconds) - 1e-9
        ):
            return True
    return False


def evaluate_lift(rows, plan, *, completed):
    """Return the trial result and signed per-frame gaps in original camera pixels."""
    if not plan.measure_belt_lift:
        return {"status": "disabled"}, []
    threshold = plan.belt_lift_threshold_px
    config = plan.classification
    result = {"status": "unknown", "reason": "no_reference", "threshold_px": threshold}
    supports = [support(row) for row in rows]
    reference = initial_reference(rows, supports, config, threshold)
    if reference is None:
        return result, [None] * len(rows)
    first, initial_end, zero = reference
    gaps = [value - zero if value is not None else None for value in supports]
    gaps[:first] = [None] * first
    result.update(reference_px=zero, reference_first_frame=first, reference_last_frame=initial_end)
    last = max(index for index in range(first, len(rows)) if gaps[index] is not None)
    peak_index = None
    streak = 0
    uninterrupted = True
    for index in range(initial_end + 1, last + 1):
        gap = gaps[index]
        adjoining = consecutive(rows[index - 1], rows[index], config.max_gap_seconds)
        if not adjoining or gap is None or gap < -threshold:
            uninterrupted = False
            streak = 0
        if gap is not None and gap > threshold:
            streak += 1
            if streak == 3:
                candidates = range(index - 2, index + 1)
            else:
                candidates = (index,) if streak > 3 else ()
            for candidate in candidates:
                if peak_index is None or gaps[candidate] > gaps[peak_index]:
                    peak_index = candidate
        else:
            streak = 0
    if peak_index is not None:
        result.update(
            status="lifted", reason=None, height_px=gaps[peak_index], peak_frame=peak_index
        )
    elif (
        completed
        and uninterrupted
        and streak == 0
        and (
            last == len(rows) - 1 or consecutive(rows[last], rows[last + 1], config.max_gap_seconds)
        )
        and all(not row.get("present") or row.get("touching_border") for row in rows[last + 1 :])
        and stable_ending(rows, initial_end, last, config)
    ):
        result.update(status="contact", reason=None, height_px=0.0)
    else:
        result["reason"] = "incomplete_observation"
    return result, gaps
