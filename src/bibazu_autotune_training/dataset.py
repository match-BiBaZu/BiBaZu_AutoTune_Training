"""Reviewed tabular exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .angular_velocity import MAX_FIELD, MEAN_FIELD
from .review_angles import complete_angles
from .shape_features import campaign_shape_features
from .storage import CampaignStore
from .workpiece_catalog import catalog_features


def flatten_scalars(value, prefix="feature"):
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            result.update(flatten_scalars(item, prefix + "_" + key))
    elif isinstance(value, (tuple, list)) and len(value) <= 9:
        for index, item in enumerate(value):
            result.update(flatten_scalars(item, prefix + "_" + str(index)))
    elif value is None or isinstance(value, (str, bool, int, float)):
        result[prefix] = value
    return result


class DatasetReader:
    def __init__(self, campaigns):
        self.stores = [
            item if isinstance(item, CampaignStore) else CampaignStore(item) for item in campaigns
        ]

    def rows(self, *, include_excluded=False, include_shape_features=False):
        for store in self.stores:
            plan = store.plan
            if plan.measure_belt_lift:
                missing_lift = {"status": "unknown", "reason": "no_reference"}
            else:
                status = (
                    "disabled" if "measure_belt_lift" in store.manifest["plan"] else "not_recorded"
                )
                missing_lift = {"status": status}
            snapshot = plan.snapshot
            features = flatten_scalars(
                {
                    key: snapshot.get(key)
                    for key in (
                        "geometry",
                        "material",
                        "configuration",
                        "candidate_mount",
                    )
                }
            )
            candidate = snapshot.get("candidate", {})
            features.update(
                flatten_scalars(
                    {
                        "catalog": catalog_features(snapshot),
                        "mechanics": candidate.get("mechanics"),
                        "impact": candidate.get("impact"),
                        "oriented_center_m": candidate.get("center_m"),
                        "oriented_inertia_kg_m2": candidate.get("inertia_cm_kg_m2"),
                    }
                )
            )
            if include_shape_features is True or (
                include_shape_features is None and plan.measure_shape_features
            ):
                features.update(flatten_scalars(campaign_shape_features(store), "feature_shape"))
            for record in store.trials():
                annotation = store.annotation(record["trial_id"])
                evaluation = record.get("evaluation", {})
                angle_review = store.angle_review(record["trial_id"])
                angles = (
                    angle_review["evaluation"]
                    if angle_review and angle_review["usable"]
                    else evaluation
                )
                reviewed_angles = bool(angle_review and angle_review["usable"])
                method = (
                    angle_review.get("selection_method", "manual_interval")
                    if reviewed_angles
                    else "automatic"
                )
                points = angle_review.get("point_frames", {}) if reviewed_angles else {}
                selected_frames = {key: points.get(key) for key in ("initial", "peak", "final")}
                interval = reviewed_angles and method != "manual_points"
                label = annotation["label"] if annotation else evaluation.get("label")
                excluded = annotation["excluded"] if annotation else False
                angle_error = angle_review.get("error", "") if angle_review else ""
                if excluded and not include_excluded:
                    continue
                automatic_lift = record.get("belt_lift", missing_lift)
                lift_review = store.lift_review(record["trial_id"])
                lift = lift_review or automatic_lift
                peak = lift.get("peak_frame")
                automatic_peak = automatic_lift.get("peak_frame")
                array = record["requested_parameters"]["arrays"][plan.array_index - 1]
                readback = record.get("readback_parameters", {}).get("arrays", [])
                actual = next((a for a in readback if a["index"] == plan.array_index), {})
                prediction = record.get("analytical", {}).get("pressure", {}).get("gauge_pa")
                yield {
                    **features,
                    "campaign_id": store.campaign_id,
                    "trial_id": record["trial_id"],
                    "slot": record["slot"],
                    "replaces_trial_id": record.get("replaces_trial_id"),
                    "part_group": snapshot.get("mesh_sha256", plan.context.get("part_name")),
                    "transition_group": json.dumps(plan.context, sort_keys=True),
                    "point_index": record["point_index"],
                    "repetition": record["repetition"],
                    "status": record["status"],
                    "stop_reason": record.get("stop_reason"),
                    "resolution": record.get("resolution"),
                    "array_index": plan.array_index,
                    "nozzles": "+".join(
                        str(i + 1) for i, on in enumerate(array["nozzles_enabled"]) if on
                    ),
                    "input_pressure_mbar": array["pressure_mbar"],
                    "input_pulse_duration_ms": array["pulse_duration_ms"],
                    "input_offset_mm": array["offset_mm"],
                    "input_delay_ms": array["delay_ms"],
                    "input_conveyor_speed_mm_per_sec": record["requested_parameters"][
                        "conveyor_speed_mm_per_sec"
                    ],
                    "input_target_angle_deg": plan.classification.target_angle_deg,
                    "input_rotation_axis": candidate.get("turn", {}).get("axis"),
                    "readback_pressure_mbar": actual.get("pressure_mbar"),
                    "analytical_pressure_mbar": prediction / 100
                    if prediction is not None
                    else None,
                    "label": label,
                    "automatic_label": evaluation.get("label"),
                    "automatic_review_conflict": bool(
                        "reanalysis_camera_direction" in record
                        and annotation
                        and not excluded
                        and label is not None
                        and evaluation.get("label") is not None
                        and label != evaluation["label"]
                    ),
                    "quality": evaluation.get("quality", "review_required"),
                    "quality_reasons": ";".join(evaluation.get("reasons", [])),
                    "quality_warnings": ";".join(evaluation.get("warnings", [])),
                    "evaluation_version": evaluation.get("algorithm_version", 1),
                    "reviewed": annotation is not None,
                    "excluded": excluded,
                    "review_reason": annotation["reason"] if annotation else "",
                    "lift_status": lift["status"],
                    "lift_height_px": lift.get("height_px"),
                    "lift_peak_frame": peak + 1 if peak is not None else None,
                    "lift_source": "reviewed"
                    if lift_review
                    else "automatic"
                    if automatic_lift["status"] not in {"disabled", "not_recorded"}
                    else None,
                    "automatic_lift_status": automatic_lift["status"],
                    "automatic_lift_height_px": automatic_lift.get("height_px"),
                    "automatic_lift_peak_frame": automatic_peak + 1
                    if automatic_peak is not None
                    else None,
                    "automatic_lift_reason": automatic_lift.get("reason"),
                    "lift_threshold_px": automatic_lift.get("threshold_px"),
                    "outcome_rotation_deg": angles.get("rotation_deg"),
                    "outcome_max_rotation_deg": angles.get("max_rotation_deg"),
                    f"outcome_{MAX_FIELD}": angles.get(MAX_FIELD)
                    if plan.measure_angular_velocity
                    else None,
                    f"outcome_{MEAN_FIELD}": angles.get(MEAN_FIELD)
                    if plan.measure_angular_velocity
                    else None,
                    "automatic_outcome_rotation_deg": evaluation.get("rotation_deg"),
                    "automatic_outcome_max_rotation_deg": evaluation.get("max_rotation_deg"),
                    "outcome_source": "reviewed_interval"
                    if interval
                    else "reviewed_points"
                    if reviewed_angles
                    else "automatic",
                    "angle_review_error": angle_error,
                    "angle_values_complete": complete_angles(angles),
                    "angle_review_required": bool(
                        annotation
                        and label is not None
                        and not excluded
                        and (not complete_angles(angles) or angle_error)
                    ),
                    "outcome_selection_method": method,
                    "outcome_first_frame": angle_review["first_frame_index"] + 1
                    if interval
                    else None,
                    "outcome_last_frame": angle_review["last_frame_index"] + 1
                    if interval
                    else None,
                    **{
                        f"outcome_{key}_frame": index + 1 if index is not None else None
                        for key, index in selected_frames.items()
                    },
                }

    def classifier_rows(self):
        return [
            row
            for row in self.rows()
            if row["label"] is not None and (row["quality"] == "valid" or row["reviewed"])
        ]

    def export_csv(self, path, *, include_excluded=True, include_shape_features=None):
        path = Path(path).resolve()
        if path.suffix.lower() != ".csv" or any(
            path.is_relative_to(store.directory / folder)
            for store in self.stores
            for folder in ("assets", "trials")
        ):
            raise ValueError("CSV außerhalb der Originaldaten-/Assetordner speichern.")
        rows = list(
            self.rows(
                include_excluded=include_excluded, include_shape_features=include_shape_features
            )
        )
        fields = sorted({key for row in rows for key in row}) or ["campaign_id", "trial_id"]
        with open(path, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)
