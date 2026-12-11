"""Build a flip dataset from reviewed campaigns."""

import copy
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from bibazu_autotune.ml.artifacts import FLIP_CLASSES
from bibazu_autotune.ml.features import (
    BASE_VERSION_BY_RESIDUAL,
    FEATURE_VERSION,
    FILL_VERSION,
    NO_ANALYTICAL_PRESSURE_VERSION,
    context_from_snapshot,
    feature_list,
)

from ..runner import parameters_match
from ..storage import CampaignStore
from .archived_geometry import campaign_fills, campaign_offset_setup


@dataclass(frozen=True)
class TrainingData:
    features: np.ndarray
    labels: tuple[str, ...]
    groups: tuple[str, ...]
    campaigns: tuple[str, ...]
    excluded: dict
    by_part: dict
    feature_version: str = FEATURE_VERSION
    trial_ids: tuple[tuple[str, str], ...] = ()
    geometry_exclusions: tuple[tuple[str, str, str], ...] = ()
    scaling_defaults: tuple[tuple[str, tuple[str, ...]], ...] = ()
    offset_training_setups: tuple[dict, ...] = ()

    @property
    def counts(self):
        return Counter(self.labels)

    def validate(self):
        counts = self.counts
        if not counts["flipped"]:
            raise ValueError("Trainingsbeispiele für erfolgreiche Flips (flipped) fehlen.")
        if not (counts["not_flipped"] or counts["overflipped"]):
            raise ValueError("Trainingsbeispiele für not_flipped oder overflipped fehlen.")


def trial_label(record, annotation):
    if annotation and annotation.get("excluded"):
        return None, "Manuell ausgeschlossen"
    if record.get("status") not in {"completed", "failed"}:
        return None, "Versuch abgebrochen oder noch offen"
    if "training_pulse_completed" in record and not record["training_pulse_completed"]:
        return None, "SPS-Druckimpuls nicht bestätigt"
    if annotation:
        label = annotation.get("label")
        if label in FLIP_CLASSES:
            return label, None
        return None, "Keine gültige Flipklasse"
    evaluation = record.get("evaluation", {})
    if (
        record["status"] == "completed"
        and evaluation.get("quality") == "valid"
        and evaluation.get("label") in FLIP_CLASSES
    ):
        return evaluation["label"], None
    return None, "Keine gültige Flipklasse"


def read_campaigns(paths, feature_version=FEATURE_VERSION):
    width = len(feature_list(feature_version))
    with_pressure = feature_version != NO_ANALYTICAL_PRESSURE_VERSION
    residual = feature_version in BASE_VERSION_BY_RESIDUAL
    with_fills = BASE_VERSION_BY_RESIDUAL.get(feature_version, feature_version) == FILL_VERSION
    rows, labels, groups = [], [], []
    trial_ids, geometry_exclusions, scaling_defaults = [], [], []
    offset_training_setups = []
    seen, used = set(), []
    exclusions = Counter()
    by_part = {}
    for path in paths:
        try:
            # Acquisition requires a complete pose. Read-only training can still
            # use the archived physics or reconstruct the pose from other evidence.
            store = CampaignStore(Path(path), require_pose=False)
            trials = store.trials()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Kampagne {path} kann nicht gelesen werden: {exc}") from exc
        if store.campaign_id in seen:
            continue
        seen.add(store.campaign_id)
        metadata = store.manifest.get("metadata") or {}
        camera = metadata.get("camera") or {}
        machine = (metadata.get("plc") or {}).get("machine_metadata") or {}
        if camera.get("demo") or machine.get("simulated"):
            exclusions["Simulation"] += len(trials)
            continue
        snapshot = store.plan.snapshot
        part = snapshot.get("mesh_sha256")
        if not part:
            hashes = {
                a.get("sha256")
                for a in store.manifest.get("assets", [])
                if a.get("kind") == "mesh" and a.get("sha256")
            }
            if len(hashes) == 1:
                part = hashes.pop()
        if not isinstance(part, str) or not part:
            exclusions["STL-Kennung fehlt"] += len(trials)
            if with_fills:
                geometry_exclusions.extend(
                    (store.campaign_id, record["trial_id"], "STL-Kennung fehlt")
                    for record in trials
                )
            continue
        part_name = (store.plan.context or {}).get("part_name") or part[:12]
        used_before = len(rows)
        references = {}
        fills, geometry_error = None, None
        for record in trials:
            label, reason = trial_label(record, store.annotation(record["trial_id"]))
            if reason:
                exclusions[reason] += 1
                continue
            requested = record.get("requested_parameters")
            actual = record.get("readback_parameters")
            array_index = store.plan.array_index
            expected = requested
            if requested and record.get("training_pulse_completed"):
                expected = copy.deepcopy(requested)
                expected["arrays"][array_index - 1]["enabled"] = False
            if not actual or not parameters_match(actual, expected):
                exclusions["SPS-Parameter fehlen oder weichen ab"] += 1
                continue
            try:
                array = requested["arrays"][array_index - 1]
                duration = array["pulse_duration_ms"]
                # A campaign fixes the hardware setup and varies pressure and duration only.
                if duration not in references:
                    context = context_from_snapshot(
                        snapshot,
                        requested,
                        array_index,
                        target_angle_deg=store.plan.classification.target_angle_deg,
                        feature_version=feature_version,
                    )
                    analytical = context.analytical_gauge(duration) if with_pressure else None
                    reference = (context.reference_sps_mbar(analytical),) if residual else ()
                    references[duration] = context, analytical, reference
                context, analytical, reference = references[duration]
                if with_pressure:
                    row = context.row(array["pressure_mbar"], duration, analytical)
                else:
                    row = context.row_without_analytical_pressure(array["pressure_mbar"], duration)
            except (ValueError, TypeError, OverflowError, KeyError, IndexError) as exc:
                exclusions[f"Merkmale unvollständig: {exc}"] += 1
                continue
            if with_fills:
                if fills is None and geometry_error is None:
                    try:
                        fills = campaign_fills(store, context.configuration)
                    except (
                        OSError,
                        ValueError,
                        TypeError,
                        KeyError,
                        IndexError,
                        yaml.YAMLError,
                    ) as exc:
                        geometry_error = f"Geometrie unvollständig: {exc}"
                if geometry_error:
                    exclusions[geometry_error] += 1
                    geometry_exclusions.append(
                        (store.campaign_id, record["trial_id"], geometry_error)
                    )
                    continue
                row += fills
            rows.append(row + reference)
            trial_ids.append((store.campaign_id, record["trial_id"]))
            labels.append(label)
            groups.append(part)
            by_part.setdefault(part, {"name": part_name, "counts": Counter()})["counts"][label] += 1
        if len(rows) > used_before:
            used.append(store.campaign_id)
            try:
                offset_setup = campaign_offset_setup(store, part)
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
                offset_setup = None  # Older archives can lack the evidence for an offset notice.
            if offset_setup is not None and offset_setup not in offset_training_setups:
                offset_training_setups.append(offset_setup)
            if residual:
                missing = tuple(
                    key.removeprefix("pressure_scale_")
                    for key in ("pressure_scale_a", "pressure_scale_b_pa")
                    if key not in snapshot["configuration"]
                )
                if missing:
                    scaling_defaults.append((store.campaign_id, missing))
    return TrainingData(
        np.asarray(rows, dtype=float).reshape(-1, width),
        tuple(labels),
        tuple(groups),
        tuple(used),
        dict(exclusions),
        by_part,
        feature_version,
        tuple(trial_ids),
        tuple(geometry_exclusions),
        tuple(scaling_defaults),
        tuple(offset_training_setups),
    )
