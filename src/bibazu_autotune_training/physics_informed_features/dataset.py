"""Build a flip dataset from reviewed campaigns."""

import copy
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml
from bibazu_autotune.analytical_model import ModelConfiguration
from bibazu_autotune.ml.artifacts import FLIP_CLASSES
from bibazu_autotune.ml.features import (
    AXIS_FEATURE_VERSION,
    AXIS_VERSIONS,
    BASE_VERSION_BY_RESIDUAL,
    FILL_BASE_VERSIONS,
    FIXED_SETUP_METHOD,
    GEOMETRY_VERSIONS,
    LEGACY_FIXED_SETUP_METHOD,
    ML_GEOMETRY_FILL_VERSIONS,
    NO_ANALYTICAL_PRESSURE_VERSIONS,
    RELATIVE_PRESSURE_VERSIONS,
    ROBUST_FILL_BASE_VERSIONS,
    SEMI_PI_GEOMETRY_FILL_VERSION,
    context_from_snapshot,
    feature_indices,
    feature_list,
    relative_pressure_values,
    with_model_coefficients,
)

from ..runner import parameters_match
from ..storage import CampaignStore
from .archived_geometry import (
    campaign_fills,
    campaign_offset_setup,
    campaign_rotation_axis,
    campaign_setup,
)


@dataclass(frozen=True)
class TrainingData:
    features: np.ndarray
    labels: tuple[str, ...]
    groups: tuple[str, ...]
    campaigns: tuple[str, ...]
    excluded: dict
    by_part: dict
    feature_version: str = AXIS_FEATURE_VERSION
    trial_ids: tuple[tuple[str, str], ...] = ()
    geometry_exclusions: tuple[tuple[str, str, str], ...] = ()
    scaling_defaults: tuple[tuple[str, tuple[str, ...]], ...] = ()
    offset_training_setups: tuple[dict, ...] = ()
    analytical_training: dict | None = None
    density_records: tuple[dict, ...] = ()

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


def read_campaigns(
    paths,
    feature_version=AXIS_FEATURE_VERSION,
    *,
    coefficients=None,
    setup_method=FIXED_SETUP_METHOD,
):
    """Rebuild the dataset using supplied model coefficients, or read legacy snapshot features."""
    recompute = coefficients is not None
    if recompute:
        if setup_method not in (FIXED_SETUP_METHOD, LEGACY_FIXED_SETUP_METHOD):
            raise ValueError("Unbekannte analytische Berechnungsgrundlage des ML-Modells.")
        coefficients = dict(coefficients)
        with_model_coefficients(ModelConfiguration(), coefficients)
    width = len(feature_list(feature_version))
    with_pressure = feature_version not in NO_ANALYTICAL_PRESSURE_VERSIONS
    with_axis = feature_version in AXIS_VERSIONS
    residual = feature_version in BASE_VERSION_BY_RESIDUAL
    with_relative = feature_version in RELATIVE_PRESSURE_VERSIONS
    needs_reference = residual or with_relative
    base_version = BASE_VERSION_BY_RESIDUAL.get(feature_version, feature_version)
    with_fills = base_version in FILL_BASE_VERSIONS
    legacy_fills = base_version not in ROBUST_FILL_BASE_VERSIONS
    with_geometry = feature_version in GEOMETRY_VERSIONS
    ml_columns = (
        feature_indices(SEMI_PI_GEOMETRY_FILL_VERSION, feature_version)
        if feature_version in ML_GEOMETRY_FILL_VERSIONS
        else None
    )
    rows, labels, groups = [], [], []
    trial_ids, geometry_exclusions, scaling_defaults = [], [], []
    offset_training_setups = []
    density_records = []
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
            if recompute or with_fills or with_geometry:
                geometry_exclusions.extend(
                    (store.campaign_id, record["trial_id"], "STL-Kennung fehlt")
                    for record in trials
                )
            continue
        part_name = (store.plan.context or {}).get("part_name") or part[:12]
        used_before = len(rows)
        references = {}
        contexts = {}
        setup = None
        setup_error = None
        fills, geometry, geometry_error = None, None, None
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
                setup_key = (
                    array["offset_mm"],
                    tuple(array["nozzles_enabled"]),
                    array["delay_ms"],
                    requested["conveyor_speed_mm_per_sec"],
                )
                if recompute:
                    if setup is None and setup_error is None:
                        try:
                            setup = campaign_setup(store, coefficients)
                        except (
                            OSError,
                            ValueError,
                            TypeError,
                            KeyError,
                            IndexError,
                            AttributeError,
                            OverflowError,
                            yaml.YAMLError,
                        ) as exc:
                            setup_error = str(exc)
                    if setup_error is not None:
                        raise ValueError(setup_error)
                    if setup_key not in contexts:
                        contexts[setup_key] = setup.feature_context(
                            requested, setup_method=setup_method
                        )
                elif setup_key not in contexts:
                    contexts[setup_key] = context_from_snapshot(
                        snapshot,
                        requested,
                        array_index,
                        target_angle_deg=store.plan.classification.target_angle_deg,
                        feature_version=feature_version,
                    )
                context = contexts[setup_key]
                if with_axis and context.rotation_axis is None and not recompute:
                    context = replace(context, rotation_axis=campaign_rotation_axis(store))
                    contexts[setup_key] = context
                key = setup_key, duration
                if key not in references:
                    analytical = context.analytical_gauge(duration) if with_pressure else None
                    reference = (
                        context.reference_sps_mbar(analytical, duration)
                        if needs_reference
                        else None
                    )
                    references[key] = analytical, reference
                analytical, reference = references[key]
                if with_pressure:
                    row = context.row(array["pressure_mbar"], duration, analytical)
                else:
                    row = context.row_without_analytical_pressure(array["pressure_mbar"], duration)
                if with_axis:
                    row += context.axis_values()
                relative = relative_pressure_values(row[0], reference) if with_relative else ()
            except (
                ValueError,
                TypeError,
                OverflowError,
                KeyError,
                IndexError,
                AttributeError,
            ) as exc:
                reason = f"Merkmale unvollständig: {exc}"
                exclusions[reason] += 1
                if recompute:
                    geometry_exclusions.append((store.campaign_id, record["trial_id"], reason))
                continue
            if with_fills:
                if fills is None and geometry_error is None:
                    try:
                        if recompute:
                            fills = context.fill_values(legacy=legacy_fills)
                        else:
                            configuration = context.configuration
                            if configuration is None:
                                setup = setup or campaign_setup(store)
                                configuration = setup.configuration
                            fills = campaign_fills(store, configuration, legacy=legacy_fills)
                    except (
                        OSError,
                        ValueError,
                        TypeError,
                        KeyError,
                        IndexError,
                        yaml.YAMLError,
                    ) as exc:
                        geometry_error = f"Geometrie unvollständig: {exc}"
            if with_geometry and geometry is None and geometry_error is None:
                try:
                    if recompute:
                        geometry = context.geometry_values()
                    else:
                        setup = setup or campaign_setup(store)
                        geometry = setup.geometry_values()
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    AttributeError,
                    OverflowError,
                    yaml.YAMLError,
                ) as exc:
                    geometry_error = f"Geometrie unvollständig: {exc}"
            if geometry_error:
                exclusions[geometry_error] += 1
                geometry_exclusions.append((store.campaign_id, record["trial_id"], geometry_error))
                continue
            row = (
                row
                + (fills if with_fills else ())
                + relative
                + (geometry if with_geometry else ())
                + ((reference,) if residual else ())
            )
            rows.append(tuple(row[i] for i in ml_columns) if ml_columns is not None else row)
            trial_ids.append((store.campaign_id, record["trial_id"]))
            labels.append(label)
            groups.append(part)
            by_part.setdefault(part, {"name": part_name, "counts": Counter()})["counts"][label] += 1
        if len(rows) > used_before:
            used.append(store.campaign_id)
            if recompute:
                density = setup.analysis.material.density_kg_m3
                density_records.append(
                    {
                        "campaign_id": store.campaign_id,
                        "campaign_name": store.directory.name,
                        "archived_kg_m3": density,
                        "used_kg_m3": density,
                    }
                )
            try:
                offset_setup = campaign_offset_setup(store, part)
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
                offset_setup = None  # Older archives can lack the evidence for an offset notice.
            if offset_setup is not None and offset_setup not in offset_training_setups:
                offset_training_setups.append(offset_setup)
            if needs_reference and not recompute:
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
        {
            "method": setup_method,
            "coefficients": coefficients,
        }
        if recompute
        else None,
        tuple(density_records),
    )
