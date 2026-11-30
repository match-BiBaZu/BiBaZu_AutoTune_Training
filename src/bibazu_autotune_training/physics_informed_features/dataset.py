"""Build a flip dataset with physics-informed features from reviewed campaigns."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from bibazu_autotune.ml.artifacts import FLIP_CLASSES
from bibazu_autotune.ml.features import context_from_snapshot

from ..runner import parameters_match
from ..storage import CampaignStore


@dataclass(frozen=True)
class TrainingData:
    features: np.ndarray
    labels: tuple[str, ...]
    groups: tuple[str, ...]
    campaigns: tuple[str, ...]
    excluded: dict
    by_part: dict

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


def read_campaigns(paths):
    rows, labels, groups = [], [], []
    seen, used = set(), []
    exclusions = Counter()
    by_part = {}
    for path in paths:
        try:
            store = CampaignStore(Path(path))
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
        if not isinstance(part, str) or not part:
            exclusions["STL-Kennung fehlt"] += len(trials)
            continue
        part_name = store.plan.context.get("part_name") or part[:12]
        used_before = len(rows)
        references = {}
        for record in trials:
            label, reason = trial_label(record, store.annotation(record["trial_id"]))
            if reason:
                exclusions[reason] += 1
                continue
            requested = record.get("requested_parameters")
            actual = record.get("readback_parameters")
            if not actual or not parameters_match(actual, requested):
                exclusions["SPS-Parameter fehlen oder weichen ab"] += 1
                continue
            array_index = store.plan.array_index
            try:
                array = requested["arrays"][array_index - 1]
                duration = array["pulse_duration_ms"]
                # A campaign fixes the hardware setup and varies pressure and duration only.
                if duration not in references:
                    context = context_from_snapshot(snapshot, requested, array_index)
                    references[duration] = context, context.analytical_gauge(duration)
                context, analytical = references[duration]
                rows.append(context.row(array["pressure_mbar"], duration, analytical))
            except (ValueError, TypeError, OverflowError, KeyError, IndexError) as exc:
                exclusions[f"Merkmale unvollständig: {exc}"] += 1
                continue
            labels.append(label)
            groups.append(part)
            by_part.setdefault(part, {"name": part_name, "counts": Counter()})["counts"][label] += 1
        if len(rows) > used_before:
            used.append(store.campaign_id)
    return TrainingData(
        np.asarray(rows, dtype=float),
        tuple(labels),
        tuple(groups),
        tuple(used),
        dict(exclusions),
        by_part,
    )
