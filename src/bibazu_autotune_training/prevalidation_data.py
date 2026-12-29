"""Freeze and verify the development data and task-specific grids for prevalidation."""

import csv
import hashlib
import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
from bibazu_autotune.engine import atomic_json
from bibazu_autotune.ml.artifacts import FLIP_CLASSES
from bibazu_autotune.ml.features import (
    AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
    feature_list,
)
from bibazu_autotune.ml.recommendation import DEFAULT_DURATION, DEFAULT_PRESSURE
from bibazu_autotune.ml.search import grid_axes, grid_features
from bibazu_autotune.orientation_animation import rotate

from .physics_informed_features.archived_geometry import campaign_setup
from .physics_informed_features.dataset import read_campaigns
from .physics_informed_features.training import validation_folds
from .storage import CampaignStore

CLASSES = tuple(sorted(FLIP_CLASSES))
VERSION = AXIS_RESIDUAL_GEOMETRY_FILL_VERSION


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_pose(pose):
    pose = np.asarray(pose, dtype=float)
    if pose[np.argmax(np.abs(pose))] < 0:
        pose = -pose
    return np.round(pose, 12).tolist()


def task_definition(setup, context, store, parameters, group):
    array = parameters["arrays"][store.plan.array_index - 1]
    pose = store.plan.context or {}
    return {
        "part": group,
        "source_pose": canonical_pose(setup.source),
        "target_pose": canonical_pose(
            rotate(setup.source, setup.turn.axis, setup.turn.signed_angle_deg)
        ),
        "source_pose_id": pose.get("source_pose_id"),
        "target_pose_id": pose.get("target_pose_id"),
        "axis": setup.turn.axis,
        "signed_angle": setup.turn.signed_angle_deg,
        "angle": context.target_angle_deg,
        "offset_mm": context.offset_mm,
        "speed": context.conveyor_speed_mm_per_sec,
        "delay_ms": context.delay_ms,
        "nozzles": array["nozzles_enabled"],
        "mount": asdict(setup.mount),
        "configuration": asdict(setup.configuration),
        "density": setup.analysis.material.density_kg_m3,
        "classification": asdict(store.plan.classification),
    }


def prepare(run, source):
    """Use the verified optimization snapshot and independently rebuild every feature."""
    info = read_json(source / "dataset.json")
    verification = read_json(source / "data_verification.json")
    digest = sha(source / "dataset.pkl")
    if digest != verification["dataset_sha256"]:
        raise ValueError("Optimization dataset checksum differs.")
    # This pickle is the local, previously created optimization dataset.
    old = pickle.loads((source / "dataset.pkl").read_bytes())
    paths = [Path(p) for p in info["campaign_paths"]]
    if len(paths) != 37 or len(set(paths)) != 37:
        raise ValueError("Expected 37 unique campaign directories.")
    print("Rebuilding the corrected development dataset", flush=True)
    data = read_campaigns(
        paths,
        VERSION,
        coefficients=old.analytical_training["coefficients"],
        setup_method=old.analytical_training["method"],
    )
    if (
        len(data.labels) != 7848
        or len(set(data.groups)) != 10
        or len(data.campaigns) != 37
        or len(set(data.trial_ids)) != 7848
        or data.geometry_exclusions
        or data.trial_ids != old.trial_ids
        or data.labels != old.labels
        or data.groups != old.groups
        or data.feature_version != old.feature_version
        or not np.array_equal(data.features, old.features)
        or dict(data.counts) != info["class_counts"]
    ):
        raise ValueError("Rebuilt development data differ from the optimization dataset.")
    axis = [name for name, _ in feature_list(VERSION)].index("rotation_axis_y")
    if not np.all(data.features[:, axis] == 1):
        raise ValueError("Expected only Y-flips.")
    labels, groups = np.asarray(data.labels), np.asarray(data.groups)
    folds = validation_folds(data.features, labels, groups, lowo=True)
    fold_ids = np.full(len(labels), -1)
    for fold, (train, test) in enumerate(folds):
        if set(groups[train]) & set(groups[test]) or len(set(groups[test])) != 1:
            raise ValueError("Invalid LOWO split.")
        if np.any(fold_ids[test] != -1):
            raise ValueError("Duplicate OOF rows.")
        fold_ids[test] = fold
    if len(folds) != 10 or np.any(fold_ids < 0):
        raise ValueError("Incomplete LOWO coverage.")

    trial_indices = {key: i for i, key in enumerate(data.trial_ids)}
    contexts, tasks = {}, {}
    trial_tasks = np.full(len(labels), "", dtype="U20")
    campaigns = []
    for path in paths:
        store = CampaignStore(path, require_pose=False)
        setup = campaign_setup(store, data.analytical_training["coefficients"])
        analytical_offset = round(store.plan.snapshot["candidate"]["impact"]["offset_m"] * 1000, 1)
        by_setup = {}
        indices = []
        for record in store.trials():
            index = trial_indices.get((store.campaign_id, record["trial_id"]))
            if index is None:
                continue
            indices.append(index)
            parameters = record["requested_parameters"]
            array = parameters["arrays"][store.plan.array_index - 1]
            if not np.isclose(array["offset_mm"], analytical_offset, rtol=0, atol=1e-6):
                raise ValueError(f"Recorded and analytical offset differ in {path.name}.")
            key = (
                array["offset_mm"],
                tuple(array["nozzles_enabled"]),
                array["delay_ms"],
                parameters["conveyor_speed_mm_per_sec"],
            )
            if key not in by_setup:
                context = setup.feature_context(
                    parameters, setup_method=data.analytical_training["method"]
                )
                definition = task_definition(setup, context, store, parameters, groups[index])
                identifier = (
                    "task-"
                    + hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()[
                        :14
                    ]
                )
                by_setup[key] = identifier
                if identifier not in tasks:
                    contexts[identifier] = context
                    tasks[identifier] = {
                        **definition,
                        "campaigns": set(),
                        "indices": [],
                        "pressures": set(),
                        "durations": set(),
                    }
            identifier = by_setup[key]
            task = tasks[identifier]
            task["indices"].append(index)
            task["campaigns"].add(store.campaign_id)
            task["pressures"].update(store.plan.pressure.values(0, 6000))
            task["pressures"].update(store.plan.additional_pressures_mbar)
            task["durations"].update(store.plan.pulse.values(1, 500))
            trial_tasks[index] = identifier
        campaigns.append(
            {
                "campaign": store.campaign_id,
                "name": path.name,
                "part": groups[indices[0]],
                "trials": len(indices),
                **{label: int(np.sum(labels[indices] == label)) for label in CLASSES},
                "tasks": sorted(set(trial_tasks[indices])),
            }
        )
    if np.any(trial_tasks == ""):
        raise ValueError("Task assignment incomplete.")

    grid_dir = run / "data" / "tasks"
    grid_dir.mkdir(parents=True, exist_ok=True)
    plot_pressures, plot_durations = grid_axes(DEFAULT_PRESSURE, DEFAULT_DURATION)
    task_info = []
    for identifier, task in sorted(tasks.items()):
        indices = np.asarray(task.pop("indices"))
        pairs = data.features[indices, :2].astype(int)
        pressures = sorted(task.pop("pressures") | set(pairs[:, 0]))
        durations = sorted(task.pop("durations") | set(pairs[:, 1]))
        pressures, durations = list(map(int, pressures)), list(map(int, durations))
        matrix, _, _ = grid_features(contexts[identifier], VERSION, pressures, durations)
        plot_matrix, _, _ = grid_features(
            contexts[identifier], VERSION, plot_pressures, plot_durations
        )
        lookup = {(p, t): i for i, (p, t) in enumerate(matrix[:, :2].astype(int))}
        locations = np.array([lookup[tuple(pair)] for pair in pairs])
        if not np.allclose(matrix[locations], data.features[indices], rtol=1e-12, atol=1e-12):
            raise ValueError(f"Grid and trial features disagree for {identifier}.")
        counts = np.zeros((len(matrix), len(CLASSES)), dtype=int)
        np.add.at(counts, (locations, [CLASSES.index(y) for y in labels[indices]]), 1)
        measured = counts.sum(axis=1) > 0
        repetitions = counts.sum(axis=1)
        experimental = np.divide(
            counts,
            repetitions[:, None],
            out=np.full(counts.shape, np.nan),
            where=repetitions[:, None] > 0,
        )
        np.savez_compressed(
            grid_dir / f"{identifier}.npz",
            features=matrix,
            plot_features=plot_matrix,
            analytical_gauge_mbar=matrix.reshape(len(durations), len(pressures), -1)[:, 0, 2],
            reference_sps_mbar=matrix.reshape(len(durations), len(pressures), -1)[:, 0, -1],
            plot_analytical_gauge_mbar=plot_matrix.reshape(
                len(plot_durations), len(plot_pressures), -1
            )[:, 0, 2],
            plot_reference_sps_mbar=plot_matrix.reshape(
                len(plot_durations), len(plot_pressures), -1
            )[:, 0, -1],
            pressures=pressures,
            durations=durations,
            plot_pressures=list(plot_pressures),
            plot_durations=list(plot_durations),
            counts=counts,
            measured=measured,
            experimental_probabilities=experimental,
            repetitions=repetitions,
            trial_indices=indices,
            trial_grid_indices=locations,
        )
        task_info.append(
            {
                **task,
                "id": identifier,
                "campaigns": sorted(task["campaigns"]),
                "trials": len(indices),
                "measured_settings": int(measured.sum()),
                "class_counts": {label: int(np.sum(labels[indices] == label)) for label in CLASSES},
            }
        )
    np.savez_compressed(
        run / "data" / "trials.npz",
        features=data.features,
        labels=labels,
        groups=groups,
        trial_ids=np.asarray(data.trial_ids),
        tasks=trial_tasks,
        folds=fold_ids,
    )
    info.update(
        source_sha256=digest,
        rebuilt_identical=True,
        analytical_offset_verified=True,
        analytical_training=data.analytical_training,
        tasks=task_info,
        campaign_details=campaigns,
        class_order=CLASSES,
        folds=[
            {"fold": i, "part": groups[test[0]], "train": len(train), "test": len(test)}
            for i, (train, test) in enumerate(folds)
        ],
        offset_training_setups=data.offset_training_setups,
        density_records=data.density_records,
    )
    write_csv(run / "data" / "campaigns.csv", campaigns)
    write_csv(run / "data" / "tasks.csv", task_info)
    write_csv(run / "data" / "folds.csv", info["folds"])
    write_csv(
        run / "data" / "trials.csv",
        [
            {
                "row": i,
                "part": groups[i],
                "campaign": campaign,
                "trial": trial,
                "task": trial_tasks[i],
                "fold": fold_ids[i],
                "label": labels[i],
            }
            for i, (campaign, trial) in enumerate(data.trial_ids)
        ],
    )
    atomic_json(run / "data" / "dataset.json", info)
    print(f"Verified {len(labels)} trials, {len(tasks)} tasks, {len(folds)} LOWO folds", flush=True)
    return info
