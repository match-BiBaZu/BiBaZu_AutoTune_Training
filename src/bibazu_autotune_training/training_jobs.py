"""Run independent training jobs without involving Qt in child processes."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
from bibazu_autotune.ml.artifacts import FLIP_MODEL_LABELS, RESIDUAL_MODEL_KINDS
from bibazu_autotune.ml.features import (
    BASE_VERSION_BY_FILL,
    BASE_VERSION_BY_RESIDUAL,
    FEATURE_VERSION,
    RESIDUAL_VERSION_BY_BASE,
    feature_list,
)

from .physics_informed_features.training import train_and_save


@dataclass(frozen=True)
class TrainingResult:
    model_kind: str
    path: Path | None = None
    error: str = ""
    feature_version: str = FEATURE_VERSION


def _result(model_kind, version, get_path):
    if model_kind not in RESIDUAL_MODEL_KINDS:
        version = BASE_VERSION_BY_RESIDUAL.get(version, version)
    try:
        return TrainingResult(model_kind, path=get_path(), feature_version=version)
    except Exception as exc:
        return TrainingResult(
            model_kind, error=str(exc) or type(exc).__name__, feature_version=version
        )


def run_training_jobs(dataset, names, directory, progress, *, comparison=None):
    version = dataset.feature_version
    if RESIDUAL_MODEL_KINDS.intersection(names) and comparison is None:
        comparison = _comparison_data(dataset)
    if len(names) == 1:
        model_kind, name = next(iter(names.items()))
        result = _result(
            model_kind,
            version,
            lambda: train_and_save(
                dataset, name, directory, progress, model_kind=model_kind, comparison=comparison
            ),
        )
        return [result]

    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)()
    results = {}
    with ProcessPoolExecutor(
        max_workers=min(6, len(names), cpu_count or 1),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        jobs = {
            pool.submit(
                train_and_save,
                dataset,
                name,
                directory,
                model_kind=model_kind,
                comparison=comparison,
            ): model_kind
            for model_kind, name in names.items()
        }
        for future in as_completed(jobs):
            model_kind = jobs[future]
            result = _result(model_kind, version, future.result)
            results[model_kind] = result
            status = "fehlgeschlagen" if result.error else "gespeichert"
            progress(f"{FLIP_MODEL_LABELS[model_kind]} {status} ({len(results)}/{len(jobs)}).")
    return [results[kind] for kind in names]


def _comparison_data(dataset):
    return {
        "id": uuid4().hex,
        "trial_ids": dataset.trial_ids,
        "mesh_sha256_by_trial": dataset.groups,
    }


def run_paired_training(dataset, names, directory, progress):
    version = dataset.feature_version
    fill_version = BASE_VERSION_BY_RESIDUAL.get(version, version)
    if fill_version not in BASE_VERSION_BY_FILL or len(dataset.trial_ids) != len(dataset.labels):
        raise ValueError("Für den Vergleich werden Füllgrade und Versuchs-IDs benötigt.")
    # Project the filtered rows and preserve their trial identities and SPS references.
    baseline_version = BASE_VERSION_BY_FILL[fill_version]
    baseline_features = dataset.features[:, : len(feature_list(baseline_version))]
    if version in BASE_VERSION_BY_RESIDUAL:
        baseline_features = np.column_stack((baseline_features, dataset.features[:, -1]))
        baseline_version = RESIDUAL_VERSION_BY_BASE[baseline_version]
    baseline = replace(dataset, features=baseline_features, feature_version=baseline_version)
    comparison = _comparison_data(dataset)
    results = []
    for data in (baseline, dataset):
        version = data.feature_version
        progress(f"Vergleich auf {len(data.labels)} gemeinsamen Versuchen · {version}")
        version_names = {kind: f"{name} · {version}" for kind, name in names.items()}
        results.extend(
            run_training_jobs(
                data, version_names, directory, progress, comparison=comparison
            )
        )
    return results
