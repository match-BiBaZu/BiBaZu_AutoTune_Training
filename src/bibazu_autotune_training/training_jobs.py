"""Run independent training jobs without involving Qt in child processes."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
from bibazu_autotune.ml.artifacts import FLIP_MODEL_LABELS, GP_MODEL_KIND, RESIDUAL_GP_MODEL_KIND
from bibazu_autotune.ml.features import (
    BASE_VERSION_BY_RESIDUAL,
    FEATURE_VERSION,
    FEATURES,
    FILL_VERSION,
    RESIDUAL_VERSION,
)

from .physics_informed_features.training import train_and_save, validation_folds


@dataclass(frozen=True)
class TrainingResult:
    model_kind: str
    path: Path | None = None
    error: str = ""
    feature_version: str = FEATURE_VERSION


def _result(model_kind, version, get_path):
    if model_kind != RESIDUAL_GP_MODEL_KIND:
        version = BASE_VERSION_BY_RESIDUAL.get(version, version)
    try:
        return TrainingResult(model_kind, path=get_path(), feature_version=version)
    except Exception as exc:
        return TrainingResult(
            model_kind, error=str(exc) or type(exc).__name__, feature_version=version
        )


def run_training_jobs(dataset, names, directory, progress, *, folds=None, comparison=None):
    version = dataset.feature_version
    if RESIDUAL_GP_MODEL_KIND in names and comparison is None:
        folds, comparison = _comparison_data(dataset, folds)
    kwargs = {
        "folds": folds,
        "comparison": comparison,
        "include_gp_reference": GP_MODEL_KIND not in names,
    }
    if len(names) == 1:
        model_kind, name = next(iter(names.items()))
        result = _result(
            model_kind,
            version,
            lambda: train_and_save(
                dataset, name, directory, progress, model_kind=model_kind, **kwargs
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
                train_and_save, dataset, name, directory, model_kind=model_kind, **kwargs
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


def _comparison_data(dataset, folds=None):
    groups = np.asarray(dataset.groups)
    if folds is None:
        folds = validation_folds(dataset.features, np.asarray(dataset.labels), groups)
    return folds, {
        "id": uuid4().hex,
        "trial_ids": dataset.trial_ids,
        "mesh_sha256_by_trial": dataset.groups,
        "test_parts_by_fold": [sorted(set(groups[test].tolist())) for _, test in folds],
    }


def run_paired_training(dataset, names, directory, progress):
    version = dataset.feature_version
    if BASE_VERSION_BY_RESIDUAL.get(version, version) != FILL_VERSION or len(
        dataset.trial_ids
    ) != len(dataset.labels):
        raise ValueError("Für den Vergleich werden Füllgrade und Versuchs-IDs benötigt.")
    # Project the filtered rows and preserve their trial identities and SPS references.
    baseline_features = dataset.features[:, : len(FEATURES)]
    baseline_version = FEATURE_VERSION
    if version in BASE_VERSION_BY_RESIDUAL:
        baseline_features = np.column_stack((baseline_features, dataset.features[:, -1]))
        baseline_version = RESIDUAL_VERSION
    baseline = replace(dataset, features=baseline_features, feature_version=baseline_version)
    folds, comparison = _comparison_data(dataset)
    results = []
    for data in (baseline, dataset):
        version = data.feature_version
        progress(f"Vergleich auf {len(data.labels)} gemeinsamen Versuchen · {version}")
        version_names = {kind: f"{name} · {version}" for kind, name in names.items()}
        results.extend(
            run_training_jobs(
                data, version_names, directory, progress, folds=folds, comparison=comparison
            )
        )
    return results
