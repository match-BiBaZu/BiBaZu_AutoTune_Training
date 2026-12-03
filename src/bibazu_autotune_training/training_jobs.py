"""Run independent training jobs without involving Qt in child processes."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import numpy as np
from bibazu_autotune.ml.artifacts import FLIP_MODEL_LABELS
from bibazu_autotune.ml.features import FEATURE_VERSION, FEATURES, FILL_VERSION

from .physics_informed_features.training import train_and_save, validation_folds


@dataclass(frozen=True)
class TrainingResult:
    model_kind: str
    path: Path | None = None
    error: str = ""
    feature_version: str = FEATURE_VERSION


def _result(model_kind, get_path):
    try:
        return TrainingResult(model_kind, path=get_path())
    except Exception as exc:
        return TrainingResult(model_kind, error=str(exc) or type(exc).__name__)


def run_training_jobs(dataset, names, directory, progress, *, folds=None, comparison=None):
    kwargs = {"folds": folds, "comparison": comparison}
    if len(names) == 1:
        model_kind, name = next(iter(names.items()))
        result = _result(
            model_kind,
            lambda: train_and_save(
                dataset, name, directory, progress, model_kind=model_kind, **kwargs
            ),
        )
        return [replace(result, feature_version=dataset.feature_version)]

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
            result = _result(model_kind, future.result)
            results[model_kind] = result
            status = "fehlgeschlagen" if result.error else "gespeichert"
            progress(f"{FLIP_MODEL_LABELS[model_kind]} {status} ({len(results)}/{len(jobs)}).")
    return [replace(results[kind], feature_version=dataset.feature_version) for kind in names]


def run_paired_training(dataset, names, directory, progress):
    if dataset.feature_version != FILL_VERSION or len(dataset.trial_ids) != len(dataset.labels):
        raise ValueError("Für den Vergleich werden Füllgrade und Versuchs-IDs benötigt.")
    # Each extended row already passed all baseline filters. Projecting it onto
    # the original columns preserves the exact intersection, including repetitions.
    baseline = replace(
        dataset, features=dataset.features[:, : len(FEATURES)], feature_version=FEATURE_VERSION
    )
    groups = np.asarray(dataset.groups)
    folds = validation_folds(dataset.features, np.asarray(dataset.labels), groups)
    comparison = {
        "id": uuid4().hex,
        "trial_ids": dataset.trial_ids,
        "mesh_sha256_by_trial": dataset.groups,
        "test_parts_by_fold": [sorted(set(groups[test].tolist())) for _, test in folds],
    }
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
