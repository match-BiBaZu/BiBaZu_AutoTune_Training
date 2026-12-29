"""Run independent training jobs without involving Qt in child processes."""

import multiprocessing
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty
from time import perf_counter
from uuid import uuid4

from bibazu_autotune.ml.artifacts import (
    FLIP_MODEL_LABELS,
    RESIDUAL_MODEL_KINDS,
    model_feature_version,
)
from bibazu_autotune.ml.features import (
    BASE_VERSION_BY_FILL,
    BASE_VERSION_BY_RESIDUAL,
    FEATURE_VERSION,
    RESIDUAL_VERSION_BY_BASE,
    feature_list,
)

from .hyperparameter_profiles import STANDARD_PROFILE
from .physics_informed_features.training import (
    GP_MODEL_KINDS,
    available_training_cpus,
    select_blas_threads,
    train_and_save,
    training_blas_threads,
)
from .training_progress import TrainingUpdate


@dataclass(frozen=True)
class TrainingResult:
    model_kind: str
    path: Path | None = None
    error: str = ""
    feature_version: str = FEATURE_VERSION
    training_seconds: float | None = None
    blas_threads: int | None = None


def paired_baseline_version(version):
    baseline = BASE_VERSION_BY_FILL[BASE_VERSION_BY_RESIDUAL.get(version, version)]
    return RESIDUAL_VERSION_BY_BASE[baseline] if version in BASE_VERSION_BY_RESIDUAL else baseline


def training_targets(version, kinds, *, paired=False):
    versions = (paired_baseline_version(version), version) if paired else (version,)
    return [(kind, model_feature_version(v, kind)) for v in versions for kind in kinds]


def _result(model_kind, version, get_path):
    version = model_feature_version(version, model_kind)
    try:
        return TrainingResult(model_kind, path=get_path(), feature_version=version)
    except Exception as exc:
        return TrainingResult(
            model_kind, error=str(exc) or type(exc).__name__, feature_version=version
        )


def _train_job(
    dataset,
    name,
    directory,
    model_kind,
    comparison,
    blas_threads,
    *,
    progress=None,
    model_progress=None,
    profile=STANDARD_PROFILE,
):
    observed = None

    def update(event):
        nonlocal observed
        observed = event
        if model_progress is not None:
            model_progress(event)

    result = _result(
        model_kind,
        dataset.feature_version,
        lambda: train_and_save(
            dataset,
            name,
            directory,
            progress or (lambda _message: None),
            model_kind=model_kind,
            comparison=comparison,
            model_progress=update,
            blas_threads=blas_threads,
            profile=profile,
        ),
    )
    seconds = observed.training_seconds if observed is not None else None
    if seconds is None and observed is not None and observed.started_at is not None:
        seconds = perf_counter() - observed.started_at
    result = replace(result, training_seconds=seconds, blas_threads=blas_threads)
    if model_progress is not None:
        update(
            TrainingUpdate(
                model_kind,
                result.feature_version,
                "finished" if result.path else "failed",
                "Modell gespeichert" if result.path else f"Fehler · {result.error}",
                training_seconds=seconds,
                blas_threads=blas_threads,
            )
        )
    return result


def _forward_updates(events, model_progress):
    if events is None:
        return
    while True:
        try:
            event = events.get_nowait()
        except Empty:
            return
        model_progress(event)


def run_training_jobs(
    dataset,
    names,
    directory,
    progress,
    *,
    comparison=None,
    model_progress=None,
    profile=STANDARD_PROFILE,
):
    version = dataset.feature_version
    if RESIDUAL_MODEL_KINDS.intersection(names) and comparison is None:
        comparison = _comparison_data(dataset)
    if model_progress is not None:
        for model_kind, feature_version in training_targets(version, names):
            model_progress(TrainingUpdate(model_kind, feature_version, "waiting", "Wartet"))
    workers = min(6, len(names), available_training_cpus())
    gp_kinds = GP_MODEL_KINDS.intersection(names)
    gp_threads = 1
    if gp_kinds:
        gp_workers = min(workers, len(gp_kinds))
        budget = training_blas_threads(next(iter(gp_kinds)), workers, gp_workers)
        gp_threads = select_blas_threads(budget, len(dataset.labels), progress)
    if len(names) == 1:
        model_kind, name = next(iter(names.items()))
        result = _train_job(
            dataset,
            name,
            directory,
            model_kind,
            comparison,
            gp_threads if model_kind in gp_kinds else 1,
            progress=progress,
            model_progress=model_progress,
            profile=profile,
        )
        return [result]

    context = multiprocessing.get_context("spawn")
    manager_context = context.Manager() if model_progress is not None else nullcontext()
    results = {}
    with (
        manager_context as manager,
        ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool,
    ):
        events = manager.Queue() if manager is not None else None
        jobs = {
            pool.submit(
                _train_job,
                dataset,
                name,
                directory,
                model_kind,
                comparison,
                gp_threads if model_kind in gp_kinds else 1,
                model_progress=events.put if events is not None else None,
                profile=profile,
            ): model_kind
            for model_kind, name in names.items()
        }
        pending = set(jobs)
        while pending:
            completed, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            _forward_updates(events, model_progress)
            for future in completed:
                model_kind = jobs[future]
                try:
                    result = future.result()
                except Exception as exc:
                    error = str(exc) or type(exc).__name__
                    feature_version = model_feature_version(version, model_kind)
                    result = TrainingResult(
                        model_kind, error=error, feature_version=feature_version
                    )
                    if model_progress is not None:
                        model_progress(
                            TrainingUpdate(
                                model_kind,
                                feature_version,
                                "failed",
                                f"Fehler · {error}",
                            )
                        )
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


def run_paired_training(dataset, names, directory, progress, *, model_progress=None):
    version = dataset.feature_version
    fill_version = BASE_VERSION_BY_RESIDUAL.get(version, version)
    if fill_version not in BASE_VERSION_BY_FILL or len(dataset.trial_ids) != len(dataset.labels):
        raise ValueError("Für den Vergleich werden Füllgrade und Versuchs-IDs benötigt.")
    # Project the filtered rows and preserve their trial identities and SPS references.
    baseline_version = paired_baseline_version(version)
    source_columns = {name: index for index, (name, _) in enumerate(feature_list(version))}
    baseline_columns = [source_columns[name] for name, _ in feature_list(baseline_version)]
    baseline_features = dataset.features[:, baseline_columns]
    baseline = replace(dataset, features=baseline_features, feature_version=baseline_version)
    comparison = _comparison_data(dataset)
    results = []
    for data in (baseline, dataset):
        version = data.feature_version
        progress(f"Vergleich auf {len(data.labels)} gemeinsamen Versuchen · {version}")
        version_names = {kind: f"{name} · {version}" for kind, name in names.items()}
        results.extend(
            run_training_jobs(
                data,
                version_names,
                directory,
                progress,
                comparison=comparison,
                model_progress=model_progress,
            )
        )
    return results
