"""Validate, fit, and export flip classifiers."""

import os
from contextlib import nullcontext
from functools import partial
from time import perf_counter

import numpy as np
from bibazu_autotune.ml.artifacts import (
    FLIP_MODEL_LABELS,
    GP_MODEL_KIND,
    ORDINAL_GP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_GPR_MODEL_KIND,
    RESIDUAL_MODEL_KINDS,
    model_feature_version,
    save_model,
)
from bibazu_autotune.ml.features import (
    BASE_VERSION_BY_RESIDUAL,
    GEOMETRY_VERSIONS,
    RELATIVE_PRESSURE_VERSIONS,
)
from bibazu_autotune.ml.fit_progress import observe_fit
from bibazu_autotune.ml.offset_coverage import OFFSET_TRAINING_SETUPS

from ..hyperparameter_profiles import (
    PROFILE_LABELS,
    STANDARD_PROFILE,
    profile_factory,
    resolve_profile,
)
from ..training_progress import TrainingUpdate
from ..training_registry import CLASSIFIERS
from .gaussian_process import observe_gp_optimizer

GP_MODEL_KINDS = frozenset(
    (GP_MODEL_KIND, ORDINAL_GP_MODEL_KIND, RESIDUAL_GP_MODEL_KIND, RESIDUAL_GPR_MODEL_KIND)
)


def model_factory(model_kind, feature_version):
    create = CLASSIFIERS[model_kind].create
    if model_kind == RANDOM_FOREST_MODEL_KIND and feature_version in GEOMETRY_VERSIONS:
        # Current schemas already contain every input, including pressure-relative features.
        # Their width can coincide with a legacy input containing a raw SPS reference.
        return partial(create, use_reference_transform=False)
    return create


def available_training_cpus():
    return getattr(os, "process_cpu_count", os.cpu_count)() or 1


def training_blas_threads(model_kind, concurrent_jobs=1, concurrent_gp_jobs=None):
    """Divide the CPU budget among GPs, reserving one thread for every other active job."""
    if model_kind not in GP_MODEL_KINDS:
        return 1
    gp_jobs = concurrent_jobs if concurrent_gp_jobs is None else concurrent_gp_jobs
    other_jobs = concurrent_jobs - gp_jobs
    return max(1, (available_training_cpus() - other_jobs) // gp_jobs)


def select_blas_threads(budget, samples, progress=lambda _message: None):
    """Measure dense factorization speed within the available per-model CPU budget."""
    if budget <= 1 or samples < 1000:
        return 1

    from scipy.linalg import cholesky
    from threadpoolctl import threadpool_limits

    progress(f"Ermittle passende BLAS-Threadzahl (bis zu {budget} je GP) …")
    size = min(samples, 3000)
    coordinates = np.linspace(0, 20, size)
    try:
        covariance = np.empty((size, size), dtype=np.float64)
    except MemoryError:
        progress(f"CPU-Messung übersprungen · {budget} BLAS-Threads je GP")
        return budget
    np.subtract(coordinates[:, None], coordinates[None, :], out=covariance)
    np.square(covariance, out=covariance)
    covariance *= -0.5
    np.exp(covariance, out=covariance)
    covariance.flat[:: size + 1] += 1

    candidates = {1, budget, budget // 2}
    threads = 2
    while threads < budget:
        candidates.add(threads)
        threads *= 2

    timings = {}
    try:
        for threads in sorted(candidates):
            with threadpool_limits(limits=threads, user_api="blas"):
                elapsed = []
                for _ in range(2):
                    started = perf_counter()
                    cholesky(covariance, lower=True, check_finite=False)
                    elapsed.append(perf_counter() - started)
            timings[threads] = min(elapsed)
    except (MemoryError, np.linalg.LinAlgError):
        progress(f"CPU-Messung übersprungen · {budget} BLAS-Threads je GP")
        return budget

    fastest = min(timings.values())
    # Prefer the smaller allocation when the measured times are effectively equal.
    selected = min(threads for threads, seconds in timings.items() if seconds <= fastest * 1.05)
    progress(f"CPU-Messung abgeschlossen · {selected} BLAS-Threads je GP")
    return selected


def validate_training_data(dataset, model_kinds):
    dataset.validate()
    if (
        RESIDUAL_MODEL_KINDS.intersection(model_kinds)
        and dataset.feature_version not in BASE_VERSION_BY_RESIDUAL
    ):
        raise ValueError("Für Residual Learning die Kampagnen mit SPS-Referenzdruck einlesen.")
    for model_kind in model_kinds:
        spec = CLASSIFIERS.get(model_kind)
        if spec is None:
            raise ValueError(f"Unbekannter Modelltyp: {model_kind}.")
        if spec.max_trials is not None and len(dataset.labels) > spec.max_trials:
            raise ValueError(
                f"{FLIP_MODEL_LABELS[model_kind]} erlaubt höchstens {spec.max_trials} Versuche. "
                "Weniger Kampagnen oder ein anderes Modell wählen."
            )


def validation_folds(features, labels, groups, *, lowo=False):
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

    count = len(set(groups))
    if count < 2:
        return []
    splitter = LeaveOneGroupOut() if lowo else GroupKFold(n_splits=min(count, 5))
    labels = np.asarray(labels)
    folds = list(splitter.split(features, labels, groups))
    classes = set(labels)
    if any(set(labels[train]) != classes for train, _ in folds):
        return []
    return folds


def validate_on_parts(
    features, labels, groups, progress, *, create_model, folds=None, angles=None, blas_threads=1
):
    from threadpoolctl import threadpool_limits

    if folds is None:
        folds = validation_folds(features, labels, groups)
    ordered = sorted(set(labels))
    predictions = np.empty((len(labels), len(ordered))) if folds else None
    projection_distances = []
    for i, (train, test) in enumerate(folds, 1):
        progress(f"Bauteilprüfung {i}/{len(folds)} …")
        model = create_model()
        with threadpool_limits(limits=1), threadpool_limits(limits=blas_threads, user_api="blas"):
            model.fit(features[train], labels[train])
            classes = list(model.classes_)
            columns = [classes.index(label) for label in ordered]
            if hasattr(model, "predict_proba_with_projection"):
                for start in range(0, len(test), 512):
                    indices = test[start : start + 512]
                    probabilities, distances = model.predict_proba_with_projection(
                        features[indices]
                    )
                    predictions[indices] = probabilities[:, columns]
                    projection_distances.append(distances)
            else:
                predictions[test] = model.predict_proba(features[test])[:, columns]
    parts = np.asarray(groups)
    return {
        **score_predictions(labels, predictions, ordered, parts, angles),
        "folds": len(folds),
        "test_parts_by_fold": [sorted(set(parts[test].tolist())) for _, test in folds],
        **projection_report(projection_distances),
    }


def projection_report(distances):
    if not distances:
        return {}
    values = np.concatenate(distances)
    return {
        "simplex_projection": {
            "fraction_corrected": float(np.mean(values > 1e-12)),
            "mean_distance": float(np.mean(values)),
            "max_distance": float(np.max(values)),
        }
    }


def score_predictions(labels, predictions, ordered, groups, angles):
    from sklearn.metrics import confusion_matrix, log_loss

    parts = np.asarray(groups)
    angle_masks = (
        {str(angle): np.isclose(angles, angle, rtol=0, atol=1e-6) for angle in (90, 180)}
        if angles is not None
        else {}
    )
    by_angle = {
        angle: {
            "status": "unvalidated",
            "trials": int(mask.sum()),
            "parts": len(set(parts[mask])),
        }
        for angle, mask in angle_masks.items()
    }
    if predictions is None:
        return {"status": "unvalidated", "by_angle": by_angle}
    flipped_index = ordered.index("flipped")

    def metrics(y, p):
        return {
            "trials": len(y),
            "accuracy": float(np.mean(np.asarray(ordered)[p.argmax(axis=1)] == y)),
            "brier_multiclass": float(np.mean(np.sum((p - (y[:, None] == ordered)) ** 2, axis=1))),
            "true_probability_zero": float(np.mean(p[y[:, None] == ordered] == 0)),
            "log_loss": float(log_loss(y, p, labels=ordered)),
            "brier_flipped": float(np.mean((p[:, flipped_index] - (y == "flipped")) ** 2)),
            "confusion_matrix": confusion_matrix(
                y, np.asarray(ordered)[p.argmax(axis=1)], labels=ordered
            ).tolist(),
        }

    for angle, mask in angle_masks.items():
        if mask.any():
            by_angle[angle].update(metrics(labels[mask], predictions[mask]), status="validated")
    by_part = {
        part: metrics(labels[parts == part], predictions[parts == part])
        for part in sorted(set(parts))
    }
    return {
        "status": "validated",
        "class_order": ordered,
        **metrics(labels, predictions),
        "by_part": by_part,
        "by_angle": by_angle,
    }


def train_and_save(
    dataset,
    name,
    directory=None,
    progress=lambda _message: None,
    *,
    model_kind=GP_MODEL_KIND,
    comparison=None,
    model_progress=None,
    blas_threads=None,
    profile=STANDARD_PROFILE,
):
    from threadpoolctl import threadpool_limits

    validate_training_data(dataset, (model_kind,))
    features = np.asarray(dataset.features, dtype=np.float64)
    labels = np.asarray(dataset.labels)
    if dataset.trial_ids and len(dataset.trial_ids) != len(labels):
        raise ValueError("Versuchskennungen und Trainingszeilen passen nicht zusammen.")
    feature_version = model_feature_version(dataset.feature_version, model_kind)
    if feature_version != dataset.feature_version:
        features = features[:, :-1]
    uses_reference = (
        feature_version in BASE_VERSION_BY_RESIDUAL or feature_version in RELATIVE_PRESSURE_VERSIONS
    )
    estimator = profile_factory(model_factory(model_kind, feature_version), model_kind, profile)()
    profile = resolve_profile(model_kind, profile)
    if blas_threads is None:
        blas_threads = select_blas_threads(training_blas_threads(model_kind), len(labels), progress)
    with threadpool_limits(limits=1), threadpool_limits(limits=blas_threads, user_api="blas"):
        progress(f"Trainiere {FLIP_MODEL_LABELS[model_kind]} auf allen ausgewählten Versuchen …")
        started = perf_counter()

        def report(message):
            model_progress(
                TrainingUpdate(
                    model_kind,
                    feature_version,
                    "training",
                    message,
                    started,
                    blas_threads=blas_threads,
                )
            )

        if model_progress is not None:
            report("Training läuft")
        optimizer = (
            observe_gp_optimizer(estimator, len(set(labels)))
            if model_kind == GP_MODEL_KIND and model_progress is not None
            else nullcontext()
        )
        with observe_fit(report if model_progress is not None else None), optimizer:
            estimator.fit(features, labels)
        training_seconds = perf_counter() - started
    progress("Modell wird gespeichert …")
    if model_progress is not None:
        model_progress(
            TrainingUpdate(
                model_kind,
                feature_version,
                "saving",
                "Modell wird gespeichert",
                started,
                training_seconds,
                blas_threads,
            )
        )
    return save_model(
        estimator,
        {
            "name": name,
            "hyperparameter_profile": profile,
            "hyperparameter_profile_label": PROFILE_LABELS[profile],
            "campaign_ids": dataset.campaigns,
            "part_groups": sorted(set(dataset.groups)),
            "class_counts": dict(dataset.counts),
            "trials": len(labels),
            "training_seconds": training_seconds,
            "training_blas_threads": blas_threads,
            "feature_bounds": np.column_stack(
                [features.min(axis=0), features.max(axis=0)]
            ).tolist(),
            "validation": {"status": "unvalidated", "folds": 0},
            "part_names": {key: info["name"] for key, info in dataset.by_part.items()},
            **(
                {OFFSET_TRAINING_SETUPS: dataset.offset_training_setups}
                if dataset.offset_training_setups
                else {}
            ),
            **({"scaling_defaults": dataset.scaling_defaults} if uses_reference else {}),
            **({"comparison": comparison} if comparison is not None else {}),
            **(
                {
                    "analytical_training": dataset.analytical_training,
                    "training_material_densities": dataset.density_records,
                }
                if dataset.analytical_training is not None
                else {}
            ),
            **(
                {"geometry_exclusions": dataset.geometry_exclusions}
                if dataset.geometry_exclusions
                else {}
            ),
        },
        directory,
        model_kind=model_kind,
        feature_version=feature_version,
        training_snapshot={
            "schema_version": np.asarray(1),
            "feature_version": np.asarray(feature_version),
            "features": features,
            "labels": np.asarray(labels, dtype=str),
            "groups": np.asarray(dataset.groups, dtype=str),
            "trial_ids": np.asarray(dataset.trial_ids, dtype=str).reshape(-1, 2),
        },
    )
