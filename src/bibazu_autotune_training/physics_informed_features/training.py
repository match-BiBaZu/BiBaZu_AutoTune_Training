"""Validate, fit, and export flip classifiers."""

import numpy as np
from bibazu_autotune.ml.artifacts import (
    FLIP_MODEL_LABELS,
    GP_MODEL_KIND,
    RESIDUAL_MODEL_KINDS,
    save_model,
)
from bibazu_autotune.ml.features import BASE_VERSION_BY_RESIDUAL
from bibazu_autotune.ml.offset_coverage import OFFSET_TRAINING_SETUPS

from ..training_registry import CLASSIFIERS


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


def validation_folds(features, labels, groups):
    from sklearn.model_selection import GroupKFold

    count = len(set(groups))
    if count < 2:
        return []
    folds = list(GroupKFold(n_splits=min(count, 5)).split(features, labels, groups))
    classes = set(labels)
    if any(set(labels[train]) != classes for train, _ in folds):
        return []
    return folds


def validate_on_parts(features, labels, groups, progress, *, create_model, folds=None, angles=None):
    if folds is None:
        folds = validation_folds(features, labels, groups)
    ordered = sorted(set(labels))
    predictions = np.empty((len(labels), len(ordered))) if folds else None
    for i, (train, test) in enumerate(folds, 1):
        progress(f"Bauteilprüfung {i}/{len(folds)} …")
        model = create_model().fit(features[train], labels[train])
        classes = list(model.classes_)
        predictions[test] = model.predict_proba(features[test])[
            :, [classes.index(label) for label in ordered]
        ]
    parts = np.asarray(groups)
    return {
        **score_predictions(labels, predictions, ordered, parts, angles),
        "folds": len(folds),
        "test_parts_by_fold": [sorted(set(parts[test].tolist())) for _, test in folds],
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
):
    from threadpoolctl import threadpool_limits

    validate_training_data(dataset, (model_kind,))
    create_model = CLASSIFIERS[model_kind].create
    features = np.asarray(dataset.features, dtype=np.float64)
    labels = np.asarray(dataset.labels)
    if dataset.trial_ids and len(dataset.trial_ids) != len(labels):
        raise ValueError("Versuchskennungen und Trainingszeilen passen nicht zusammen.")
    feature_version = dataset.feature_version
    residual = model_kind in RESIDUAL_MODEL_KINDS
    if not residual and feature_version in BASE_VERSION_BY_RESIDUAL:
        features = features[:, :-1]
        feature_version = BASE_VERSION_BY_RESIDUAL[feature_version]
    estimator = create_model()
    with threadpool_limits(limits=1):
        progress(f"Trainiere {FLIP_MODEL_LABELS[model_kind]} auf allen ausgewählten Versuchen …")
        estimator.fit(features, labels)
    progress("Modell wird gespeichert …")
    return save_model(
        estimator,
        {
            "name": name,
            "campaign_ids": dataset.campaigns,
            "part_groups": sorted(set(dataset.groups)),
            "class_counts": dict(dataset.counts),
            "trials": len(labels),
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
            **({"scaling_defaults": dataset.scaling_defaults} if residual else {}),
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
