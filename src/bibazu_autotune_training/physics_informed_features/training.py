"""Validate, fit, and export flip classifiers."""

import numpy as np
from bibazu_autotune.ml.artifacts import (
    FLIP_MODEL_LABELS,
    GP_MODEL_KIND,
    RESIDUAL_GP_MODEL_KIND,
    save_model,
)
from bibazu_autotune.ml.features import BASE_VERSION_BY_RESIDUAL, target_angle_column

from ..residual_learning import create_residual_gp
from ..training_registry import CLASSIFIERS


def validate_training_data(dataset, model_kinds):
    dataset.validate()
    if (
        RESIDUAL_GP_MODEL_KIND in model_kinds
        and dataset.feature_version not in BASE_VERSION_BY_RESIDUAL
    ):
        raise ValueError("Für den Residual-GP die Kampagnen mit SPS-Referenzdruck einlesen.")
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
    from sklearn.metrics import confusion_matrix, log_loss

    if folds is None:
        folds = validation_folds(features, labels, groups)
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
    if not folds:
        return {"status": "unvalidated", "folds": 0, "by_angle": by_angle}

    ordered = sorted(set(labels))
    flipped_index = ordered.index("flipped")
    predictions = np.empty((len(labels), len(ordered)))
    for i, (train, test) in enumerate(folds, 1):
        progress(f"Bauteilprüfung {i}/{len(folds)} …")
        model = create_model().fit(features[train], labels[train])
        classes = list(model.classes_)
        predictions[test] = model.predict_proba(features[test])[
            :, [classes.index(label) for label in ordered]
        ]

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
        "folds": len(folds),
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
    folds=None,
    comparison=None,
    include_gp_reference=True,
):
    from threadpoolctl import threadpool_limits

    validate_training_data(dataset, (model_kind,))
    create_model = CLASSIFIERS[model_kind].create
    features, labels = dataset.features, np.asarray(dataset.labels)
    feature_version = dataset.feature_version
    residual = model_kind == RESIDUAL_GP_MODEL_KIND
    if not residual and feature_version in BASE_VERSION_BY_RESIDUAL:
        features = features[:, :-1]
        feature_version = BASE_VERSION_BY_RESIDUAL[feature_version]
    if folds is None:
        folds = validation_folds(features, labels, dataset.groups)
    angles = features[:, target_angle_column(feature_version)]
    estimator = create_model()
    with threadpool_limits(limits=1):
        validation = validate_on_parts(
            features,
            labels,
            dataset.groups,
            progress,
            create_model=create_model,
            folds=folds,
            angles=angles,
        )
        if residual:
            progress("Vergleich mit Probit-Gaußprozess mit m = 0 …")
            comparators = {
                "zero_mean_probit": validate_on_parts(
                    features,
                    labels,
                    dataset.groups,
                    progress,
                    create_model=lambda: create_residual_gp(use_physics_prior=False),
                    folds=folds,
                    angles=angles,
                )
            }
            if include_gp_reference:
                progress("Vergleich mit bestehendem OvR-Gaußprozess …")
                comparators[GP_MODEL_KIND] = validate_on_parts(
                    features[:, :-1],
                    labels,
                    dataset.groups,
                    progress,
                    create_model=CLASSIFIERS[GP_MODEL_KIND].create,
                    folds=folds,
                    angles=angles,
                )
            validation["comparators"] = comparators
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
            "validation": validation,
            **({"scaling_defaults": dataset.scaling_defaults} if residual else {}),
            **({"comparison": comparison} if comparison is not None else {}),
            **(
                {"geometry_exclusions": dataset.geometry_exclusions}
                if dataset.geometry_exclusions
                else {}
            ),
        },
        directory,
        model_kind=model_kind,
        feature_version=feature_version,
    )
