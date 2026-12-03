"""Validate, fit, and export flip classifiers with physics-informed features."""

import numpy as np
from bibazu_autotune.ml.artifacts import FLIP_MODEL_LABELS, GP_MODEL_KIND, save_model

from . import CLASSIFIERS


def validate_training_data(dataset, model_kinds):
    dataset.validate()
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


def validate_on_parts(features, labels, groups, progress, *, create_model, folds=None):
    from sklearn.metrics import confusion_matrix, log_loss

    if folds is None:
        folds = validation_folds(features, labels, groups)
    if not folds:
        return {"status": "unvalidated", "folds": 0}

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

    parts = np.asarray(groups)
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
):
    from threadpoolctl import threadpool_limits

    validate_training_data(dataset, (model_kind,))
    create_model = CLASSIFIERS[model_kind].create
    features, labels = dataset.features, np.asarray(dataset.labels)
    estimator = create_model()
    with threadpool_limits(limits=1):
        validation = validate_on_parts(
            features, labels, dataset.groups, progress, create_model=create_model, folds=folds
        )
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
            **({"comparison": comparison} if comparison is not None else {}),
            **(
                {"geometry_exclusions": dataset.geometry_exclusions}
                if dataset.geometry_exclusions
                else {}
            ),
        },
        directory,
        model_kind=model_kind,
        feature_version=dataset.feature_version,
    )
