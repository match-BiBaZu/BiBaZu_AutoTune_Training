"""Validate saved classifiers using either held-out workpieces or new campaigns."""

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
from bibazu_autotune.engine import atomic_json
from bibazu_autotune.ml.artifacts import (
    DEEP_MLP_MODEL_KIND,
    FLIP_CLASSES,
    GP_MODEL_KIND,
    PROBABILITY_RESIDUAL_MODEL_KINDS,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_GPR_MODEL_KIND,
    RESIDUAL_MLP_MODEL_KIND,
    RESIDUAL_MLPR_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
    TRAINING_SNAPSHOT_FILENAME,
    load_model,
    model_feature_version,
    read_metadata,
)
from bibazu_autotune.ml.features import (
    ANALYTICAL_TRAINING,
    BASE_VERSION_BY_RESIDUAL,
    FIXED_SETUP_METHOD,
    LEGACY_FIXED_SETUP_METHOD,
    feature_list,
    target_angle_column,
)
from joblib import hash as configuration_hash
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .physics_informed_features.dataset import read_campaigns
from .physics_informed_features.training import (
    model_factory,
    projection_report,
    score_predictions,
    select_blas_threads,
    training_blas_threads,
    validate_on_parts,
    validation_folds,
)
from .training_registry import CLASSIFIERS


@dataclass(frozen=True)
class TrainingSnapshot:
    features: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    trial_ids: np.ndarray
    version: str

    @classmethod
    def load(cls, path, metadata):
        version = metadata["feature_version"]
        try:
            with np.load(path / TRAINING_SNAPSHOT_FILENAME, allow_pickle=False) as archive:
                if archive["schema_version"].item() != 1:
                    raise ValueError("Unbekanntes Format des Trainingsdatensatzes.")
                if archive["feature_version"].item() != version:
                    raise ValueError("Trainingsdatensatz und Merkmalsatz passen nicht zusammen.")
                features = archive["features"]
                labels = archive["labels"]
                groups = archive["groups"]
                trial_ids = archive["trial_ids"]
        except FileNotFoundError as exc:
            raise ValueError("Für dieses Modell ist kein Trainingsdatensatz gespeichert.") from exc
        size = metadata["trials"]
        if (
            features.shape != (size, len(feature_list(version)))
            or features.dtype != np.float64
            or not np.isfinite(features).all()
            or labels.shape != (size,)
            or groups.shape != (size,)
            or trial_ids.shape not in ((size, 2), (0, 2))
            or any(array.dtype.kind != "U" for array in (labels, groups, trial_ids))
            or set(labels) != set(metadata["classes"])
            or set(groups) != set(metadata["part_groups"])
        ):
            raise ValueError("Trainingsdatensatz und Modellmetadaten passen nicht zusammen.")
        return cls(features, labels, groups, trial_ids, version)

    def reference_key(self, features, version):
        digest = sha256(version.encode("utf-8"))
        for array in (features, self.labels, self.groups, self.trial_ids):
            digest.update(repr((array.shape, array.dtype.str)).encode("ascii"))
            digest.update(array.tobytes())
        return digest.digest()


def _save_report(path, kind, report):
    report = {**report, "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    atomic_json(path / f"{kind}.json", report)
    return report


def _file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verified_precomputed_report(path, metadata, *, lowo):
    key = "lowo_validation" if lowo else "validation"
    report = metadata.get(key, {})
    provenance = report.get("precomputed_provenance", {})
    if report.get("status") != "validated" or report.get("method") != (
        "leave_one_workpiece_out" if lowo else "group_kfold"
    ):
        return None
    if provenance.get("study") != "frozen_development_validation":
        return None
    for filename, hash_key in (
        (TRAINING_SNAPSHOT_FILENAME, "snapshot_sha256"),
        ("model.skops", "model_sha256"),
    ):
        try:
            if _file_sha256(path / filename) != provenance.get(hash_key):
                return None
        except OSError:
            return None
    return report


def cross_validate_model(
    path, progress=lambda _message: None, *, references=False, gp_cache=None, lowo=False
):
    path = Path(path)
    metadata = read_metadata(path)
    if not references:
        if report := _verified_precomputed_report(path, metadata, lowo=lowo):
            progress("Vorhandene, identische Vorvalidierung wird wiederverwendet.")
            return report
    model_kind = metadata["model_kind"]
    data = TrainingSnapshot.load(path, metadata)
    estimator = load_model(path).estimator
    saved = clone(estimator)
    create_model = (
        estimator.refit_factory()
        if model_kind in PROBABILITY_RESIDUAL_MODEL_KINDS
        else partial(clone, saved)
    )
    # Release the fitted state, including dense GP covariance matrices, before fitting folds.
    del estimator
    folds = validation_folds(data.features, data.labels, data.groups, lowo=lowo)
    angles = data.features[:, target_angle_column(data.version)]
    largest_fold = max((len(train) for train, _ in folds), default=0)
    threads_by_budget = {}

    def validate(features, factory, kind=model_kind):
        budget = training_blas_threads(kind)
        if budget not in threads_by_budget:
            threads_by_budget[budget] = select_blas_threads(budget, largest_fold, progress)
        return validate_on_parts(
            features,
            data.labels,
            data.groups,
            progress,
            create_model=factory,
            folds=folds,
            angles=angles,
            blas_threads=threads_by_budget[budget],
        )

    def gp_reference_key(features, version, template):
        return data.reference_key(features, version), configuration_hash(clone(template)), lowo

    def direct_reference(features, version, kind):
        template = model_factory(kind, version)()
        if gp_cache is None or kind != GP_MODEL_KIND:
            return validate(features, partial(clone, template), kind)
        key = gp_reference_key(features, version, template)
        if key not in gp_cache:
            gp_cache[key] = validate(features, partial(clone, template), kind)
        return gp_cache[key]

    with threadpool_limits(limits=1):
        report = validate(data.features, create_model)
        if not folds:
            report["reason"] = (
                "Mindestens zwei Bauteile werden benötigt. Jede Trainingsfalte muss alle "
                "Flipklassen des Modells enthalten."
            )
        elif model_kind == RESIDUAL_GP_MODEL_KIND and references:
            progress("Vergleich mit Probit-Gaußprozess mit m = 0 …")
            zero_mean = validate(
                data.features, lambda: clone(saved).set_params(use_physics_prior=False)
            )
            reference_features = data.features[:, :-1]
            base_version = BASE_VERSION_BY_RESIDUAL[data.version]
            progress("Vergleich mit bestehendem OvR-Gaußprozess …")
            reference = direct_reference(reference_features, base_version, GP_MODEL_KIND)
            report["comparators"] = {"zero_mean_probit": zero_mean, GP_MODEL_KIND: reference}
        elif model_kind == RESIDUAL_MLP_MODEL_KIND and references:
            comparators = {}
            for weight in (0.0, 0.5, 1.0):
                if weight == metadata["prior_weight"]:
                    continue
                progress(f"Vergleich mit Residual-MLP · Physikgewicht {weight:g} …")
                template = clone(saved).set_params(prior_weight=weight)
                result = validate(data.features, partial(clone, template))
                comparators[f"residual_mlp_{weight:g}"] = {**result, "prior_weight": weight}
            gp = CLASSIFIERS[RESIDUAL_GP_MODEL_KIND]
            if gp.max_trials is not None and len(data.labels) > gp.max_trials:
                reference = {
                    "status": "unvalidated",
                    "reason": f"Der Residual-GP erlaubt höchstens {gp.max_trials} Versuche.",
                }
            else:
                progress("Vergleich mit Residual-Gaußprozess …")
                try:
                    reference = validate(data.features, gp.create, RESIDUAL_GP_MODEL_KIND)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    reference = {"status": "unvalidated", "reason": str(exc)}
            comparators[RESIDUAL_GP_MODEL_KIND] = reference
            report["comparators"] = comparators
        elif (
            model_kind
            in (RESIDUAL_RF_MODEL_KIND, RESIDUAL_GPR_MODEL_KIND, RESIDUAL_MLPR_MODEL_KIND)
            and references
        ):
            direct_kind = {
                RESIDUAL_RF_MODEL_KIND: RANDOM_FOREST_MODEL_KIND,
                RESIDUAL_GPR_MODEL_KIND: GP_MODEL_KIND,
                RESIDUAL_MLPR_MODEL_KIND: DEEP_MLP_MODEL_KIND,
            }[model_kind]
            progress("Vergleich mit direktem Klassifikator …")
            reference_version = model_feature_version(data.version, direct_kind)
            reference_features = (
                data.features if reference_version == data.version else data.features[:, :-1]
            )
            report["comparators"] = {
                direct_kind: direct_reference(reference_features, reference_version, direct_kind)
            }
        elif gp_cache is not None and model_kind == GP_MODEL_KIND:
            gp_cache[gp_reference_key(data.features, data.version, saved)] = report
    report["method"] = "leave_one_workpiece_out" if lowo else "group_kfold"
    return _save_report(path, "lowo_validation" if lowo else "validation", report)


def evaluate_external_model(path, campaigns, progress=lambda _message: None):
    path = Path(path)
    progress("Modell laden und externe Kampagnen einlesen …")
    model = load_model(path)
    known_parts = set(model.metadata["part_groups"])
    known_campaigns = set(model.metadata.get("campaign_ids", ()))
    if not known_parts:
        raise ValueError("Im Modell fehlen die STL-Hashes der Trainingsbauteile.")
    analytical = model.metadata.get(ANALYTICAL_TRAINING)
    if analytical is None:
        data = read_campaigns(campaigns, model.feature_version)
    else:
        if analytical.get("method") not in (FIXED_SETUP_METHOD, LEGACY_FIXED_SETUP_METHOD):
            raise ValueError("Unbekannte analytische Berechnungsgrundlage des ML-Modells.")
        data = read_campaigns(
            campaigns,
            model.feature_version,
            coefficients=analytical["coefficients"],
            setup_method=analytical["method"],
        )
    keep = np.asarray(
        [
            part not in known_parts and campaign not in known_campaigns
            for part, (campaign, _) in zip(data.groups, data.trial_ids, strict=True)
        ],
        dtype=bool,
    )
    excluded = Counter(data.excluded)
    known_count = len(keep) - int(keep.sum())
    if known_count:
        excluded["Bauteil oder Kampagne war im Training"] += known_count
    if not keep.any():
        details = " · ".join(f"{count} × {reason}" for reason, count in sorted(excluded.items()))
        summary = "Keine verwendbaren Versuche an neuen Bauteilen."
        raise ValueError(f"{summary} {details}" if details else summary)

    features = data.features[keep]
    labels, groups = np.asarray(data.labels)[keep], np.asarray(data.groups)[keep]
    ordered = sorted(FLIP_CLASSES)
    columns = [ordered.index(label) for label in model.classes]
    probabilities = np.zeros((len(labels), len(ordered)))
    projection_distances = []
    progress(f"Vorhersagen für {len(labels)} externe Versuche berechnen …")
    with threadpool_limits(limits=1):
        for start in range(0, len(features), 512):
            batch = slice(start, start + 512)
            if hasattr(model.estimator, "predict_proba_with_projection"):
                predicted, distances = model.estimator.predict_proba_with_projection(
                    features[batch]
                )
                class_order = list(model.estimator.classes_)
                probabilities[batch, columns] = predicted[
                    :, [class_order.index(label) for label in model.classes]
                ]
                projection_distances.append(distances)
            else:
                probabilities[batch, columns] = model.probabilities(features[batch])
    angles = features[:, target_angle_column(model.feature_version)]
    report = score_predictions(labels, probabilities, ordered, groups, angles)
    report.update(projection_report(projection_distances))
    missing = set(FLIP_CLASSES) - set(model.classes)
    report.update(
        campaign_ids=sorted({key[0] for key, use in zip(data.trial_ids, keep, strict=True) if use}),
        part_names={key: data.by_part[key]["name"] for key in sorted(set(groups))},
        excluded=dict(excluded),
        unmodelled_class_counts={label: int((labels == label).sum()) for label in sorted(missing)},
    )
    if data.analytical_training is not None:
        report[ANALYTICAL_TRAINING] = data.analytical_training
        report["material_densities"] = [
            record
            for record in data.density_records
            if record["campaign_id"] in report["campaign_ids"]
        ]
    return _save_report(path, "external_validation", report)
