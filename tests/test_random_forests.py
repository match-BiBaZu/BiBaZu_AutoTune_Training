"""Exercise the physics features, probability corrections and forest model artifacts."""

from dataclasses import replace

import numpy as np
import pytest
from bibazu_autotune.ml.artifacts import (
    FLIP_CLASSES,
    ORDINAL_GP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
    load_model,
    save_model,
)
from bibazu_autotune.ml.features import (
    AXIS_FEATURE_VERSION,
    AXIS_RELATIVE_FEATURE_VERSION,
    AXIS_RELATIVE_FILL_VERSION,
    AXIS_RESIDUAL_RELATIVE_FILL_VERSION,
    AXIS_RESIDUAL_RELATIVE_VERSION,
    AXIS_RESIDUAL_VERSION,
    feature_list,
)
from bibazu_autotune.ml.forest_features import PressureReferenceFeatures
from bibazu_autotune.ml.residual_learning.random_forest import project_probability_simplex
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel

from bibazu_autotune_training import model_validation, training_jobs
from bibazu_autotune_training.physics_informed_features.dataset import TrainingData
from bibazu_autotune_training.physics_informed_features.gaussian_process import create_ordinal_gp
from bibazu_autotune_training.physics_informed_features.training import train_and_save
from bibazu_autotune_training.training_registry import CLASSIFIERS


@pytest.fixture
def data():
    features = np.zeros((9, len(feature_list(AXIS_RESIDUAL_VERSION))))
    features[:, 0] = np.tile([1000, 2000, 3000], 3)
    features[:, 1] = 100
    features[:, 2] = 2000
    features[:, -1] = 2000
    groups = tuple(f"part-{i}" for i in range(3) for _ in range(3))
    return TrainingData(
        features,
        FLIP_CLASSES * 3,
        groups,
        ("campaign",),
        {},
        {group: {"name": group} for group in groups},
        AXIS_RESIDUAL_VERSION,
        tuple(("campaign", str(i)) for i in range(len(groups))),
    )


def test_pressure_reference_features(data):
    features = data.features.copy()
    features[0, -1] = 0
    derived = PressureReferenceFeatures().fit_transform(features)
    np.testing.assert_array_equal(derived[:, :-2], features[:, :-1])
    np.testing.assert_array_equal(derived[:, -2], features[:, 0] - features[:, -1])
    assert derived[0, -1] == 0
    np.testing.assert_allclose(derived[1:, -1], features[1:, 0] / features[1:, -1])
    base = features[:, :-1]
    np.testing.assert_array_equal(PressureReferenceFeatures().fit_transform(base), base)


def test_probability_simplex():
    projected = project_probability_simplex(np.array([[0.5, 0.4, 0.1], [-0.2, 0.5, 0.7]]))
    np.testing.assert_allclose(projected, [[0.5, 0.4, 0.1], [0, 0.4, 0.6]])
    assert (projected >= 0).all()
    np.testing.assert_allclose(projected.sum(axis=1), 1)


@pytest.mark.parametrize("kind", [RANDOM_FOREST_MODEL_KIND, RESIDUAL_RF_MODEL_KIND])
def test_forest_training_export_and_validation_with_reference(data, tmp_path, kind):
    artifact = train_and_save(data, "Forest", tmp_path, model_kind=kind)
    model = load_model(artifact)
    assert model.feature_version == AXIS_RESIDUAL_VERSION
    assert model.classes == FLIP_CLASSES
    forest = model.estimator[-1] if kind == RANDOM_FOREST_MODEL_KIND else model.estimator.forest_
    if kind == RANDOM_FOREST_MODEL_KIND:
        assert forest.n_estimators == 300
        assert forest.max_features == 0.5
        assert forest.min_samples_leaf == 20
        assert forest.max_depth is None
        assert forest.criterion == "gini"
    else:
        assert forest.n_estimators == 600
        assert forest.max_features == 0.25
        assert forest.min_samples_leaf == 2
        assert forest.max_depth == 10
        assert forest.criterion == "squared_error"
    assert forest.bootstrap
    probabilities = model.probabilities(data.features)
    assert probabilities.shape == (len(data.labels), 3)
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    report = model_validation.cross_validate_model(artifact, references=True)
    assert report["status"] == "validated"
    if kind == RESIDUAL_RF_MODEL_KIND:
        assert report["comparators"][RANDOM_FOREST_MODEL_KIND]["status"] == "validated"


@pytest.mark.parametrize("kind", [RANDOM_FOREST_MODEL_KIND, RESIDUAL_RF_MODEL_KIND])
def test_shared_feature_schema_does_not_duplicate_forest_inputs(data, tmp_path, kind):
    original = load_model(train_and_save(data, "Legacy schema", tmp_path, model_kind=kind))
    old = data.features
    relative = np.column_stack((old[:, 0] - old[:, -1], old[:, 0] / old[:, -1]))
    expanded = np.column_stack((old[:, :-1], relative, old[:, -1]))
    current = replace(data, features=expanded, feature_version=AXIS_RESIDUAL_RELATIVE_VERSION)
    model = load_model(train_and_save(current, "Shared schema", tmp_path, model_kind=kind))
    if kind == RANDOM_FOREST_MODEL_KIND:
        assert model.feature_version == AXIS_RELATIVE_FEATURE_VERSION
        X = expanded[:, :-1]
    else:
        assert model.feature_version == AXIS_RESIDUAL_RELATIVE_VERSION
        X = expanded
    np.testing.assert_allclose(model.probabilities(X), original.probabilities(old))


def test_paired_shared_features_and_model_versions(data, tmp_path, monkeypatch):
    old = data.features
    relative = np.column_stack((old[:, 0] - old[:, -1], old[:, 0] / old[:, -1]))
    filled = np.column_stack((old[:, :-1], np.ones((len(old), 8)), relative, old[:, -1]))
    dataset = replace(data, features=filled, feature_version=AXIS_RESIDUAL_RELATIVE_FILL_VERSION)
    captured = []

    def observe(data, names, directory, progress, **kwargs):
        captured.append(data)
        return []

    monkeypatch.setattr(training_jobs, "run_training_jobs", observe)
    names = {kind: kind for kind in CLASSIFIERS}
    training_jobs.run_paired_training(dataset, names, tmp_path, lambda _: None)
    baseline, full = captured
    assert baseline.feature_version == AXIS_RESIDUAL_RELATIVE_VERSION
    np.testing.assert_array_equal(
        baseline.features, np.column_stack((old[:, :-1], relative, old[:, -1]))
    )
    np.testing.assert_array_equal(full.features, filled)
    for kind, version in training_jobs.training_targets(
        dataset.feature_version, names, paired=True
    ):
        features = [name for name, _ in feature_list(version)]
        assert "pressure_difference_mbar" in features and "pressure_ratio" in features
        if kind == RANDOM_FOREST_MODEL_KIND:
            assert version in (AXIS_RELATIVE_FEATURE_VERSION, AXIS_RELATIVE_FILL_VERSION)


@pytest.mark.parametrize("kind", [RANDOM_FOREST_MODEL_KIND, ORDINAL_GP_MODEL_KIND])
def test_existing_artifacts_keep_their_classifier_for_validation(data, tmp_path, monkeypatch, kind):
    features = data.features[:, :-1]
    if kind == RANDOM_FOREST_MODEL_KIND:
        estimator = RandomForestClassifier(n_estimators=7, random_state=0)
    else:
        estimator = create_ordinal_gp()
        estimator[0].set_params(with_mean=False)
        estimator[-1].set_params(kernel=ConstantKernel(2.7, (0.05, 20)) * RBF(0.65, (0.05, 20)))
    estimator.fit(features, data.labels)
    artifact = save_model(
        estimator,
        {
            "name": "Älteres Modell",
            "part_groups": sorted(set(data.groups)),
            "trials": len(data.labels),
            "validation": {"status": "unvalidated", "folds": 0},
            "feature_bounds": np.column_stack(
                (features.min(axis=0), features.max(axis=0))
            ).tolist(),
        },
        tmp_path,
        model_kind=kind,
        feature_version=AXIS_FEATURE_VERSION,
        training_snapshot={
            "schema_version": np.asarray(1),
            "feature_version": np.asarray(AXIS_FEATURE_VERSION),
            "features": features.copy(),
            "labels": np.asarray(data.labels),
            "groups": np.asarray(data.groups),
            "trial_ids": np.asarray(data.trial_ids),
        },
    )
    assert ORDINAL_GP_MODEL_KIND not in CLASSIFIERS
    assert load_model(artifact).classes == FLIP_CLASSES
    original = model_validation.validate_on_parts

    def observe(*args, create_model, **kwargs):
        restored = create_model()
        assert type(restored) is type(estimator)
        if kind == RANDOM_FOREST_MODEL_KIND:
            assert restored.n_estimators == 7
        else:
            assert not hasattr(restored[-1], "kernel_")
            assert not hasattr(restored[0], "mean_")
            assert not restored[0].with_mean
            np.testing.assert_array_equal(restored[-1].kernel.theta, estimator[-1].kernel.theta)
        return original(*args, create_model=create_model, **kwargs)

    monkeypatch.setattr(model_validation, "validate_on_parts", observe)
    assert model_validation.cross_validate_model(artifact)["status"] == "validated"
