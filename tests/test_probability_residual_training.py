"""Exercise registration, stored settings and validation of probability residuals."""

from dataclasses import replace

import numpy as np
import pytest
from bibazu_autotune.ml.artifacts import (
    FLIP_CLASSES,
    PROBABILITY_RESIDUAL_MODEL_KINDS,
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_GPR_MODEL_KIND,
    RESIDUAL_MLP_MODEL_KIND,
    RESIDUAL_MLPR_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
    load_model,
)
from bibazu_autotune.ml.features import (
    AXIS_GEOMETRY_FILL_VERSION,
    AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
    ML_GEOMETRY_FILL_VERSION,
    SEMI_PI_GEOMETRY_FILL_VERSION,
    feature_list,
)
from bibazu_autotune.ml.residual_learning.probability_regression import regression_inputs
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from bibazu_autotune_training import model_validation
from bibazu_autotune_training.physics_informed_features.dataset import TrainingData
from bibazu_autotune_training.physics_informed_features.training import (
    GP_MODEL_KINDS,
    train_and_save,
    validate_training_data,
    validation_folds,
)
from bibazu_autotune_training.training_jobs import run_training_jobs
from bibazu_autotune_training.training_page import TrainingPage
from bibazu_autotune_training.training_registry import CLASSIFIERS

VERSION = AXIS_RESIDUAL_GEOMETRY_FILL_VERSION


@pytest.fixture
def data():
    features = np.zeros((18, len(feature_list(VERSION))), dtype=float)
    names = [name for name, _ in feature_list(VERSION)]
    features[:, 0] = np.tile([1000, 1000, 1000, 3000, 3000, 3000], 3)
    features[:, 1] = 100
    features[:, 2] = 2000
    features[:, -1] = 2000
    features[:, names.index("mass_kg")] = np.repeat([0.01, 0.02, 0.05], 6)
    features[:, names.index("target_angle_deg")] = np.tile([90] * 3 + [180] * 3, 3)
    features[:, names.index("pressure_difference_mbar")] = features[:, 0] - features[:, -1]
    features[:, names.index("pressure_ratio")] = features[:, 0] / features[:, -1]
    groups = tuple(f"part-{i}" for i in range(3) for _ in range(6))
    return TrainingData(
        features,
        FLIP_CLASSES * 6,
        groups,
        ("campaign",),
        {},
        {group: {"name": group} for group in groups},
        VERSION,
        tuple(("campaign", str(i)) for i in range(len(groups))),
    )


def test_registry_and_feature_modes(qt_application, tmp_path, data):
    assert len(CLASSIFIERS) == 8
    assert PROBABILITY_RESIDUAL_MODEL_KINDS <= CLASSIFIERS.keys()
    assert RESIDUAL_GPR_MODEL_KIND in GP_MODEL_KINDS
    assert CLASSIFIERS[RESIDUAL_GPR_MODEL_KIND].max_trials == 10_000
    page = TrainingPage(lambda: None, lambda: tmp_path)
    try:
        assert set(page.model_checkboxes) == set(CLASSIFIERS)
        assert page.model_checkboxes[RESIDUAL_GP_MODEL_KIND].text().endswith("(Probit OvR)")
        assert page.model_checkboxes[RESIDUAL_MLP_MODEL_KIND].text().endswith("(Logit)")
        for version in (ML_GEOMETRY_FILL_VERSION, SEMI_PI_GEOMETRY_FILL_VERSION):
            page.feature_mode.setCurrentIndex(page.feature_mode.findData(version))
            for kind in PROBABILITY_RESIDUAL_MODEL_KINDS:
                assert not page.model_checkboxes[kind].isEnabled()
            with pytest.raises(ValueError, match="SPS-Referenzdruck"):
                validate_training_data(
                    replace(data, feature_version=version), PROBABILITY_RESIDUAL_MODEL_KINDS
                )
        page.feature_mode.setCurrentIndex(page.feature_mode.findData(AXIS_GEOMETRY_FILL_VERSION))
        assert all(
            page.model_checkboxes[kind].isEnabled() for kind in PROBABILITY_RESIDUAL_MODEL_KINDS
        )
    finally:
        page.close()


@pytest.mark.parametrize("kind", sorted(PROBABILITY_RESIDUAL_MODEL_KINDS))
def test_training_validation_and_external_snapshot(kind, data, tmp_path, monkeypatch):
    spec = CLASSIFIERS[kind]
    parameters = {"prior_c": 1.15, "prior_b": 800.0, "prior_weight": 0.6}
    if kind == RESIDUAL_GPR_MODEL_KIND:
        parameters.update(noise_variance=0.15, optimizer=None)
    elif kind == RESIDUAL_MLPR_MODEL_KIND:
        parameters.update(alpha=0.25, max_iter=80)
    else:
        parameters.update(n_estimators=8)
    monkeypatch.setitem(CLASSIFIERS, kind, replace(spec, create=lambda: spec.create(**parameters)))
    with threadpool_limits(limits=1):
        artifact = train_and_save(data, "Synthetic", tmp_path, model_kind=kind, blas_threads=1)
    model = load_model(artifact)
    assert model.metadata["training_seconds"] >= 0
    assert model.estimator.get_params() == spec.create(**parameters).get_params()
    snapshot = model_validation.TrainingSnapshot.load(artifact, model.metadata)
    np.testing.assert_array_equal(snapshot.features, data.features)
    np.testing.assert_array_equal(snapshot.labels, data.labels)
    np.testing.assert_array_equal(snapshot.trial_ids, data.trial_ids)
    assert snapshot.version == VERSION

    def unexpected_default():
        pytest.fail("Kreuzvalidierung muss die gespeicherten Einstellungen klonen.")

    monkeypatch.setitem(CLASSIFIERS, kind, replace(spec, create=unexpected_default))
    fit_means = []
    original = StandardScaler.fit

    def observe_scaler(scaler, X, *args, **kwargs):
        fit_means.append(X.mean(axis=0))
        return original(scaler, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", observe_scaler)
    folds = validation_folds(snapshot.features, snapshot.labels, snapshot.groups)
    report = model_validation.cross_validate_model(artifact)
    assert report["status"] == "validated"
    assert report["test_parts_by_fold"] == [sorted(set(snapshot.groups[test])) for _, test in folds]
    assert report["folds"] == 3
    if kind != RESIDUAL_RF_MODEL_KIND:
        np.testing.assert_allclose(
            fit_means, [regression_inputs(snapshot.features[train]).mean(0) for train, _ in folds]
        )
    else:
        assert fit_means == []
    assert 0 <= report["simplex_projection"]["fraction_corrected"] <= 1
    assert set(report["by_angle"]) == {"90", "180"}

    external = replace(
        data,
        groups=("new",) * len(data.labels),
        campaigns=("external",),
        by_part={"new": {"name": "new"}},
        trial_ids=tuple(("external", str(i)) for i in range(len(data.labels))),
    )
    monkeypatch.setattr(model_validation, "read_campaigns", lambda *args, **kwargs: external)
    external_report = model_validation.evaluate_external_model(artifact, ["external"])
    assert external_report["status"] == "validated"
    assert "simplex_projection" in external_report
    assert external_report["campaign_ids"] == ["external"]


def test_new_regressors_training_jobs(data, tmp_path):
    updates = []
    kinds = (RESIDUAL_GPR_MODEL_KIND, RESIDUAL_MLPR_MODEL_KIND)
    results = run_training_jobs(
        data,
        {kind: kind for kind in kinds},
        tmp_path,
        lambda _: None,
        model_progress=updates.append,
    )
    assert len(results) == 2
    for result in results:
        assert result.path is not None, result.error
        assert result.training_seconds is not None
        assert load_model(result.path).feature_version == VERSION
    assert {event.model_kind for event in updates if event.phase == "finished"} == set(kinds)
    assert any("Gemeinsamer Residual-Kernel" in event.message for event in updates)
