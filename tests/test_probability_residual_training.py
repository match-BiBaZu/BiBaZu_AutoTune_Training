"""Exercise registration, stored settings and validation of probability residuals."""

from dataclasses import replace

import numpy as np
import pytest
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
    load_model,
)
from bibazu_autotune.ml.features import (
    AXIS_GEOMETRY_FILL_VERSION,
    AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
    ML_GEOMETRY_FILL_VERSION,
    SEMI_PI_GEOMETRY_FILL_VERSION,
    feature_indices,
    feature_list,
)
from bibazu_autotune.ml.residual_learning.probability_regression import regression_inputs
from joblib import hash as configuration_hash
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from bibazu_autotune_training import model_validation
from bibazu_autotune_training.physics_informed_features.dataset import TrainingData
from bibazu_autotune_training.physics_informed_features.training import (
    GP_MODEL_KINDS,
    model_factory,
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
    parameters = {"prior_c": 1.15, "prior_b": 800.0}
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


MODEL_CONFIGURATIONS = [
    (kind, version)
    for kind in (GP_MODEL_KIND, DEEP_MLP_MODEL_KIND, RANDOM_FOREST_MODEL_KIND)
    for version in (
        ML_GEOMETRY_FILL_VERSION,
        SEMI_PI_GEOMETRY_FILL_VERSION,
        AXIS_GEOMETRY_FILL_VERSION,
    )
] + [
    (kind, VERSION)
    for kind in sorted(
        PROBABILITY_RESIDUAL_MODEL_KINDS | {RESIDUAL_GP_MODEL_KIND, RESIDUAL_MLP_MODEL_KIND}
    )
]


@pytest.mark.parametrize("kind,version", [
    (kind, version) for kind, version in MODEL_CONFIGURATIONS
    if kind not in (RESIDUAL_GP_MODEL_KIND, RESIDUAL_MLP_MODEL_KIND)
])
def test_final_regular_model_defaults(kind, version):
    model = model_factory(kind, version)()
    if kind in PROBABILITY_RESIDUAL_MODEL_KINDS:
        assert model.prior_parameters() == {"a": 2.0, "b": 2000.0, "c": 1.0, "epsilon": 0.02}
        assert "prior_weight" not in model.get_params()
        assert model.set_params(prior_c=1.2).prior_parameters()["c"] == 1.2
        inner = model._make_regressor()
    else:
        inner = model
    if isinstance(inner, Pipeline):
        assert type(inner[0]) is StandardScaler
        assert inner[0].with_mean and inner[0].with_std
        inner = inner[-1]
    expected = {
        RANDOM_FOREST_MODEL_KIND: (RandomForestClassifier, {
            "n_estimators": 300, "min_samples_leaf": 20, "max_features": 0.5,
            "max_depth": None, "criterion": "gini", "bootstrap": True, "n_jobs": 1,
        }),
        DEEP_MLP_MODEL_KIND: (MLPClassifier, {
            "hidden_layer_sizes": (32, 16), "alpha": 100, "activation": "tanh",
            "solver": "lbfgs", "max_iter": 2000, "max_fun": 15000, "tol": 1e-4,
        }),
        GP_MODEL_KIND: (GaussianProcessClassifier, {"multi_class": "one_vs_rest", "n_jobs": 1}),
        RESIDUAL_RF_MODEL_KIND: (RandomForestRegressor, {
            "n_estimators": 600, "min_samples_leaf": 2, "max_features": 0.25,
            "max_depth": 10, "criterion": "squared_error", "bootstrap": True, "n_jobs": 1,
        }),
        RESIDUAL_MLPR_MODEL_KIND: (MLPRegressor, {
            "hidden_layer_sizes": (64, 32), "alpha": 300, "activation": "tanh",
            "loss": "squared_error",
            "solver": "lbfgs", "max_iter": 2000, "max_fun": 15000, "tol": 1e-4,
        }),
        RESIDUAL_GPR_MODEL_KIND: (GaussianProcessRegressor, {
            "alpha": 5.00000001, "normalize_y": False,
        }),
    }
    expected_class, parameters = expected[kind]
    assert type(inner) is expected_class
    assert inner.random_state == 0
    assert all(inner.get_params()[key] == value for key, value in parameters.items())
    if kind in (GP_MODEL_KIND, RESIDUAL_GPR_MODEL_KIND):
        assert inner.optimizer == "fmin_l_bfgs_b" and inner.n_restarts_optimizer == 0
        assert inner.kernel.k1.constant_value == inner.kernel.k2.length_scale == 1.0
        assert inner.kernel.k1.constant_value_bounds == (0.01, 100)
        assert inner.kernel.k2.length_scale_bounds == (0.01, 100)
    if kind == RESIDUAL_GPR_MODEL_KIND:
        assert model.noise_variance == 5.0 and model.jitter == 1e-8


def _configured_estimator(kind, estimator):
    if kind == GP_MODEL_KIND:
        estimator[0].set_params(with_mean=False)
        estimator[-1].set_params(
            kernel=ConstantKernel(2.7, (0.05, 20)) * RBF(0.65, (0.05, 20)),
            max_iter_predict=37,
            random_state=17,
            warm_start=True,
        )
    elif kind == DEEP_MLP_MODEL_KIND:
        estimator[0].set_params(with_std=False)
        estimator[-1].set_params(alpha=0.7, max_iter=25, random_state=17)
    elif kind == RANDOM_FOREST_MODEL_KIND:
        forest = estimator[-1] if isinstance(estimator, Pipeline) else estimator
        forest.set_params(n_estimators=7, min_samples_leaf=2, random_state=17)
    elif kind == RESIDUAL_GPR_MODEL_KIND:
        estimator.set_params(
            constant_value=2.7,
            length_scale=0.65,
            noise_variance=0.15,
            prior_b=800.0,
            random_state=17,
        )
    elif kind == RESIDUAL_MLPR_MODEL_KIND:
        estimator.set_params(alpha=0.7, max_iter=25, prior_b=800.0, random_state=17)
    elif kind == RESIDUAL_RF_MODEL_KIND:
        estimator.set_params(n_estimators=7, min_samples_leaf=2, prior_b=800.0, random_state=17)
    elif kind == RESIDUAL_MLP_MODEL_KIND:
        estimator.set_params(alpha=0.07, prior_weight=0.6, max_iter=25, random_state=17)
    return estimator


@pytest.mark.parametrize("kind,version", MODEL_CONFIGURATIONS)
def test_cv_refits_all_configurations_from_saved_settings(
    kind, version, data, tmp_path, monkeypatch
):
    assert len(MODEL_CONFIGURATIONS) == 14
    dataset = replace(
        data,
        features=data.features[:, feature_indices(VERSION, version)],
        feature_version=version,
    )
    spec = CLASSIFIERS[kind]
    classifier_type = type(spec.create())

    def create(**kwargs):
        return _configured_estimator(kind, spec.create(**kwargs))

    monkeypatch.setitem(CLASSIFIERS, kind, replace(spec, create=create))
    if kind in PROBABILITY_RESIDUAL_MODEL_KINDS:
        original_make = classifier_type._make_regressor

        def custom_inner(self):
            regressor = original_make(self)
            if isinstance(regressor, Pipeline):
                regressor[0].set_params(with_mean=False)
                if kind == RESIDUAL_GPR_MODEL_KIND:
                    regressor[-1].set_params(copy_X_train=False)
                else:
                    regressor[-1].set_params(warm_start=True)
            else:
                regressor.set_params(min_samples_split=4, max_samples=0.8)
            return regressor

        monkeypatch.setattr(classifier_type, "_make_regressor", custom_inner)

    with threadpool_limits(limits=1):
        artifact = train_and_save(dataset, "Synthetic", tmp_path, model_kind=kind, blas_threads=1)
    saved = load_model(artifact).estimator
    expected_hash = configuration_hash(clone(saved))
    if kind in PROBABILITY_RESIDUAL_MODEL_KINDS:
        inner = getattr(saved, saved._regressor_attribute)
        expected_inner_hash = configuration_hash(clone(inner))

    def unexpected_factory(**kwargs):
        pytest.fail("Kreuzvalidierung muss den gespeicherten Schätzer verwenden.")

    monkeypatch.setitem(CLASSIFIERS, kind, replace(spec, create=unexpected_factory))
    if kind in PROBABILITY_RESIDUAL_MODEL_KINDS:
        monkeypatch.setattr(classifier_type, "_make_regressor", lambda self: unexpected_factory())
    observed = []
    original_validate = model_validation.validate_on_parts

    def observe(*args, create_model, **kwargs):
        def checked_factory():
            candidate = create_model()
            assert configuration_hash(clone(candidate)) == expected_hash
            assert not hasattr(candidate, "classes_")
            assert not hasattr(candidate, "n_features_in_")
            if kind in PROBABILITY_RESIDUAL_MODEL_KINDS:
                refit = candidate._refit_regressor_template
                assert configuration_hash(clone(refit)) == expected_inner_hash
                assert not hasattr(refit, "n_features_in_")
                if isinstance(refit, Pipeline):
                    assert not hasattr(refit[0], "mean_")
                    assert not hasattr(refit[-1], "kernel_")
                    assert not hasattr(refit[-1], "coefs_")
            elif isinstance(candidate, Pipeline):
                assert not hasattr(candidate[0], "mean_")
                assert not hasattr(candidate[-1], "kernel_")
                assert not hasattr(candidate[-1], "base_estimator_")
                assert not hasattr(candidate[-1], "coefs_")
            if kind == GP_MODEL_KIND:
                np.testing.assert_array_equal(candidate[-1].kernel.theta, saved[-1].kernel.theta)
                assert not hasattr(candidate[-1], "base_estimator_")
            observed.append(candidate)
            return candidate

        return original_validate(*args, create_model=checked_factory, **kwargs)

    monkeypatch.setattr(model_validation, "validate_on_parts", observe)
    with threadpool_limits(limits=1):
        report = model_validation.cross_validate_model(artifact)
    assert report["status"] == "validated"
    assert report["folds"] == len(observed) == 3
    assert len({id(model) for model in observed}) == 3
    if kind in PROBABILITY_RESIDUAL_MODEL_KINDS:
        assert all(
            configuration_hash(clone(getattr(model, model._regressor_attribute)))
            == expected_inner_hash
            for model in observed
        )


def test_gp_reference_cache_includes_hyperparameters(data, tmp_path, monkeypatch):
    direct = replace(
        data,
        features=data.features[:, feature_indices(VERSION, AXIS_GEOMETRY_FILL_VERSION)],
        feature_version=AXIS_GEOMETRY_FILL_VERSION,
    )
    spec = CLASSIFIERS[GP_MODEL_KIND]
    with monkeypatch.context() as settings:
        settings.setitem(
            CLASSIFIERS,
            GP_MODEL_KIND,
            replace(spec, create=lambda: _configured_estimator(GP_MODEL_KIND, spec.create())),
        )
        custom = train_and_save(
            direct, "Custom GP", tmp_path, model_kind=GP_MODEL_KIND, blas_threads=1
        )
    residual = train_and_save(
        data, "Probit GP", tmp_path, model_kind=RESIDUAL_GP_MODEL_KIND, blas_threads=1
    )
    cache = {}
    model_validation.cross_validate_model(custom, gp_cache=cache)
    assert len(cache) == 1
    reference_settings = []
    original_validate = model_validation.validate_on_parts

    def observe(*args, create_model, **kwargs):
        model = create_model()
        if isinstance(model, Pipeline):
            reference_settings.append(model[-1].max_iter_predict)
        return original_validate(*args, create_model=create_model, **kwargs)

    monkeypatch.setattr(model_validation, "validate_on_parts", observe)
    report = model_validation.cross_validate_model(residual, references=True, gp_cache=cache)
    assert reference_settings == [spec.create()[-1].max_iter_predict]
    assert len(cache) == 2
    reference_settings.clear()
    repeated = model_validation.cross_validate_model(residual, references=True, gp_cache=cache)
    assert reference_settings == []
    assert repeated["comparators"][GP_MODEL_KIND] == report["comparators"][GP_MODEL_KIND]
