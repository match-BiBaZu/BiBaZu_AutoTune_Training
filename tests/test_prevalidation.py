import numpy as np
from bibazu_autotune.ml.artifacts import FlipModel
from bibazu_autotune.ml.features import FeatureContext, feature_list
from bibazu_autotune.ml.search import GridRange, grid_features, score_grid
from sklearn.preprocessing import StandardScaler

from bibazu_autotune_training.physics_informed_features.training import validation_folds
from bibazu_autotune_training.prevalidation import MODELS, fresh_estimator, tasks
from bibazu_autotune_training.prevalidation_data import CLASSES, VERSION
from bibazu_autotune_training.prevalidation_metrics import (
    FLIP,
    evaluate_recommendations,
    evaluate_task,
    metrics,
    rank_restricted,
)
from bibazu_autotune_training.prevalidation_report import prediction_rows, recommendation_rows


def test_lowo_and_group_kfold_with_independent_scalers():
    groups = np.repeat([f"part-{i}" for i in range(10)], 6)
    labels = np.tile(CLASSES, 20)
    features = np.arange(60 * 20, dtype=float).reshape(60, 20)
    folds = validation_folds(features, labels, groups, lowo=True)
    assert len(folds) == 10
    assert len(validation_folds(features, labels, groups)) == 5
    coverage = np.zeros(len(labels))
    for train, test in folds:
        assert len(set(groups[train])) == 9
        assert len(set(groups[test])) == 1
        assert not set(groups[train]) & set(groups[test])
        coverage[test] += 1
        model = fresh_estimator("Pure_ML_MLPC", 2)
        assert not hasattr(model[0], "mean_")
        model.fit(features[train], labels[train])
        assert isinstance(model[0], StandardScaler)
        np.testing.assert_array_equal(model[0].mean_, features[train].mean(axis=0))
        assert model[-1].random_state == 2
    assert np.all(coverage == 1)
    assert len(MODELS) == 12
    assert len(tasks()) == 292
    assert sum(t["fold"] is not None for t in tasks()) == 280


def test_metrics_and_workpiece_aggregation():
    labels = np.array([CLASSES[FLIP], CLASSES[1], CLASSES[2], CLASSES[2]])
    p = np.eye(3)[[FLIP, 1, 0, 0]]
    distance = np.array([0, 0.1, 0, 0.2])
    report = metrics(labels, p, distance)
    assert report["accuracy"] == 0.5
    assert report["brier_flipped"] == 0.5
    assert report["brier_multiclass"] == 1
    assert report["projection_fraction"] == 0.5
    assert report["true_probability_zero"] == 0.5
    data = {
        "labels": labels,
        "features": np.zeros((4, 30)),
        "groups": np.array(["a", "b", "b", "b"]),
        "tasks": np.array(["a", "b", "b", "b"]),
        "trial_ids": np.array([["a", "1"], ["b", "2"], ["b", "3"], ["b", "4"]]),
    }
    rows = prediction_rows(data, p, distance, {"model": "m", "seed": 0})
    macro = next(r for r in rows if r["scope"] == "workpiece_mean")
    assert np.isclose(macro["brier_flipped"], 1 / 3)


def test_restricted_ranking_and_regret():
    pressures = [1000, 2000, 3000, 4000, 5000]
    durations = [20, 40, 60]
    flip = np.linspace(0.1, 0.9, 15)
    p = np.column_stack((flip, 1 - flip, np.zeros(15)))
    measured = np.ones(15, dtype=bool)
    measured[14] = False
    indices, scores = rank_restricted(pressures, durations, p, measured)
    assert len(indices) == 3 and all(measured[i] for i in indices)
    assert indices[0] == max(np.flatnonzero(measured), key=lambda i: scores[i])
    features = np.zeros((15, 30))
    features[:, :2] = [(p, t) for t in durations for p in pressures]
    counts = np.zeros((15, 3), dtype=int)
    counts[measured, 1] = 5
    counts[indices[0]] = [4, 1, 0]
    counts[indices[1]] = [5, 0, 0]
    rows, summary = evaluate_recommendations(indices, features, p, counts, scores)
    assert rows[0]["pressure_mbar"] == features[indices[0], 0]
    assert np.isclose(summary["top1_regret"], 0.2)
    assert summary["top3_regret"] == 0
    counts[indices[0]] = [5, 0, 0]
    new_indices, _ = rank_restricted(pressures, durations, p, counts.sum(axis=1) > 0)
    assert new_indices == indices
    _, changed = evaluate_recommendations(new_indices, features, p, counts, scores)
    assert changed["top1_regret"] == 0
    aggregates = recommendation_rows(
        [
            {"part": "a", "task": "1", "angle": 90, **summary},
            {"part": "b", "task": "2", "angle": 180, "status": "no_recommendation"},
        ],
        {"model": "m", "seed": 0},
    )
    assert aggregates[0]["failed_tasks"] == 1
    assert aggregates[0]["tasks"] == 2


def test_grid_ranking_matches_production_and_exports(tmp_path):
    from bibazu_autotune.analytical_model import ModelConfiguration

    context = FeatureContext(
        ModelConfiguration(),
        0.02,
        1e-5,
        0.005,
        0.01,
        0.0001,
        90,
        12,
        100,
        0,
        material_fill=lambda: (0.5,) * 8,
        rotation_axis="y",
        geometry=(20, 20, 30, 20),
    )
    pressures = GridRange(1000, 3000, 1000)
    durations = GridRange(20, 60, 20)
    matrix, _, _ = grid_features(
        context, VERSION, pressures.values("pressure_mbar"), durations.values("pulse_duration_ms")
    )
    estimator = fresh_estimator("Residual_PI_RFR", 0).set_params(n_estimators=5)
    estimator.fit(matrix, np.tile(CLASSES, 3))
    model = FlipModel(
        estimator,
        {"feature_version": VERSION, "classes": list(CLASSES)},
        np.column_stack((matrix.min(axis=0), matrix.max(axis=0))),
    )
    production = score_grid(model, context, pressures, durations, include_reference=True)
    counts = np.tile([2, 1, 2], (len(matrix), 1))
    grid = {
        "features": matrix,
        "plot_features": matrix,
        "counts": counts,
        "measured": counts.sum(axis=1) > 0,
        "pressures": list(pressures.values("pressure_mbar")),
        "durations": list(durations.values("pulse_duration_ms")),
    }
    path = tmp_path / "grid.npz"
    recs, _ = evaluate_task(estimator, grid, tuple(range(len(feature_list(VERSION)))), path)
    assert (recs[0]["pressure_mbar"], recs[0]["pulse_duration_ms"]) == (
        production[0].pressure_mbar,
        production[0].pulse_duration_ms,
    )
    assert np.isclose(recs[0]["score"], production[0].selection_score)
    with np.load(path) as saved:
        np.testing.assert_allclose(saved["prior"] + saved["residual"], saved["raw"])
        np.testing.assert_allclose(saved["probabilities"], model.probabilities(matrix))
        np.testing.assert_allclose(saved["plot_probabilities"], saved["probabilities"])


def test_separate_lowo_report_and_gui_selector(qt_application, tmp_path, monkeypatch):
    from bibazu_autotune.ml.artifacts import DEEP_MLP_MODEL_KIND, read_metadata
    from bibazu_autotune.ml.features import ML_GEOMETRY_FILL_VERSION

    from bibazu_autotune_training import validation_page
    from bibazu_autotune_training.model_validation import cross_validate_model
    from bibazu_autotune_training.physics_informed_features.dataset import TrainingData
    from bibazu_autotune_training.physics_informed_features.training import train_and_save

    version = ML_GEOMETRY_FILL_VERSION
    groups = tuple(f"part-{i}" for i in range(10) for _ in range(3))
    features = np.random.default_rng(42).normal(size=(30, len(feature_list(version))))
    data = TrainingData(
        features,
        CLASSES * 10,
        groups,
        ("campaign",),
        {},
        {part: {"name": part} for part in set(groups)},
        version,
        tuple(("campaign", str(i)) for i in range(30)),
    )
    path = train_and_save(data, "Synthetic", tmp_path, model_kind=DEEP_MLP_MODEL_KIND)
    conventional = cross_validate_model(path)
    lowo = cross_validate_model(path, lowo=True)
    metadata = read_metadata(path)
    assert conventional["folds"] == metadata["validation"]["folds"] == 5
    assert lowo["folds"] == metadata["lowo_validation"]["folds"] == 10
    assert len({part[0] for part in lowo["test_parts_by_fold"]}) == 10
    monkeypatch.setattr(validation_page, "model_directory", lambda: tmp_path)
    page = validation_page.ValidationPage(lambda: tmp_path)
    try:
        assert page.validation_method.count() == 2
        page.validation_method.setCurrentIndex(1)
        assert page.validation_method.currentData() is True
    finally:
        page.close()
