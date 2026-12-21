"""Check timing, optimizer progress, BLAS limits and model export."""

import os
from dataclasses import replace

import numpy as np
import pytest
from bibazu_autotune.ml.artifacts import (
    FLIP_CLASSES,
    GP_MODEL_KIND,
    ORDINAL_GP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
    load_model,
)
from bibazu_autotune.ml.features import (
    AXIS_FEATURE_VERSION,
    AXIS_FILL_VERSION,
    AXIS_RESIDUAL_FILL_VERSION,
    AXIS_RESIDUAL_VERSION,
    feature_list,
)
from threadpoolctl import threadpool_info, threadpool_limits

from bibazu_autotune_training.physics_informed_features.dataset import TrainingData
from bibazu_autotune_training.physics_informed_features.training import (
    select_blas_threads,
    train_and_save,
    training_blas_threads,
)
from bibazu_autotune_training.training_jobs import run_paired_training, run_training_jobs
from bibazu_autotune_training.training_registry import CLASSIFIERS


@pytest.fixture
def data():
    features = np.zeros((9, len(feature_list(AXIS_RESIDUAL_VERSION))))
    features[:, 0] = np.tile([1000, 2000, 3000], 3)
    features[:, 1] = 100
    features[:, 2] = 2000
    features[:, -1] = 2000
    return TrainingData(
        features,
        FLIP_CLASSES * 3,
        ("part",) * 9,
        ("campaign",),
        {},
        {"part": {"name": "Bauteil"}},
        AXIS_RESIDUAL_VERSION,
    )


def test_training_blas_budget(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 24, raising=False)
    assert training_blas_threads(GP_MODEL_KIND, 1) == 24
    assert training_blas_threads(ORDINAL_GP_MODEL_KIND, 3) == 8
    assert training_blas_threads(RESIDUAL_GP_MODEL_KIND, 6, 3) == 7
    assert training_blas_threads(RESIDUAL_GP_MODEL_KIND, 6, 1) == 19
    assert training_blas_threads(RANDOM_FOREST_MODEL_KIND, 1) == 1
    monkeypatch.setattr(os, "process_cpu_count", lambda: 8)
    assert training_blas_threads(GP_MODEL_KIND, 3, 2) == 3
    monkeypatch.setattr(os, "process_cpu_count", lambda: 2)
    assert training_blas_threads(GP_MODEL_KIND, 2) == 1


def test_automatic_blas_selection_stays_within_budget():
    messages = []
    assert select_blas_threads(4, 9, messages.append) == 1
    assert select_blas_threads(1, 2000, messages.append) == 1
    assert not messages
    selected = select_blas_threads(4, 1200, messages.append)
    assert selected in (1, 2, 4)
    assert len(messages) == 2
    assert f"{selected} BLAS-Threads" in messages[-1]


def test_automatic_blas_selection_falls_back_to_budget(monkeypatch):
    from scipy import linalg

    def fail(*_args, **_kwargs):
        raise MemoryError

    monkeypatch.setattr(linalg, "cholesky", fail)
    assert select_blas_threads(4, 1200) == 4


def test_training_observes_blas_limit(data, tmp_path, monkeypatch):
    from sklearn.pipeline import Pipeline

    fit = Pipeline.fit
    observed = []

    def record_threads(estimator, X, y):
        observed.extend(p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas")
        return fit(estimator, X, y)

    monkeypatch.setattr(Pipeline, "fit", record_threads)
    artifact = train_and_save(data, "GP", tmp_path, blas_threads=2)
    assert observed and set(observed) == {2}
    assert load_model(artifact).metadata["training_blas_threads"] == 2


def test_parallel_gp_progress_and_export(data, tmp_path):
    updates = []
    kinds = (GP_MODEL_KIND, RESIDUAL_GP_MODEL_KIND)
    results = run_training_jobs(
        data,
        {kind: kind for kind in kinds},
        tmp_path,
        lambda _: None,
        model_progress=updates.append,
    )
    for result in results:
        assert result.path is not None, result.error
        model = load_model(result.path)
        assert model.metadata["training_seconds"] == result.training_seconds > 0
        assert model.metadata["training_blas_threads"] == result.blas_threads
        events = [event for event in updates if event.model_kind == result.model_kind]
        assert events[0].phase == "waiting"
        assert events[-1].phase == "finished"
        assert any(event.phase == "training" and "Optimierung" in event.message for event in events)
        assert any(event.phase == "saving" for event in events)
        assert events[-1].training_seconds == result.training_seconds
        features = (
            data.features if result.model_kind == RESIDUAL_GP_MODEL_KIND else data.features[:, :-1]
        )
        with threadpool_limits(limits=1):
            reference = CLASSIFIERS[result.model_kind].create().fit(features, data.labels)
        np.testing.assert_allclose(
            model.estimator.predict_proba(features),
            reference.predict_proba(features),
            atol=1e-6,
        )


@pytest.mark.parametrize(
    "base_kind,residual_kind,base_version,fill_version",
    [
        (GP_MODEL_KIND, RESIDUAL_GP_MODEL_KIND, AXIS_FEATURE_VERSION, AXIS_FILL_VERSION),
        (
            RANDOM_FOREST_MODEL_KIND,
            RESIDUAL_RF_MODEL_KIND,
            AXIS_RESIDUAL_VERSION,
            AXIS_RESIDUAL_FILL_VERSION,
        ),
    ],
)
def test_paired_training_reports_each_feature_version(
    data, tmp_path, base_kind, residual_kind, base_version, fill_version
):
    fill_count = len(feature_list(AXIS_RESIDUAL_FILL_VERSION)) - data.features.shape[1]
    data = replace(
        data,
        features=np.column_stack(
            (
                data.features[:, :-1],
                np.zeros((len(data.labels), fill_count)),
                data.features[:, -1],
            )
        ),
        feature_version=AXIS_RESIDUAL_FILL_VERSION,
        trial_ids=tuple(("campaign", str(i)) for i in range(len(data.labels))),
    )
    updates = []
    results = run_paired_training(
        data,
        {base_kind: "Basis", residual_kind: "Residual"},
        tmp_path,
        lambda _: None,
        model_progress=updates.append,
    )
    keys = [(result.model_kind, result.feature_version) for result in results]
    assert keys == [
        (base_kind, base_version),
        (residual_kind, AXIS_RESIDUAL_VERSION),
        (base_kind, fill_version),
        (residual_kind, AXIS_RESIDUAL_FILL_VERSION),
    ]
    assert all(result.path is not None and result.training_seconds > 0 for result in results)
    finished = {
        (event.model_kind, event.feature_version) for event in updates if event.phase == "finished"
    }
    assert finished == set(keys)


def test_training_page_timer_stops_at_fit_end(qt_application, monkeypatch):
    from bibazu_autotune_training import training_page
    from bibazu_autotune_training.training_progress import TrainingUpdate

    clock = [100.0]
    monkeypatch.setattr(training_page, "perf_counter", lambda: clock[0])
    page = training_page.TrainingPage(lambda: None, lambda: "")
    try:
        page.start_training_progress(AXIS_RESIDUAL_VERSION, [RESIDUAL_GP_MODEL_KIND], paired=False)
        page.show_training_update(
            TrainingUpdate(
                RESIDUAL_GP_MODEL_KIND,
                AXIS_RESIDUAL_VERSION,
                "training",
                "Optimierung",
                started_at=98.0,
                blas_threads=8,
            )
        )
        assert page.training_table.item(0, 2).text() == "00:00:02.0"
        clock[0] = 110.0
        page.refresh_training_times()
        assert page.training_table.item(0, 2).text() == "00:00:12.0"
        page.show_training_update(
            TrainingUpdate(
                RESIDUAL_GP_MODEL_KIND,
                AXIS_RESIDUAL_VERSION,
                "saving",
                "Modell wird gespeichert",
                started_at=98.0,
                training_seconds=12.0,
                blas_threads=8,
            )
        )
        clock[0] = 115.0
        page.refresh_training_times()
        assert page.training_table.item(0, 2).text() == "00:00:12.0"
        page.show_training_update(
            TrainingUpdate(
                RESIDUAL_GP_MODEL_KIND,
                AXIS_RESIDUAL_VERSION,
                "finished",
                "Modell gespeichert",
                training_seconds=12.0,
                blas_threads=8,
            )
        )
        assert page.training_progress.value() == 1
        assert page.training_table.item(0, 3).text() == "8"
    finally:
        page.training_timer.stop()
        page.close()
