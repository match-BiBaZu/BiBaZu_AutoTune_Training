"""Exercise stored campaigns, whole-workpiece validation and AutoTune inference."""

import json
from copy import deepcopy
from dataclasses import asdict, replace
from uuid import uuid4

import numpy as np
import pytest
import trimesh
from bibazu_autotune.analytical_model import AnalyticalModel, ModelConfiguration
from bibazu_autotune.candidate_transfer import candidate_setup_offset, candidate_setup_parameters
from bibazu_autotune.geometry import analyze_stl
from bibazu_autotune.ml.artifacts import (
    DATA_DRIVEN_FEATURES,
    DEEP_MLP_MODEL_KIND,
    FLIP_CLASSES,
    FLIP_MODEL_LABELS,
    FOUR_LAYER_MLP_MODEL_KIND,
    GP_MODEL_KIND,
    ORDINAL_GP_MODEL_KIND,
    ORDINAL_MLP_MODEL_KIND,
    PHYSICS_INFORMED_FEATURES,
    PHYSICS_INFORMED_FEATURES_LABEL,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_GPR_MODEL_KIND,
    RESIDUAL_LEARNING_LABEL,
    RESIDUAL_MLP_MODEL_KIND,
    RESIDUAL_MLPR_MODEL_KIND,
    RESIDUAL_MODEL_KINDS,
    RESIDUAL_RF_MODEL_KIND,
    SEMI_PI_FEATURES,
    TRAINING_SNAPSHOT_FILENAME,
    load_model,
    read_metadata,
    save_model,
)
from bibazu_autotune.ml.features import (
    AXIS_FEATURE_VERSION,
    AXIS_FILL_VERSION,
    AXIS_GEOMETRY_FEATURE_VERSION,
    AXIS_GEOMETRY_FILL_VERSION,
    AXIS_GEOMETRY_NO_ANALYTICAL_PRESSURE_VERSION,
    AXIS_NO_ANALYTICAL_PRESSURE_VERSION,
    AXIS_RELATIVE_FEATURE_VERSION,
    AXIS_RELATIVE_FILL_VERSION,
    AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
    AXIS_RESIDUAL_GEOMETRY_VERSION,
    AXIS_RESIDUAL_RELATIVE_FILL_VERSION,
    AXIS_RESIDUAL_RELATIVE_VERSION,
    AXIS_RESIDUAL_VERSION,
    FEATURE_VERSION,
    FEATURES,
    FIXED_SETUP_METHOD,
    LEGACY_FIXED_SETUP_METHOD,
    ML_GEOMETRY_FILL_VERSION,
    RESIDUAL_VERSION,
    SEMI_PI_GEOMETRY_FILL_VERSION,
    FeatureContext,
    context_from_snapshot,
    feature_indices,
    feature_list,
    model_coefficients,
    relative_pressure_values,
)
from bibazu_autotune.ml.grid_heatmap import point_summary
from bibazu_autotune.ml.offset_coverage import OFFSET_TRAINING_SETUPS
from bibazu_autotune.ml.recommendation import RecommendationDialog
from bibazu_autotune.ml.search import GridRange, score_grid
from bibazu_autotune.trial_context import manual_context
from PyQt6.QtWidgets import QLabel
from skops.io import dump
from test_experiments import plan_assets as plan_assets
from test_experiments_gui import training_window as training_window
from threadpoolctl import threadpool_limits

from bibazu_autotune_training import model_validation
from bibazu_autotune_training.model_validation import cross_validate_model, evaluate_external_model
from bibazu_autotune_training.models import SweepRange
from bibazu_autotune_training.physics_informed_features import ClassifierSpec
from bibazu_autotune_training.physics_informed_features.archived_geometry import campaign_setup
from bibazu_autotune_training.physics_informed_features.dataset import read_campaigns
from bibazu_autotune_training.physics_informed_features.gaussian_process import (
    MAX_GP_TRIALS,
    create_gp,
    create_ordinal_gp,
)
from bibazu_autotune_training.physics_informed_features.neural_network import (
    create_deep_mlp,
    create_four_layer_mlp,
    create_ordinal_mlp,
)
from bibazu_autotune_training.physics_informed_features.training import (
    train_and_save,
    validation_folds,
)
from bibazu_autotune_training.storage import CampaignStore
from bibazu_autotune_training.training_jobs import run_training_jobs
from bibazu_autotune_training.training_registry import CLASSIFIERS


def campaign_for_part(
    tmp_path,
    plan,
    index,
    metadata=None,
    *,
    outcomes=FLIP_CLASSES,
    pressure=None,
    config=None,
    mesh_geometry=None,
):
    mesh = tmp_path / f"part-{index}.stl"
    if mesh_geometry is None:
        mesh_geometry = trimesh.creation.box(extents=[35 + 5 * index, 30, 20])
    mesh_geometry.export(mesh)
    analysis = analyze_stl(mesh, density=1200)
    digest = analysis.sha256
    config = config or ModelConfiguration()
    context = {**plan.context, "mesh_sha256": digest, "part_name": f"Part {index}"}
    candidate = next(
        candidate
        for candidate in AnalyticalModel().evaluate(
            analysis, context, plan.parameters, config, setup_only=True
        )
        if candidate.mount.array_index == plan.array_index and candidate.status == "ready"
    )
    parameters = deepcopy(plan.parameters)
    array = parameters["arrays"][plan.array_index - 1]
    array["offset_mm"] = candidate_setup_offset(candidate)
    array["nozzles_enabled"] = [i in candidate.impact.active_nozzles for i in range(1, 7)]
    snapshot = {
        "mesh_sha256": digest,
        "import_unit": "mm",
        "configuration": asdict(config),
        "material": asdict(analysis.material),
        "candidate": asdict(candidate),
    }
    plan = replace(
        plan,
        context=context,
        parameters=parameters,
        snapshot=snapshot,
        pressure=pressure or SweepRange(1000, 3000, 1000),
        pulse=SweepRange(100, 100, 10),
    )
    store = CampaignStore.create(
        tmp_path / "campaigns", plan, assets={"mesh": mesh}, metadata=metadata
    )
    for point, label in zip(plan.points(), outcomes, strict=True):
        save_example(store, point, label)
    return store


def reconstructed_context(store, page):
    setup = campaign_setup(store, page.current_coefficients())
    return setup.feature_context(store.plan.parameters)


def test_distance_weighting_method_is_preserved_in_ml_models(plan_assets, tmp_path):
    plan, _ = plan_assets
    stores = []
    for index, length in enumerate((30, 35)):
        geometry = trimesh.creation.extrude_triangulation(
            [[0, 0], [20, 10], [0, 20]], [[0, 1, 2]], length
        )
        geometry.apply_transform(np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]))
        stores.append(campaign_for_part(tmp_path, plan, index, mesh_geometry=geometry))
    source, target = stores
    coefficients = model_coefficients(ModelConfiguration())
    data = read_campaigns([source.directory], coefficients=coefficients)
    legacy = read_campaigns(
        [source.directory],
        coefficients={**coefficients, "cylinder_distance_loss_factor": 2.0},
        setup_method=LEGACY_FIXED_SETUP_METHOD,
    )
    assert data.trial_ids == legacy.trial_ids
    area_column = next(i for i, (name, _) in enumerate(FEATURES) if name == "area_eff_m2")
    assert np.all(data.features[:, area_column] < legacy.features[:, area_column])
    assert np.all(data.features[:, 2] > legacy.features[:, 2])
    live = campaign_setup(source, coefficients).feature_context(source.plan.parameters)
    for dataset, method in ((data, FIXED_SETUP_METHOD), (legacy, LEGACY_FIXED_SETUP_METHOD)):
        artifact = train_and_save(dataset, method, tmp_path / "models")
        model = load_model(artifact)
        assert model.metadata["analytical_training"]["method"] == method
        point = score_grid(model, live, GridRange(1000, 1000, 1), GridRange(100, 100, 1))[0]
        assert point.analytical_mbar == pytest.approx(dataset.features[0, 2])
        report = evaluate_external_model(artifact, [target.directory])
        assert report["analytical_training"] == dataset.analytical_training


@pytest.mark.parametrize(
    "old_version,new_version,new_residual_version",
    [
        (AXIS_FEATURE_VERSION, AXIS_RELATIVE_FEATURE_VERSION, AXIS_RESIDUAL_RELATIVE_VERSION),
        (AXIS_FILL_VERSION, AXIS_RELATIVE_FILL_VERSION, AXIS_RESIDUAL_RELATIVE_FILL_VERSION),
    ],
)
def test_shared_relative_pressure_features_match_recommendation(
    plan_assets, tmp_path, old_version, new_version, new_residual_version
):
    plan, _ = plan_assets
    source = campaign_for_part(tmp_path, plan, 0)
    coefficients = model_coefficients(ModelConfiguration())
    paths = [source.directory]
    old = read_campaigns(paths, old_version, coefficients=coefficients)
    base = read_campaigns(paths, new_version, coefficients=coefficients)
    residual = read_campaigns(paths, new_residual_version, coefficients=coefficients)
    assert base.trial_ids == residual.trial_ids == old.trial_ids
    np.testing.assert_array_equal(base.features[:, :-2], old.features)
    np.testing.assert_array_equal(base.features, residual.features[:, :-1])
    expected = [relative_pressure_values(row[0], row[-1]) for row in residual.features]
    np.testing.assert_allclose(base.features[:, -2:], expected)

    context = campaign_setup(source, coefficients).feature_context(source.plan.parameters)

    class Probe:
        classes = FLIP_CLASSES
        metadata = {}

        def __init__(self, dataset):
            self.feature_version = dataset.feature_version
            self.feature_bounds = np.column_stack(
                (dataset.features.min(0), dataset.features.max(0))
            )
            self.rows = []

        def probabilities(self, X):
            self.rows.extend(X)
            return np.full((len(X), 3), 1 / 3)

    for data in (base, residual):
        probe = Probe(data)
        pressure, duration = map(int, data.features[0, :2])
        points = score_grid(
            probe, context, GridRange(pressure, pressure, 1), GridRange(duration, duration, 1)
        )
        np.testing.assert_allclose(probe.rows[0], data.features[0])
        assert points[0].reference_sps_mbar == pytest.approx(residual.features[0, -1])


@pytest.mark.parametrize(
    "old_version,new_version,new_residual_version",
    [
        (
            AXIS_RELATIVE_FEATURE_VERSION,
            AXIS_GEOMETRY_FEATURE_VERSION,
            AXIS_RESIDUAL_GEOMETRY_VERSION,
        ),
        (
            AXIS_RELATIVE_FILL_VERSION,
            AXIS_GEOMETRY_FILL_VERSION,
            AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
        ),
    ],
)
def test_geometry_features_match_training_and_prediction(
    plan_assets, tmp_path, old_version, new_version, new_residual_version
):
    plan, _ = plan_assets
    upright = campaign_for_part(tmp_path, plan, 0)
    rotated = campaign_for_part(
        tmp_path,
        replace(
            plan,
            context=manual_context(
                "part",
                plan.context["mesh_sha256"],
                [0, 2**-0.5, 0, 2**-0.5],
                [0, 1, 0, 0],
                rotation_axis="y",
                signed_angle_deg=90,
            ),
        ),
        1,
    )
    coefficients = model_coefficients(ModelConfiguration())
    paths = [upright.directory, rotated.directory]
    old = read_campaigns(paths, old_version, coefficients=coefficients)
    base = read_campaigns(paths, new_version, coefficients=coefficients)
    residual = read_campaigns(paths, new_residual_version, coefficients=coefficients)
    assert base.trial_ids == residual.trial_ids == old.trial_ids
    np.testing.assert_array_equal(base.features[:, :-4], old.features)
    np.testing.assert_array_equal(base.features, residual.features[:, :-1])
    expected = [(35, 30, 20, 30)] * 3 + [(20, 30, 40, 30)] * 3
    np.testing.assert_allclose(base.features[:, -4:], expected, atol=1e-6)
    archived = read_campaigns(paths, new_version)
    assert archived.trial_ids == base.trial_ids
    np.testing.assert_allclose(archived.features[:, -4:], expected, atol=1e-6)

    artifact = train_and_save(
        residual, "Geometrie", tmp_path / "models", model_kind=RANDOM_FOREST_MODEL_KIND
    )
    model = load_model(artifact)
    assert model.feature_version == new_version
    # The 21-column schema collides with an old residual schema's width.
    # Both geometry and relative-pressure inputs must reach the forest intact.
    assert len(model.estimator.feature_importances_) == base.features.shape[1]
    for store, index in ((upright, 0), (rotated, 3)):
        context = campaign_setup(store, coefficients).feature_context(store.plan.parameters)
        pressure, duration = map(int, base.features[index, :2])
        points = score_grid(
            model, context, GridRange(pressure, pressure, 1), GridRange(duration, duration, 1)
        )
        np.testing.assert_allclose(
            [points[0].probabilities[label] for label in FLIP_CLASSES],
            model.probabilities(base.features[index : index + 1])[0],
        )


def test_training_and_prediction_use_rotation_axis(plan_assets, tmp_path):
    plan, _ = plan_assets
    y = campaign_for_part(tmp_path, plan, 0)
    parameters = deepcopy(plan.parameters)
    parameters["arrays"][0].update(enabled=True, nozzles_enabled=[True, False, False] * 2)
    parameters["arrays"][1]["enabled"] = False
    context = manual_context(
        "part",
        plan.context["mesh_sha256"],
        [0, 0, 0, 1],
        [0, 0, 2**-0.5, 2**-0.5],
        rotation_axis="z",
        signed_angle_deg=90,
    )
    z = campaign_for_part(
        tmp_path, replace(plan, context=context, parameters=parameters, array_index=1), 1
    )
    paths = [y.directory, z.directory]
    coefficients = model_coefficients(ModelConfiguration())
    data = read_campaigns(paths, coefficients=coefficients)
    assert data.feature_version == AXIS_FEATURE_VERSION
    expected = [(0, 1, 0)] * 3 + [(0, 0, 1)] * 3
    np.testing.assert_array_equal(data.features[:, -3:], expected)
    archived = read_campaigns(paths)
    np.testing.assert_array_equal(archived.features[:, -3:], expected)

    artifact = train_and_save(data, "Kippachsen", tmp_path / "models")
    model = load_model(artifact)
    assert model.feature_version == AXIS_FEATURE_VERSION
    for store, expected_axis in ((y, (0, 1, 0)), (z, (0, 0, 1))):
        live = campaign_setup(store, coefficients).feature_context(store.plan.parameters)
        assert live.axis_values() == expected_axis
        points = score_grid(model, live, GridRange(1000, 1000, 1), GridRange(100, 100, 1))
        row = next(
            i
            for i, key in enumerate(data.trial_ids)
            if key[0] == store.campaign_id and tuple(data.features[i, :2]) == (1000, 100)
        )
        np.testing.assert_allclose(
            [points[0].probabilities[label] for label in FLIP_CLASSES],
            model.probabilities(data.features[row : row + 1])[0],
        )

    # Older snapshots can retain the turn in the pose context alone.
    path = y.directory / "campaign.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    snapshot = manifest["plan"]["snapshot"]
    del snapshot["configuration"]
    del snapshot["candidate"]["turn"], snapshot["candidate"]["mount"]
    del snapshot["candidate"]["mechanics"]["edge_m"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    legacy = read_campaigns([y.directory], AXIS_NO_ANALYTICAL_PRESSURE_VERSION)
    np.testing.assert_array_equal(legacy.features[:, -3:], [(0, 1, 0)] * 3)


def test_recompute_uses_actual_setup_and_current_coefficients(
    training_window, plan_assets, tmp_path
):
    window, wait, _ = training_window
    plan, _ = plan_assets
    store = campaign_for_part(tmp_path, plan, 0)
    path = store.directory / "campaign.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    # Stale calculated values must never influence the reconstructed features.
    snapshot = manifest["plan"]["snapshot"]
    snapshot["material"]["mass_kg"] = 1.0
    snapshot["candidate"]["mechanics"]["inertia_axis_kg_m2"] = 1.0
    snapshot["candidate"]["impact"]["area_eff_m2"] = 1.0
    path.write_text(json.dumps(manifest), encoding="utf-8")
    original = path.read_bytes()

    page = window.training
    coefficients = page.current_coefficients()
    baseline = read_campaigns([store.directory], coefficients=coefficients)
    assert len(baseline.labels) == 3
    updated = read_campaigns(
        [store.directory], coefficients={**coefficients, "drag_coefficient": 2.0}
    )
    assert np.all(updated.features[:, 2] < baseline.features[:, 2])
    columns = {name: index for index, (name, _) in enumerate(FEATURES)}
    for name in (
        "mass_kg",
        "inertia_axis_kg_m2",
        "offset_mm",
        "lever_arm_m",
        "area_eff_m2",
        "pressure_mbar",
        "pulse_duration_ms",
    ):
        np.testing.assert_array_equal(
            updated.features[:, columns[name]], baseline.features[:, columns[name]]
        )
    assert updated.trial_ids == baseline.trial_ids
    assert updated.labels == baseline.labels
    assert path.read_bytes() == original

    window.settings.model_panel.density.setText("2400")
    assert not hasattr(page, "override_density")
    page.add_campaigns([store.directory])
    page.inspect_button.click()
    wait(lambda: page.worker is None)
    shared = read_campaigns(
        [store.directory], AXIS_GEOMETRY_FILL_VERSION, coefficients=coefficients
    )
    np.testing.assert_array_equal(page.dataset.features, shared.features)
    columns = feature_indices(page.dataset.feature_version, baseline.feature_version)
    np.testing.assert_array_equal(page.dataset.features[:, columns], baseline.features)
    page.train_button.click()
    wait(lambda: page.worker is None)
    metadata = read_metadata(window.validation.selected_models()[0])
    assert "density_override" not in metadata["analytical_training"]
    assert metadata["training_material_densities"][0]["archived_kg_m3"] == 1200
    assert metadata["training_material_densities"][0]["used_kg_m3"] == 1200
    assert path.read_bytes() == original

    del manifest["plan"]["snapshot"]["candidate"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    independent = read_campaigns([store.directory], coefficients=coefficients)
    np.testing.assert_array_equal(independent.features, baseline.features)

    asset = next(item for item in store.manifest["assets"] if item["kind"] == "mesh")
    (store.directory / asset["path"]).write_bytes(b"corrupt mesh")
    incomplete = read_campaigns([store.directory], coefficients=coefficients)
    assert not incomplete.labels
    assert {trial for _, trial, _ in incomplete.geometry_exclusions} == {
        trial for _, trial in baseline.trial_ids
    }


def save_example(store, point, label, *, confirmed=True, reviewed=False, excluded=False):
    parameters = store.plan.parameters_at(point)
    trial_id = uuid4().hex
    store.save_trial(
        {
            "trial_id": trial_id,
            "created_utc": "2026-11-25T12:00:00Z",
            "requested_parameters": parameters,
            "readback_parameters": parameters if confirmed else {},
            "status": "failed" if reviewed else "completed",
            "evaluation": {
                "quality": "review_required" if reviewed else "valid",
                "label": None if reviewed else label,
                "rotation_deg": None,
                "max_rotation_deg": None,
                **(
                    {"max_angular_velocity_deg_s": 500.0, "mean_angular_velocity_deg_s": 400.0}
                    if store.plan.measure_angular_velocity and not reviewed
                    else {}
                ),
            },
        }
    )
    if reviewed or excluded:
        store.annotate(trial_id, label, excluded, "Im Prüfvideo beurteilt")


def test_export_offset_coverage_from_the_campaigns_used_in_training(plan_assets, tmp_path):
    plan, _ = plan_assets
    mesh = tmp_path / "standing.stl"
    trimesh.creation.box(extents=[20, 20, 30]).export(mesh)
    analysis = analyze_stl(mesh, density=1200)
    context = manual_context(
        "Quader",
        analysis.sha256,
        [0, 0, 0, 1],
        [0, -(2**-0.5), 0, 2**-0.5],
        rotation_axis="y",
        signed_angle_deg=-90,
    )
    campaign_paths = []
    for fraction in (0.1, 0, 0.05):
        config = ModelConfiguration(distance_m=0.0174, offset_inset_fraction=fraction)
        candidate = AnalyticalModel().evaluate(analysis, context, plan.parameters, config)[0]
        parameters = candidate_setup_parameters(plan.parameters, candidate)
        campaign = replace(
            plan,
            context=context,
            parameters=parameters,
            pulse=SweepRange(100, 100, 10),
            repetitions=1,
            snapshot={
                "mesh_sha256": analysis.sha256,
                "import_unit": "mm",
                "configuration": asdict(config),
                "material": asdict(analysis.material),
                "candidate": asdict(candidate),
            },
        )
        store = CampaignStore.create(tmp_path / "campaigns", campaign, assets={"mesh": mesh})
        for point, label in zip(campaign.points(), ("not_flipped", "flipped"), strict=True):
            save_example(store, point, label, excluded=fraction == 0.05)
        campaign_paths.append(store.directory)

    data = read_campaigns(campaign_paths)
    offset_column = [name for name, _ in FEATURES].index("offset_mm")
    assert data.features[:, offset_column].tolist() == [5.6, 5.6, 4.5, 4.5]
    artifact = train_and_save(data, "Offsetvergleich", tmp_path / "models")
    setups = read_metadata(artifact)[OFFSET_TRAINING_SETUPS]
    assert [setup["inset_fraction"] for setup in setups] == [0.1, 0]
    assert [setup["offset_mm"] for setup in setups] == [5.6, 4.5]
    assert all(setup["standing_20x20"] and setup["signed_angle_deg"] == -90 for setup in setups)


def test_train_four_parts_and_use_the_model_on_another_geometry(plan_assets, tmp_path):
    plan, _ = plan_assets
    stores = [
        campaign_for_part(tmp_path, replace(plan, measure_angular_velocity=index == 1), index)
        for index in range(3)
    ]
    stores.append(
        campaign_for_part(tmp_path, plan, 3, outcomes=("not_flipped", "flipped", "flipped"))
    )
    paths = [store.directory for store in stores]
    data = read_campaigns(paths + paths[:1], FEATURE_VERSION)
    assert data.counts == {"not_flipped": 4, "flipped": 5, "overflipped": 3}
    assert len(data.groups) == 12 and len(data.campaigns) == 4
    groups = np.asarray(data.groups)
    folds = validation_folds(data.features, np.asarray(data.labels), groups)
    assert len(folds) == 4
    for train, test in folds:
        assert set(groups[train]).isdisjoint(groups[test])
        assert len(set(groups[test])) == 1

    artifact = train_and_save(data, "Vier Geometrien", tmp_path / "models")
    loaded = load_model(artifact)
    assert (artifact / "model.skops").is_file()
    assert loaded.metadata["schema_version"] == 1
    assert loaded.metadata["validation"] == {"status": "unvalidated", "folds": 0}
    assert (artifact / TRAINING_SNAPSHOT_FILENAME).is_file()
    cross_validate_model(artifact)
    loaded = load_model(artifact)
    assert loaded.metadata["validation"]["folds"] == 4
    assert len(loaded.metadata["validation"]["by_part"]) == 4
    direct = create_gp().fit(data.features, data.labels)
    np.testing.assert_allclose(
        loaded.probabilities(data.features),
        direct.predict_proba(data.features)[
            :, [list(direct.classes_).index(c) for c in FLIP_CLASSES]
        ],
    )

    new = campaign_for_part(tmp_path, plan, 4)
    assert new.plan.snapshot["mesh_sha256"] not in loaded.metadata["part_groups"]
    context = context_from_snapshot(new.plan.snapshot, new.plan.parameters, new.plan.array_index)
    grid = score_grid(loaded, context, GridRange(1000, 3000, 1000), GridRange(100, 120, 10))
    assert len(grid) == 9
    assert grid[0].flip_probability == max(point.flip_probability for point in grid)
    assert "mass_kg" in grid[0].outside_features
    assert grid[0].analytical_mbar == pytest.approx(
        context.analytical_gauge(grid[0].pulse_duration_ms)
    )
    metadata = read_metadata(artifact)
    assert metadata.pop("model_approach") == PHYSICS_INFORMED_FEATURES
    metadata_path = artifact / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert load_model(artifact).metadata["model_approach"] == PHYSICS_INFORMED_FEATURES

    metadata["model_approach"] = "residual_learning"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Modellansatz und Modelltyp"):
        load_model(artifact)

    metadata["model_approach"] = PHYSICS_INFORMED_FEATURES
    metadata["feature_version"] = "unknown"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="anderen Merkmalsatz"):
        load_model(artifact)


def test_reviewed_labels_without_angles_and_missing_class_detection(plan_assets, tmp_path):
    plan, _ = plan_assets
    source = campaign_for_part(tmp_path, plan, 0)
    simulated = campaign_for_part(tmp_path, plan, 1, metadata={"camera": {"demo": True}})
    point = source.plan.points()[1]
    save_example(source, point, "flipped", reviewed=True)
    save_example(source, point, "flipped", reviewed=True, confirmed=False)
    save_example(source, point, "flipped", excluded=True)
    data = read_campaigns([source.directory, simulated.directory])
    assert data.counts == {"not_flipped": 1, "flipped": 2, "overflipped": 1}
    assert data.excluded == {
        "Simulation": 3,
        "Manuell ausgeschlossen": 1,
        "SPS-Parameter fehlen oder weichen ab": 1,
    }
    with pytest.raises(ValueError, match="erfolgreiche Flips"):
        replace(data, labels=("not_flipped", "overflipped")).validate()
    with pytest.raises(ValueError, match="not_flipped oder overflipped"):
        replace(data, labels=("flipped", "flipped")).validate()
    path = train_and_save(data, "Ein Bauteil", tmp_path / "models")
    assert read_metadata(path)["validation"]["status"] == "unvalidated"


@pytest.mark.parametrize("create_model", [create_ordinal_gp, create_ordinal_mlp])
def test_ordinal_model_learns_ordered_intervals(create_model):
    X = np.linspace(-2, 2, 31)[:, None]
    labels = np.asarray(FLIP_CLASSES)[np.digitize(X[:, 0], (-0.6, 0.6))]
    points = [[-1.4], [0.0], [1.4], [100.0]]
    with threadpool_limits(limits=1):
        estimator = create_model().fit(X, labels)
        probabilities = estimator.predict_proba(points)
        assert tuple(estimator.predict(points[:3])) == FLIP_CLASSES

    assert tuple(estimator.classes_) == FLIP_CLASSES
    assert np.all(np.diff(probabilities[:3, 0]) < 0)
    assert np.all(np.diff(probabilities[:3, 2]) > 0)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)


@pytest.mark.parametrize(
    "model_kind,create_model",
    [
        (DEEP_MLP_MODEL_KIND, create_deep_mlp),
        (FOUR_LAYER_MLP_MODEL_KIND, create_four_layer_mlp),
        (ORDINAL_GP_MODEL_KIND, create_ordinal_gp),
        (ORDINAL_MLP_MODEL_KIND, create_ordinal_mlp),
    ],
)
@pytest.mark.parametrize("outcomes", [("not_flipped", "flipped", "flipped"), FLIP_CLASSES])
def test_scaled_model_export_preserves_class_probabilities(
    plan_assets, tmp_path, outcomes, model_kind, create_model
):
    plan, _ = plan_assets
    source = campaign_for_part(tmp_path, plan, 0, outcomes=outcomes)
    data = read_campaigns([source.directory])
    estimator = create_model()
    with threadpool_limits(limits=1):
        estimator.fit(data.features, data.labels)
        before_export = estimator.predict_proba(data.features)

    artifact = save_model(
        estimator,
        {
            "name": FLIP_MODEL_LABELS[model_kind],
            "part_groups": sorted(set(data.groups)),
            "validation": {"status": "unvalidated", "folds": 0},
            "feature_bounds": np.column_stack(
                [data.features.min(axis=0), data.features.max(axis=0)]
            ).tolist(),
        },
        tmp_path / "models",
        model_kind=model_kind,
        feature_version=data.feature_version,
    )
    loaded = load_model(artifact)
    expected_classes = tuple(label for label in FLIP_CLASSES if label in outcomes)
    assert loaded.classes == expected_classes
    assert loaded.metadata["model_approach"] == PHYSICS_INFORMED_FEATURES
    order = [list(estimator.classes_).index(label) for label in expected_classes]
    np.testing.assert_allclose(loaded.probabilities(data.features), before_export[:, order])

    dump(estimator.steps[-1][1], artifact / "model.skops")
    with pytest.raises(ValueError, match="geladene Klassifikator"):
        load_model(artifact)


@pytest.mark.parametrize(
    "kind,old_alpha,new_alpha,legacy_factory",
    [
        (DEEP_MLP_MODEL_KIND, 0.1, 300.0, None),
        (FOUR_LAYER_MLP_MODEL_KIND, 0.1, 300.0, create_four_layer_mlp),
        (ORDINAL_MLP_MODEL_KIND, 0.01, 0.03, create_ordinal_mlp),
        (RESIDUAL_MLP_MODEL_KIND, 0.001, 0.03, None),
    ],
)
def test_mlp_validation_preserves_saved_regularization(
    plan_assets, tmp_path, monkeypatch, kind, old_alpha, new_alpha, legacy_factory
):
    plan, _ = plan_assets
    paths = [campaign_for_part(tmp_path, plan, index).directory for index in range(2)]
    residual = kind == RESIDUAL_MLP_MODEL_KIND
    data = read_campaigns(paths, AXIS_RESIDUAL_VERSION if residual else AXIS_FEATURE_VERSION)
    if legacy_factory is not None:
        assert kind not in CLASSIFIERS
        spec = ClassifierSpec(legacy_factory)
    else:
        spec = CLASSIFIERS[kind]

    def classifier(model):
        return model if residual else model[-1]

    assert classifier(spec.create()).alpha == new_alpha

    def historical_model():
        model = spec.create()
        classifier(model).set_params(alpha=old_alpha, max_iter=50)
        return model

    with monkeypatch.context() as previous_settings:
        previous_settings.setitem(CLASSIFIERS, kind, replace(spec, create=historical_model))
        artifact = train_and_save(data, "Älteres MLP", tmp_path / "models", model_kind=kind)

    prior_weights = []
    observed_classifier = type(classifier(spec.create()))
    original = model_validation.validate_on_parts

    def observe(*args, create_model, **kwargs):
        model = create_model()
        candidate = model[-1] if hasattr(model, "steps") else model
        if type(candidate) is observed_classifier:
            assert candidate.alpha == old_alpha
            assert candidate.max_iter == 50
            prior_weights.append(getattr(candidate, "prior_weight", None))
        return original(*args, create_model=create_model, **kwargs)

    monkeypatch.setattr(model_validation, "validate_on_parts", observe)
    report = cross_validate_model(artifact, references=residual)
    assert report["status"] == "validated"
    assert prior_weights == ([0.5, 0, 1] if residual else [None])


@pytest.mark.parametrize(
    "model_kind",
    (
        GP_MODEL_KIND,
        RANDOM_FOREST_MODEL_KIND,
        DEEP_MLP_MODEL_KIND,
        RESIDUAL_RF_MODEL_KIND,
        RESIDUAL_GPR_MODEL_KIND,
        RESIDUAL_MLPR_MODEL_KIND,
    ),
)
@pytest.mark.parametrize(
    "outcomes,missing",
    [
        (("not_flipped", "flipped", "flipped"), "overflipped"),
        (("flipped", "flipped", "overflipped"), "not_flipped"),
    ],
)
def test_training_page_exports_two_class_model_for_recommendation_dialog(
    training_window,
    plan_assets,
    tmp_path,
    outcomes,
    missing,
    model_kind,
):
    window, wait, errors = training_window
    plan, _ = plan_assets
    grid = SweepRange(2000, 6000, 2000)
    sources = [
        campaign_for_part(tmp_path, plan, i, outcomes=outcomes, pressure=grid) for i in range(2)
    ]
    target = campaign_for_part(tmp_path, plan, 2)
    page = window.training
    for kind, checkbox in page.model_checkboxes.items():
        checkbox.setChecked(kind == model_kind)
    page.add_campaigns([source.directory for source in sources])
    page.inspect_button.click()
    wait(lambda: page.worker is None)
    assert "6 verwendbare Versuche" in page.report.toPlainText()
    assert f"Keine Schätzung für {missing}" in page.status.text()
    assert page.train_button.isEnabled()
    page.train_button.click()
    wait(lambda: page.worker is None)
    assert "Modell gespeichert" in page.status.text()
    window.validation.cross_button.click()
    wait(lambda: window.validation.worker is None)

    context = reconstructed_context(target, page)
    dialog = RecommendationDialog(
        context, target.plan.snapshot["mesh_sha256"], "Neues Bauteil", window
    )
    try:
        assert len(dialog.catalog) == 1
        model = load_model(dialog.selected_model.path)
        assert model.metadata["model_kind"] == model_kind
        assert model.feature_version == (
            AXIS_RESIDUAL_GEOMETRY_FILL_VERSION
            if model_kind in RESIDUAL_MODEL_KINDS
            else AXIS_GEOMETRY_FILL_VERSION
        )
        assert model.classes == tuple(label for label in FLIP_CLASSES if label != missing)
        assert model.metadata["validation"]["status"] == "validated"
        assert len(model.metadata["validation"]["confusion_matrix"]) == 2
        dialog.pressure[0].setValue(2000)
        dialog.pressure[1].setValue(6000)
        dialog.pressure[2].setValue(2000)
        dialog.duration[0].setValue(100)
        dialog.duration[1].setValue(100)
        dialog.search.click()
        wait(lambda: dialog.worker is None)
        assert dialog.grid.rowCount() == 3
        assert "Vorschlag" in dialog.status.text()
        assert "Extrapolation" in dialog.status.text()
        assert "Bauteil war nicht in den Trainingsdaten" in dialog.status.text()
        assert f"keine Schätzung für {missing}" in dialog.status.text()
        assert missing not in dialog.grid.rows[0].probabilities
        column = dialog.grid.headers.index(f"P({missing})")
        assert dialog.grid.data(dialog.grid.index(0, column)) == "—"
        dialog.duration[1].setValue(110)
        assert dialog.grid.rowCount() == 0
    finally:
        if dialog.worker is not None:
            wait(lambda: dialog.worker is None)
        dialog.close()
    assert not errors


def test_legacy_no_analytical_pressure_model_remains_usable(plan_assets, tmp_path, monkeypatch):
    plan, _ = plan_assets
    source = campaign_for_part(tmp_path, plan, 0)
    coefficients = model_coefficients(ModelConfiguration())
    data = read_campaigns(
        [source.directory],
        AXIS_GEOMETRY_NO_ANALYTICAL_PRESSURE_VERSION,
        coefficients=coefficients,
    )
    assert data.features.shape[1] == 18
    artifact = train_and_save(
        data, "Älteres Modell", tmp_path / "models", model_kind=RANDOM_FOREST_MODEL_KIND
    )
    model = load_model(artifact)
    context = campaign_setup(source, coefficients).feature_context(source.plan.parameters)

    def unexpected_pressure_calculation(*_args):
        raise AssertionError("Der historische Merkmalsatz enthält keinen analytischen Druck.")

    monkeypatch.setattr(FeatureContext, "analytical_gauge", unexpected_pressure_calculation)
    point = score_grid(model, context, GridRange(1000, 1000, 1), GridRange(100, 100, 1))[0]
    assert point.analytical_mbar is None
    assert sum(point.probabilities.values()) == pytest.approx(1)


@pytest.mark.parametrize("model_kind", [GP_MODEL_KIND, RANDOM_FOREST_MODEL_KIND])
@pytest.mark.parametrize(
    "feature_version,expected_width,approach",
    [
        (ML_GEOMETRY_FILL_VERSION, 20, DATA_DRIVEN_FEATURES),
        (SEMI_PI_GEOMETRY_FILL_VERSION, 26, SEMI_PI_FEATURES),
    ],
)
def test_training_without_analytical_pressure(
    training_window,
    plan_assets,
    tmp_path,
    monkeypatch,
    model_kind,
    feature_version,
    expected_width,
    approach,
):
    window, wait, errors = training_window
    plan, _ = plan_assets
    sources = [campaign_for_part(tmp_path, plan, index) for index in range(2)]
    paths = [source.directory for source in sources]
    page = window.training
    physics = read_campaigns(
        paths, AXIS_GEOMETRY_FILL_VERSION, coefficients=page.current_coefficients()
    )
    assert read_campaigns(paths, feature_version).features.shape == (
        len(physics.labels),
        expected_width,
    )
    manifest_path = paths[0] / "campaign.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot = manifest["plan"]["snapshot"]
    del snapshot["configuration"]["mesh_coefficient"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def unexpected_pressure_calculation(*_args):
        raise AssertionError("Der Merkmalsatz darf keinen analytischen Druck berechnen.")

    analytical_gauge = FeatureContext.analytical_gauge
    monkeypatch.setattr(FeatureContext, "analytical_gauge", unexpected_pressure_calculation)
    residual_options = [page.model_checkboxes[kind] for kind in RESIDUAL_MODEL_KINDS]
    for option in residual_options:
        option.setChecked(True)
    page.feature_mode.setCurrentIndex(page.feature_mode.findData(feature_version))
    assert all(not option.isEnabled() and not option.isChecked() for option in residual_options)
    page.model_checkboxes[GP_MODEL_KIND].setChecked(model_kind == GP_MODEL_KIND)
    page.model_checkboxes[RANDOM_FOREST_MODEL_KIND].setChecked(
        model_kind == RANDOM_FOREST_MODEL_KIND
    )
    page.add_campaigns(paths)
    page.inspect_button.click()
    wait(lambda: page.worker is None)
    data = page.dataset
    assert data.feature_version == feature_version
    assert data.features.shape[1] == expected_width
    assert data.trial_ids == physics.trial_ids
    assert data.labels == physics.labels
    assert data.groups == physics.groups
    physics_columns = [name for name, _ in feature_list(physics.feature_version)]
    columns = [physics_columns.index(name) for name, _ in feature_list(data.feature_version)]
    np.testing.assert_array_equal(data.features, physics.features[:, columns])
    assert page.train_button.isEnabled()
    page.train_button.click()
    wait(lambda: page.worker is None)
    assert "Modell gespeichert" in page.status.text()
    window.validation.cross_button.click()
    wait(lambda: window.validation.worker is None)

    # The recommendation may calculate an independent reference for display.
    monkeypatch.setattr(FeatureContext, "analytical_gauge", analytical_gauge)
    source = sources[0]
    context = reconstructed_context(source, page)
    dialog = RecommendationDialog(context, source.plan.snapshot["mesh_sha256"], "Teil", window)
    try:
        model = load_model(dialog.selected_model.path)
        assert model.feature_version == data.feature_version
        assert model.metadata["model_approach"] == approach
        assert model.metadata["validation"]["by_angle"]["90"]["trials"] == len(data.labels)
        assert "analytical_gauge_mbar" not in {f["name"] for f in model.metadata["features"]}
        dialog.pressure[0].setValue(1000)
        dialog.pressure[1].setValue(1000)
        dialog.duration[0].setValue(100)
        dialog.duration[1].setValue(100)
        dialog.search.click()
        wait(lambda: dialog.worker is None)
        assert dialog.grid.rowCount() == 1
        assert "Vorschlag" in dialog.status.text()
        point = dialog.grid.rows[0]
        row = next(
            i
            for i, key in enumerate(data.trial_ids)
            if key[0] == source.campaign_id and tuple(data.features[i, :2]) == (1000, 100)
        )
        np.testing.assert_allclose(
            [point.probabilities[label] for label in model.classes],
            model.probabilities(data.features[row : row + 1])[0],
        )
        gauge = context.analytical_gauge(100)
        assert point.analytical_mbar == pytest.approx(gauge)
        assert point.reference_sps_mbar == pytest.approx(context.reference_sps_mbar(gauge))
        probabilities = point.probabilities
        assert dialog.heatmap.references == [point.reference_sps_mbar]

        def unavailable_reference(*_args):
            raise ValueError("Analytischer Druck nicht berechenbar.")

        monkeypatch.setattr(FeatureContext, "analytical_gauge", unavailable_reference)
        dialog.search.click()
        wait(lambda: dialog.worker is None)
        assert dialog.grid.rowCount() == 1
        point = dialog.grid.rows[0]
        assert point.probabilities == probabilities
        assert point.analytical_mbar is None
        assert "Analytisch" not in point_summary(point)
        assert dialog.grid.data(dialog.grid.index(0, 3)) == "—"
    finally:
        if dialog.worker is not None:
            wait(lambda: dialog.worker is None)
        dialog.close()
    assert not errors


@pytest.mark.parametrize(
    "kind",
    [GP_MODEL_KIND, RANDOM_FOREST_MODEL_KIND, RESIDUAL_GP_MODEL_KIND, RESIDUAL_RF_MODEL_KIND],
)
def test_training_only_fits_one_estimator(plan_assets, tmp_path, monkeypatch, kind):
    plan, _ = plan_assets
    stores = [campaign_for_part(tmp_path, plan, index) for index in range(2)]
    paths = [store.directory for store in stores]
    data = (
        read_campaigns(paths, RESIDUAL_VERSION)
        if kind in RESIDUAL_MODEL_KINDS or kind == RANDOM_FOREST_MODEL_KIND
        else (read_campaigns(paths))
    )
    spec = CLASSIFIERS[kind]
    fits = []

    def create():
        estimator = spec.create()
        original_fit = type(estimator).fit

        def fit(model, features, labels):
            fits.append(len(labels))
            return original_fit(model, features, labels)

        monkeypatch.setattr(type(estimator), "fit", fit)
        return estimator

    monkeypatch.setitem(CLASSIFIERS, kind, replace(spec, create=create))
    path = train_and_save(data, "Ein Fit", tmp_path / "models", model_kind=kind)
    assert fits == [len(data.labels)]
    assert read_metadata(path)["validation"]["status"] == "unvalidated"
    assert load_model(path).classes == FLIP_CLASSES


@pytest.mark.parametrize("external_first", [False, True])
def test_validation_methods_are_independent(
    training_window, plan_assets, tmp_path, monkeypatch, external_first
):
    window, wait, errors = training_window
    plan, _ = plan_assets
    outcomes = ("not_flipped", "flipped", "flipped")
    stores = [campaign_for_part(tmp_path, plan, index, outcomes=outcomes) for index in range(2)]
    external = campaign_for_part(tmp_path, plan, 2)
    page = window.training
    page.add_campaigns(store.directory for store in stores)
    page.inspect_button.click()
    wait(lambda: page.worker is None)
    page.train_button.click()
    wait(lambda: page.worker is None)

    validation = window.validation
    [artifact] = validation.selected_models()
    original_model = (artifact / "model.skops").read_bytes()
    assert read_metadata(artifact)["validation"]["status"] == "unvalidated"
    assert not (artifact / "external_validation.json").exists()

    # Changes after training must not change the stored cross-validation inputs.
    for store in stores:
        record = store.trials()[0]
        store.annotate(record["trial_id"], "flipped", False, "Spätere Sichtprüfung")
    validation.add_campaigns([stores[0].directory, external.directory])

    buttons = (validation.cross_button, validation.external_button)
    if external_first:
        buttons = buttons[::-1]

    def unexpected_fit(*_args, **_kwargs):
        raise AssertionError("Externe Prüfung darf das Modell nicht neu trainieren.")

    for button in buttons:
        assert button.isEnabled()
        with monkeypatch.context() as phase:
            if button is validation.external_button:
                phase.setattr("sklearn.pipeline.Pipeline.fit", unexpected_fit)
            button.click()
            assert not page.train_button.isEnabled()
            wait(lambda: not validation.running())
        assert "1 Prüfbericht gespeichert" in validation.status.text()

    metadata = read_metadata(artifact)
    cross = metadata["validation"]
    assert cross["folds"] == 2 and cross["trials"] == 6
    report = metadata["external_validation"]
    assert report["campaign_ids"] == [external.campaign_id]
    assert report["trials"] == 3
    assert report["excluded"] == {"Bauteil oder Kampagne war im Training": 3}
    assert report["unmodelled_class_counts"] == {"overflipped": 1}
    assert np.asarray(report["confusion_matrix"]).sum() == 3
    assert (artifact / "model.skops").read_bytes() == original_model
    assert not errors


def test_legacy_model_keeps_report_and_supports_external_validation(plan_assets, tmp_path):
    plan, _ = plan_assets
    source = campaign_for_part(tmp_path, plan, 0)
    target = campaign_for_part(tmp_path, plan, 1)
    data = read_campaigns([source.directory], FEATURE_VERSION)
    estimator = create_gp().fit(data.features, data.labels)
    previous_report = {"status": "validated", "folds": 2, "log_loss": 0.8}
    artifact = save_model(
        estimator,
        {
            "part_groups": list(set(data.groups)),
            "validation": previous_report,
            "feature_bounds": np.column_stack(
                (data.features.min(0), data.features.max(0))
            ).tolist(),
        },
        tmp_path / "models",
    )
    with pytest.raises(ValueError, match="kein Trainingsdatensatz"):
        cross_validate_model(artifact)
    report = evaluate_external_model(artifact, [target.directory])
    metadata = read_metadata(artifact)
    assert metadata["validation"] == previous_report
    assert metadata["external_validation"] == report
    assert report["campaign_ids"] == [target.campaign_id]


def test_training_page_exports_all_models_in_one_run(training_window, plan_assets, tmp_path):
    window, wait, errors = training_window
    plan, _ = plan_assets
    sources = [campaign_for_part(tmp_path, plan, i) for i in range(3)]
    target = campaign_for_part(tmp_path, plan, 3)
    page = window.training
    assert [page.feature_mode.itemData(i) for i in range(page.feature_mode.count())] == [
        ML_GEOMETRY_FILL_VERSION,
        SEMI_PI_GEOMETRY_FILL_VERSION,
        AXIS_GEOMETRY_FILL_VERSION,
    ]
    assert page.feature_mode.currentData() == AXIS_GEOMETRY_FILL_VERSION
    assert PHYSICS_INFORMED_FEATURES_LABEL in {label.text() for label in page.findChildren(QLabel)}
    assert page.selected_model_kinds() == (GP_MODEL_KIND,)
    expected_kinds = (
        GP_MODEL_KIND,
        RANDOM_FOREST_MODEL_KIND,
        DEEP_MLP_MODEL_KIND,
    )
    assert set(page.model_checkboxes) == {*expected_kinds, *RESIDUAL_MODEL_KINDS}
    assert {ORDINAL_GP_MODEL_KIND, FOUR_LAYER_MLP_MODEL_KIND, ORDINAL_MLP_MODEL_KIND}.isdisjoint(
        page.model_checkboxes
    )
    page.name.setText("Vergleich")
    for kind in expected_kinds:
        page.model_checkboxes[kind].setChecked(True)
    page.add_campaigns([source.directory for source in sources])
    page.inspect_button.click()
    wait(lambda: page.worker is None)
    page.train_button.click()
    assert page.worker is not None
    assert not page.train_button.isEnabled()
    wait(lambda: page.worker is None, timeout=60)
    assert page.status.text().count("Modell gespeichert") == len(expected_kinds)
    assert page.status.text().count("Prüfung ausstehend") == len(expected_kinds)
    assert page.training_progress.value() == page.training_progress.maximum() == len(expected_kinds)
    assert page.training_table.rowCount() == len(expected_kinds)
    assert not page.training_timer.isActive()
    assert all(
        update.phase == "finished" and update.training_seconds > 0
        for update in page.training_updates.values()
    )
    window.validation.cross_button.click()
    wait(lambda: window.validation.worker is None, timeout=60)
    assert window.validation.report.toPlainText().count("Konfusionsmatrix") == len(expected_kinds)

    context = reconstructed_context(target, page)
    dialog = RecommendationDialog(
        context, target.plan.snapshot["mesh_sha256"], "Neues Bauteil", window
    )
    validations = {}
    try:
        assert len(dialog.catalog) == len(expected_kinds)
        dialog.pressure[0].setValue(2000)
        dialog.pressure[1].setValue(6000)
        dialog.pressure[2].setValue(2000)
        dialog.duration[0].setValue(100)
        dialog.duration[1].setValue(100)
        for entry in dialog.catalog:
            dialog.select_model(entry)
            assert PHYSICS_INFORMED_FEATURES_LABEL in dialog.model_summary.toolTip()
            model = load_model(entry.path)
            model_kind = model.metadata["model_kind"]
            assert FLIP_MODEL_LABELS[model_kind] in dialog.model_summary.text()
            if model_kind == DEEP_MLP_MODEL_KIND:
                assert model.estimator.steps[-1][1].hidden_layer_sizes == (32, 16)
            assert model.metadata["model_approach"] == PHYSICS_INFORMED_FEATURES
            assert model.feature_version == AXIS_GEOMETRY_FILL_VERSION
            assert model.classes == FLIP_CLASSES
            assert model.metadata["name"].startswith("Vergleich · ")
            assert str(entry.path) in page.report.toPlainText()
            validations[model_kind] = model.metadata["validation"]
            dialog.search.click()
            wait(lambda: dialog.worker is None)
            assert dialog.grid.rowCount() == 3
            assert "Vorschlag" in dialog.status.text()
            assert set(dialog.grid.rows[0].probabilities) == set(FLIP_CLASSES)
            scores = [row.selection_score for row in dialog.grid.rows]
            assert scores == sorted(scores, reverse=True)
            assert dialog.grid.rows[0].reference_sps_mbar is not None
            assert dialog.heatmap.references == [dialog.grid.rows[0].reference_sps_mbar]
    finally:
        if dialog.worker is not None:
            wait(lambda: dialog.worker is None)
        dialog.close()
    assert set(validations) == set(expected_kinds)
    trials_by_part = {source.plan.snapshot["mesh_sha256"]: len(FLIP_CLASSES) for source in sources}
    for validation in validations.values():
        assert validation["folds"] == len(sources)
        assert validation["class_order"] == sorted(FLIP_CLASSES)
        assert 0 <= validation["brier_flipped"] <= 1
        assert {
            part: metrics["trials"] for part, metrics in validation["by_part"].items()
        } == trials_by_part
    assert not errors


def test_residual_training_compares_both_angles_on_shared_trials(
    training_window, plan_assets, tmp_path
):
    window, wait, errors = training_window
    plan, _ = plan_assets
    turned = replace(
        plan,
        context=manual_context(
            "part",
            plan.snapshot["mesh_sha256"],
            [0, 0, 0, 1],
            [0, 1, 0, 0],
            rotation_axis="y",
            signed_angle_deg=180,
        ),
        classification=replace(plan.classification, target_angle_deg=180),
    )
    legacy = campaign_for_part(tmp_path, plan, 0)
    manifest_path = legacy.directory / "campaign.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest["plan"]["snapshot"]["configuration"]
    config.pop("pressure_scale_a")
    config.pop("pressure_scale_b_pa")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    scaled = campaign_for_part(
        tmp_path, turned, 2, config=ModelConfiguration(pressure_scale_a=2, pressure_scale_b_pa=1234)
    )
    sources = [
        legacy,
        campaign_for_part(tmp_path, plan, 1),
        scaled,
        campaign_for_part(tmp_path, turned, 3),
    ]
    overflow = campaign_for_part(
        tmp_path, plan, 4, config=ModelConfiguration(pressure_scale_a=1e308)
    )
    page = window.training
    page.model_configuration = lambda: ModelConfiguration(
        pressure_scale_a=2, pressure_scale_b_pa=1234
    )
    assert RESIDUAL_LEARNING_LABEL in {label.text() for label in page.findChildren(QLabel)}
    page.model_checkboxes[RESIDUAL_GP_MODEL_KIND].setChecked(True)
    page.model_checkboxes[RESIDUAL_MLP_MODEL_KIND].setChecked(True)
    overflow_data = read_campaigns(
        [overflow.directory], RESIDUAL_VERSION, coefficients=page.current_coefficients()
    )
    assert len(overflow_data.labels) == 3
    page.add_campaigns([source.directory for source in sources])
    page.inspect_button.click()
    wait(lambda: page.worker is None)
    assert page.dataset.feature_version == AXIS_RESIDUAL_GEOMETRY_FILL_VERSION
    assert len(page.dataset.trial_ids) == 12
    assert overflow.campaign_id not in page.dataset.campaigns
    assert page.dataset.scaling_defaults == ()
    rows = page.dataset.features[6:9]
    np.testing.assert_allclose(rows[:, -1], rows[:, 2] * 2 + 12.34)
    page.train_button.click()
    wait(lambda: page.worker is None, timeout=60)
    window.validation.references.setChecked(True)
    window.validation.cross_button.click()
    wait(lambda: window.validation.worker is None, timeout=60)
    report = window.validation.report.toPlainText()
    assert "90° · 6 Versuche · 2 Werkstücke" in report
    assert "180° · 6 Versuche · 2 Werkstücke" in report
    assert report.count("Residual-GP gegenüber m = 0") == 2
    assert "Bestehender OvR-GP" in report
    assert all(f"λ = {weight}" in report for weight in ("0", "0,5", "1"))

    context = reconstructed_context(scaled, page)
    dialog = RecommendationDialog(context, scaled.plan.snapshot["mesh_sha256"], "Bauteil", window)
    try:
        models = {
            model.metadata["model_kind"]: model
            for model in (load_model(entry.path) for entry in dialog.catalog)
        }
        gp, residual = models[GP_MODEL_KIND], models[RESIDUAL_GP_MODEL_KIND]
        assert gp.metadata["comparison"] == residual.metadata["comparison"]
        mlp = models[RESIDUAL_MLP_MODEL_KIND]
        assert mlp.metadata["prior_weight"] == mlp.estimator.prior_weight == 0.5
        assert mlp.metadata["comparison"] == residual.metadata["comparison"]
        assert mlp.feature_version == AXIS_RESIDUAL_GEOMETRY_FILL_VERSION
        np.testing.assert_allclose(mlp.probabilities(page.dataset.features).sum(axis=1), 1)
        comparison = residual.metadata["comparison"]
        assert len(residual.metadata["validation"]["test_parts_by_fold"]) == 4
        assert (
            gp.metadata["validation"]["test_parts_by_fold"]
            == (residual.metadata["validation"]["test_parts_by_fold"])
        )
        gp_report = dict(gp.metadata["validation"])
        gp_report.pop("checked_utc")
        assert residual.metadata["validation"]["comparators"][GP_MODEL_KIND] == gp_report
        assert comparison["trial_ids"] == [list(key) for key in page.dataset.trial_ids]
        mlp_report = mlp.metadata["validation"]
        mlp_references = mlp_report["comparators"]
        assert set(mlp_references) == {"residual_mlp_0", "residual_mlp_1", RESIDUAL_GP_MODEL_KIND}
        assert mlp_references["residual_mlp_0"]["prior_weight"] == 0
        assert mlp_references["residual_mlp_1"]["prior_weight"] == 1
        for variant in (mlp_report, *mlp_references.values()):
            assert variant["test_parts_by_fold"] == gp_report["test_parts_by_fold"]
        for variant in (
            gp.metadata["validation"],
            residual.metadata["validation"],
            residual.metadata["validation"]["comparators"]["zero_mean_probit"],
            mlp_report,
            *mlp_references.values(),
        ):
            for angle in ("90", "180"):
                result = variant["by_angle"][angle]
                assert result["status"] == "validated"
                assert result["trials"] == 6 and result["parts"] == 2
                assert np.asarray(result["confusion_matrix"]).sum() == 6
        for model in (residual, mlp):
            entry = next(
                item for item in dialog.catalog if item.path.name == model.metadata["model_id"]
            )
            dialog.select_model(entry)
            assert RESIDUAL_LEARNING_LABEL in dialog.model_summary.toolTip()
            dialog.search.click()
            wait(lambda: dialog.worker is None)
            point = dialog.grid.rows[0]
            gauge = context.analytical_gauge(point.pulse_duration_ms)
            assert point.reference_sps_mbar == pytest.approx(gauge * 2 + 12.34)
            assert set(point.probabilities) == set(FLIP_CLASSES)
    finally:
        dialog.close()
    assert not errors


def test_failed_gp_job_does_not_discard_forest(training_window, plan_assets, tmp_path):
    window, _, _ = training_window
    plan, _ = plan_assets
    data = read_campaigns([campaign_for_part(tmp_path, plan, 0).directory], AXIS_RESIDUAL_VERSION)
    repeats = MAX_GP_TRIALS // len(data.labels) + 1
    data = replace(
        data,
        features=np.tile(data.features, (repeats, 1)),
        labels=data.labels * repeats,
        groups=data.groups * repeats,
        trial_ids=data.trial_ids * repeats,
    )
    page = window.training
    page.show_dataset(data)
    assert not page.train_button.isEnabled()
    page.model_checkboxes[RANDOM_FOREST_MODEL_KIND].setChecked(True)
    assert not page.train_button.isEnabled()
    page.model_checkboxes[GP_MODEL_KIND].setChecked(False)
    assert page.train_button.isEnabled()

    results = run_training_jobs(
        data,
        {GP_MODEL_KIND: "GP", RANDOM_FOREST_MODEL_KIND: "Forest"},
        tmp_path / "models",
        lambda _message: None,
    )
    gp, forest = results
    assert gp.path is None and str(MAX_GP_TRIALS) in gp.error
    assert load_model(forest.path).metadata["trials"] > MAX_GP_TRIALS
    page.show_models(results)
    assert "Gaußprozess · Fehler" in page.status.text()
    assert "Random Forest · Modell gespeichert" in page.status.text()
