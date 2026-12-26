import hashlib
import json
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from bibazu_autotune.analytical_model import AnalyticalModel, ModelConfiguration, Turn
from bibazu_autotune.candidate_transfer import candidate_setup_offset
from bibazu_autotune.geometry import analyze_stl
from bibazu_autotune.ml import material_fill
from bibazu_autotune.ml.artifacts import (
    FLIP_CLASSES,
    GP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_GPR_MODEL_KIND,
    RESIDUAL_MLP_MODEL_KIND,
    RESIDUAL_MLPR_MODEL_KIND,
    RESIDUAL_MODEL_KINDS,
    RESIDUAL_RF_MODEL_KIND,
    load_model,
    model_directory,
)
from bibazu_autotune.ml.features import (
    AXIS_GEOMETRY_FEATURE_VERSION,
    AXIS_GEOMETRY_FILL_VERSION,
    AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
    AXIS_RESIDUAL_GEOMETRY_VERSION,
    FILL_VERSION,
    context_for_candidate,
)
from bibazu_autotune.ml.recommendation import RecommendationDialog
from bibazu_autotune.orientation_animation import rotate
from bibazu_autotune.trial_context import manual_context
from test_experiments import plan_assets as plan_assets
from test_experiments_gui import training_window as training_window
from test_physics_informed_training import save_example

from bibazu_autotune_training.models import SweepRange
from bibazu_autotune_training.physics_informed_features.dataset import read_campaigns
from bibazu_autotune_training.storage import CampaignStore
from bibazu_autotune_training.training_jobs import run_paired_training


def campaign(root, template, name, size=1, corner=False, angle=180, physical=False):
    root.mkdir(exist_ok=True)
    centers = [p for p in product(range(4), repeat=3) if not corner or p != (3, 0, 3)]
    mesh = trimesh.voxel.ops.multibox(centers, remove_internal_faces=True)
    path = root / f"{name}.stl"
    mesh.apply_scale(size * (10 if physical else 1))
    mesh.export(path)
    analysis = analyze_stl(path, density=1200)
    source = (0, 0, 0, 1)
    # The current nozzle layout supports a full physical turn of these boxes around Y.
    axis = "y" if physical else "x"
    turn = Turn(axis, angle)
    pose = manual_context(
        name,
        analysis.sha256,
        source,
        rotate(source, axis, angle),
        rotation_axis=axis,
        signed_angle_deg=angle,
    )
    config = ModelConfiguration()
    mount = next(m for m in config.mounts if m.array_index == 2 and m.nozzle_index == 4)
    array = template.parameters["arrays"][1]
    mechanics = dict(inertia_axis_kg_m2=1e-6, delta_h_m=0.005, edge_m=[[0, 0, 0], [0.01, 0, 0]])
    impact = dict(
        lever_arm_m=0.01, area_eff_m2=1e-5, offset_m=array["offset_mm"] / 1000, active_nozzles=[4]
    )
    recorded = dict(turn=asdict(turn), mount=asdict(mount), mechanics=mechanics, impact=impact)
    parameters = deepcopy(template.parameters)
    if physical:
        candidate = next(
            candidate
            for candidate in AnalyticalModel().evaluate(
                analysis, pose, parameters, config, setup_only=True
            )
            if candidate.status == "ready"
        )
        mount = candidate.mount
        for item in parameters["arrays"]:
            item["enabled"] = item["index"] == mount.array_index
        array = parameters["arrays"][mount.array_index - 1]
        array["offset_mm"] = candidate_setup_offset(candidate)
        array["nozzles_enabled"] = [i in candidate.impact.active_nozzles for i in range(1, 7)]
        recorded = asdict(candidate)
    plan = replace(
        template,
        context=pose,
        parameters=parameters,
        array_index=mount.array_index,
        pressure=SweepRange(1000, 3000, 1000),
        pulse=SweepRange(50, 60, 10),
        snapshot=dict(
            mesh_sha256=analysis.sha256,
            import_unit="mm",
            candidate=recorded,
            material=asdict(analysis.material),
            configuration=asdict(config),
        ),
    )
    store = CampaignStore.create(root, plan, assets={"mesh": path})
    for i, point in enumerate(plan.points()):
        save_example(store, point, FLIP_CLASSES[i % len(FLIP_CLASSES)])
    live = (
        candidate
        if physical
        else SimpleNamespace(
            turn=turn,
            mount=mount,
            status="ready",
            pressure=True,
            mechanics=SimpleNamespace(**mechanics),
            impact=SimpleNamespace(**impact),
            pulse_ms=array["pulse_duration_ms"],
        )
    )
    context = context_for_candidate(
        analysis, live, config, plan.parameters, source_quaternion=source
    )
    return store, context


def change_plan(store, change):
    path = store.directory / "campaign.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    change(raw["plan"])
    path.write_text(json.dumps(raw), encoding="utf-8")


def test_archived_and_gui_cells_and_cache(tmp_path, plan_assets, monkeypatch):
    plan, _ = plan_assets
    store, live = campaign(tmp_path, plan, "Ecke", corner=True)
    monkeypatch.setattr(material_fill, "_cache", OrderedDict())
    sample = material_fill._sample_box_legacy
    calls = []

    def counted(vertices, faces):
        calls.append(len(faces))
        return sample(vertices, faces)

    monkeypatch.setattr(material_fill, "_sample_box_legacy", counted)
    data = read_campaigns([store.directory], FILL_VERSION)
    values = live.fill_values(legacy=True)
    assert values == (1, 1, 1, 1, 1, 0.875, 1, 1)
    assert len(data.labels) == 6 and len(calls) == 1
    np.testing.assert_array_equal(data.features[:, 12:], np.tile(values, (6, 1)))
    inverse, _ = campaign(tmp_path, plan, "Inverse", corner=True, angle=-180)
    negative = read_campaigns([inverse.directory], FILL_VERSION)
    assert tuple(negative.features[0, 12:]) == (1, 1, 1, 1, 1, 1, 0.875, 1)


@pytest.mark.parametrize("defect", ["pose", "ambiguous", "conflict", "hash"])
def test_archive_exclusions_identify_trials(tmp_path, plan_assets, defect):
    plan, _ = plan_assets
    store, _ = campaign(tmp_path, plan, "Alt", corner=True)

    def damage(p):
        if defect == "pose":
            del p["context"]["source_quaternion_xyzw"], p["context"]["target_quaternion_xyzw"]
        elif defect == "ambiguous":
            del p["context"]["rotation_axis"], p["context"]["signed_angle_deg"]
            del p["snapshot"]["candidate"]["turn"]
        elif defect == "conflict":
            p["snapshot"]["candidate"]["turn"]["signed_angle_deg"] = -180
        else:
            p["snapshot"]["mesh_sha256"] = "0" * 64

    change_plan(store, damage)
    base = read_campaigns([store.directory])
    data = read_campaigns([store.directory], FILL_VERSION)
    assert len(base.labels) == 6 and not data.labels
    assert {(c, t) for c, t, _ in data.geometry_exclusions} == set(base.trial_ids)
    reason = {
        "pose": "Ausgangspose",
        "ambiguous": "mehrdeutig",
        "conflict": "widersprechen",
        "hash": "Inhaltshash",
    }[defect]
    assert all(reason in why for _, _, why in data.geometry_exclusions)


@pytest.mark.parametrize("evidence", ["manual_target", "manual_command", "roadmap", "member"])
def test_reconstruct_archived_sources(tmp_path, plan_assets, evidence):
    template, _ = plan_assets
    store, live = campaign(tmp_path, template, "Archiv", corner=True)
    path = store.directory / "campaign.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    plan = manifest["plan"]
    context = plan["context"]
    del plan["snapshot"]["mesh_sha256"]
    if evidence == "manual_target":
        del context["source_quaternion_xyzw"]
    elif evidence == "manual_command":
        del context["target_quaternion_xyzw"], plan["snapshot"]["candidate"]["turn"]
    else:
        pose = context["source_quaternion_xyzw"]
        plan["context"] = {"source_pose_id": 7, "target_pose_id": 8}
        document = {"nodes": [{"node_id": 7, "representative_quaternion_xyzw": pose}]}
        if evidence == "member":
            document["nodes"][0]["representative_quaternion_xyzw"] = [0, 0, 1, 0]
            document["member_states"] = [
                {"member_id": "s1", "group_id": 7, "quaternion_xyzw": pose}
            ]
            plan["context"]["member_context"] = {"source_member_ids": ["s1"]}
        roadmap = store.directory / "assets" / "roadmap.json"
        roadmap.write_text(json.dumps(document), encoding="utf-8")
        manifest["assets"].append(
            dict(
                kind="roadmap",
                path="assets/roadmap.json",
                sha256=hashlib.sha256(roadmap.read_bytes()).hexdigest(),
            )
        )
    path.write_text(json.dumps(manifest), encoding="utf-8")
    data = read_campaigns([store.directory], FILL_VERSION)
    assert not data.geometry_exclusions
    assert tuple(data.features[0, 12:]) == live.fill_values(legacy=True)


@pytest.mark.parametrize(
    "model_kind",
    [
        RANDOM_FOREST_MODEL_KIND,
        RESIDUAL_GP_MODEL_KIND,
        RESIDUAL_MLP_MODEL_KIND,
        RESIDUAL_RF_MODEL_KIND,
        RESIDUAL_GPR_MODEL_KIND,
        RESIDUAL_MLPR_MODEL_KIND,
    ],
)
def test_saved_paired_models_and_gui_grid(training_window, plan_assets, tmp_path, model_kind):
    window, wait, errors = training_window
    plan, _ = plan_assets
    boxes = [campaign(tmp_path, plan, f"Box{i}", size=i + 1, physical=True)[0] for i in range(3)]
    missing, _ = campaign(tmp_path, plan, "OhnePose", corner=True, physical=True)
    change_plan(missing, lambda p: p.update(context={}))
    paths = [store.directory for store in [*boxes, missing]]
    base = read_campaigns(paths)
    assert len(base.labels) == 24
    page = window.training
    assert page.feature_mode.findData("paired") == -1
    assert page.feature_mode.currentData() == AXIS_GEOMETRY_FILL_VERSION
    page.model_checkboxes[GP_MODEL_KIND].setChecked(False)
    page.model_checkboxes[model_kind].setChecked(True)
    page.add_campaigns(paths)
    page.inspect_button.click()
    wait(lambda: page.worker is None)
    assert len(page.dataset.trial_ids) == 18
    assert missing.trials()[0]["trial_id"] in page.report.toPlainText()
    results = run_paired_training(
        page.dataset, {model_kind: "Historischer Vergleich"}, model_directory(), lambda _: None
    )
    assert all(result.path is not None for result in results)
    window.validation.refresh_models([result.path for result in results])
    window.validation.references.setChecked(
        model_kind in (RESIDUAL_GP_MODEL_KIND, RESIDUAL_RF_MODEL_KIND)
    )
    window.validation.cross_button.click()
    wait(lambda: window.validation.worker is None, timeout=60)
    assert "18 gemeinsame Versuche" in window.validation.report.toPlainText()
    assert "Brier flipped" in window.validation.report.toPlainText()

    target, live = campaign(tmp_path, plan, "Ecke", corner=True, physical=True)
    archived = read_campaigns([target.directory], FILL_VERSION)
    np.testing.assert_array_equal(
        archived.features[:, 12:], np.tile(live.fill_values(legacy=True), (6, 1))
    )
    dialog = RecommendationDialog(live, target.plan.snapshot["mesh_sha256"], "Ecke", window)
    comparisons = []
    validations = []
    try:
        versions = (
            {AXIS_RESIDUAL_GEOMETRY_VERSION, AXIS_RESIDUAL_GEOMETRY_FILL_VERSION}
            if model_kind in RESIDUAL_MODEL_KINDS
            else {AXIS_GEOMETRY_FEATURE_VERSION, AXIS_GEOMETRY_FILL_VERSION}
        )
        assert {entry.feature_version for entry in dialog.catalog} == versions
        for entry in dialog.catalog:
            model = load_model(entry.path)
            if model_kind == RESIDUAL_GP_MODEL_KIND:
                assert GP_MODEL_KIND in model.metadata["validation"]["comparators"]
            if model_kind == RESIDUAL_RF_MODEL_KIND:
                assert RANDOM_FOREST_MODEL_KIND in model.metadata["validation"]["comparators"]
            comparisons.append(model.metadata["comparison"])
            validations.append(model.metadata["validation"])
            dialog.select_model(entry)
            dialog.search.click()
            wait(lambda: dialog.worker is None)
            assert "Vorschlag" in dialog.status.text()
            assert dialog.grid.rowCount() == 459
            for point in dialog.grid.rows:
                assert sum(point.probabilities.values()) == pytest.approx(1)
                with_fill = entry.feature_version in (
                    AXIS_GEOMETRY_FILL_VERSION,
                    AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
                )
                expected = ("fill_h1_q0_l0",) if with_fill else ()
                assert tuple(n for n in point.outside_features if n.startswith("fill_")) == expected
    finally:
        dialog.close()
    assert comparisons[0] == comparisons[1]
    common = set(page.dataset.trial_ids)
    assert common == set(base.trial_ids) - {
        (missing.campaign_id, r["trial_id"]) for r in missing.trials()
    }
    assert {tuple(key) for key in comparisons[0]["trial_ids"]} == common
    assert validations[0]["test_parts_by_fold"] == validations[1]["test_parts_by_fold"]
    assert sorted(validations[0]["test_parts_by_fold"]) == sorted(
        [store.plan.snapshot["mesh_sha256"]] for store in boxes
    )
    assert not errors
