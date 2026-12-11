"""Direct video capture, media-only deletion and low-space behavior."""

import csv
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from bibazu_autotune.engine import atomic_json
from test_experiments import experiment as experiment
from test_experiments import plan_assets as plan_assets

from bibazu_autotune_training.angular_velocity import MAX_FIELD, MEAN_FIELD
from bibazu_autotune_training.dataset import DatasetReader
from bibazu_autotune_training.models import ExperimentPlan
from bibazu_autotune_training.storage import read_json
from bibazu_autotune_training.video import VideoFrames


def compact(experiment, plan_assets, tmp_path, **settings):
    runner, pressure, vision, clock, until, events = experiment
    runner.end_campaign(False, runner.store.directory)
    runner.connect()
    until("ready")
    plan, assets = plan_assets
    plan = replace(plan, storage_profile="review_video_v1", **settings)
    runner.create(tmp_path / "compact", plan, assets, {})
    until("gate")
    runner.confirm()
    until("waiting")
    runner.conveyor(True)
    until("gate")
    return runner.store


def test_campaign_with_retired_lift_settings_can_resume_and_export(
    experiment, plan_assets, tmp_path
):
    runner, _, _, _, until, _ = experiment
    store = compact(experiment, plan_assets, tmp_path)
    runner.release()

    manifest_path = store.directory / "campaign.json"
    manifest = read_json(manifest_path)
    manifest["plan"].update(measure_belt_lift=True, belt_lift_threshold_px=2.0)
    atomic_json(manifest_path, manifest)
    record = store.trials()[0]
    trial_id = record["trial_id"]
    directory = store.trial_directory(trial_id)
    record["belt_lift"] = {"status": "contact", "height_px": 0.0}
    store.save_trial(record)
    review_path = directory / "lift_reviews.json"
    atomic_json(review_path, {"schema_version": 1, "history": [{"status": "lifted"}]})
    originals = {
        path: path.read_bytes() for path in (manifest_path, directory / "trial.json", review_path)
    }

    runner.connect()
    until("ready")
    runner.resume(store.directory)
    until("gate")
    plan = runner.store.plan.to_dict()
    assert "measure_belt_lift" not in plan
    assert "belt_lift_threshold_px" not in plan
    dataset = DatasetReader([runner.store])
    row = next(dataset.rows())
    assert row["label"] == record["evaluation"]["label"]
    csv_path = tmp_path / "results.csv"
    assert dataset.export_csv(csv_path) == 2
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        fields = csv.DictReader(stream).fieldnames
    assert not any(field.startswith(("lift_", "automatic_lift_")) for field in fields)
    for path, contents in originals.items():
        assert path.read_bytes() == contents


def test_older_plans_default_to_no_optional_measurements(experiment):
    runner, _, _, _, _, _ = experiment
    saved = runner.store.plan.to_dict()
    saved.pop("measure_angular_velocity")
    saved.pop("measure_shape_features")
    plan = ExperimentPlan.from_dict(saved)
    assert not plan.measure_angular_velocity
    assert not plan.measure_shape_features
    runner.check_capture_support(plan)


def test_pulse_limited_attempts_wait_for_their_own_camera_arm(
    experiment, plan_assets, tmp_path, monkeypatch
):
    runner, _, vision, _, until, _ = experiment
    caps, start = vision.capabilities, vision.start
    requests = []

    def observe(*args, buffer_following=False, previous_trial_id=None, **kwargs):
        requests.append((args[1], buffer_following, previous_trial_id))
        return start(*args, **kwargs)

    monkeypatch.setattr(vision, "capabilities", lambda: caps() | {"presence_trial_handoff": True})
    monkeypatch.setattr(vision, "start", observe)
    compact(experiment, plan_assets, tmp_path, capture_start_mode="presence")
    runner.confirm()
    until("gate")

    first, second, third, fourth = requests
    assert all(request[1:] == (False, None) for request in (first, second, third, fourth))


@pytest.mark.parametrize("pause_next", [False, True])
def test_next_pulse_waits_for_fresh_camera_while_previous_video_finishes(
    experiment, plan_assets, tmp_path, monkeypatch, pause_next
):
    runner, pressure, vision, clock, until, _ = experiment
    caps, start, trial = vision.capabilities, vision.start, vision.trial
    requests = []
    allow_second_pulse = False
    finish_first_video = False
    old_read_started, release_old_read = threading.Event(), threading.Event()

    def observe(*args, **kwargs):
        assert kwargs["overlap_save"]
        requests.append(args[1])
        return start(*args, **kwargs)

    def delayed(trial_id):
        if len(requests) == 2 and trial_id == requests[1] and not allow_second_pulse:
            return {"status": "armed", "ready_for_pulse": False}
        result = trial(trial_id)
        if trial_id == requests[0] and result["status"] == "completed" and not finish_first_video:
            if runner.previous_trial:
                old_read_started.set()
                if not release_old_read.wait(5):
                    raise TimeoutError("Test did not release preceding video status request")
            return {"status": "saving", "successor_available": True}
        return result

    monkeypatch.setattr(vision, "capabilities", lambda: caps() | {"review_video_overlap": True})
    monkeypatch.setattr(vision, "start", observe)
    monkeypatch.setattr(vision, "trial", delayed)
    runner.end_campaign(False, runner.store.directory)
    runner.connect()
    until("ready")
    plan, assets = plan_assets
    plan = replace(
        plan,
        storage_profile="review_video_v1",
        capture_start_mode="presence",
        presence_confirm_seconds=0.1,
    )
    runner.create(tmp_path / "overlap", plan, assets, {})
    until("gate")
    runner.confirm()
    until("waiting")
    runner.conveyor(True)
    for _ in range(120):
        clock[0] += 0.05
        runner.tick()
        if len(requests) == 2:
            break
        time.sleep(0.001)
    assert len(requests) == 2
    try:
        runner.tick()
        assert old_read_started.wait(2)
        assert runner.state == "arming" and pressure.training_pulse_array == 0
        assert runner.previous_trial.record["trial_id"] == requests[0]
        assert runner.store.next_slot() == 0
        allow_second_pulse = True
        until("waiting")
        assert pressure.training_pulse_array == plan.array_index and runner.previous_trial

        if pause_next:
            runner.pause()
    finally:
        finish_first_video = True
        release_old_read.set()
    until("paused" if pause_next else "gate")
    first, second = runner.store.trials()
    assert [first["trial_id"], second["trial_id"]] == requests
    assert second["overlaps_previous_video"]
    assert second["training_camera_ready_utc"] <= second["training_pulse_granted_utc"]
    assert first["training_pulse_completed"] and first["resolution"] == "accepted"
    if pause_next:
        assert second["status"] == "aborted"
        assert not second["training_pulse_completed"]
        assert pressure.training_pulse_array == 0
    else:
        assert second["training_pulse_completed"] and second["resolution"] == "accepted"


@pytest.mark.parametrize("enabled", [False, True])
def test_shape_csv_respects_campaign_and_export_choice(
    experiment, plan_assets, tmp_path, monkeypatch, enabled
):
    store = compact(experiment, plan_assets, tmp_path, measure_shape_features=enabled)
    assert store.manifest["plan"]["measure_shape_features"] is enabled
    calls = []

    def measure(campaign):
        calls.append(campaign.campaign_id)
        return {"reference_volume_mm3": 24000.0}

    monkeypatch.setattr("bibazu_autotune_training.dataset.campaign_shape_features", measure)
    dataset = DatasetReader([store])
    assert list(dataset.rows())
    assert not calls
    path = tmp_path / "shape.csv"
    for override, expected in ((None, enabled), (False, False), (True, True)):
        calls.clear()
        assert dataset.export_csv(path, include_shape_features=override) == 2
        header = path.read_text(encoding="utf-8-sig").splitlines()[0]
        assert ("feature_shape_reference_volume_mm3" in header) is expected
        assert calls == ([store.campaign_id] if expected else [])


def test_velocity_follows_the_measured_range_in_review_and_export(
    experiment, plan_assets, tmp_path
):
    store = compact(experiment, plan_assets, tmp_path, measure_angular_velocity=True)
    stored = store.trials()
    trial_id = stored[0]["trial_id"]
    automatic = stored[0]["evaluation"]
    fields = (f"outcome_{MAX_FIELD}", f"outcome_{MEAN_FIELD}")
    outcomes = [automatic[MAX_FIELD], automatic[MEAN_FIELD]]
    assert outcomes == pytest.approx([281.25, 281.25], rel=0.025)
    directory = store.trial_directory(trial_id)
    original = (directory / "trial.json").read_bytes()
    rows = store.angle_measurements(trial_id)
    store.save_angle_review(trial_id, 0, len(rows) - 1, "Vollständige Bewegung geprüft")
    exported = tmp_path / "velocity.csv"
    assert DatasetReader([store]).export_csv(exported) == 2
    with exported.open(encoding="utf-8-sig", newline="") as stream:
        row = next(row for row in csv.DictReader(stream) if row["trial_id"] == trial_id)
    assert [float(row[key]) for key in fields] == pytest.approx(outcomes)
    store.save_manual_angles(trial_id, 95, 90, {"initial": None, "peak": None, "final": None})
    reviewed = next(row for row in DatasetReader([store]).rows() if row["trial_id"] == trial_id)
    assert [reviewed[key] for key in fields] == [None, None]
    assert reviewed["label"] == automatic["label"]
    assert not reviewed["excluded"]
    assert (directory / "trial.json").read_bytes() == original


def test_compact_capture_is_not_copied_and_deletion_preserves_training_data(
    experiment, plan_assets, tmp_path, monkeypatch
):
    from bibazu_autotune_training import storage

    def no_copy(*args):
        raise AssertionError("Compact capture must not copy images")

    monkeypatch.setattr(storage.shutil, "copyfile", no_copy)
    store = compact(experiment, plan_assets, tmp_path)
    records = store.trials()
    assert len(records) == 2
    assert not list(store.directory.rglob("*.npy"))
    assert len(list(store.directory.rglob("*.mp4"))) == 2
    record = records[0]
    directory = store.trial_directory(record["trial_id"])
    video = directory / "clip/review.mp4"
    assert Path(record["original_clip_path"]) == directory / "clip"
    manifest = read_json(directory / "clip/manifest.json")
    images = VideoFrames(video.parent, manifest)
    assert images[20].shape == (192, 256, 3)
    assert images[0].shape == (192, 256, 3)
    with pytest.raises(ValueError, match="gespeicherter Prüfung"):
        store.delete_review_video(record["trial_id"])
    store.annotate(record["trial_id"], "flipped", False, "Visuell geprüft")
    before = {
        name: (directory / name).read_bytes()
        for name in ("trial.json", "measurements.csv", "annotations.json")
    }
    row_before = list(DatasetReader([store]).classifier_rows())
    assert store.delete_review_video(record["trial_id"]) > 0
    assert not video.exists()
    assert all((directory / name).read_bytes() == data for name, data in before.items())
    assert list(DatasetReader([store]).classifier_rows()) == row_before
    assert read_json(directory / "clip/manifest.json")["media"]["state"] == "deleted"
    assert len(VideoFrames(video.parent, read_json(video.parent / "manifest.json"))) == 0
    assert (store.trial_directory(records[1]["trial_id"]) / "clip/review.mp4").exists()


def test_low_space_pauses_before_recording_or_applying_new_parameters(experiment, monkeypatch):
    from bibazu_autotune_training import storage

    runner, pressure, vision, clock, until, events = experiment
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: type("D", (), {"free": 10})())
    runner.confirm()
    until("paused")
    assert not vision.trials
    assert runner.store.trials()[0]["status"] == "interrupted"
    assert not any(a["enabled"] for a in pressure.parameters["arrays"])
    assert pressure.session_id is not None


def test_failed_video_deletion_keeps_file_and_records_failure(
    experiment, plan_assets, tmp_path, monkeypatch
):
    store = compact(experiment, plan_assets, tmp_path)
    trial_id = store.trials()[0]["trial_id"]
    store.annotate(trial_id, "flipped", False, "Geprüft")
    directory = store.trial_directory(trial_id) / "clip"
    unlink = Path.unlink

    def locked(path, *args, **kwargs):
        if path == directory / "review.mp4":
            raise PermissionError("Video is open elsewhere")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked)
    with pytest.raises(PermissionError):
        store.delete_review_video(trial_id)
    assert (directory / "review.mp4").exists()
    assert read_json(directory / "manifest.json")["media"]["state"] == "available"


def test_video_deletion_never_selects_legacy_frames(experiment):
    runner, pressure, vision, clock, until, events = experiment
    runner.confirm()
    until("waiting")
    runner.conveyor(True)
    until("gate")
    record = runner.store.trials()[0]
    runner.store.annotate(record["trial_id"], "flipped", False, "Legacy geprüft")
    assert not runner.store.reviewed_videos()
    with pytest.raises(ValueError):
        runner.store.delete_review_video(record["trial_id"])
    assert list(runner.store.trial_directory(record["trial_id"]).rglob("*.npy"))


@pytest.mark.parametrize("published", [False, True])
def test_recovery_accepts_complete_pending_video_without_recopying(
    experiment, plan_assets, tmp_path, published
):
    store = compact(experiment, plan_assets, tmp_path)
    record = store.trials()[0]
    clip = store.trial_directory(record["trial_id"]) / "clip"
    pending = clip.with_name("clip.tmp")
    if not published:
        clip.rename(pending)
    record.pop("clip")
    record.update(status="recording", resolution=None)
    store.save_trial(record)
    store.interrupt_unfinished()
    result = next(r for r in store.trials() if r["trial_id"] == record["trial_id"])
    assert result["status"] == "aborted"
    assert result["clip"] == "clip"
    assert (clip / "review.mp4").is_file()
    assert not pending.exists()


def test_resume_recovers_journal_of_interrupted_new_capture(experiment):
    import json

    from bibazu_autotune.engine import atomic_json

    runner, pressure, vision, clock, until, events = experiment
    store = runner.store
    record = {
        "trial_id": "e" * 32,
        "campaign_id": store.campaign_id,
        "slot": 0,
        "point_index": 0,
        "repetition": 1,
        "created_utc": "2026-01-01",
        "status": "interrupted",
        "storage_profile": "review_video_v1",
        "requested_parameters": store.plan.parameters_at(store.plan.points()[0]),
    }
    store.save_trial(record)
    directory = store.trial_directory(record["trial_id"])
    pending = directory / "clip.tmp"
    pending.mkdir()
    atomic_json(
        directory / "capture-request.json",
        {"format": "review_video_v1", "run_id": store.campaign_id, "trial_id": record["trial_id"]},
    )
    atomic_json(
        pending / "capture.json",
        {
            "trigger_timestamp": 0,
            "metadata": {"run_id": store.campaign_id, "trial_id": record["trial_id"]},
        },
    )
    with (pending / "measurements.jsonl").open("w") as stream:
        for index in range(5):
            stream.write(
                json.dumps(
                    {
                        "video_frame_index": index,
                        "timestamp": index * 0.02,
                        "frame_id": index,
                        "measurement": {"angle_deg": 0.0},
                    }
                )
                + "\n"
            )
        stream.write('{"video_frame_index":')
    store.interrupt_unfinished()
    result = next(r for r in store.trials() if r["trial_id"] == record["trial_id"])
    assert result["status"] == "aborted"
    assert result["clip"] == "clip"
    assert (directory / "measurements.csv").is_file()
    assert read_json(directory / "clip/manifest.json")["frame_count"] == 5
