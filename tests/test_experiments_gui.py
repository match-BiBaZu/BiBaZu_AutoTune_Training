"""Desktop acceptance tests using the isolated simulator and real Qt widgets."""

import os
import time
from types import SimpleNamespace

import pytest
import trimesh

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from bibazu_autotune.geometry import analyze_stl
from bibazu_autotune.ml.features import context_from_snapshot
from bibazu_autotune.ml.material_fill import FILL_FEATURES
from bibazu_autotune.orientation_animation import rotate
from bibazu_autotune.trial_context import manual_context
from bibazu_autotune.workpiece import WorkpieceSelection
from PyQt6.QtCore import QEvent, QSettings, Qt, QTimer
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox, QPushButton
from training_test_support import prepare

from bibazu_autotune_training.app import TrainingWindow
from bibazu_autotune_training.dataset import DatasetReader
from bibazu_autotune_training.demo import DemoVision
from bibazu_autotune_training.physics_informed_features.archived_geometry import campaign_fills
from bibazu_autotune_training.shape_features import mesh_axis
from bibazu_autotune_training.storage import CampaignStore


@pytest.fixture
def training_window(tmp_path, monkeypatch, qt_application):
    class IsolatedSettings(QSettings):
        def __init__(self, *_):
            super().__init__(str(tmp_path / "training.ini"), QSettings.Format.IniFormat)

    monkeypatch.setattr("bibazu_autotune_training.app.QSettings", IsolatedSettings)
    errors = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    window = TrainingWindow(None, "simulation", tmp_path / "campaigns", demo=True)
    window.show()

    def wait(predicate, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            qt_application.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        raise AssertionError(f"State {window.state}; errors {errors}; {window.log.toPlainText()}")

    yield window, wait, errors
    window.close()
    wait(lambda: not window.isVisible())
    window.deleteLater()
    qt_application.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def prepare_candidate(window, wait, tmp_path, *, angle=90):
    # Exercise the existing analytical preparation and new candidate capture together.
    adapter = SimpleNamespace(
        autotune_settings=window.settings,
        editor=window.editor,
        accept_selection=window.settings.accept_selection,
    )
    prepare(adapter, wait, tmp_path, angle=angle)
    window.settings.calculate_model()
    wait(lambda: window.settings.model_result is not None)
    window.select_candidate()
    assert window.candidate is not None


def prepare_campaign(window, wait, tmp_path):
    prepare_candidate(window, wait, tmp_path)
    for pressure in window.pressures[:2]:
        pressure.setValue(2000)
    window.repetitions.setValue(2)
    window.settling.setValue(0)
    window.observable.setChecked(True)
    window.confirm_setup.setChecked(True)
    window.connect_services()
    wait(lambda: window.state == "ready")
    window.create_campaign()
    wait(lambda: window.state == "gate")


def test_window_starts_offline_and_has_five_workspaces(training_window, tmp_path):
    window, wait, errors = training_window
    assert [window.pages.tabText(i) for i in range(window.pages.count())] == [
        "Versuche aufnehmen",
        "Daten prüfen",
        "Wiederholungsrunde",
        "Modelltraining",
        "Modellvalidierung",
    ]
    assert window.repeat_page.isAncestorOf(window.repeat_uncertain_button)
    assert window.repeat_page.isAncestorOf(window.repeat_pressure)
    assert window.repeat_page.isAncestorOf(window.repeat_pulse_duration)
    assert window.repeat_pressure.text() == window.repeat_pulse_duration.text() == "—"
    assert window.repeat_resume_button.isEnabled()
    assert not window.repeat_uncertain_button.isEnabled()
    assert window.state == "disconnected"
    assert window.settling.value() == 2.0
    assert not window.confirm_button.isEnabled()
    assert not (tmp_path / "campaigns").exists()
    assert not errors


def test_repeat_metrics_follow_current_point_through_pause(training_window, tmp_path):
    window, _, _ = training_window
    progress = {
        "slot": 0,
        "total": 4,
        "point": {"index": 0, "pressure_mbar": 2000, "pulse_duration_ms": 100},
        "repetition": 1,
        "repetitions": 1,
        "directory": str(tmp_path),
        "can_skip": True,
        "sweep_slot": 4,
        "repeat_active": True,
        "repeat_remaining": 2,
        "pending_repeats": 2,
    }
    window.handle_event("state", "waiting")
    window.handle_event("progress", progress)
    assert window.repeat_pressure.text() == "2000 mbar"
    assert window.repeat_pulse_duration.text() == "100 ms"

    window.handle_event("state", "paused")
    window.handle_event("progress", progress)
    assert window.repeat_pressure.text() == "2000 mbar"
    assert window.repeat_pulse_duration.text() == "100 ms"

    window.handle_event("state", "applying")
    window.handle_event(
        "progress",
        {
            **progress,
            "slot": 2,
            "point": {"index": 2, "pressure_mbar": 2200, "pulse_duration_ms": 120},
        },
    )
    assert window.repeat_pressure.text() == "2200 mbar"
    assert window.repeat_pulse_duration.text() == "120 ms"

    window.handle_event("state", "complete")
    window.handle_event("progress", {**progress, "slot": 4, "repeat_active": False})
    assert window.repeat_pressure.text() == window.repeat_pulse_duration.text() == "—"


def test_model_training_adds_campaigns_from_output_or_archive(
    training_window, tmp_path, monkeypatch
):
    window, wait, errors = training_window
    output = tmp_path / "configured-output"
    archive = output / "OLD"
    first, second = output / "first", output / "second"
    archived = archive / "group" / "archived"
    for campaign in (first, second, archived):
        campaign.mkdir(parents=True)
        (campaign / "campaign.json").touch()
    (output / "unrelated").mkdir()
    window.output.setText(str(output))
    page = window.training

    page.add_output.click()
    wait(lambda: page.worker is None)
    assert page.selected_paths() == (first, second)
    assert "2 Kampagnen hinzugefügt" in page.status.text()
    assert page.inspect_button.isEnabled()

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(archive))
    page.add_folder.click()
    wait(lambda: page.worker is None)
    assert page.selected_paths() == (first, second, archived)

    page.add_output.click()
    wait(lambda: page.worker is None)
    assert page.selected_paths() == (first, second, archived)
    assert "bereits in der Liste" in page.status.text()

    page.campaigns.item(1).setSelected(True)
    page.remove.click()
    assert page.selected_paths() == (first, archived)
    assert not errors


def test_resume_dialog_shows_camera_difference_and_continues(
    training_window, tmp_path, monkeypatch
):
    window, wait, errors = training_window
    prepare_campaign(window, wait, tmp_path)
    directory = window.campaign_path
    window.release_session()
    wait(lambda: window.state == "disconnected")
    original_state = DemoVision.state
    monkeypatch.setattr(
        DemoVision,
        "state",
        lambda vision: {**original_state(vision), "processing": {"chute_angle_deg": -1.0}},
    )
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: directory)
    original_exec = QMessageBox.exec
    seen = []

    def confirm(dialog):
        seen.append(dialog.detailedText())
        button = next(b for b in dialog.buttons() if b.text() == "Mit aktueller Kamera fortsetzen")
        QTimer.singleShot(0, button.click)
        return original_exec(dialog)

    monkeypatch.setattr(QMessageBox, "exec", confirm)
    window.resume_campaign(connect_if_needed=True)
    wait(lambda: window.state == "gate" and bool(seen))
    assert "Rutschenwinkel im Bild" in seen[0]
    assert window.campaign_path == directory
    assert not errors


def test_camera_direction_follows_manual_and_roadmap_commands(training_window, tmp_path):
    window, wait, errors = training_window
    prepare_candidate(window, wait, tmp_path, angle=-180)
    assert window.direction.currentData() == "transition"
    assert window.direction_hint.text() == "Y -180° → Kameradrehsinn -1"
    window.confirm_setup.setChecked(True)
    assert window.build_plan().classification.camera_direction == -1

    window.direction.setCurrentIndex(window.direction.findData("inverted"))
    assert window.build_plan().classification.camera_direction == 1
    preferences = QSettings(str(tmp_path / "training.ini"), QSettings.Format.IniFormat)
    assert preferences.value("camera_direction/invert_transition", type=bool)
    window.direction.setCurrentIndex(window.direction.findData(-1))
    assert window.build_plan().classification.camera_direction == -1

    manual = window.settings.context
    window.settings.set_context(
        {
            "part_name": manual["part_name"],
            "source_pose_id": "start",
            "target_pose_id": "target",
            "source_quaternion_xyzw": manual["source_quaternion_xyzw"],
            "target_quaternion_xyzw": manual["target_quaternion_xyzw"],
            "commands": [{"axis": "y", "signed_angle_deg": 180}],
        },
        window.settings.path,
    )
    wait(lambda: window.settings.analysis is not None)
    window.direction.setCurrentIndex(window.direction.findData("transition"))
    assert window.direction_hint.text() == "Y +180° → Kameradrehsinn +1"
    window.settings.calculate_model()
    wait(lambda: window.settings.model_result is not None)
    window.select_candidate()
    window.confirm_setup.setChecked(True)
    assert window.build_plan().classification.camera_direction == 1
    assert not errors


def test_extra_settings_are_saved_and_restored(training_window, tmp_path):
    window, wait, errors = training_window
    names = [window.setup.tabText(index) for index in range(window.setup.count())]
    camera = names.index("2 · Kamera und Kampagne")
    assert names[camera - 1 : camera + 2] == [
        "Zusatzfunktionen",
        "2 · Kamera und Kampagne",
        "3 · Durchführung",
    ]
    assert not window.measure_angular_velocity.isChecked()
    assert not window.measure_shape_features.isChecked()
    window.measure_angular_velocity.setChecked(True)
    window.measure_shape_features.setChecked(True)
    prepare_campaign(window, wait, tmp_path)
    store = CampaignStore(window.campaign_path)
    assert store.plan.measure_angular_velocity
    assert store.plan.measure_shape_features
    window.measure_angular_velocity.setChecked(False)
    window.measure_shape_features.setChecked(False)
    window.handle_event("campaign", str(store.directory))
    assert window.measure_angular_velocity.isChecked()
    assert window.measure_shape_features.isChecked()
    window.review.load(store.directory)
    assert window.review.export_shape_features.isChecked()
    window.review.export_shape_features.setChecked(False)
    window.review.refresh()
    assert not window.review.export_shape_features.isChecked()
    assert not errors


def test_row_review_buttons_suggest_and_save_classes(training_window, tmp_path, monkeypatch):
    window, wait, errors = training_window
    prepare_campaign(window, wait, tmp_path)
    window.confirm_button.click()
    wait(lambda: window.state == "waiting")
    window.band_start.click()
    wait(lambda: window.state == "complete")
    store = CampaignStore(window.campaign_path)
    first, second = store.trials()
    first["evaluation"].update(
        label=None, quality="review_required", reasons=["capture_incomplete", "dropped_frames"]
    )
    first["stop_reason"] = "memory_limit"
    store.save_trial(first)
    second["evaluation"].update(label="flipped", quality="valid", reasons=[])
    store.save_trial(second)
    directory = store.trial_directory(first["trial_id"])
    original = {
        name: (directory / name).read_bytes() for name in ("trial.json", "measurements.csv")
    }
    dialogs = []

    def unexpected_class_dialog(*args):
        dialogs.append(args)
        return "", False

    monkeypatch.setattr(QInputDialog, "getItem", unexpected_class_dialog)
    window.open_review()
    QApplication.processEvents()
    review = window.review
    first_id, second_id = first["trial_id"], second["trial_id"]

    def buttons_at(index):
        widget = review.table.cellWidget(index, 8)
        return {button.text(): button for button in widget.findChildren(QPushButton)}

    def checked_at(index):
        return [title for title, button in buttons_at(index).items() if button.isChecked()]

    assert [row["trial_id"] for row in review.records] == [first_id, second_id]
    assert "Aufnahmepuffer voll" in review.table.item(0, 7).text()
    assert list(buttons_at(0)) == ["Not Flipped", "Flipped", "Overflipped", "Ungültig"]
    actions = review.table.cellWidget(0, 8)
    assert review.table.viewport().rect().contains(actions.geometry())
    for button in buttons_at(0).values():
        assert actions.rect().contains(button.geometry())
        assert button.width() >= button.sizeHint().width()
    assert checked_at(0) == []
    assert checked_at(1) == ["Flipped"]
    assert review.table.item(1, 5).text() == "Automatisch gültig"
    assert store.annotation(second_id) is None

    buttons_at(1)["Flipped"].click()
    assert store.annotation(second_id)["label"] == "flipped"
    assert review.table.item(1, 5).text() == "Gültig"
    assert checked_at(1) == ["Flipped"]
    buttons_at(1)["Ungültig"].click()
    assert store.annotation(second_id)["excluded"]
    assert store.annotation(second_id)["label"] == "flipped"
    assert review.selected()["trial_id"] == second_id
    assert review.table.item(1, 5).text() == "Ungültig"
    assert checked_at(1) == ["Ungültig"]
    assert not DatasetReader([store]).classifier_rows()

    buttons_at(0)["Not Flipped"].click()
    assert not store.annotation(first_id)["excluded"]
    assert store.annotation(first_id)["label"] == "not_flipped"
    assert checked_at(0) == ["Not Flipped"]
    assert review.table.item(0, 5).text() == "Gültig · Winkel fehlen"
    assert review.records[0]["angle_review_required"]
    assert all((directory / name).read_bytes() == content for name, content in original.items())
    buttons_at(1)["Overflipped"].click()
    assert checked_at(1) == ["Overflipped"]
    assert review.records[1]["automatic_label"] == "flipped"
    assert {row["label"] for row in DatasetReader([store]).classifier_rows()} == {
        "not_flipped",
        "overflipped",
    }
    assert not dialogs
    assert not errors


def test_full_gui_acquisition_review_and_training_data(training_window, tmp_path):
    window, wait, errors = training_window
    prepare_campaign(window, wait, tmp_path)
    window.confirm_button.click()
    wait(lambda: window.state == "waiting")
    assert "steht" in window.band_label.text()
    window.band_start.click()
    wait(lambda: window.state == "complete")
    store = CampaignStore(window.campaign_path)
    records = store.trials()
    assert len(records) == 2
    assert all(record["resolution"] == "accepted" for record in records)
    assert all(record["analytical"]["pressure"]["gauge_pa"] > 0 for record in records)
    assert store.manifest["assets"][0]["sha256"] == window.settings.analysis.sha256
    assert "läuft" in window.band_label.text()
    window.open_review()
    assert window.review.table.rowCount() == 2
    assert window.review.frames
    window.review.slider.setValue(10)
    assert not window.review.image_label.pixmap().isNull()
    trial_id = window.review.selected()["trial_id"]
    window.review.quick_review(trial_id, "overflipped")
    window.review.quick_review(trial_id, None)
    assert len(DatasetReader([store]).classifier_rows()) == 1
    window.training.add_current.click()
    assert window.training.selected_paths() == (store.directory,)
    window.training.inspect_button.click()
    wait(lambda: window.training.worker is None)
    assert "Simulation" in window.training.report.toPlainText()
    assert not window.training.train_button.isEnabled()
    assert not errors


def test_review_decisions_update_live_repeat_count_and_finish_campaign(
    training_window, tmp_path, monkeypatch
):
    from bibazu_autotune_training import storage

    evaluate = storage.evaluate

    def uncertain(*args, **kwargs):
        result, samples = evaluate(*args, **kwargs)
        result.update(label=None, quality="review_required", reasons=["interrupted_rotation"])
        return result, samples

    monkeypatch.setattr(storage, "evaluate", uncertain)
    window, wait, errors = training_window
    prepare_campaign(window, wait, tmp_path)
    window.confirm_button.click()
    wait(lambda: window.state == "waiting")
    window.band_start.click()
    wait(lambda: window.state == "review_pending")
    assert window.pending_repeats == 2
    window.open_review()
    first, second = window.review.records
    window.review.quick_review(first["trial_id"], "not_flipped")
    wait(lambda: window.pending_repeats == 1)
    window.review.quick_review(second["trial_id"], None)
    store = CampaignStore(window.campaign_path)
    assert store.annotation(second["trial_id"])["excluded"]
    assert len(DatasetReader([store]).classifier_rows()) == 1
    assert window.pending_repeats == 1
    monkeypatch.setattr(storage, "evaluate", evaluate)
    window.release_session()
    wait(lambda: window.state == "disconnected")
    assert window.band_label.text() == "Band: Status unbekannt"
    window.pages.setCurrentWidget(window.repeat_page)
    opened_at = []

    def choose_campaign(_window, _title, directory):
        opened_at.append(directory)
        return str(store.directory)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", choose_campaign)
    window.repeat_resume_button.click()
    wait(lambda: window.state == "review_pending" and window.repeat_uncertain_button.isEnabled())
    assert opened_at == [str(store.directory)]
    assert len(store.trials()) == 2
    assert window.repeat_valid.text() == "1/2"
    assert window.repeat_pending.text() == "1"
    window.repeat_uncertain_button.click()
    wait(lambda: window.state == "waiting")
    window.band_start.click()
    wait(lambda: window.pending_repeats == 0 and window.state == "complete")
    assert not window.repeat_uncertain_button.isEnabled()
    assert window.repeat_valid.text() == "2/2"
    assert window.repeat_pending.text() == "0"
    assert len(store.trials()) == 3
    assert store.trials()[-1]["replaces_trial_id"] == second["trial_id"]
    assert not store.pending_repeats()
    assert len(DatasetReader([store]).classifier_rows()) == 2
    window.open_review()
    review = window.review
    assert review.table.item(1, 0).text() == second["trial_id"][:10]
    item = review.table.item(2, 0)
    assert item.text().endswith(" · Wiederholung")
    assert f"Wiederholt Versuch {second['trial_id'][:10]}" in item.toolTip()
    review.filter.setCurrentText("Wiederholungen")
    assert review.table.rowCount() == 1
    assert review.selected()["replaces_trial_id"] == second["trial_id"]
    assert not errors


def test_review_video_delete_buttons_preserve_curves_labels_and_exports(
    training_window, tmp_path, monkeypatch
):
    window, wait, errors = training_window
    prepare_campaign(window, wait, tmp_path)
    window.confirm_button.click()
    wait(lambda: window.state == "waiting")
    window.band_start.click()
    wait(lambda: window.state == "complete")
    window.open_review()
    review = window.review
    store = review.store
    assert len(list(store.directory.rglob("*.mp4"))) == 2
    assert not review.delete_video_button.isEnabled()
    review.quick_review(review.selected()["trial_id"], "flipped")
    assert review.delete_video_button.isEnabled()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    review.delete_video_button.click()
    assert len(list(store.directory.rglob("*.mp4"))) == 2
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    review.delete_video_button.click()
    assert len(list(store.directory.rglob("*.mp4"))) == 1
    assert "gelöscht" in review.image_label.text()
    assert review.curve.rows
    assert review.slider.isEnabled()  # Archived measurements remain navigable.
    review.table.selectRow(1)
    review.quick_review(review.selected()["trial_id"], "flipped")
    assert review.delete_all_videos_button.isEnabled()
    review.delete_all_videos_button.click()
    assert not list(store.directory.rglob("*.mp4"))
    assert DatasetReader([store]).export_csv(tmp_path / "after-review.csv") == 2
    assert len(DatasetReader([store]).classifier_rows()) == 2
    assert not errors


@pytest.mark.parametrize("delete", [False, True])
def test_campaign_dialog_stops_capture_and_optionally_deletes(
    training_window, tmp_path, monkeypatch, delete
):
    window, wait, errors = training_window
    prepare_campaign(window, wait, tmp_path)
    wait(lambda: all(p.pixmap() and not p.pixmap().isNull() for p in window.run_previews))
    directory = window.campaign_path
    # Resumed campaigns render their archived poses even without a current editor selection.
    window.settings.set_context(None)
    window.load_run_poses(directory)
    wait(lambda: all(p.pixmap() and not p.pixmap().isNull() for p in window.run_previews))
    window.confirm_button.click()
    wait(lambda: window.state == "waiting")

    def choose(dialog):
        title = "Abbrechen und Daten löschen" if delete else "Abbrechen · Daten behalten"
        next(b for b in dialog.buttons() if b.text() == title).click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec", choose)
    window.open_review()
    assert window.review.store is not None
    window.pages.setCurrentIndex(0)
    window.end_campaign_button.click()
    wait(lambda: window.campaign_path is None)
    assert window.state == "disconnected"
    from pathlib import Path

    assert Path(directory).exists() != delete
    if not delete:
        assert CampaignStore(directory).trials()[0]["status"] == "aborted"
    else:
        assert window.review.store is None
    assert not window.end_campaign_button.isEnabled()
    assert not errors


def test_pause_archives_aborted_attempt_and_retry_waits_for_new_part(training_window, tmp_path):
    window, wait, errors = training_window
    prepare_campaign(window, wait, tmp_path)
    window.confirm_button.click()
    wait(lambda: window.state == "waiting")
    window.pause()
    wait(lambda: window.state == "paused")
    records = CampaignStore(window.campaign_path).trials()
    assert len(records) == 1
    assert records[0]["status"] == "aborted"
    assert records[0]["evaluation"]["label"] is None
    assert window.skip_button.isEnabled()
    window.retry_button.click()
    wait(lambda: window.state == "waiting")
    records = CampaignStore(window.campaign_path).trials()
    assert len(records) == 2
    assert records[-1]["replaces_trial_id"] == records[0]["trial_id"]
    assert not errors


def test_space_in_text_field_is_not_a_series_confirmation(training_window, tmp_path):
    window, wait, errors = training_window
    prepare_campaign(window, wait, tmp_path)
    window.pages.setCurrentWidget(window.review)
    window.output.setFocus()
    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ")
    assert not window.eventFilter(window.output, event)
    assert window.state == "gate"
    assert not CampaignStore(window.campaign_path).trials()
    assert not errors


def test_space_confirms_once_even_with_button_focus(training_window, monkeypatch):
    window, wait, errors = training_window
    window.state = "gate"
    window.setup.setCurrentWidget(window.run_page)
    monkeypatch.setattr(window, "isActiveWindow", lambda: True)
    confirmations = []
    monkeypatch.setattr(window, "confirm_series", lambda: confirmations.append(True))
    window.confirm_button.setFocus()
    press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ")
    repeat = QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ", True
    )
    assert window.eventFilter(window.confirm_button, press)
    assert window.eventFilter(window.confirm_button, repeat)
    assert confirmations == [True]


@pytest.mark.parametrize("repeat_timing", ["campaign_end", "series_end"])
def test_automatic_series_can_be_switched_off_during_a_campaign(
    training_window, tmp_path, repeat_timing
):
    window, wait, errors = training_window
    prepare_candidate(window, wait, tmp_path)
    for control, value in zip(window.pressures, (2000, 2200, 100), strict=True):
        control.setValue(value)
    window.repetitions.setValue(2)
    window.settling.setValue(0)
    window.uncertain_repeat_timing.setCurrentIndex(
        window.uncertain_repeat_timing.findData(repeat_timing)
    )
    window.confirm_setup.setChecked(True)
    window.connect_services()
    wait(lambda: window.state == "ready")
    window.create_campaign()
    wait(lambda: window.state == "gate" and window.run_campaign_progress.text() == "0/6")
    assert not window.automatic_series.isChecked()

    window.automatic_series.click()
    wait(lambda: window.state == "waiting")
    window.band_start.click()
    wait(lambda: window.state == "waiting" and window.run_campaign_progress.text() == "2/6")
    window.automatic_series.click()
    wait(lambda: window.confirm_button.isEnabled() and window.run_campaign_progress.text() == "4/6")
    window.confirm_button.click()
    wait(lambda: window.state == "waiting")
    window.automatic_series.click()
    wait(lambda: window.state == "review_pending" and window.run_campaign_progress.text() == "6/6")
    assert window.pending_repeats == 6
    assert not window.confirm_button.isEnabled()
    assert window.repeat_uncertain_button.isEnabled()
    assert not errors


@pytest.mark.parametrize("immediate_offer", [False, True])
def test_gui_continues_uncertain_series_and_offers_deferred_repeat(
    training_window, tmp_path, monkeypatch, immediate_offer
):
    window, wait, errors = training_window
    prepare_candidate(window, wait, tmp_path)
    for control, value in zip(window.pressures, (2000, 2100, 100), strict=True):
        control.setValue(value)
    window.repetitions.setValue(2)
    window.settling.setValue(0.1)
    window.observable.setChecked(False)
    if immediate_offer:
        window.uncertain_repeat_timing.setCurrentIndex(
            window.uncertain_repeat_timing.findData("series_end")
        )
    window.confirm_setup.setChecked(True)
    window.connect_services()
    wait(lambda: window.state == "ready")
    window.create_campaign()
    wait(lambda: window.state == "gate")
    store = CampaignStore(window.campaign_path)
    assert store.plan.uncertain_repeat_timing == (
        "series_end" if immediate_offer else "campaign_end"
    )
    window.confirm_button.click()
    wait(lambda: window.state == "waiting")
    window.band_start.click()
    wait(
        lambda: (
            window.state == ("review_pending" if immediate_offer else "gate")
            and window.confirm_button.isEnabled()
            and not window.motor_pending
        )
    )
    assert len(store.trials()) == 2
    assert len(store.pending_repeats()) == 2
    if immediate_offer:
        monkeypatch.setattr(window, "isActiveWindow", lambda: True)
        window.confirm_button.setFocus()
        QTest.keyClick(window.confirm_button, Qt.Key.Key_Space)
    else:
        window.confirm_button.click()

    wait(lambda: window.state == "review_pending" and window.pending_repeats == 4)
    originals = store.trials()
    assert len(originals) == 4
    assert all(r["replaces_trial_id"] is None for r in originals)
    assert not window.confirm_button.isEnabled()
    assert window.repeat_uncertain_button.isEnabled()
    assert window.defer_uncertain_button.isEnabled()
    window.pages.setCurrentWidget(window.repeat_page)
    window.defer_uncertain_button.click()
    wait(lambda: window.state == "complete")
    assert window.repeat_uncertain_button.isEnabled()
    assert not window.automatic_series.isChecked()
    window.repeat_uncertain_button.click()
    wait(
        lambda: (
            window.repeat_active
            and window.repeat_remaining.text() == "4"
            and window.state in {"applying", "settling", "waiting", "recording"}
        )
    )
    assert window.repeat_pause.isEnabled()
    assert window.repeat_pressure.text() == "2000 mbar"
    assert window.repeat_pulse_duration.text() == "100 ms"
    wait(lambda: window.repeat_active and window.repeat_pressure.text() == "2100 mbar")
    assert window.repeat_pulse_duration.text() == "100 ms"
    wait(
        lambda: (
            window.saved_attempts == 8
            and window.state == "review_pending"
            and not window.repeat_active
        )
    )
    assert window.run_campaign_progress.text() == "4/4"
    assert window.repeat_pending.text() == "4"
    assert window.repeat_remaining.text() == "—"
    assert window.repeat_pressure.text() == window.repeat_pulse_duration.text() == "—"
    assert window.pages.currentWidget() is window.repeat_page
    repeats = store.trials()[4:]
    assert {r["replaces_trial_id"] for r in repeats} == {r["trial_id"] for r in originals}
    assert [r["settling_seconds"] for r in repeats] == [0.1, 0, 0.1, 0]
    assert not errors


def test_impulse_grid_has_pressure_references_and_survives_candidate_selection(
    training_window, tmp_path
):
    window, wait, errors = training_window
    for control, value in zip(window.pulses, (50, 150, 50), strict=True):
        control.setValue(value)
    for control, value in zip(window.pressures, (1000, 2000, 100), strict=True):
        control.setValue(value)
    prepare_candidate(window, wait, tmp_path)
    first_page = window.setup.widget(0)
    assert first_page.isAncestorOf(window.pulses[0])
    assert first_page.isAncestorOf(window.pressures[0])
    assert first_page.isAncestorOf(window.reference_table)
    assert [control.value() for control in window.pulses] == [50, 150, 50]
    assert [control.value() for control in window.pressures] == [1000, 2000, 100]
    assert window.reference_table.rowCount() == 3
    window.confirm_setup.setChecked(True)
    plan = window.build_plan()
    preview = window.raster_summary.toPlainText().splitlines()[1].split(" → ")
    assert preview[:6] == [
        "1000 mbar / 50 ms",
        "1000 mbar / 100 ms",
        "1000 mbar / 150 ms",
        "1100 mbar / 150 ms",
        "1100 mbar / 100 ms",
        "1100 mbar / 50 ms",
    ]
    assert preview[:6] == [
        f"{point.pressure_mbar} mbar / {point.pulse_duration_ms} ms" for point in plan.points()[:6]
    ]
    pressures = []
    for row, duration in enumerate((50, 100, 150)):
        analytical = plan.snapshot["analytical_by_duration"][str(duration)]
        assert window.reference_table.item(row, 0).data(Qt.ItemDataRole.UserRole) == duration
        pressure = window.reference_table.item(row, 1).data(Qt.ItemDataRole.UserRole)
        pressures.append(pressure)
        assert pressure == pytest.approx(analytical["pressure"]["gauge_pa"] / 100)
        assert window.reference_table.item(row, 2).data(Qt.ItemDataRole.UserRole) == pytest.approx(
            analytical["sps_pressure"]["gauge_pa"] / 100
        )
    assert pressures[0] > pressures[1] > pressures[2]
    # Pressure bounds do not affect the analytical reference for an impulse duration.
    window.pressures[1].setValue(0)
    assert window.reference_table.rowCount() == 3
    window.pulses[2].setValue(40)
    assert window.reference_table.rowCount() == 0
    assert "Endwert" in window.reference_status.text()
    window.pulses[2].setValue(50)
    assert window.reference_table.rowCount() == 3
    window.settings.model_panel.fields["spread_angle_deg"][0].setValue(1)
    assert window.reference_table.rowCount() == 0
    assert window.candidate is None
    assert not errors


def test_point_contact_survives_training_campaign_archive(training_window, tmp_path):
    window, wait, errors = training_window
    mesh = tmp_path / "cylinder.stl"
    trimesh.creation.cylinder(radius=10, height=80, sections=64).export(mesh)
    window.settings.density.setText("1200")
    analysis = analyze_stl(mesh, density=1200)
    source = rotate([0, 0, 0, 1], "y", 90)
    context = manual_context(
        mesh.stem,
        analysis.sha256,
        source,
        rotate(source, "y", 90),
        rotation_axis="y",
        signed_angle_deg=90,
    )
    window.settings.accept_selection(WorkpieceSelection(context, mesh, "mm", analysis))
    for row in window.editor.rows:
        row["pulse_duration_ms"].setValue(500)
    for control in window.pulses[:2]:
        control.setValue(500)
    window.settings.calculate_model()
    wait(lambda: window.settings.model_result is not None)
    window.select_candidate()
    assert window.candidate.mechanics.edge_m is None
    window.observable.setChecked(True)
    window.confirm_setup.setChecked(True)
    window.connect_services()
    wait(lambda: window.state == "ready")
    window.create_campaign()
    wait(lambda: window.state == "gate")

    store = CampaignStore(window.campaign_path)
    plan = store.plan
    snapshot = plan.snapshot
    candidate = snapshot["candidate"]
    assert candidate["mechanics"]["edge_m"] is None
    assert candidate["turn"]["axis"] == "y"
    pivot, direction = mesh_axis(analysis, plan.context, candidate)
    assert pivot == pytest.approx((10, 0, 40))
    assert direction == pytest.approx((0, 1, 0))
    features = context_from_snapshot(snapshot, plan.parameters, plan.array_index)
    expected = snapshot["analytical_by_duration"]["500"]["pressure"]["gauge_pa"] / 100
    assert features.analytical_gauge(500) == pytest.approx(expected)
    fills = campaign_fills(store, features.configuration)
    assert len(fills) == len(FILL_FEATURES)
    assert all(0 <= fill <= 1 for fill in fills)
    assert not errors
