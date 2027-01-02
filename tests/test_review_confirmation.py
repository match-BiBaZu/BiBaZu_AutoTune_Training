"""Bulk confirmation preserves manual decisions and raw records, across table filters."""

import os
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_experiments import plan_assets as plan_assets

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from bibazu_autotune.analytical_model import ModelConfiguration
from bibazu_autotune.engine import atomic_json
from bibazu_autotune.ml.features import model_coefficients
from bibazu_autotune.pressure_reference_view import REFERENCE_COLOR
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QApplication, QMessageBox, QPushButton

from bibazu_autotune_training.grid_overview import GridOverviewDialog, archived_predictions
from bibazu_autotune_training.models import BAD_REVIEW_REASON, GOOD_REVIEW_REASON, SweepRange
from bibazu_autotune_training.review import ReviewPage
from bibazu_autotune_training.storage import CampaignStore, read_json


@pytest.fixture
def review_case(tmp_path, plan_assets, monkeypatch, qt_application):
    plan, assets = plan_assets
    store = CampaignStore.create(tmp_path / "campaigns", plan, assets=assets)
    records = []
    for index in range(5):
        record = {
            "trial_id": uuid4().hex,
            "slot": index,
            "point_index": index // 2,
            "repetition": index % 2 + 1,
            "created_utc": f"2026-11-18T00:00:0{index}",
            "requested_parameters": plan.parameters_at(plan.points()[index // 2]),
            "status": "completed",
            "resolution": "accepted" if index < 4 else "uncertain",
            "evaluation": {
                "quality": "valid" if index < 4 else "review_required",
                "label": "flipped" if index < 4 else None,
                "reasons": [] if index < 4 else ["interrupted_rotation"],
                "rotation_deg": 90.0 if index < 4 else None,
                "max_rotation_deg": 90.0 if index < 4 else None,
            },
        }
        store.save_trial(record)
        records.append(record)
    store.annotate(records[1]["trial_id"], "not_flipped", False, "Manuell korrigiert")
    store.annotate(records[2]["trial_id"], "flipped", True, "Manuell ausgeschlossen")
    errors, changes = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    page = ReviewPage()
    page.review_changed.connect(changes.append)
    page.load(store.directory)
    yield page, store, records, errors, changes
    page.close()
    page.deleteLater()
    qt_application.sendPostedEvents(page, QEvent.Type.DeferredDelete)


def test_review_sort_keeps_numeric_order_selection_and_row_actions(review_case):
    page, store, records, errors, _ = review_case
    combinations = [(2500, 100), (2500, 25), (1000, 100), (500, 50), (2500, 25)]
    for record, (pressure, duration) in zip(records, combinations, strict=True):
        array = record["requested_parameters"]["arrays"][store.plan.array_index - 1]
        array.update(pressure_mbar=pressure, pulse_duration_ms=duration)
        store.save_trial(record)
    page.refresh()
    page.table.selectRow(1)

    def assert_order(*indices):
        expected = [records[i]["trial_id"] for i in indices]
        assert [row["trial_id"] for row in page.records] == expected
        assert [
            (int(page.table.item(i, 2).text()), int(page.table.item(i, 3).text()))
            for i in range(len(indices))
        ] == [combinations[i] for i in indices]

    page.sort_by.setCurrentText("Druck, dann Impulsdauer")
    assert_order(3, 2, 1, 4, 0)
    page.sort_direction.click()
    assert_order(0, 1, 4, 2, 3)
    page.sort_by.setCurrentText("Impulsdauer, dann Druck")
    assert_order(0, 2, 3, 1, 4)
    page.sort_direction.click()
    assert_order(1, 4, 3, 2, 0)
    assert page.selected()["trial_id"] == records[1]["trial_id"]

    actions = page.table.cellWidget(2, 8)
    exclude = next(
        button for button in actions.findChildren(QPushButton) if button.text() == "Ungültig"
    )
    exclude.click()
    assert store.annotation(records[3]["trial_id"])["excluded"]
    assert_order(1, 4, 3, 2, 0)
    page.filter.setCurrentText("Ausgeschlossen")
    assert_order(3, 2)
    page.filter.setCurrentText("Alle Versuche")
    page.sort_by.setCurrentText("Aufnahmereihenfolge")
    assert_order(0, 1, 2, 3, 4)
    assert not errors


def test_grid_overview_stays_open_during_review_and_updates_counts(review_case):
    page, _, _, errors, _ = review_case
    page.show()
    page.filter.setCurrentText("Ausgeschlossen")
    assert len(page.records) == 1
    page.grid_overview_button.click()
    dialog = page.grid_overview_dialog
    assert dialog.isVisible()
    assert QApplication.activeModalWidget() is None
    grid = dialog.table.model()
    assert grid.headerData(0, Qt.Orientation.Vertical) == "2100 mbar"
    assert grid.headerData(1, Qt.Orientation.Horizontal) == "110 ms"
    assert grid.data(grid.index(1, 0)) == "1/1/0"
    assert grid.data(grid.index(1, 1)) == "0/1/0"
    assert grid.data(grid.index(0, 0)) == "0/0/0"
    assert "1 ausgeschlossen" in grid.data(grid.index(1, 1), Qt.ItemDataRole.ToolTipRole)
    assert grid.data(grid.index(0, 1)) == "0/0/0"
    assert "1 zu prüfen" in grid.data(grid.index(0, 1), Qt.ItemDataRole.ToolTipRole)
    assert grid.references == [None, None]
    assert "nicht verfügbar" in dialog.reference_legend.text()
    assert not dialog.reference_legend.isEnabled()

    dialog.bounds[1].setValue(2500)
    dialog.bounds[2].setValue(90)
    assert grid.pressures[-1] == 2500
    assert grid.durations == [90, 100, 110]
    assert grid.data(grid.index(0, 0)) == "—"
    page.filter.setCurrentText("Zu prüfen")
    actions = page.table.cellWidget(0, 8)
    overflip = next(
        button for button in actions.findChildren(QPushButton) if button.text() == "Overflipped"
    )
    overflip.click()
    assert dialog.isVisible()
    assert page.table.rowCount() == 0
    grid = dialog.table.model()
    assert grid.data(grid.index(4, 2)) == "0/0/1"
    assert "0 zu prüfen" in grid.data(grid.index(4, 2), Qt.ItemDataRole.ToolTipRole)
    assert grid.pressures[-1] == 2500
    assert grid.durations[0] == 90

    dialog.close()
    assert not dialog.isVisible()
    page.grid_overview_button.click()
    assert page.grid_overview_dialog is dialog and dialog.isVisible()
    assert dialog.table.model().pressures[-1] == 2500
    dialog.reset_range_button.click()
    assert dialog.table.model().pressures == [2000, 2100]
    assert dialog.table.model().durations == [100, 110]
    assert not errors


def test_archived_reference_pressure_uses_recorded_calibration():
    durations = [20, 30, 40]
    values = {str(t): {"pressure": {"gauge_pa": 200000}} for t in durations}
    plan = SimpleNamespace(
        snapshot={
            "configuration": {"pressure_scale_a": 1.5485, "pressure_scale_b_pa": 43216.7},
            "analytical_by_duration": values,
        }
    )
    observations = {t: set() for t in durations}
    legacy = archived_predictions(plan, durations, observations)
    assert [legacy[t][1] for t in durations] == pytest.approx([3529.167] * 3)
    plan.snapshot["configuration"] = model_coefficients(ModelConfiguration())
    current = archived_predictions(plan, durations, observations)
    assert [current[t][1] for t in durations] == pytest.approx([4121.689, 3619.504, 3529.167])


def test_grid_overview_shows_archived_and_scaled_reference(plan_assets, tmp_path, qt_application):
    plan, _ = plan_assets
    plan = replace(
        plan,
        additional_pressures_mbar=(2020,),
        snapshot={
            **plan.snapshot,
            "configuration": {"pressure_scale_a": 2.0, "pressure_scale_b_pa": 1000},
            "analytical_by_duration": {
                "100": {"pressure": {"gauge_pa": 100000}, "sps_pressure": {"gauge_pa": 208000}},
                "110": {"pressure": {"gauge_pa": 100000}},
            },
        },
    )
    dialog = GridOverviewDialog(SimpleNamespace(plan=plan, directory=tmp_path), [])
    dialog.show()
    try:
        qt_application.processEvents()
        table = dialog.table
        grid = table.model()
        assert grid.pressures == [2000, 2020, 2100]
        assert grid.references == [2080, 2010]
        header = grid.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole)
        assert "1000.00 mbar Überdruck" in header
        assert "2080.00 mbar" in header
        assert "Analytischer SPS-Druck 2010.00 mbar" in grid.data(
            grid.index(0, 1), Qt.ItemDataRole.ToolTipRole
        )
        first, second = [table.visualRect(grid.index(row, 0)).center() for row in (1, 0)]
        x = first.x()
        y = round(first.y() + (second.y() - first.y()) * 0.75)
        image = table.viewport().grab().toImage()
        assert any(
            image.pixelColor(x + dx, y + dy) == REFERENCE_COLOR
            for dx in range(-2, 3)
            for dy in range(-2, 3)
        )
        dialog.reference_legend.setChecked(False)
        image = table.viewport().grab().toImage()
        assert all(
            image.pixelColor(x + dx, y + dy) != REFERENCE_COLOR
            for dx in range(-2, 3)
            for dy in range(-2, 3)
        )
    finally:
        dialog.close()


def test_grid_overview_expands_reference_and_keeps_acquired_bounds(
    plan_assets, tmp_path, qt_application
):
    plan, _ = plan_assets
    plan = replace(
        plan,
        pulse=SweepRange(90, 100, 10),
        snapshot={
            **plan.snapshot,
            "analytical_by_duration": {
                "90": {"sps_pressure": {"gauge_pa": 240000}},
                "100": {"sps_pressure": {"gauge_pa": 160000}},
            },
        },
    )
    dialog = GridOverviewDialog(SimpleNamespace(plan=plan, directory=tmp_path), [])
    dialog.show()
    try:
        qt_application.processEvents()
        grid = dialog.table.model()
        assert grid.pressures == [2000, 2100]
        assert grid.durations == [90, 100]
        assert dialog.fit_reference_button.isEnabled()
        dialog.fit_reference_button.click()
        assert grid.pressures == list(range(1600, 2401, 100))
        assert grid.references == [2400, 1600]
        assert grid.data(grid.index(8, 1)) == "—"
        assert "1600.00 mbar" in grid.data(grid.index(8, 1), Qt.ItemDataRole.ToolTipRole)
        assert grid.data(grid.index(4, 0)) == "0/0/0"
        assert not dialog.fit_reference_button.isEnabled()
        dialog.bounds[1].setValue(6000)
        assert grid.headerData(0, Qt.Orientation.Vertical) == "6000 mbar"
        assert grid.headerData(grid.columnCount() - 1, Qt.Orientation.Horizontal) == "100 ms"
        dialog.bounds[2].setValue(70)
        assert grid.durations == [70, 80, 90, 100]
        assert grid.references == [None, None, 2400, 1600]
        dialog.reset_range_button.click()
        assert grid.pressures == [2000, 2100]
        assert grid.durations == [90, 100]
        assert dialog.fit_reference_button.isEnabled()

        dialog.bounds[1].setValue(6000)
        other_plan = replace(
            plan,
            pressure=SweepRange(5000, 5100, 100),
            snapshot={
                **plan.snapshot,
                "analytical_by_duration": {
                    "90": {"sps_pressure": {"gauge_pa": 100000}},
                    "100": {"sps_pressure": {"gauge_pa": 90000}},
                },
            },
        )
        dialog.update_grid(SimpleNamespace(plan=other_plan, directory=tmp_path / "other"), [])
        grid = dialog.table.model()
        assert grid.pressures == [5000, 5100]
        dialog.fit_reference_button.click()
        qt_application.processEvents()
        assert grid.pressures[0] == 900
        cell = dialog.table.visualRect(grid.index(grid.pressure_rows.index(1000), 0))
        assert dialog.table.viewport().rect().contains(cell.center())
    finally:
        dialog.close()


@pytest.mark.parametrize("decision", ["Flipped", "Ungültig"])
def test_review_count_is_campaign_wide_and_updates_after_decision(review_case, decision):
    page, _, _, errors, _ = review_case
    assert page.pending_summary.text() == "Noch zu prüfen · 1"
    page.filter.setCurrentText("Ausgeschlossen")
    assert page.pending_summary.text() == "Noch zu prüfen · 1"
    page.filter.setCurrentText("Zu prüfen")
    assert page.table.rowCount() == 1
    actions = page.table.cellWidget(0, 8)
    button = next(item for item in actions.findChildren(QPushButton) if item.text() == decision)
    button.click()
    assert page.table.rowCount() == 0
    assert page.pending_summary.text() == "Noch zu prüfen · 0"
    assert not errors


def test_quick_review_updates_only_edited_row_and_reuses_other_widgets(review_case, monkeypatch):
    page, store, records, errors, changes = review_case
    other_actions = page.table.cellWidget(1, 8)
    edited_actions = page.table.cellWidget(4, 8)

    def unexpected_scan():
        raise AssertionError("Eine Einzelprüfung darf nicht die gesamte Kampagne einlesen.")

    monkeypatch.setattr(page.store, "trials", unexpected_scan)
    page.quick_review(records[4]["trial_id"], "not_flipped")
    assert store.annotation(records[4]["trial_id"])["label"] == "not_flipped"
    assert page.table.cellWidget(1, 8) is other_actions
    assert page.table.cellWidget(4, 8) is edited_actions
    assert page.selected()["trial_id"] == records[4]["trial_id"]
    assert page.pending_summary.text() == "Noch zu prüfen · 0"
    assert page.table.item(4, 4).text() == "not_flipped"
    assert changes == [str(store.directory)]
    page.filter.setCurrentText("Zu prüfen")
    assert page.table.rowCount() == 0
    assert not errors


def test_unresolved_trial_marking_takes_precedence_over_repeat(review_case):
    page, store, records, errors, _ = review_case
    assert page.table.item(4, 0).background().color().name() == "#fef3c7"
    for record in records[3:]:
        store.save_trial({**record, "replaces_trial_id": records[0]["trial_id"]})
    page.refresh()

    assert page.table.item(3, 0).background().color().name() == "#dbeafe"
    item = page.table.item(4, 0)
    assert item.background().color().name() == "#fef3c7"
    assert f"Wiederholt Versuch {records[0]['trial_id'][:10]}" in item.toolTip()

    page.quick_review(records[4]["trial_id"], None)
    assert page.table.item(4, 0).background().color().name() == "#dbeafe"
    assert not errors


def test_confirm_automatic_is_campaign_wide_preserves_manual_and_is_idempotent(review_case):
    page, store, records, errors, changes = review_case
    original = {
        r["trial_id"]: (store.trial_directory(r["trial_id"]) / "trial.json").read_bytes()
        for r in records
    }
    manual = {
        r["trial_id"]: (store.trial_directory(r["trial_id"]) / "annotations.json").read_bytes()
        for r in records[1:3]
    }
    page.filter.setCurrentText("Zu prüfen")
    assert len(page.records) == 1
    assert page.confirm_automatic_button.isEnabled()
    page.confirm_automatic_button.click()
    for index in (0, 3):
        assert store.annotation(records[index]["trial_id"])["label"] == "flipped"
        assert not store.annotation(records[index]["trial_id"])["excluded"]
    assert store.annotation(records[4]["trial_id"]) is None
    assert all(
        (store.trial_directory(key) / "annotations.json").read_bytes() == value
        for key, value in manual.items()
    )
    assert all(
        (store.trial_directory(key) / "trial.json").read_bytes() == value
        for key, value in original.items()
    )
    assert changes == [str(store.directory)]
    assert not page.confirm_automatic_button.isEnabled()
    page.confirm_automatic()
    assert changes == [str(store.directory)]
    assert (
        len(
            read_json(store.trial_directory(records[0]["trial_id"]) / "annotations.json")["history"]
        )
        == 1
    )
    assert not errors


def test_bulk_confirmation_reports_partial_failure_and_can_retry(review_case, monkeypatch):
    page, store, records, errors, changes = review_case
    original = page.store.annotate
    failed = records[0]["trial_id"]

    def locked(trial_id, *args):
        if trial_id == failed:
            raise PermissionError("Gesperrt")
        return original(trial_id, *args)

    monkeypatch.setattr(page.store, "annotate", locked)
    page.confirm_automatic_button.click()
    assert store.annotation(failed) is None
    assert store.annotation(records[3]["trial_id"]) is not None
    assert page.confirm_automatic_button.isEnabled()
    assert "Gesperrt" in errors[0]
    assert len(changes) == 1
    monkeypatch.setattr(page.store, "annotate", original)
    page.confirm_automatic_button.click()
    assert store.annotation(failed) is not None
    assert len(changes) == 2
    assert not page.confirm_automatic_button.isEnabled()


def test_repeated_review_clicks_do_not_append_reasons_or_duplicate_history(review_case):
    page, store, records, errors, changes = review_case
    trial_id = records[0]["trial_id"]
    directory = store.trial_directory(trial_id)
    original = (directory / "trial.json").read_bytes()
    path = directory / "annotations.json"
    for label, reason, count in (
        ("flipped", GOOD_REVIEW_REASON, 1),
        (None, BAD_REVIEW_REASON, 2),
        ("overflipped", GOOD_REVIEW_REASON, 3),
    ):
        page.quick_review(trial_id, label)
        assert store.annotation(trial_id)["reason"] == reason
        assert len(read_json(path)["history"]) == count
        saved = path.read_bytes()
        page.quick_review(trial_id, label)
        assert path.read_bytes() == saved
    assert (directory / "trial.json").read_bytes() == original
    assert not errors


def test_review_switch_preserves_custom_note_and_manual_save_is_idempotent(review_case):
    page, store, records, errors, changes = review_case
    trial_id = records[1]["trial_id"]
    page.quick_review(trial_id, None)
    assert store.annotation(trial_id)["reason"] == "Manuell korrigiert; " + BAD_REVIEW_REASON
    page.quick_review(trial_id, "not_flipped")
    assert store.annotation(trial_id)["reason"] == "Manuell korrigiert; " + GOOD_REVIEW_REASON
    path = store.trial_directory(trial_id) / "annotations.json"
    original = path.read_bytes()
    annotation = store.annotation(trial_id)
    for _ in range(2):
        store.annotate(trial_id, annotation["label"], annotation["excluded"], annotation["reason"])
    assert path.read_bytes() == original
    assert not errors


def test_legacy_accumulated_reasons_are_displayed_once_without_rewriting_history(review_case):
    page, store, records, errors, changes = review_case
    trial_id = records[0]["trial_id"]
    path = store.trial_directory(trial_id) / "annotations.json"
    legacy = {
        "label": "flipped",
        "excluded": False,
        "created_utc": "2026-11-18",
        "reason": "; ".join(
            ["Eigene Notiz", GOOD_REVIEW_REASON, BAD_REVIEW_REASON, GOOD_REVIEW_REASON]
        ),
    }
    atomic_json(path, {"schema_version": 1, "history": [legacy]})
    original = path.read_bytes()
    page.refresh()
    assert page.table.item(0, 7).text() == "Eigene Notiz; " + GOOD_REVIEW_REASON
    assert path.read_bytes() == original
    page.quick_review(trial_id, "flipped")
    history = read_json(path)["history"]
    assert history[0] == legacy
    assert history[-1]["reason"] == "Eigene Notiz; " + GOOD_REVIEW_REASON
    assert len(history) == 2
    saved = path.read_bytes()
    page.quick_review(trial_id, "flipped")
    assert path.read_bytes() == saved
    assert not errors


def test_bulk_confirmation_reports_class_changes_even_if_angle_saving_fails(
    review_case, monkeypatch
):
    page, store, records, errors, changes = review_case

    def unavailable(trial_id):
        raise OSError("Winkelbereich konnte nicht gespeichert werden")

    monkeypatch.setattr(page.store, "ensure_review_angles", unavailable)
    page.confirm_automatic_button.click()
    assert store.annotation(records[0]["trial_id"]) is not None
    assert store.annotation(records[3]["trial_id"]) is not None
    assert changes == [str(store.directory)]
    assert "Winkelbereich" in errors[0]
