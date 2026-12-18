"""Recorded angle plots and a small, usable dataset review surface."""

from __future__ import annotations

import csv
from dataclasses import replace
from operator import itemgetter

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .angular_velocity import MAX_FIELD, MEAN_FIELD
from .classification import evaluate
from .dataset import DatasetReader
from .grid_overview import GridOverviewDialog
from .manual_angle_editor import ManualAngleEditor
from .models import AUTOMATIC_REVIEW_REASON, LABELS, current_review_reason
from .review_angles import interval_evaluation, suggested_interval
from .storage import CampaignStore, inside, read_json
from .video import VideoFrames


def quality_explanation(row):
    reasons = {
        "capture_incomplete": "Aufnahme unvollständig",
        "training_pulse_unconfirmed": "SPS hat keinen vollständigen Druckimpuls bestätigt",
        "dropped_frames": "Bilder im Aufnahmepuffer verworfen",
        "observability_not_confirmed": "Sichtbarkeit der Drehung nicht bestätigt",
        "no_valid_angles": "Keine gültigen Winkel erkannt",
        "no_stable_initial_pose": "Keine stabile Ausgangspose erkannt",
        "no_stable_final_pose": "Keine stabile Endpose erkannt",
        "interrupted_rotation": "Winkelverfolgung unterbrochen (Mess- oder Bildlücke)",
        "insufficient_observation": "Zu kurze Beobachtung zwischen Ausgangs- und Endpose",
    }
    messages = [reasons.get(code, code) for code in row["quality_reasons"].split(";") if code]
    warnings = {
        "rest_gap_bridged": "Kurze Messlücke in bestätigter Ruhephase toleriert",
        "unusable_prefix_ignored": "Unbrauchbaren Vorlauf außerhalb der Auswertung belassen",
        "unusable_suffix_ignored": "Unbrauchbaren Nachlauf außerhalb der Auswertung belassen",
        "resting_suffix_ignored": (
            "Nachlauf mit Bildlücken nach durchgehend gemessener Endlage ausgeklammert"
        ),
        "opposite_target_rotation": (
            "Zielwinkel im entgegengesetzten Drehsinn gemessen. Kameradrehsinn prüfen"
        ),
        "memory_limit_after_stable_final_pose": (
            "Speicherabbruch nach beobachteter Bewegung und stabiler Endpose toleriert"
        ),
    }
    messages.extend(
        "Hinweis: " + warnings.get(code, code)
        for code in row.get("quality_warnings", "").split(";")
        if code
    )
    stop = row.get("stop_reason")
    if stop and stop != "part_left":
        messages.append(
            "Aufnahmeende: "
            + {
                "memory_limit": "Aufnahmepuffer voll",
                "max_duration": "Maximale Aufnahmedauer erreicht",
                "write_error": "Schreibfehler",
                "no_motion_timeout": "Zeitlimit ohne Bewegung erreicht",
            }.get(stop, stop)
        )
    return "; ".join(messages)


class AngleCurve(QWidget):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.marker = None
        self.interval = None
        self.setMinimumHeight(190)

    def set_rows(self, rows):
        self.rows = rows
        self.marker = None
        self.interval = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#f1f5f9"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = self.rect().adjusted(55, 25, -15, -35)
        painter.setPen(QColor("#334155"))
        painter.drawText(12, 17, "Winkel [°] · Zeit relativ zum ersten Messpunkt [s]")
        painter.drawRect(area)
        valid = [r for r in self.rows if r.get("continuous_angle_deg") is not None]
        if not valid:
            painter.drawText(70, 60, "Noch keine Winkelmessreihe.")
            return
        start, end = self.rows[0]["timestamp"], self.rows[-1]["timestamp"]
        low = min(-10, min(r["continuous_angle_deg"] for r in valid))
        high = max(10, max(r["continuous_angle_deg"] for r in valid))

        def point(stamp, angle):
            return QPointF(
                area.left() + (stamp - start) / max(1e-9, end - start) * area.width(),
                area.bottom() - (angle - low) / (high - low) * area.height(),
            )

        if self.interval is not None:
            left = max(area.left(), point(self.interval[0], high).x())
            right = min(area.right(), point(self.interval[1], high).x())
            painter.fillRect(
                QRectF(left, area.top(), max(0, right - left), area.height()), QColor("#dcfce7")
            )

        for value in (low, (low + high) / 2, high):
            pos = point(start, value)
            painter.setPen(QColor("#cbd5e1"))
            painter.drawLine(QPointF(area.left(), pos.y()), QPointF(area.right(), pos.y()))
            painter.setPen(QColor("#334155"))
            painter.drawText(3, int(pos.y()), f"{value:.0f}")
        painter.setPen(QPen(QColor("#0369a1"), 2))
        segment = []
        for row in self.rows:
            if row.get("continuous_angle_deg") is None or row.get("gap"):
                if len(segment) > 1:
                    painter.drawPolyline(QPolygonF(segment))
                segment = []
            if row.get("continuous_angle_deg") is not None:
                segment.append(point(row["timestamp"], row["continuous_angle_deg"]))
        if len(segment) > 1:
            painter.drawPolyline(QPolygonF(segment))
        if self.marker is not None:
            painter.setPen(QPen(QColor("#d97706"), 1))
            painter.drawLine(point(self.marker, low), point(self.marker, high))
        painter.setPen(QColor("#334155"))
        painter.drawText(area.left(), area.bottom() + 23, "0")
        painter.drawText(area.right() - 60, area.bottom() + 23, f"{end - start:.3f}")


class AngleReviewDialog(QDialog):
    def __init__(self, store, trial_id, parent=None):
        super().__init__(parent)
        self.store, self.trial_id = store, trial_id
        self.classification = store.trial_classification(trial_id)
        self.rows = store.angle_measurements(trial_id)
        if len(self.rows) < 2:
            raise ValueError("Keine ausreichende Winkelmessreihe vorhanden.")
        self.setWindowTitle("Winkel aus geprüftem Messbereich übernehmen")
        self.resize(1000, 570)
        layout = QVBoxLayout(self)
        hint = QLabel(
            "Der grüne Bereich muss Ausgangslage, die vollständige Flipbewegung und die stabile "
            "Endlage enthalten. Speichern übernimmt den gewählten Bereich. "
            "Die Flipklasse wird separat geprüft; aus not_flipped wird kein Winkelwert abgeleitet."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.plot = AngleCurve()
        _, samples = evaluate(self.rows, replace(self.classification, algorithm_version=2))
        self.plot.set_rows(samples)
        layout.addWidget(self.plot, 1)
        form = QFormLayout()
        self.first, self.last = QSpinBox(), QSpinBox()
        for field in (self.first, self.last):
            field.setRange(1, len(self.rows))
        previous = store.angle_review(trial_id)
        first, last = (
            (previous["first_frame_index"], previous["last_frame_index"])
            if previous and previous["usable"]
            else suggested_interval(self.rows, self.classification)
        )
        self.first.setValue(first + 1)
        self.last.setValue(last + 1)
        form.addRow("Erstes Bild", self.first)
        form.addRow("Letztes Bild", self.last)
        self.reason = QLineEdit("Vollständigen Flip im ausgewählten Messbereich visuell geprüft")
        form.addRow("Begründung", self.reason)
        layout.addLayout(form)
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        layout.addWidget(self.preview)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.save_interval)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.first.valueChanged.connect(self.update_preview)
        self.last.valueChanged.connect(self.update_preview)
        self.reason.textChanged.connect(self.update_save)
        self.update_preview()

    def update_preview(self):
        self.evaluation = None
        first, last = self.first.value() - 1, self.last.value() - 1
        self.plot.interval = (self.rows[first]["timestamp"], self.rows[last]["timestamp"])
        self.plot.update()
        try:
            self.evaluation = interval_evaluation(self.rows, self.classification, first, last)
            start = self.rows[first]["timestamp"] - self.rows[0]["timestamp"]
            end = self.rows[last]["timestamp"] - self.rows[0]["timestamp"]
            self.preview.setText(
                f"Bild {first + 1}–{last + 1} · {start:.3f}–{end:.3f} s · "
                f"Enddrehung: {self.evaluation['rotation_deg']:.3f}° · "
                f"Maximaldrehung: {self.evaluation['max_rotation_deg']:.3f}°"
            )
        except ValueError as exc:
            self.preview.setText(str(exc))
        self.update_save()

    def update_save(self, *_):
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(
            self.evaluation is not None and bool(self.reason.text().strip())
        )

    def save_interval(self):
        if not self.buttons.button(QDialogButtonBox.StandardButton.Save).isEnabled():
            return
        try:
            self.store.save_angle_review(
                self.trial_id, self.first.value() - 1, self.last.value() - 1, self.reason.text()
            )
            self.accept()
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Winkelwerte", str(exc))


class ReviewPage(QWidget):
    storage_changed = pyqtSignal(str)
    review_changed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.store = None
        self.records = []
        self.filtered_records = []
        self.all_records = []
        self.reviewed_video_ids = set()
        self.campaign_changed = False
        self.frames = []
        self.frame_directory = None
        self.video_frames = None
        self.grid_overview_dialog = None
        root = QVBoxLayout(self)
        actions = QHBoxLayout()
        for title, callback in (
            ("Kampagne öffnen", self.open_campaign),
            ("Aktualisieren", self.refresh),
            ("CSV exportieren", self.export),
        ):
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, action=callback: action())
            actions.addWidget(button)
        self.export_shape_features = QCheckBox("STL-Formmerkmale ins CSV")
        self.export_shape_features.setEnabled(False)
        actions.addWidget(self.export_shape_features)
        self.filter = QComboBox()
        self.filter.addItems(
            [
                "Alle Versuche",
                "Wiederholungen",
                "Zu prüfen",
                "Winkelwerte fehlen",
                "Abweichung zur Automatik",
                *LABELS,
                "Ausgeschlossen",
            ]
        )
        self.filter.currentTextChanged.connect(self.filter_trials)
        actions.addWidget(self.filter)
        root.addLayout(actions)
        self.confirm_automatic_button = QPushButton("Alle automatisch gültigen bestätigen")
        self.confirm_automatic_button.setToolTip(
            "Alle noch ungeprüften, automatisch gültigen Versuche dieser Kampagne bestätigen. "
            "Vorhandene manuelle Entscheidungen bleiben erhalten; Tabellenfilter gelten hier nicht."
        )
        self.confirm_automatic_button.setEnabled(False)
        self.confirm_automatic_button.clicked.connect(self.confirm_automatic)
        evaluation_actions = QHBoxLayout()
        evaluation_actions.addWidget(self.confirm_automatic_button)
        self.reanalysis_button = QPushButton("Automatik neu auswerten …")
        self.reanalysis_button.setEnabled(False)
        self.reanalysis_button.clicked.connect(self.reanalyse)
        evaluation_actions.addWidget(self.reanalysis_button)
        root.addLayout(evaluation_actions)
        media_actions = QHBoxLayout()
        self.delete_video_button = QPushButton("Prüfvideo löschen")
        self.delete_all_videos_button = QPushButton("Geprüfte Videos dieser Kampagne löschen")
        self.delete_video_button.clicked.connect(lambda: self.delete_videos(False))
        self.delete_all_videos_button.clicked.connect(lambda: self.delete_videos(True))
        media_actions.addWidget(self.delete_video_button)
        media_actions.addWidget(self.delete_all_videos_button)
        root.addLayout(media_actions)
        summary = QHBoxLayout()
        self.path_label = QLabel("Noch keine Kampagne geöffnet.")
        self.path_label.setWordWrap(True)
        summary.addWidget(self.path_label, 1)
        self.pending_summary = QLabel()
        font = self.pending_summary.font()
        font.setBold(True)
        self.pending_summary.setFont(font)
        self.pending_summary.setToolTip("Anzahl im Filter „Zu prüfen“ für die gesamte Kampagne.")
        summary.addWidget(self.pending_summary)
        root.addLayout(summary)
        sort_controls = QHBoxLayout()
        self.sort_by = QComboBox()
        self.sort_by.addItem("Aufnahmereihenfolge")
        pressure = "input_pressure_mbar"
        duration = "input_pulse_duration_ms"
        self.sort_by.addItem("Druck, dann Impulsdauer", (pressure, duration))
        self.sort_by.addItem("Impulsdauer, dann Druck", (duration, pressure))
        sort_label = QLabel("Sortieren nach")
        sort_label.setBuddy(self.sort_by)
        self.sort_direction = QPushButton("↑ Aufsteigend")
        self.sort_direction.setCheckable(True)
        self.sort_by.currentIndexChanged.connect(self.sort_trials)
        self.sort_direction.toggled.connect(self.sort_trials)
        sort_controls.addWidget(sort_label)
        sort_controls.addWidget(self.sort_by)
        sort_controls.addWidget(self.sort_direction)
        sort_controls.addStretch()
        self.grid_overview_button = QPushButton("Rasterübersicht …")
        self.grid_overview_button.setEnabled(False)
        self.grid_overview_button.clicked.connect(self.open_grid_overview)
        sort_controls.addWidget(self.grid_overview_button)
        root.addLayout(sort_controls)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            [
                "Versuch",
                "Kombination / Wdh.",
                "Druck [mbar]",
                "Dauer [ms]",
                "Klasse",
                "Qualität",
                "Ausgeschlossen",
                "Grund",
                "Prüfung",
            ]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().moveSection(8, 7)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self.select)
        root.addWidget(self.table, 1)
        split = QSplitter()
        self.curve = AngleCurve()
        split.addWidget(self.curve)
        self.image_label = QLabel("Originalbild auswählen")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(300, 180)
        split.addWidget(self.image_label)
        root.addWidget(split, 1)
        self.frame_label = QLabel()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.show_frame)
        root.addWidget(self.slider)
        root.addWidget(self.frame_label)
        self.details = QLabel()
        self.details.setWordWrap(True)
        root.addWidget(self.details)
        angle_actions = QHBoxLayout()
        self.angle_review_button = QPushButton("Winkel aus Messbereich übernehmen …")
        self.manual_angles_button = QPushButton("Winkel manuell festlegen …")
        self.clear_angles_button = QPushButton("Winkelkorrektur zurücksetzen")
        self.angle_review_button.setEnabled(False)
        self.manual_angles_button.setEnabled(False)
        self.clear_angles_button.setEnabled(False)
        self.angle_review_button.clicked.connect(self.review_angles)
        self.manual_angles_button.clicked.connect(self.edit_manual_angles)
        self.clear_angles_button.clicked.connect(self.clear_angles)
        angle_actions.addWidget(self.angle_review_button)
        angle_actions.addWidget(self.manual_angles_button)
        angle_actions.addWidget(self.clear_angles_button)
        root.addLayout(angle_actions)
        self.manual_angle_editor = ManualAngleEditor(self.slider.value)
        self.manual_angle_editor.submitted.connect(self.save_manual_angles)
        root.addWidget(self.manual_angle_editor)

    def open_campaign(self):
        path = QFileDialog.getExistingDirectory(self, "Kampagnenordner auswählen")
        if path:
            self.load(path)

    def load(self, path):
        try:
            self.store = CampaignStore(path)
            self.grid_overview_button.setEnabled(True)
            self.export_shape_features.setChecked(self.store.plan.measure_shape_features)
            self.export_shape_features.setEnabled(True)
            self.path_label.setText(str(self.store.directory))
            self.refresh()
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Datenprüfung", str(exc))

    def open_grid_overview(self):
        if self.store is None:
            return
        dialog = self.grid_overview_dialog
        try:
            if dialog is None or not dialog.isVisible():
                if self.campaign_changed:
                    self.refresh()
                rows = self.all_records
                if dialog is None:
                    dialog = GridOverviewDialog(self.store, rows, self)
                    self.grid_overview_dialog = dialog
                else:
                    dialog.update_grid(self.store, rows)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Rasterübersicht", str(exc))
            return
        if dialog.isMinimized():
            dialog.showNormal()
        else:
            dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def refresh(self, *_):
        if self.store is None:
            return
        try:
            self.all_records = list(DatasetReader([self.store]).rows(include_excluded=True))
            self.reviewed_video_ids = {video["trial_id"] for video in self.store.reviewed_videos()}
            self.campaign_changed = False
            self.update_summary()
            self.filtered_records = [row for row in self.all_records if self.matches_filter(row)]
            self.show_trials()
            self.update_grid()
        except (OSError, ValueError, KeyError) as exc:
            self.pending_summary.clear()
            QMessageBox.warning(self, "Datenprüfung", str(exc))

    def update_summary(self):
        self.pending_summary.setText(
            f"Noch zu prüfen · {sum(map(self.needs_review, self.all_records))}"
        )
        self.reanalysis_button.setEnabled(bool(self.all_records))
        self.confirm_automatic_button.setEnabled(
            any(self.automatic_candidate(row) for row in self.all_records)
        )
        self.delete_all_videos_button.setEnabled(bool(self.reviewed_video_ids))

    def matches_filter(self, row):
        wanted = self.filter.currentText()
        return (
            wanted == "Alle Versuche"
            or (wanted == "Wiederholungen" and row["replaces_trial_id"])
            or (wanted == "Zu prüfen" and self.needs_review(row))
            or wanted == row["label"]
            or (wanted == "Winkelwerte fehlen" and row["angle_review_required"])
            or (wanted == "Abweichung zur Automatik" and row["automatic_review_conflict"])
            or (wanted == "Ausgeschlossen" and row["excluded"])
        )

    def filter_trials(self, *_):
        if self.store is None:
            return
        if self.campaign_changed:
            self.refresh()
        else:
            self.filtered_records = [row for row in self.all_records if self.matches_filter(row)]
            self.show_trials()

    def update_grid(self):
        if self.grid_overview_dialog is not None and self.grid_overview_dialog.isVisible():
            self.grid_overview_dialog.update_grid(self.store, self.all_records)

    def refresh_trial(self, trial_id):
        """Refresh only the edited trial, leaving the other rows and selected video intact."""
        index = next((i for i, row in enumerate(self.records) if row["trial_id"] == trial_id), None)
        if self.campaign_changed or index is None:
            if index is not None:
                previous = self.table.blockSignals(True)
                self.table.selectRow(index)
                self.table.blockSignals(previous)
            self.refresh()
            return
        previous_selection = self.selected()
        row = next(DatasetReader([self.store]).rows(include_excluded=True, trial_id=trial_id))
        has_reviewed_video = bool(self.store.reviewed_videos(trial_id=trial_id))
        campaign_index = next(
            i for i, old in enumerate(self.all_records) if old["trial_id"] == trial_id
        )
        self.all_records[campaign_index] = row
        self.reviewed_video_ids.discard(trial_id)
        if has_reviewed_video:
            self.reviewed_video_ids.add(trial_id)
        self.update_summary()
        self.filtered_records = [item for item in self.all_records if self.matches_filter(item)]

        was_blocked = self.table.blockSignals(True)
        try:
            if self.matches_filter(row):
                self.records[index] = row
                # ResizeToContents otherwise scans the table for each of the eight cells.
                model = self.table.model()
                with QSignalBlocker(model):
                    self.render_trial_row(index, row)
                model.dataChanged.emit(model.index(index, 0), model.index(index, 7), [])
                self.table.selectRow(index)
            else:
                self.records.pop(index)
                self.table.removeRow(index)
                if self.records:
                    self.table.selectRow(0)
        finally:
            self.table.blockSignals(was_blocked)
        selected = self.selected()
        if (
            selected
            and previous_selection
            and selected["trial_id"] == previous_selection["trial_id"]
        ):
            if selected["trial_id"] == trial_id:
                self.manual_angle_editor.hide()
                self.update_details(selected, self.store.trial(trial_id))
                self.update_curve_interval(selected)
        else:
            self.select()
        self.update_grid()

    def sort_trials(self, *_):
        self.sort_direction.setText(
            "↓ Absteigend" if self.sort_direction.isChecked() else "↑ Aufsteigend"
        )
        if self.store is not None:
            self.show_trials(reload_selection=False)

    def show_trials(self, *, reload_selection=True):
        selected = self.selected()
        selected_id = selected["trial_id"] if selected else None
        fields = self.sort_by.currentData()
        descending = self.sort_direction.isChecked()
        if fields:
            self.records = sorted(
                self.filtered_records, key=itemgetter(*fields), reverse=descending
            )
        else:
            self.records = (
                self.filtered_records[::-1] if descending else list(self.filtered_records)
            )

        was_blocked = self.table.blockSignals(True)
        updates_enabled = self.table.updatesEnabled()
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(self.records))
            for index, row in enumerate(self.records):
                self.render_trial_row(index, row)
            if self.records:
                index = next(
                    (i for i, row in enumerate(self.records) if row["trial_id"] == selected_id), 0
                )
                self.table.selectRow(index)
        finally:
            self.table.blockSignals(was_blocked)
            self.table.setUpdatesEnabled(updates_enabled)
        if reload_selection or selected_id is None:
            self.select()

    def render_trial_row(self, index, row):
        replaces = row["replaces_trial_id"]
        needs_review = self.needs_review(row)
        trial_text = row["trial_id"][:10]
        if replaces:
            trial_text += " · Wiederholung"
        checked_label = None
        if row["excluded"]:
            quality = "Ungültig"
        elif row["reviewed"] and row["label"] in LABELS:
            quality = "Gültig · Winkel fehlen" if row["angle_review_required"] else "Gültig"
            checked_label = row["label"]
        elif self.automatic_candidate(row):
            quality = "Automatisch gültig"
            checked_label = row["automatic_label"]
        else:
            quality = "Zu prüfen"
        values = [
            trial_text,
            f"{row['point_index'] + 1} / {row['repetition']}",
            row["input_pressure_mbar"],
            row["input_pulse_duration_ms"],
            row["label"] or "Zu prüfen",
            quality,
            "Ja" if row["excluded"] else "Nein",
            (row["review_reason"] or quality_explanation(row))
            + (
                " · Winkelwerte fehlen: "
                + (row["angle_review_error"] or "Kein verlässlicher Messbereich verfügbar")
                if row["angle_review_required"]
                else ""
            )
            + (
                f" · Neue Automatik: {row['automatic_label']}. Prüfung vergleichen."
                if row["automatic_review_conflict"]
                else ""
            ),
        ]
        for column, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setToolTip(str(value))
            if column == 0:
                if replaces:
                    item.setToolTip(f"{value}\nWiederholt Versuch {replaces[:10]}")
                if needs_review:
                    item.setBackground(QColor("#fef3c7"))
                    item.setForeground(QColor("#78350f"))
                elif replaces:
                    item.setBackground(QColor("#dbeafe"))
                    item.setForeground(QColor("#1e3a8a"))
            if row["angle_review_required"]:
                item.setBackground(QColor("#fee2e2"))
                item.setForeground(QColor("#991b1b"))
            self.table.setItem(index, column, item)
        actions = self.table.cellWidget(index, 8)
        if actions is not None and actions.property("trial_id") == row["trial_id"]:
            for action in actions.findChildren(QPushButton):
                label = action.property("review_label")
                action.setChecked(row["excluded"] if label is None else label == checked_label)
            return
        actions = QWidget()
        actions.setProperty("trial_id", row["trial_id"])
        buttons = QGridLayout(actions)
        buttons.setContentsMargins(2, 2, 2, 2)
        buttons.setSpacing(2)
        for label, title, button_row, button_column in (
            ("not_flipped", "Not Flipped", 0, 0),
            ("flipped", "Flipped", 0, 1),
            ("overflipped", "Overflipped", 1, 0),
            (None, "Ungültig", 1, 1),
        ):
            action = QPushButton(title)
            action.setProperty("review_label", label)
            action.setToolTip(
                f"Als {title} bestätigen und fürs Training freigeben."
                if label is not None
                else "Fehlerhafte Daten vom Training ausschließen."
            )
            action.setCheckable(True)
            action.setChecked(row["excluded"] if label is None else label == checked_label)
            color = "#fecaca" if label is None else "#bbf7d0"
            action.setStyleSheet(f"QPushButton:checked {{ background: {color}; }}")
            action.clicked.connect(
                lambda checked=False, trial_id=row["trial_id"], label=label: self.quick_review(
                    trial_id, label
                )
            )
            buttons.addWidget(action, button_row, button_column)
        self.table.setCellWidget(index, 8, actions)

    def selected(self):
        index = self.table.currentRow()
        return self.records[index] if 0 <= index < len(self.records) else None

    def select(self):
        self.angle_review_button.setEnabled(False)
        self.manual_angles_button.setEnabled(False)
        self.manual_angle_editor.hide()
        self.clear_angles_button.setEnabled(False)
        if self.store is None:
            self.filtered_records = []
            self.all_records = []
            self.reviewed_video_ids.clear()
            self.campaign_changed = False
            self.grid_overview_button.setEnabled(False)
            if self.grid_overview_dialog is not None:
                self.grid_overview_dialog.close()
            self.pending_summary.clear()
            self.confirm_automatic_button.setEnabled(False)
            self.reanalysis_button.setEnabled(False)
        if self.video_frames is not None:
            self.video_frames.close()
        self.video_frames = None
        self.frames = []
        self.slider.setEnabled(False)
        self.image_label.clear()
        self.curve.set_rows([])
        self.details.clear()
        self.details.setStyleSheet("")
        self.frame_label.clear()
        self.delete_video_button.setEnabled(False)
        self.delete_all_videos_button.setEnabled(bool(self.reviewed_video_ids))
        row = self.selected()
        if row is None:
            return
        directory = self.store.trial_directory(row["trial_id"])
        try:
            path = directory / "measurements.csv"
            if path.exists():
                with path.open(encoding="utf-8", newline="") as stream:
                    samples = list(csv.DictReader(stream))
                for sample in samples:
                    sample["timestamp"] = float(sample["timestamp"])
                    sample["continuous_angle_deg"] = (
                        float(sample["continuous_angle_deg"])
                        if sample["continuous_angle_deg"]
                        else None
                    )
                self.curve.set_rows(samples)
            record = self.store.trial(row["trial_id"])
            self.update_details(row, record)
            if record.get("clip"):
                self.frame_directory = inside(directory, record["clip"])
                manifest = read_json(self.frame_directory / "manifest.json")
                self.frames = manifest["frames"]
                self.angle_review_button.setEnabled(len(self.frames) > 1)
                self.manual_angles_button.setEnabled(bool(self.frames))
                self.update_curve_interval(row)
                if manifest.get("schema_version") == 2:
                    self.video_frames = VideoFrames(self.frame_directory, manifest)
                    if not len(self.video_frames):
                        self.image_label.setText(
                            "Prüfvideo gelöscht"
                            if manifest["media"]["state"] in {"deleted", "deleting"}
                            else "Prüfvideo nicht verfügbar: "
                            + (manifest["media"].get("error") or "")
                        )
                with QSignalBlocker(self.slider):
                    self.slider.setRange(0, max(0, len(self.frames) - 1))
                    self.slider.setEnabled(bool(self.frames))
                    self.slider.setValue(0)
                self.show_frame(0)
        except (OSError, ValueError, KeyError) as exc:
            self.details.setText("Aufnahme nicht vollständig verfügbar: " + str(exc))

    def update_details(self, row, record):
        self.details.setStyleSheet(
            "color:#b91b1b;font-weight:bold" if row["angle_review_required"] else ""
        )
        self.clear_angles_button.setEnabled(
            row["outcome_source"] in {"reviewed_interval", "reviewed_points"}
            or bool(row["angle_review_error"])
        )
        self.delete_video_button.setEnabled(row["trial_id"] in self.reviewed_video_ids)
        point_info = ""
        if row["outcome_source"] == "reviewed_points":
            point_info = " · Winkel manuell festgelegt"
            for key, name in (("peak", "Maximum"), ("final", "Endlage")):
                if (frame := row[f"outcome_{key}_frame"]) is not None:
                    point_info += f" · {name}: Bild {frame}"
        max_speed = row[f"outcome_{MAX_FIELD}"]
        mean_speed = row[f"outcome_{MEAN_FIELD}"]
        velocity_info = (
            f" · Winkelgeschwindigkeit max. {max_speed:.1f} °/s · Mittel {mean_speed:.1f} °/s"
            if max_speed is not None and mean_speed is not None
            else ""
        )
        self.details.setText(
            f"Status: {record['status']} · Auflösung: {record.get('resolution') or 'offen'} · "
            "Enddrehung: " + self.format_angle(row["outcome_rotation_deg"]) + " · "
            "Maximaldrehung: "
            + self.format_angle(row["outcome_max_rotation_deg"])
            + " · "
            + (record.get("error") or quality_explanation(row))
            + (
                (
                    " · Winkelwerte aus automatisch ermitteltem Bereich Bild "
                    if row["outcome_selection_method"] == "automatic_after_label_review"
                    else " · Winkelwerte aus geprüftem Bereich Bild "
                )
                + f"{row['outcome_first_frame']}–{row['outcome_last_frame']}"
                if row["outcome_source"] == "reviewed_interval"
                else ""
            )
            + point_info
            + velocity_info
            + (
                " · Bereichsprüfung ungültig: " + row["angle_review_error"]
                if row["angle_review_error"]
                else ""
            )
            + (
                " · Winkelwerte fehlen – Messbereich oder Einzelbilder prüfen."
                if row["angle_review_required"]
                else ""
            )
        )

    def update_curve_interval(self, row):
        self.curve.interval = None
        if self.frames and row["outcome_source"] == "reviewed_interval":
            self.curve.interval = (
                self.frames[row["outcome_first_frame"] - 1]["timestamp"],
                self.frames[row["outcome_last_frame"] - 1]["timestamp"],
            )
        self.curve.update()

    @staticmethod
    def format_angle(value):
        return f"{value:.3f}°" if value is not None else "—"

    def show_frame(self, index):
        if not 0 <= index < len(self.frames):
            return
        frame = self.frames[index]
        measurement = frame["measurement"]
        self.frame_label.setText(
            f"Bild {index + 1}/{len(self.frames)} · Frame-ID {frame.get('frame_id')} · "
            f"Rohwinkel {measurement.get('angle_deg')}°"
        )
        self.curve.marker = frame["timestamp"]
        self.curve.update()
        if self.video_frames is not None and not len(self.video_frames):
            return
        try:
            data = (
                self.video_frames[index]
                if self.video_frames is not None
                else np.load(inside(self.frame_directory, frame["file"]), allow_pickle=False)
            )
            if data.dtype != np.uint8 or data.ndim not in (2, 3):
                raise ValueError("Vorschau unterstützt Mono8 und BGR8.")
            data = np.ascontiguousarray(data)
            if data.ndim == 2:
                fmt = QImage.Format.Format_Grayscale8
            elif data.shape[2] == 3:
                fmt = QImage.Format.Format_BGR888
            else:
                raise ValueError("Unbekannte Kanalzahl.")
            image = QImage(data.data, data.shape[1], data.shape[0], data.strides[0], fmt).copy()
            self.image_label.setPixmap(
                QPixmap.fromImage(image).scaled(
                    self.image_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        except (OSError, ValueError, KeyError) as exc:
            self.image_label.setText(str(exc))

    def review_angles(self):
        row = self.selected()
        if row is None:
            return
        try:
            dialog = AngleReviewDialog(self.store, row["trial_id"], self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.refresh_trial(row["trial_id"])
                self.review_changed.emit(str(self.store.directory))
            dialog.deleteLater()
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Winkelwerte", str(exc))

    def clear_angles(self):
        row = self.selected()
        if row is None:
            return
        try:
            self.store.clear_angle_review(row["trial_id"])
            self.refresh_trial(row["trial_id"])
            self.review_changed.emit(str(self.store.directory))
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Winkelwerte", str(exc))

    def edit_manual_angles(self):
        row = self.selected()
        if row is None:
            return
        trial_id = row["trial_id"]
        try:
            self.manual_angle_editor.open(
                self.store.angle_measurements(trial_id),
                self.store.trial_classification(trial_id),
                self.store.angle_review(trial_id),
                row["outcome_max_rotation_deg"],
                row["outcome_rotation_deg"],
            )
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Winkelwerte", str(exc))

    def save_manual_angles(self, maximum, final, points):
        row = self.selected()
        if row is None:
            return
        trial_id, position = row["trial_id"], self.slider.value()
        try:
            self.store.save_manual_angles(trial_id, maximum, final, points)
        except (OSError, ValueError, KeyError) as exc:
            self.manual_angle_editor.status.setText(str(exc))
            return
        try:
            self.refresh_trial(trial_id)
        except (OSError, ValueError, KeyError) as exc:
            self.refresh()
            QMessageBox.warning(self, "Datenprüfung", str(exc))
        if self.selected() and self.selected()["trial_id"] == trial_id:
            self.slider.setValue(position)
        self.review_changed.emit(str(self.store.directory))

    def reanalyse(self):
        if self.store is None:
            return
        options = (
            "Positive Kameradrehung führt zum Ziel (+1)",
            "Negative Kameradrehung führt zum Ziel (−1)",
        )
        try:
            previous = self.store.automatic_reanalysis()
            direction = previous.get(
                "camera_direction", self.store.plan.classification.camera_direction
            )
            selected, accepted = QInputDialog.getItem(
                self,
                "Gespeicherte Versuche neu auswerten",
                "Drehsinn für die Neuauswertung und weitere Aufnahmen dieser Kampagne wählen. "
                "Manuelle Prüfentscheidungen bleiben erhalten.",
                options,
                0 if direction == 1 else 1,
                False,
            )
            if not accepted:
                return
            counts = self.store.reanalyse(1 if selected == options[0] else -1)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Neuauswertung fehlgeschlagen", str(exc))
            return
        self.refresh()
        self.review_changed.emit(str(self.store.directory))
        summary = " · ".join(f"{label}: {counts[label]}" for label in LABELS)
        self.details.setText(
            f"Neue automatische Auswertung · {summary} · Zu prüfen: {counts['uncertain']} · "
            f"Abweichende Prüfentscheidungen: {counts['review_conflicts']}"
        )

    def quick_review(self, trial_id, label):
        index = next((i for i, row in enumerate(self.records) if row["trial_id"] == trial_id), None)
        if index is None:
            return
        row = self.records[index]
        excluded = label is None
        if excluded:
            label = row["label"]
        reason = current_review_reason(row["review_reason"], excluded, quick=True)
        try:
            self.store.annotate(trial_id, label, excluded, reason)
            if not excluded:
                try:
                    self.store.ensure_review_angles(trial_id)
                except (OSError, ValueError, KeyError) as exc:
                    self.refresh_trial(trial_id)
                    self.review_changed.emit(str(self.store.directory))
                    QMessageBox.warning(self, "Winkelbereich nicht gespeichert", str(exc))
                    return
            self.refresh_trial(trial_id)
            self.review_changed.emit(str(self.store.directory))
        except (OSError, ValueError, KeyError) as exc:
            self.refresh()
            QMessageBox.warning(self, "Datenprüfung", str(exc))

    @staticmethod
    def needs_review(row):
        return not row["excluded"] and (
            row["label"] is None or (row["quality"] != "valid" and not row["reviewed"])
        )

    @staticmethod
    def automatic_candidate(row):
        return (
            row["quality"] == "valid"
            and row["automatic_label"] in LABELS
            and not row["reviewed"]
            and not row["excluded"]
        )

    def confirm_automatic(self):
        if self.store is None:
            return
        confirmed, errors = 0, []
        try:
            rows = list(DatasetReader([self.store]).rows(include_excluded=True))
            for row in rows:
                if not self.automatic_candidate(row):
                    continue
                try:
                    if self.store.annotation(row["trial_id"]) is not None:
                        continue
                    self.store.annotate(
                        row["trial_id"],
                        row["automatic_label"],
                        False,
                        AUTOMATIC_REVIEW_REASON,
                    )
                    confirmed += 1
                    self.store.ensure_review_angles(row["trial_id"])
                except (OSError, ValueError) as exc:
                    errors.append(f"{row['trial_id'][:10]}: {exc}")
        except (OSError, ValueError, KeyError) as exc:
            errors.append(str(exc))
        self.refresh()
        if confirmed:
            self.review_changed.emit(str(self.store.directory))
            self.details.setText(f"{confirmed} automatisch gültige Versuche bestätigt.")
        if errors:
            QMessageBox.warning(self, "Bestätigung nicht vollständig", "\n".join(errors))

    def delete_videos(self, all_reviewed):
        if self.store is None:
            return
        row = self.selected()
        candidates = self.store.reviewed_videos()
        if not all_reviewed:
            candidates = [v for v in candidates if row and v["trial_id"] == row["trial_id"]]
        if not candidates:
            return
        size = sum(v["bytes"] for v in candidates)
        answer = QMessageBox.question(
            self,
            "Geprüfte Videos löschen",
            f"{len(candidates)} geprüfte Videos ({size / 1024**2:.2f} MiB) löschen?\n"
            f"Kampagne: {self.store.directory}\n"
            "Messwerte, Klassen, Prüfentscheidungen und alte Originalbilder bleiben erhalten.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.video_frames is not None:
            self.video_frames.close()
        errors = []
        for video in candidates:
            try:
                self.store.delete_review_video(video["trial_id"])
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
        self.refresh()
        self.storage_changed.emit(str(self.store.directory))
        if errors:
            QMessageBox.warning(self, "Videolöschung nicht vollständig", "\n".join(errors))

    def export(self):
        if self.store is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Versuchsdaten exportieren", "versuche.csv", "CSV (*.csv)"
        )
        if path:
            try:
                count = DatasetReader([self.store]).export_csv(
                    path, include_shape_features=self.export_shape_features.isChecked()
                )
                self.details.setText(f"{count} Versuche exportiert; Ausschlussstatus enthalten.")
            except (OSError, ValueError, KeyError) as exc:
                QMessageBox.warning(self, "Export", str(exc))
