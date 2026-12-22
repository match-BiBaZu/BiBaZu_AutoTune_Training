"""Flip outcome counts for the pressure and pulse-duration grid."""

from collections import Counter, defaultdict
from math import ceil, isfinite

from bibazu_autotune.ml.features import context_from_snapshot
from bibazu_autotune.pressure_reference_view import (
    draw_reference_path,
    reference_label,
    reference_path,
    reference_swatch,
)
from bibazu_autotune.pressure_scaling import (
    DEFAULT_PRESSURE_SCALE_A,
    DEFAULT_PRESSURE_SCALE_B_PA,
    scale_pressure,
)
from bibazu_autotune.recipes import LIMITS
from PyQt6.QtCore import QAbstractTableModel, QSignalBlocker, Qt
from PyQt6.QtGui import QBrush, QColor, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableView,
    QVBoxLayout,
)

from .models import LABELS

OUTCOME_COLORS = ("#e2e8f0", "#bbf7d0", "#fed7aa")
PRESSURE_MIN, PRESSURE_MAX, _ = LIMITS["pressure_mbar"]
DURATION_MIN, DURATION_MAX, _ = LIMITS["pulse_duration_ms"]


def finite_pressure(value):
    return value if type(value) in (float, int) and isfinite(value) else None


def archived_predictions(plan, durations, trial_pressures):
    snapshot = plan.snapshot
    stored = snapshot.get("analytical_by_duration") or {}
    config = snapshot.get("configuration") or {}
    try:
        context = context_from_snapshot(
            snapshot,
            plan.parameters,
            plan.array_index,
            target_angle_deg=plan.classification.target_angle_deg,
        )
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
        context = None

    predictions = {}
    for duration in durations:
        saved = stored.get(str(duration)) or {}
        raw_pa = finite_pressure((saved.get("pressure") or {}).get("gauge_pa"))
        sps_pa = finite_pressure((saved.get("sps_pressure") or {}).get("gauge_pa"))
        analytical = raw_pa / 100 if raw_pa is not None and raw_pa >= 0 else None
        sps = sps_pa / 100 if sps_pa is not None else None
        observed = trial_pressures[duration]
        if analytical is None and len(observed) == 1:
            analytical = next(iter(observed))
        if analytical is None and context is not None:
            try:
                analytical = context.analytical_gauge(duration)
            except (ValueError, OverflowError):
                pass
        if sps is None and analytical is not None:
            try:
                sps = (
                    scale_pressure(
                        analytical * 100,
                        config.get("pressure_scale_a", DEFAULT_PRESSURE_SCALE_A),
                        config.get("pressure_scale_b_pa", DEFAULT_PRESSURE_SCALE_B_PA),
                    ).gauge_pa
                    / 100
                )
            except (ValueError, OverflowError):
                pass
        predictions[duration] = analytical, sps
    return predictions


def extended_levels(levels, minimum, maximum, step):
    """Keep the campaign's exact setpoints and extend at its original raster spacing."""
    extended = set(levels)
    extended.update(range(levels[0] - step, minimum, -step))
    extended.update(range(levels[-1] + step, maximum, step))
    extended.update((minimum, maximum))
    return sorted(extended)


class GridOverviewModel(QAbstractTableModel):
    def __init__(self, plan, rows, parent=None):
        super().__init__(parent)
        self.plan = plan
        self.planned_pressures = set(plan.pressure.values(PRESSURE_MIN, PRESSURE_MAX))
        self.planned_pressures.update(plan.additional_pressures_mbar)
        self.planned_durations = set(plan.pulse.values(DURATION_MIN, DURATION_MAX))
        pressures = self.planned_pressures.copy()
        durations = self.planned_durations.copy()
        self.counts = defaultdict(Counter)
        self.trial_pressures = defaultdict(set)
        for row in rows:
            pressure, duration = row["input_pressure_mbar"], row["input_pulse_duration_ms"]
            pressures.add(pressure)
            durations.add(duration)
            label = row["label"]
            if row["excluded"]:
                outcome = "excluded"
            elif label in LABELS and (row["quality"] == "valid" or row["reviewed"]):
                outcome = label
            else:
                outcome = "unclassified"
            self.counts[pressure, duration][outcome] += 1
            analytical = finite_pressure(row.get("analytical_pressure_mbar"))
            if analytical is not None and analytical >= 0:
                self.trial_pressures[duration].add(analytical)
        self.base_pressures = sorted(pressures)
        self.base_durations = sorted(durations)
        self.base_bounds = (min(pressures), max(pressures), min(durations), max(durations))
        self.pressures = []
        self.pressure_rows = []
        self.durations = []
        self.predictions = {}
        self.set_bounds(*self.base_bounds)

    def set_bounds(self, pressure_min, pressure_max, duration_min, duration_max):
        pressures = extended_levels(
            self.base_pressures, pressure_min, pressure_max, self.plan.pressure.step
        )
        durations = extended_levels(
            self.base_durations, duration_min, duration_max, self.plan.pulse.step
        )
        if pressures == self.pressures and durations == self.durations:
            return
        predictions = self.predictions
        if durations != self.durations:
            predictions = archived_predictions(self.plan, durations, self.trial_pressures)
        self.beginResetModel()
        self.pressures = pressures
        self.pressure_rows = pressures[::-1]
        self.durations = durations
        self.predictions = predictions
        self.references = [predictions[duration][1] for duration in durations]
        self.endResetModel()

    def reference_details(self, duration):
        analytical, sps = self.predictions[duration]
        details = []
        if analytical is not None:
            details.append(f"Analytisch {analytical:.2f} mbar Überdruck")
        if sps is not None:
            details.append(f"Analytischer SPS-Druck {sps:.2f} mbar")
        return "\n".join(details)

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.pressure_rows)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.durations)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if (
            role == Qt.ItemDataRole.ToolTipRole
            and orientation == Qt.Orientation.Horizontal
            and 0 <= section < len(self.durations)
        ):
            return self.reference_details(self.durations[section]) or None
        if role == Qt.ItemDataRole.DisplayRole:
            levels, unit = (
                (self.durations, "ms")
                if orientation == Qt.Orientation.Horizontal
                else (self.pressure_rows, "mbar")
            )
            if 0 <= section < len(levels):
                return f"{levels[section]} {unit}"
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        if role not in (
            Qt.ItemDataRole.DisplayRole,
            Qt.ItemDataRole.ToolTipRole,
            Qt.ItemDataRole.BackgroundRole,
            Qt.ItemDataRole.ForegroundRole,
        ):
            return None

        pressure = self.pressure_rows[index.row()]
        duration = self.durations[index.column()]
        counts = self.counts.get((pressure, duration), {})
        if not counts and (
            pressure not in self.planned_pressures or duration not in self.planned_durations
        ):
            if role == Qt.ItemDataRole.ToolTipRole:
                detail = f"{pressure} mbar · {duration} ms\nKeine Aufnahme für diese Kombination"
                reference = self.reference_details(duration)
                return f"{detail}\n{reference}" if reference else detail
            return "—" if role == Qt.ItemDataRole.DisplayRole else None
        values = [counts.get(label, 0) for label in LABELS]
        if role == Qt.ItemDataRole.DisplayRole:
            return "/".join(map(str, values))
        if role == Qt.ItemDataRole.ToolTipRole:
            detail = (
                f"{pressure} mbar · {duration} ms\n"
                f"{values[0]} ohne Flip · {values[1]} Flip · {values[2]} Overflip\n"
                f"{counts.get('unclassified', 0)} zu prüfen · "
                f"{counts.get('excluded', 0)} ausgeschlossen"
            )
            reference = self.reference_details(duration)
            return f"{detail}\n{reference}" if reference else detail
        maximum = max(values)
        if values.count(maximum) == 1:
            color = OUTCOME_COLORS[values.index(maximum)]
            return QBrush(QColor(color if role == Qt.ItemDataRole.BackgroundRole else "#172033"))
        return None


class ReferenceGridTable(QTableView):
    def __init__(self):
        super().__init__()
        self.reference_visible = True

    def set_reference_visible(self, visible):
        self.reference_visible = visible
        self.viewport().update()

    def paintEvent(self, event):
        super().paintEvent(event)
        model = self.model()
        if (
            not self.reference_visible
            or model is None
            or not any(value is not None for value in model.references)
        ):
            return
        path = reference_path(
            model.pressures,
            [
                self.rowViewportPosition(row) + self.rowHeight(row) / 2
                for row in reversed(range(model.rowCount()))
            ],
            [
                self.columnViewportPosition(column) + self.columnWidth(column) / 2
                for column in range(model.columnCount())
            ],
            model.references,
            horizontal=False,
        )
        painter = QPainter(self.viewport())
        draw_reference_path(painter, path)
        painter.end()


class GridOverviewDialog(QDialog):
    def __init__(self, store, rows, parent=None):
        super().__init__(parent)
        self.resize(1080, 680)
        self.campaign_directory = None
        layout = QVBoxLayout(self)
        range_controls = QHBoxLayout()
        self.bounds = (
            *self.range_widgets(range_controls, "SPS-Druck [mbar]"),
            *self.range_widgets(range_controls, "Impulsdauer [ms]"),
        )
        self.fit_reference_button = QPushButton("Referenz einpassen")
        self.fit_reference_button.setToolTip(
            "Druckbereich erweitern, bis die analytische Referenz innerhalb der "
            "SPS-Grenzen sichtbar ist."
        )
        self.fit_reference_button.clicked.connect(self.fit_reference)
        range_controls.addWidget(self.fit_reference_button)
        self.reset_range_button = QPushButton("Aufnahmebereich")
        self.reset_range_button.setToolTip("Zum ursprünglichen Kampagnenraster zurückkehren.")
        self.reset_range_button.clicked.connect(self.reset_range)
        range_controls.addWidget(self.reset_range_button)
        layout.addLayout(range_controls)
        legend = QHBoxLayout()
        legend.addWidget(QLabel("Kein Flip / Flip / Overflip"))
        legend.addStretch()
        swatch = QLabel()
        swatch.setPixmap(reference_swatch())
        legend.addWidget(swatch)
        self.reference_legend = QCheckBox()
        self.reference_legend.setChecked(True)
        self.reference_legend.setToolTip(
            "Analytischer Druck der Kampagne, auf den SPS-Sollwert skaliert. "
            "Fehlende archivierte Skalierungskoeffizienten werden durch Standardwerte ergänzt."
        )
        legend.addWidget(self.reference_legend)
        layout.addLayout(legend)
        self.table = ReferenceGridTable()
        self.reference_legend.toggled.connect(self.table.set_reference_visible)
        self.table.setAccessibleName("Druck- und Impulsdauerraster")
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(76)
        self.table.verticalHeader().setDefaultSectionSize(25)
        layout.addWidget(self.table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Schließen")
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.update_grid(store, rows)

    def range_widgets(self, layout, label):
        layout.addWidget(QLabel(label))
        widgets = []
        for caption in ("Von", "Bis"):
            spin = QSpinBox()
            spin.setAccessibleName(f"{label} {caption}")
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.update_range)
            layout.addWidget(QLabel(caption))
            layout.addWidget(spin)
            widgets.append(spin)
        return widgets

    def configure_bounds(self, model, previous_model):
        p_min, p_max, t_min, t_max = model.base_bounds
        limits = (
            (PRESSURE_MIN, p_min),
            (p_max, PRESSURE_MAX),
            (DURATION_MIN, t_min),
            (t_max, DURATION_MAX),
        )
        old_bounds = previous_model.base_bounds if previous_model is not None else model.base_bounds
        steps = (model.plan.pressure.step,) * 2 + (model.plan.pulse.step,) * 2
        for spin, (low, high), default, old_default, step in zip(
            self.bounds, limits, model.base_bounds, old_bounds, steps, strict=True
        ):
            value = spin.value()
            if previous_model is None or value == old_default:
                value = default
            with QSignalBlocker(spin):
                spin.setRange(low, high)
                spin.setSingleStep(step)
                spin.setValue(value)
        model.set_bounds(*(spin.value() for spin in self.bounds))

    def set_bounds(self, values):
        for spin, value in zip(self.bounds, values, strict=True):
            with QSignalBlocker(spin):
                spin.setValue(value)
        self.update_range()

    def reset_range(self):
        self.set_bounds(self.table.model().base_bounds)

    def fitted_pressure_bounds(self):
        model = self.table.model()
        low, high = model.pressures[0], model.pressures[-1]
        values = [value for value in model.references if value is not None and isfinite(value)]
        if values:
            step = model.plan.pressure.step
            below = max(0, low - max(PRESSURE_MIN, min(values)))
            above = max(0, min(PRESSURE_MAX, max(values)) - high)
            low = max(PRESSURE_MIN, low - ceil(below / step) * step)
            high = min(PRESSURE_MAX, high + ceil(above / step) * step)
        return low, high

    def fit_reference(self):
        low, high = self.fitted_pressure_bounds()
        self.set_bounds((low, high, self.bounds[2].value(), self.bounds[3].value()))
        self.reference_legend.setChecked(True)
        self.table.doItemsLayout()
        model = self.table.model()
        for column, pressure in enumerate(model.references):
            if pressure is not None and low <= pressure <= high:
                row = min(
                    range(model.rowCount()),
                    key=lambda index: abs(model.pressure_rows[index] - pressure),
                )
                self.table.scrollTo(model.index(row, column))
                break

    def update_range(self):
        model = self.table.model()
        bars = (self.table.verticalScrollBar(), self.table.horizontalScrollBar())
        positions = [bar.value() for bar in bars]
        model.set_bounds(*(spin.value() for spin in self.bounds))
        for bar, position in zip(bars, positions, strict=True):
            bar.setValue(position)
        self.update_reference_controls()

    def update_reference_controls(self):
        model = self.table.model()
        self.reference_legend.setText(reference_label(model.pressures, model.references))
        self.reference_legend.setEnabled(any(value is not None for value in model.references))
        self.fit_reference_button.setEnabled(
            self.fitted_pressure_bounds() != (model.pressures[0], model.pressures[-1])
        )
        self.reset_range_button.setEnabled(
            tuple(spin.value() for spin in self.bounds) != model.base_bounds
        )

    def update_grid(self, store, rows):
        model = GridOverviewModel(store.plan, rows, self.table)
        previous_model = self.table.model()
        bars = (self.table.verticalScrollBar(), self.table.horizontalScrollBar())
        scroll_positions = [bar.value() for bar in bars]
        same_campaign = store.directory == self.campaign_directory
        self.configure_bounds(model, previous_model if same_campaign else None)
        self.table.setModel(model)
        self.update_reference_controls()
        for bar, position in zip(bars, scroll_positions, strict=True):
            bar.setValue(position if same_campaign else 0)
        if previous_model is not None:
            previous_model.deleteLater()
        self.campaign_directory = store.directory
        self.setWindowTitle(f"Rasterübersicht · {store.directory.name}")
