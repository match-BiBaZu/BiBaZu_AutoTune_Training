"""Flip outcome counts for the pressure and pulse-duration grid."""

from collections import Counter, defaultdict

from PyQt6.QtCore import QAbstractTableModel, Qt
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QTableView,
    QVBoxLayout,
)

from .models import LABELS

OUTCOME_COLORS = ("#e2e8f0", "#bbf7d0", "#fed7aa")


class GridOverviewModel(QAbstractTableModel):
    def __init__(self, plan, rows, parent=None):
        super().__init__(parent)
        self.planned_pressures = set(plan.pressure.values(0, 6000))
        self.planned_pressures.update(plan.additional_pressures_mbar)
        self.planned_durations = set(plan.pulse.values(1, 500))
        pressures = self.planned_pressures.copy()
        durations = self.planned_durations.copy()
        self.counts = defaultdict(Counter)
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
        self.pressures = sorted(pressures)
        self.durations = sorted(durations)

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.pressures)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.durations)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole:
            levels, unit = (
                (self.durations, "ms") if orientation == Qt.Orientation.Horizontal
                else (self.pressures, "mbar")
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

        pressure = self.pressures[index.row()]
        duration = self.durations[index.column()]
        counts = self.counts.get((pressure, duration), {})
        if not counts and (
            pressure not in self.planned_pressures or duration not in self.planned_durations
        ):
            return "—" if role == Qt.ItemDataRole.DisplayRole else None
        values = [counts.get(label, 0) for label in LABELS]
        if role == Qt.ItemDataRole.DisplayRole:
            return "/".join(map(str, values))
        if role == Qt.ItemDataRole.ToolTipRole:
            return (
                f"{pressure} mbar · {duration} ms\n"
                f"{values[0]} ohne Flip · {values[1]} Flip · {values[2]} Overflip\n"
                f"{counts.get('unclassified', 0)} zu prüfen · "
                f"{counts.get('excluded', 0)} ausgeschlossen"
            )
        maximum = max(values)
        if values.count(maximum) == 1:
            color = OUTCOME_COLORS[values.index(maximum)]
            return QBrush(QColor(color if role == Qt.ItemDataRole.BackgroundRole else "#172033"))
        return None


class GridOverviewDialog(QDialog):
    def __init__(self, store, rows, parent=None):
        super().__init__(parent)
        self.resize(620, 680)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Kein Flip / Flip / Overflip"))
        self.table = QTableView()
        self.table.setAccessibleName("Druck- und Impulsdauerraster")
        self.update_grid(store, rows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(86)
        self.table.verticalHeader().setDefaultSectionSize(25)
        layout.addWidget(self.table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Schließen")
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def update_grid(self, store, rows):
        model = GridOverviewModel(store.plan, rows, self.table)
        previous_model = self.table.model()
        bars = (self.table.verticalScrollBar(), self.table.horizontalScrollBar())
        scroll_positions = [bar.value() for bar in bars]
        self.table.setModel(model)
        for bar, position in zip(bars, scroll_positions, strict=True):
            bar.setValue(position)
        if previous_model is not None:
            previous_model.deleteLater()
        self.setWindowTitle(f"Rasterübersicht · {store.directory.name}")
