"""Select reviewed campaigns, inspect their coverage, and train flip classifiers."""

from pathlib import Path

from bibazu_autotune.ml.artifacts import (
    FLIP_CLASSES,
    FLIP_MODEL_LABELS,
    GP_MODEL_KIND,
    PHYSICS_INFORMED_FEATURES_LABEL,
    RESIDUAL_LEARNING_LABEL,
    RESIDUAL_MODEL_KINDS,
    model_directory,
)
from bibazu_autotune.ml.features import (
    AXIS_FEATURE_VERSION,
    AXIS_FILL_VERSION,
    AXIS_NO_ANALYTICAL_PRESSURE_VERSION,
    NO_ANALYTICAL_PRESSURE_VERSIONS,
    RESIDUAL_VERSION_BY_BASE,
    feature_list,
    model_coefficients,
)
from bibazu_autotune.model_defaults import ModelDefaultsStore
from PyQt6.QtCore import QSignalBlocker, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .physics_informed_features import CLASSIFIERS
from .physics_informed_features.dataset import read_campaigns
from .physics_informed_features.training import validate_training_data
from .training_jobs import run_paired_training, run_training_jobs


def find_campaigns(root, *, recursive):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Ordner nicht gefunden: {root}")
    pending = [root]
    campaigns = []
    while pending:
        directory = pending.pop()
        if (directory / "campaign.json").is_file():
            campaigns.append(directory)
        elif recursive or directory == root:
            # Campaign directories contain trial data. Only descend through grouping folders,
            # and skip links so a folder scan stays in the chosen directory tree.
            pending.extend(
                path for path in directory.iterdir() if path.is_dir() and path.resolve() == path
            )
    return sorted(campaigns)


class TrainingWorker(QThread):
    progress = pyqtSignal(str)

    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation
        self.result = None
        self.error = ""

    def run(self):
        try:
            self.result = self.operation(self.progress.emit)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class TrainingPage(QWidget):
    busy_changed = pyqtSignal(bool)
    models_saved = pyqtSignal(object)

    def __init__(
        self,
        current_campaign,
        campaign_directory,
        parent=None,
        *,
        model_configuration=None,
    ):
        super().__init__(parent)
        self.current_campaign = current_campaign
        self.campaign_directory = campaign_directory
        self.worker = None
        self.validation_busy = False
        self.dataset = None
        self.model_configuration = model_configuration or (
            lambda: ModelDefaultsStore().load().configuration
        )

        layout = QVBoxLayout(self)
        title = QLabel("Flipklassifikation")
        layout.addWidget(title)
        form = QFormLayout()
        self.name = QLineEdit("Flipmodell")
        form.addRow("Modellname", self.name)
        self.feature_mode = QComboBox()
        for label, version in (
            ("Physik und Kippachse", AXIS_FEATURE_VERSION),
            ("Ohne analytischen Druck, mit Kippachse", AXIS_NO_ANALYTICAL_PRESSURE_VERSION),
            ("Physik, Kippachse und STL-Füllgrade", AXIS_FILL_VERSION),
        ):
            self.feature_mode.addItem(f"{label} · {len(feature_list(version))} Merkmale", version)
        self.feature_mode.addItem("Physik und STL-Füllgrade als Paar trainieren", "paired")
        form.addRow("Merkmalsatz", self.feature_mode)
        model_options = QGridLayout()
        self.model_checkboxes = {}
        for index, model_kind in enumerate(CLASSIFIERS):
            row, column = divmod(index, 3)
            choice = QCheckBox(FLIP_MODEL_LABELS[model_kind])
            choice.setChecked(model_kind == GP_MODEL_KIND)
            choice.toggled.connect(self.update_training_selection)
            self.model_checkboxes[model_kind] = choice
            model_options.addWidget(choice, row, column)
        model_options.setColumnStretch(3, 1)
        form.addRow(PHYSICS_INFORMED_FEATURES_LABEL, model_options)
        residual_options = QHBoxLayout()
        for kind, label in FLIP_MODEL_LABELS.items():
            if kind in RESIDUAL_MODEL_KINDS:
                choice = QCheckBox(label)
                self.model_checkboxes[kind] = choice
                residual_options.addWidget(choice)
        residual_options.addStretch()
        form.addRow(RESIDUAL_LEARNING_LABEL, residual_options)
        form.addRow("Speicherordner", QLabel(str(model_directory())))
        layout.addLayout(form)
        bulk_buttons = QHBoxLayout()
        self.add_output = QPushButton("Alle aus Ausgabeordner hinzufügen")
        self.add_output.setToolTip(
            "Kampagnen direkt im Ausgabeordner unter „Versuche aufnehmen“ hinzufügen."
        )
        self.add_output.clicked.connect(self.add_from_output)
        self.add_folder = QPushButton("Ordner mit Kampagnen auswählen …")
        self.add_folder.setToolTip("Kampagnen im gewählten Ordner und seinen Unterordnern suchen.")
        self.add_folder.clicked.connect(self.browse_folder)
        bulk_buttons.addWidget(self.add_output)
        bulk_buttons.addWidget(self.add_folder)
        layout.addLayout(bulk_buttons)
        buttons = QHBoxLayout()
        self.add = QPushButton("Kampagnendateien auswählen …")
        self.add.clicked.connect(self.browse)
        self.add_current = QPushButton("Kampagne aus Datenprüfung hinzufügen")
        self.add_current.clicked.connect(self.add_open_campaign)
        self.remove = QPushButton("Auswahl entfernen")
        self.remove.clicked.connect(self.remove_selected)
        for button in (self.add, self.add_current, self.remove):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.campaigns = QListWidget()
        self.campaigns.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        layout.addWidget(self.campaigns, 1)
        actions = QHBoxLayout()
        self.inspect_button = QPushButton("Daten einlesen")
        self.inspect_button.clicked.connect(self.inspect)
        self.train_button = QPushButton("Trainieren und speichern")
        self.train_button.clicked.connect(self.train)
        actions.addWidget(self.inspect_button)
        actions.addWidget(self.train_button)
        layout.addLayout(actions)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.report = QTextBrowser()
        layout.addWidget(self.report, 2)
        self.name.textChanged.connect(self.update_controls)
        self.feature_mode.currentIndexChanged.connect(self.invalidate)
        for kind in RESIDUAL_MODEL_KINDS:
            self.model_checkboxes[kind].toggled.connect(self.invalidate)
        self.invalidate()

    def running(self):
        return self.worker is not None and self.worker.isRunning()

    def selected_paths(self):
        return tuple(
            self.campaigns.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.campaigns.count())
        )

    def browse(self):
        start = self.selected_paths()
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Kampagnen auswählen",
            str(start[-1] if start else self.campaign_directory()),
            "Kampagnen (campaign.json)",
        )
        self.add_campaigns(Path(path).parent for path in paths)

    def add_from_output(self):
        path = str(self.campaign_directory()).strip()
        if path:
            self.scan_campaigns(path, recursive=False)
        else:
            self.status.setText("Zuerst unter „Versuche aufnehmen“ einen Ausgabeordner einstellen.")

    def browse_folder(self):
        path = QFileDialog.getExistingDirectory(
            self, "Ordner mit Kampagnen auswählen", str(self.campaign_directory())
        )
        if path:
            self.scan_campaigns(path, recursive=True)

    def scan_campaigns(self, path, *, recursive):
        self.status.setText("Suche Kampagnen …")
        self.start_worker(
            lambda _progress: find_campaigns(path, recursive=recursive), self.show_found_campaigns
        )

    def show_found_campaigns(self, paths):
        if not paths:
            self.status.setText("Keine Kampagnen im Ordner gefunden.")
        elif added := self.add_campaigns(paths):
            count = "1 Kampagne" if added == 1 else f"{added} Kampagnen"
            self.status.setText(f"{count} hinzugefügt. Jetzt Daten einlesen.")
        else:
            self.status.setText("Alle gefundenen Kampagnen stehen bereits in der Liste.")

    def add_open_campaign(self):
        path = self.current_campaign()
        if path is None:
            self.status.setText("Zuerst eine Kampagne unter „Daten prüfen“ öffnen.")
        else:
            self.add_campaigns([path])

    def add_campaigns(self, paths):
        existing = set(self.selected_paths())
        added = 0
        for path in paths:
            directory = Path(path).resolve()
            if directory not in existing:
                item = QListWidgetItem(str(directory))
                item.setData(Qt.ItemDataRole.UserRole, directory)
                self.campaigns.addItem(item)
                existing.add(directory)
                added += 1
        if added:
            self.invalidate()
        return added

    def remove_selected(self):
        for item in self.campaigns.selectedItems():
            self.campaigns.takeItem(self.campaigns.row(item))
        self.invalidate()

    def invalidate(self):
        self.dataset = None
        self.report.clear()
        self.status.setText("Kampagnen auswählen und Daten einlesen.")
        self.update_controls()

    def update_controls(self):
        busy = self.worker is not None or self.validation_busy
        supports_residual = self.feature_mode.currentData() not in NO_ANALYTICAL_PRESSURE_VERSIONS
        for kind, checkbox in self.model_checkboxes.items():
            supported = supports_residual or kind not in RESIDUAL_MODEL_KINDS
            if not supported and checkbox.isChecked():
                with QSignalBlocker(checkbox):
                    checkbox.setChecked(False)
            checkbox.setEnabled(not busy and supported)
        for widget in (
            self.add_output,
            self.add_folder,
            self.add,
            self.add_current,
            self.remove,
            self.campaigns,
            self.name,
            self.feature_mode,
        ):
            widget.setEnabled(not busy)
        self.inspect_button.setEnabled(not busy and self.campaigns.count() > 0)
        self.train_button.setEnabled(
            not busy and bool(self.name.text().strip()) and not self.training_selection_error()
        )

    def set_validation_busy(self, busy):
        self.validation_busy = busy
        self.update_controls()

    def selected_model_kinds(self):
        return tuple(kind for kind, choice in self.model_checkboxes.items() if choice.isChecked())

    def training_selection_error(self):
        if self.dataset is None:
            return "Kampagnen auswählen und Daten einlesen."
        if self.dataset.analytical_training is not None:
            try:
                coefficients = self.current_coefficients()
            except (OSError, ValueError) as exc:
                return str(exc)
            if coefficients != self.dataset.analytical_training["coefficients"]:
                return "Analytische Modellparameter geändert. Daten erneut einlesen."
        kinds = self.selected_model_kinds()
        if not kinds:
            return "Mindestens ein Modell auswählen."
        try:
            validate_training_data(self.dataset, kinds)
        except ValueError as exc:
            return str(exc)
        return ""

    def update_training_selection(self):
        if error := self.training_selection_error():
            self.status.setText(error)
        else:
            missing = [label for label in FLIP_CLASSES if label not in self.dataset.counts]
            if missing:
                self.status.setText(
                    "Zwei-Klassen-Training möglich. Keine Schätzung für " + ", ".join(missing) + "."
                )
            else:
                self.status.setText("Trainingsdaten bereit.")
        self.update_controls()

    def start_worker(self, operation, on_result):
        if self.worker is not None or self.validation_busy:
            return
        worker = TrainingWorker(operation, self)
        self.worker = worker
        worker.progress.connect(self.status.setText)
        worker.finished.connect(lambda: self.finish_worker(worker, on_result))
        self.update_controls()
        self.busy_changed.emit(True)
        worker.start()

    def finish_worker(self, worker, on_result):
        self.worker = None
        if worker.error:
            self.status.setText("Fehler: " + worker.error)
        else:
            on_result(worker.result)
        self.update_controls()
        self.busy_changed.emit(False)
        worker.deleteLater()

    def current_coefficients(self):
        return model_coefficients(self.model_configuration())

    def inspect(self):
        paths = self.selected_paths()
        self.dataset = None
        self.report.clear()
        self.status.setText("Lese Kampagnen und berechne Merkmale …")
        mode = self.feature_mode.currentData()
        version = AXIS_FILL_VERSION if mode == "paired" else mode
        if RESIDUAL_MODEL_KINDS.intersection(self.selected_model_kinds()):
            version = RESIDUAL_VERSION_BY_BASE[version]
        try:
            coefficients = self.current_coefficients()
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            self.update_controls()
            return
        self.start_worker(
            lambda _progress: read_campaigns(paths, version, coefficients=coefficients),
            self.show_dataset,
        )

    def show_dataset(self, data):
        self.dataset = data
        counts = data.counts
        lines = [
            self.feature_mode.currentText(),
            f"{len(data.labels)} verwendbare Versuche · {len(data.by_part)} Bauteile · "
            f"{len(data.campaigns)} Kampagnen",
            " · ".join(f"{label}: {counts[label]}" for label in FLIP_CLASSES),
        ]
        for part, info in data.by_part.items():
            summary = " · ".join(f"{label}: {info['counts'][label]}" for label in FLIP_CLASSES)
            lines.append(f"{info['name']} ({part[:8]}) · {summary}")
        if data.analytical_training is not None:
            lines.extend(
                ("", "Analytische Merkmale mit aktuellen Modellkoeffizienten neu berechnet.")
            )
        if data.excluded:
            lines.extend(("", "Nicht verwendet:"))
            lines.extend(f"{count} × {reason}" for reason, count in data.excluded.items())
        if data.geometry_exclusions:
            lines.extend(("", "Geometrieprüfung je Versuch (Kampagne / Versuch)"))
            lines.extend(
                f"{campaign} / {trial} · {reason}"
                for campaign, trial, reason in data.geometry_exclusions
            )
        if data.scaling_defaults:
            lines.extend(("", "Standardwerte der SPS-Druckskalierung aus AutoTune"))
            lines.extend(
                f"{campaign} · {', '.join(missing)}" for campaign, missing in data.scaling_defaults
            )
        self.report.setPlainText("\n".join(lines))
        self.update_training_selection()

    def train(self):
        if not self.train_button.isEnabled():
            return
        if self.training_selection_error():
            self.update_training_selection()
            return
        dataset, name = self.dataset, self.name.text().strip()
        kinds = self.selected_model_kinds()
        names = {
            kind: f"{name} · {FLIP_MODEL_LABELS[kind]}" if len(kinds) > 1 else name
            for kind in kinds
        }
        directory = model_directory()
        labels = " und ".join(FLIP_MODEL_LABELS[kind] for kind in kinds)
        self.status.setText(f"Training startet für {labels} …")
        run = (
            run_paired_training
            if self.feature_mode.currentData() == "paired"
            else run_training_jobs
        )
        self.start_worker(
            lambda progress: run(dataset, names, directory, progress),
            self.show_models,
        )

    def show_models(self, results):
        statuses = []
        reports = [self.report.toPlainText()]
        saved = []
        for result in results:
            label = FLIP_MODEL_LABELS[result.model_kind]
            if self.feature_mode.currentData() == "paired":
                label += f" · {result.feature_version}"
            if result.path is None:
                status = f"Fehler · {result.error}"
                reports.append(f"{label}\n{status}")
            else:
                status = "Modell gespeichert · Prüfung ausstehend"
                reports.append(f"{label}\n{result.path}")
                saved.append(result.path)
            statuses.append(f"{label} · {status}")
        self.status.setText("\n".join(statuses))
        self.report.setPlainText("\n\n".join(reports))
        if saved:
            self.models_saved.emit(saved)
