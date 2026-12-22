"""Select reviewed campaigns, inspect their coverage, and train flip classifiers."""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

from bibazu_autotune.ml.artifacts import (
    DATA_DRIVEN_FEATURES_LABEL,
    FLIP_CLASSES,
    FLIP_MODEL_LABELS,
    GP_MODEL_KIND,
    PHYSICS_INFORMED_FEATURES_LABEL,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_LEARNING_LABEL,
    RESIDUAL_MODEL_KINDS,
    SEMI_PI_FEATURES_LABEL,
    model_directory,
)
from bibazu_autotune.ml.features import (
    AXIS_GEOMETRY_FEATURE_VERSION,
    AXIS_GEOMETRY_FILL_VERSION,
    AXIS_GEOMETRY_NO_ANALYTICAL_PRESSURE_VERSION,
    GEOMETRY_VERSIONS,
    ML_GEOMETRY_FILL_VERSION,
    NO_ANALYTICAL_PRESSURE_VERSIONS,
    RELATIVE_PRESSURE_VERSIONS,
    RESIDUAL_VERSION_BY_BASE,
    SEMI_PI_GEOMETRY_FILL_VERSION,
    feature_list,
    model_coefficients,
)
from bibazu_autotune.model_defaults import ModelDefaultsStore
from PyQt6.QtCore import QSignalBlocker, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .physics_informed_features import CLASSIFIERS
from .physics_informed_features.dataset import read_campaigns
from .physics_informed_features.training import validate_training_data
from .training_jobs import run_paired_training, run_training_jobs, training_targets
from .training_progress import TrainingUpdate, format_training_time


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
    model_progress = pyqtSignal(object)

    def __init__(self, operation, parent, *, reports_models=False):
        super().__init__(parent)
        self.operation = operation
        self.reports_models = reports_models
        self.result = None
        self.error = ""

    def run(self):
        try:
            if self.reports_models:
                self.result = self.operation(self.progress.emit, self.model_progress.emit)
            else:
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
        self.training_rows = {}
        self.training_updates = {}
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
            ("Physik, Kippachse und Abmessungen", AXIS_GEOMETRY_FEATURE_VERSION),
            (
                "Ohne analytischen Druck, mit Abmessungen",
                AXIS_GEOMETRY_NO_ANALYTICAL_PRESSURE_VERSION,
            ),
            ("Physik, Kippachse, Abmessungen und STL-Füllgrade", AXIS_GEOMETRY_FILL_VERSION),
            ("Reines ML, Prozessparameter und STL-Geometrie", ML_GEOMETRY_FILL_VERSION),
            ("Semi-PI, mit physikalischen Eingangsgrößen", SEMI_PI_GEOMETRY_FILL_VERSION),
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
        self.classifier_label = QLabel(PHYSICS_INFORMED_FEATURES_LABEL)
        form.addRow(self.classifier_label, model_options)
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
        self.training_progress = QProgressBar()
        self.training_progress.setFormat("%v/%m Modelle abgeschlossen")
        self.training_progress.hide()
        layout.addWidget(self.training_progress)
        self.training_table = QTableWidget(0, 4)
        self.training_table.setHorizontalHeaderLabels(
            ("Modell", "Fortschritt", "Trainingsdauer", "BLAS-Threads")
        )
        self.training_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.training_table.verticalHeader().hide()
        header = self.training_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.training_table.setMaximumHeight(300)
        self.training_table.hide()
        layout.addWidget(self.training_table)
        self.training_timer = QTimer(self)
        self.training_timer.setInterval(1000)
        self.training_timer.timeout.connect(self.refresh_training_times)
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
        mode = self.feature_mode.currentData()
        supports_residual = mode not in NO_ANALYTICAL_PRESSURE_VERSIONS
        self.classifier_label.setText(
            {
                ML_GEOMETRY_FILL_VERSION: DATA_DRIVEN_FEATURES_LABEL,
                SEMI_PI_GEOMETRY_FILL_VERSION: SEMI_PI_FEATURES_LABEL,
            }.get(mode, PHYSICS_INFORMED_FEATURES_LABEL)
        )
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
        if (
            RANDOM_FOREST_MODEL_KIND in kinds
            and self.dataset.feature_version in RESIDUAL_VERSION_BY_BASE
            and self.dataset.feature_version not in RELATIVE_PRESSURE_VERSIONS
        ):
            return (
                "Für den Random Forest den SPS-Referenzdruck mit einlesen. Daten erneut einlesen."
            )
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

    def start_worker(self, operation, on_result, *, reports_models=False):
        if self.worker is not None or self.validation_busy:
            return
        worker = TrainingWorker(operation, self, reports_models=reports_models)
        self.worker = worker
        worker.progress.connect(self.status.setText)
        if reports_models:
            worker.model_progress.connect(self.show_training_update)
        worker.finished.connect(lambda: self.finish_worker(worker, on_result))
        self.update_controls()
        self.busy_changed.emit(True)
        worker.start()

    def finish_worker(self, worker, on_result):
        self.worker = None
        if worker.error:
            self.status.setText("Fehler: " + worker.error)
            if worker.reports_models:
                for (kind, version), update in self.training_updates.copy().items():
                    if update.phase not in ("finished", "failed"):
                        self.show_training_update(
                            TrainingUpdate(
                                kind,
                                version,
                                "failed",
                                f"Fehler · {worker.error}",
                            )
                        )
        else:
            on_result(worker.result)
        if worker.reports_models:
            self.training_timer.stop()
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
        version = AXIS_GEOMETRY_FILL_VERSION if mode == "paired" else mode
        if version in RESIDUAL_VERSION_BY_BASE and RESIDUAL_MODEL_KINDS.intersection(
            self.selected_model_kinds()
        ):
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
        if data.feature_version in RELATIVE_PRESSURE_VERSIONS:
            lines.append("Druckdifferenz und Druckverhältnis zur SPS-Referenz sind enthalten.")
        if data.feature_version == ML_GEOMETRY_FILL_VERSION:
            lines.append("Länge, Breite, Höhe und STL-Füllgrade sind enthalten.")
        elif data.feature_version in GEOMETRY_VERSIONS:
            lines.append("Länge, Breite, Höhe und Kippkantenlänge sind enthalten.")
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
        paired = self.feature_mode.currentData() == "paired"
        self.start_training_progress(dataset.feature_version, kinds, paired=paired)
        run = run_paired_training if paired else run_training_jobs
        self.start_worker(
            lambda progress, model_progress: run(
                dataset,
                names,
                directory,
                progress,
                model_progress=model_progress,
            ),
            self.show_models,
            reports_models=True,
        )

    def start_training_progress(self, version, kinds, *, paired):
        targets = training_targets(version, kinds, paired=paired)
        self.training_rows = {key: row for row, key in enumerate(targets)}
        self.training_updates = {}
        self.training_table.setRowCount(len(targets))
        self.training_progress.setRange(0, len(targets))
        self.training_progress.setValue(0)
        for row, (kind, feature_version) in enumerate(targets):
            label = FLIP_MODEL_LABELS[kind]
            if paired:
                label += f" · {feature_version}"
            for column, value in enumerate((label, "Wartet", "—", "—")):
                self.training_table.setItem(row, column, QTableWidgetItem(value))
            self.training_updates[kind, feature_version] = TrainingUpdate(
                kind,
                feature_version,
                "waiting",
                "Wartet",
            )
        self.training_table.show()
        self.training_progress.show()
        self.training_timer.start()

    def show_training_update(self, update):
        key = update.model_kind, update.feature_version
        if key not in self.training_rows:
            return
        previous = self.training_updates[key]
        if update.phase in ("finished", "failed") and update.training_seconds is None:
            duration = previous.training_seconds
            if duration is None and previous.started_at is not None:
                duration = perf_counter() - previous.started_at
            update = replace(update, training_seconds=duration)
        self.training_updates[key] = update
        row = self.training_rows[key]
        self.training_table.item(row, 1).setText(update.message)
        self.training_table.item(row, 1).setToolTip(update.message)
        threads = update.blas_threads or previous.blas_threads
        if threads is not None:
            self.training_table.item(row, 3).setText(str(threads))
        self.training_progress.setValue(
            sum(event.phase in ("finished", "failed") for event in self.training_updates.values())
        )
        self.refresh_training_times()

    def refresh_training_times(self):
        now = perf_counter()
        for key, update in self.training_updates.items():
            seconds = update.training_seconds
            if seconds is None and update.started_at is not None:
                seconds = now - update.started_at
            cell = self.training_table.item(self.training_rows[key], 2)
            cell.setText(format_training_time(seconds))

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
                reports.append(
                    f"{label}\n{result.path}\n"
                    f"Trainingsdauer {format_training_time(result.training_seconds)}"
                )
                saved.append(result.path)
            self.show_training_update(
                TrainingUpdate(
                    result.model_kind,
                    result.feature_version,
                    "finished" if result.path else "failed",
                    status,
                    training_seconds=result.training_seconds,
                    blas_threads=result.blas_threads,
                )
            )
            statuses.append(f"{label} · {status}")
        self.status.setText("\n".join(statuses))
        self.report.setPlainText("\n\n".join(reports))
        if saved:
            self.models_saved.emit(saved)
