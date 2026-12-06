"""Select reviewed campaigns, inspect their coverage, and train flip classifiers."""

from pathlib import Path

from bibazu_autotune.ml.artifacts import (
    FLIP_CLASSES,
    FLIP_MODEL_LABELS,
    GP_MODEL_KIND,
    PHYSICS_INFORMED_FEATURES_LABEL,
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_LEARNING_LABEL,
    model_directory,
    read_metadata,
)
from bibazu_autotune.ml.features import (
    BASE_VERSION_BY_RESIDUAL,
    FEATURE_VERSION,
    FILL_VERSION,
    NO_ANALYTICAL_PRESSURE_VERSION,
    RESIDUAL_VERSION_BY_BASE,
)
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
    def __init__(self, current_campaign, campaign_directory, parent=None):
        super().__init__(parent)
        self.current_campaign = current_campaign
        self.campaign_directory = campaign_directory
        self.worker = None
        self.dataset = None

        layout = QVBoxLayout(self)
        title = QLabel("Flipklassifikation")
        layout.addWidget(title)
        form = QFormLayout()
        self.name = QLineEdit("Flipmodell")
        form.addRow("Modellname", self.name)
        self.feature_mode = QComboBox()
        self.feature_mode.addItem("Physik · 12 Merkmale", FEATURE_VERSION)
        self.feature_mode.addItem(
            "Ohne analytischen Druck · 11 Merkmale", NO_ANALYTICAL_PRESSURE_VERSION
        )
        self.feature_mode.addItem("Physik und STL-Füllgrade · 20 Merkmale", FILL_VERSION)
        self.feature_mode.addItem(
            "Gepaarter Vergleich · gleiche Versuche und Testwerkstücke", "paired"
        )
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
        residual_model = QCheckBox(FLIP_MODEL_LABELS[RESIDUAL_GP_MODEL_KIND])
        self.model_checkboxes[RESIDUAL_GP_MODEL_KIND] = residual_model
        form.addRow(RESIDUAL_LEARNING_LABEL, residual_model)
        form.addRow("Speicherordner", QLabel(str(model_directory())))
        layout.addLayout(form)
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
        residual_model.toggled.connect(self.invalidate)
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
        self.add_campaigns([Path(path).parent for path in paths])

    def add_open_campaign(self):
        path = self.current_campaign()
        if path is None:
            self.status.setText("Zuerst eine Kampagne unter „Daten prüfen“ öffnen.")
        else:
            self.add_campaigns([path])

    def add_campaigns(self, paths):
        existing = set(self.selected_paths())
        for path in paths:
            directory = Path(path).resolve()
            if directory not in existing:
                item = QListWidgetItem(str(directory))
                item.setData(Qt.ItemDataRole.UserRole, directory)
                self.campaigns.addItem(item)
                existing.add(directory)
        if paths:
            self.invalidate()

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
        busy = self.worker is not None
        residual = self.model_checkboxes[RESIDUAL_GP_MODEL_KIND]
        supports_residual = self.feature_mode.currentData() != NO_ANALYTICAL_PRESSURE_VERSION
        if not supports_residual and residual.isChecked():
            with QSignalBlocker(residual):
                residual.setChecked(False)
        for widget in (
            self.add,
            self.add_current,
            self.remove,
            self.campaigns,
            self.name,
            self.feature_mode,
            *self.model_checkboxes.values(),
        ):
            widget.setEnabled(not busy and (widget is not residual or supports_residual))
        self.inspect_button.setEnabled(not busy and self.campaigns.count() > 0)
        self.train_button.setEnabled(
            not busy and bool(self.name.text().strip()) and not self.training_selection_error()
        )

    def selected_model_kinds(self):
        return tuple(kind for kind, choice in self.model_checkboxes.items() if choice.isChecked())

    def training_selection_error(self):
        if self.dataset is None:
            return "Kampagnen auswählen und Daten einlesen."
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
        if self.worker is not None:
            return
        worker = TrainingWorker(operation, self)
        self.worker = worker
        worker.progress.connect(self.status.setText)
        worker.finished.connect(lambda: self.finish_worker(worker, on_result))
        self.update_controls()
        worker.start()

    def finish_worker(self, worker, on_result):
        self.worker = None
        if worker.error:
            self.status.setText("Fehler: " + worker.error)
        else:
            on_result(worker.result)
        self.update_controls()
        worker.deleteLater()

    def inspect(self):
        paths = self.selected_paths()
        self.dataset = None
        self.report.clear()
        self.status.setText("Lese Kampagnen und berechne Merkmale …")
        mode = self.feature_mode.currentData()
        version = FILL_VERSION if mode == "paired" else mode
        if RESIDUAL_GP_MODEL_KIND in self.selected_model_kinds():
            version = RESIDUAL_VERSION_BY_BASE[version]
        self.start_worker(lambda _progress: read_campaigns(paths, version), self.show_dataset)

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
        paired = self.feature_mode.currentData() == "paired"
        comparisons = {}
        by_feature = {}
        for result in results:
            label = FLIP_MODEL_LABELS[result.model_kind]
            if paired:
                label += f" · {result.feature_version}"
            if result.path is None:
                status = f"Fehler: {result.error}"
                reports.append(f"{label}\n{status}")
            else:
                try:
                    metadata = read_metadata(result.path)
                    status, lines = self.model_report(metadata)
                    version = BASE_VERSION_BY_RESIDUAL.get(
                        result.feature_version, result.feature_version
                    )
                    by_feature.setdefault(version, {})[result.model_kind] = metadata
                    if paired:
                        comparisons.setdefault(result.model_kind, {})[version] = metadata
                except (OSError, ValueError, KeyError) as exc:
                    status, lines = "Modell gespeichert", [f"Prüfbericht nicht lesbar: {exc}"]
                reports.append("\n".join([label, str(result.path), *lines]))
            statuses.append(f"{label} · {status}")
        if paired:
            reports.extend(
                self.comparison_report(kind, models) for kind, models in comparisons.items()
            )
        reports.extend(
            self.residual_comparison_report(version, models)
            for version, models in by_feature.items()
            if RESIDUAL_GP_MODEL_KIND in models
        )
        self.status.setText("\n".join(statuses))
        self.report.setPlainText("\n\n".join(reports))

    def residual_comparison_report(self, version, models):
        residual = models[RESIDUAL_GP_MODEL_KIND]["validation"]
        comparators = residual["comparators"]
        gp = models.get(GP_MODEL_KIND, {}).get("validation", comparators.get(GP_MODEL_KIND, {}))
        zero_mean = comparators["zero_mean_probit"]
        lines = [f"Vergleich auf zurückgehaltenen Werkstücken · {version}"]
        for angle in ("90", "180"):
            result = residual["by_angle"][angle]
            uncorrected = zero_mean["by_angle"][angle]
            lines.append(f"{angle}° · {result['trials']} Versuche · {result['parts']} Werkstücke")
            for label, score in (
                ("Residual-GP", result),
                ("Probit-GP mit m = 0", uncorrected),
                ("Bestehender OvR-GP", gp.get("by_angle", {}).get(angle, {})),
            ):
                if score.get("status") != "validated":
                    lines.append(f"{label} · ungeprüft")
                    continue
                lines.append(
                    f"{label} · Brier flipped {score['brier_flipped']:.4f} · "
                    f"Log Loss {score['log_loss']:.4f} · Konfusionsmatrix "
                    f"{score['confusion_matrix']}"
                )
            if result["status"] == uncorrected["status"] == "validated":
                brier_delta = result["brier_flipped"] - uncorrected["brier_flipped"]
                loss_delta = result["log_loss"] - uncorrected["log_loss"]
                advantage = brier_delta < 0 and loss_delta <= 0
                conclusion = "Vorteil gemessen" if advantage else "Vorteil nicht nachgewiesen"
                lines.append(
                    f"Residual-GP gegenüber m = 0 · Δ Brier {brier_delta:+.4f} · "
                    f"Δ Log Loss {loss_delta:+.4f} · {conclusion}"
                )
        return "\n".join(lines)

    def comparison_report(self, kind, models):
        first = next(iter(models.values()))
        comparison = first["comparison"]
        lines = [f"{FLIP_MODEL_LABELS[kind]} · {len(comparison['trial_ids'])} gemeinsame Versuche"]
        for i, parts in enumerate(comparison["test_parts_by_fold"], 1):
            lines.append(f"Testwerkstücke Fold {i} · " + ", ".join(parts))
        if len(models) != 2 or any(
            m["validation"]["status"] != "validated" for m in models.values()
        ):
            return "\n".join([*lines, "Vergleich ungeprüft."])
        baseline = models[FEATURE_VERSION]["validation"]
        extended = models[FILL_VERSION]["validation"]
        lines.append("Werkstück · Log Loss · Brier flipped (jeweils Physik / mit Füllgraden)")

        def metrics(name, a, b):
            return (
                f"{name} · {a['log_loss']:.4f} / {b['log_loss']:.4f} · "
                f"{a['brier_flipped']:.4f} / {b['brier_flipped']:.4f}"
            )

        lines.append(metrics("Gesamt", baseline, extended))
        for part, values in baseline["by_part"].items():
            lines.append(
                metrics(self.dataset.by_part[part]["name"], values, extended["by_part"][part])
            )
        return "\n".join(lines)

    def model_report(self, metadata):
        validation = metadata["validation"]
        if validation["status"] == "validated":
            status = (
                f"Modell gespeichert · {validation['folds']} Gruppenfalten · "
                f"Log Loss {validation['log_loss']:.3f}"
            )
            if "brier_flipped" in validation:
                status += f" · Brier-Score (flipped) {validation['brier_flipped']:.3f}"
            lines = [
                "Klassenreihenfolge: " + ", ".join(validation["class_order"]),
                "Konfusionsmatrix (Zeilen: beobachtet, Spalten: vorhergesagt):",
                *(str(row) for row in validation["confusion_matrix"]),
            ]
            for part, result in validation["by_part"].items():
                name = self.dataset.by_part[part]["name"]
                lines.append(f"{name} ({part[:8]}) · Log Loss {result['log_loss']:.3f}")
        else:
            status = "Modell gespeichert · An neuen Bauteilen ungeprüft"
            lines = ["Bauteilprüfung benötigt alle modellierten Klassen in jeder Trainingsfalte."]
        missing = [label for label in FLIP_CLASSES if label not in metadata["classes"]]
        if missing:
            lines.insert(0, "Keine Schätzung für " + ", ".join(missing) + ".")
        return status, lines
