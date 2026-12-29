"""Run and inspect both validation methods for saved models."""

from math import isfinite
from pathlib import Path

from bibazu_autotune.ml.artifacts import (
    DEEP_MLP_MODEL_KIND,
    FLIP_MODEL_LABELS,
    GP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_MLP_MODEL_KIND,
    RESIDUAL_MODEL_KINDS,
    TRAINING_SNAPSHOT_FILENAME,
    model_directory,
    read_metadata,
)
from bibazu_autotune.ml.features import BASE_VERSION_BY_FILL, BASE_VERSION_BY_RESIDUAL
from bibazu_autotune.ml.model_catalog import read_catalog
from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .model_validation import cross_validate_model, evaluate_external_model
from .training_page import TrainingWorker
from .training_progress import format_training_time

CHECKS = {
    "validation": "Kreuzvalidierung",
    "lowo_validation": "LOWO-Vorvalidierung",
    "external_validation": "Externe Prüfung",
}


def metrics_line(label, result):
    if "log_loss" not in result:
        return f"{label} · ungeprüft"
    scores = [f"Log Loss {result['log_loss']:.4f}"]
    if "brier_flipped" in result:
        scores.append(f"Brier flipped {result['brier_flipped']:.4f}")
    return " · ".join((label, str(result.get("trials", "—")) + " Versuche", *scores))


def report_text(title, report, part_names):
    if report.get("status") != "validated":
        return f"{title} · {report.get('reason') or 'Prüfung ausstehend'}"
    part_names = {**part_names, **report.get("part_names", {})}
    lines = [metrics_line(title, report)]
    if "folds" in report:
        lines.append(f"{report['folds']} Gruppenfalten")
    if summary := report.get("seed_summary"):
        lines.append(
            f"Mittelwert über {summary['seeds']} Seeds · "
            f"Brier flipped {summary['brier_flipped']:.4f} · "
            f"Top 1 je Werkstück {summary['workpiece_top1_success']:.1%} · "
            f"Top 3 je Werkstück {summary['workpiece_top3_best_success']:.1%} · "
            f"Regret Top 1 {summary['workpiece_top1_regret']:.1%}"
        )
        lines.append("Konfusionsmatrix und Einzelkennzahlen: Seed 0")
    if projection := report.get("simplex_projection"):
        lines.append(
            f"Simplex-Projektion · {projection['fraction_corrected']:.1%} korrigiert"
            f" · mittlere Distanz {projection['mean_distance']:.4g}"
            f" · maximale Distanz {projection['max_distance']:.4g}"
        )
    if report.get("class_order"):
        classes = ", ".join(report["class_order"])
        lines.append(f"Konfusionsmatrix · beobachtet × vorhergesagt · {classes}")
        lines.extend(str(row) for row in report.get("confusion_matrix", ()))
    for angle, result in report.get("by_angle", {}).items():
        label = f"{angle}° · {result['trials']} Versuche · {result['parts']} Werkstücke"
        if result.get("status") == "validated":
            lines.extend((label, metrics_line("  Kennzahlen", result)))
            lines.append(f"  {result['confusion_matrix']}")
        else:
            lines.append(f"{label} · ungeprüft")
    for part, result in report.get("by_part", {}).items():
        lines.append(metrics_line(part_names.get(part, part[:8]), result))
        lines.append(f"  {result['confusion_matrix']}")
    for reason, count in sorted(report.get("excluded", {}).items()):
        lines.append(f"{count} × {reason}")
    for label, count in report.get("unmodelled_class_counts", {}).items():
        lines.append(f"{count} externe Fälle für {label} · Klasse im Training unbeobachtet")
    return "\n".join(lines)


def comparison_text(metadata):
    pairs = {}
    for model in metadata:
        comparison = model.get("comparison", {})
        version = model["feature_version"]
        if comparison.get("id"):
            versions = pairs.setdefault((comparison["id"], model["model_kind"]), {})
            versions[BASE_VERSION_BY_RESIDUAL.get(version, version)] = model
    blocks = []
    for (_, kind), versions in pairs.items():
        pair = next(
            (
                (base, fill)
                for fill, base in BASE_VERSION_BY_FILL.items()
                if {base, fill} <= versions.keys()
            ),
            None,
        )
        if pair is None:
            continue
        base, extended = (versions[key] for key in pair)
        a, b = base["validation"], extended["validation"]
        lines = [f"Gepaarter Vergleich · {FLIP_MODEL_LABELS[kind]}"]
        comparison = base["comparison"]
        folds_a = a.get("test_parts_by_fold", comparison.get("test_parts_by_fold"))
        folds_b = b.get("test_parts_by_fold", comparison.get("test_parts_by_fold"))
        if a.get("status") == b.get("status") == "validated" and folds_a == folds_b:
            trials = a.get("trials", len(comparison.get("trial_ids", ())))
            lines.append(f"{trials} gemeinsame Versuche")
            for index, parts in enumerate(folds_a or (), 1):
                lines.append(f"Testwerkstücke Fold {index} · " + ", ".join(parts))
            lines.extend((metrics_line("Physik", a), metrics_line("Physik und STL-Füllgrade", b)))
            for part in a.get("by_part", {}):
                name = base.get("part_names", {}).get(part, part[:8])
                lines.extend(
                    (
                        metrics_line(f"{name} · Physik", a["by_part"][part]),
                        metrics_line(
                            f"{name} · Physik und STL-Füllgrade", b["by_part"].get(part, {})
                        ),
                    )
                )
        else:
            lines.append("Kreuzvalidierung für beide Modelle erforderlich.")
        blocks.append("\n".join(lines))
    return blocks


class ValidationPage(QWidget):
    busy_changed = pyqtSignal(bool)

    def __init__(self, campaign_directory, parent=None):
        super().__init__(parent)
        self.campaign_directory = campaign_directory
        self.worker = None
        self.training_busy = False
        self.metadata = {}
        layout = QVBoxLayout(self)

        layout.addWidget(QLabel("Gespeicherte Modelle"))
        self.models = QListWidget()
        self.models.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.models.itemSelectionChanged.connect(self.show_reports)
        layout.addWidget(self.models, 1)
        self.refresh_button = QPushButton("Modellliste aktualisieren")
        self.refresh_button.clicked.connect(lambda: self.refresh_models())
        self.cross_button = QPushButton("Kreuzvalidierung starten")
        self.cross_button.clicked.connect(self.cross_validate)
        self.validation_method = QComboBox()
        self.validation_method.addItem("5 Gruppenfalten", False)
        self.validation_method.addItem("Leave-One-Workpiece-Out", True)
        self.references = QCheckBox("Referenzmodelle für Residual Learning mitprüfen")
        row = QHBoxLayout()
        for widget in (
            self.refresh_button,
            self.validation_method,
            self.cross_button,
            self.references,
        ):
            row.addWidget(widget)
        layout.addLayout(row)

        layout.addWidget(QLabel("Kampagnen für die externe Prüfung"))
        self.campaigns = QListWidget()
        self.campaigns.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        layout.addWidget(self.campaigns, 1)
        self.add = QPushButton("Kampagnen auswählen …")
        self.add.clicked.connect(self.browse)
        self.remove = QPushButton("Auswahl entfernen")
        self.remove.clicked.connect(self.remove_selected)
        self.external_button = QPushButton("Externe Prüfung starten")
        self.external_button.clicked.connect(self.evaluate_external)
        row = QHBoxLayout()
        for widget in (self.add, self.remove, self.external_button):
            row.addWidget(widget)
        layout.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.report = QTextBrowser()
        layout.addWidget(self.report, 2)
        self.refresh_models()

    def running(self):
        return self.worker is not None

    def set_training_busy(self, busy):
        self.training_busy = busy
        self.update_controls()

    def selected_models(self):
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.models.selectedItems()]

    def refresh_models(self, selected=None):
        if self.running():
            return
        selected = set(self.selected_models() if selected is None else selected)
        metadata = {}
        try:
            entries = read_catalog(model_directory())
        except OSError as exc:
            self.status.setText(f"Modellliste konnte nicht geladen werden · {exc}")
            return
        with QSignalBlocker(self.models):
            self.models.clear()
            for entry in entries:
                try:
                    model = read_metadata(entry.path)
                except (OSError, ValueError):
                    continue
                if model.get("model_kind") not in FLIP_MODEL_LABELS:
                    continue
                metadata[entry.path] = model
                checks = [
                    f"{caption} "
                    + (
                        "abgeschlossen"
                        if model.get(key, {}).get("status") == "validated"
                        else "ausstehend"
                    )
                    for key, caption in CHECKS.items()
                ]
                item = QListWidgetItem(
                    " · ".join(filter(None, (entry.summary, entry.feature_version, *checks)))
                )
                item.setData(Qt.ItemDataRole.UserRole, entry.path)
                self.models.addItem(item)
                item.setSelected(entry.path in selected)
        self.metadata = metadata
        self.show_reports()

    def browse(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Externe Kampagnen auswählen",
            self.campaign_directory(),
            "Kampagnen (campaign.json)",
        )
        self.add_campaigns(Path(path).parent for path in paths)

    def add_campaigns(self, paths):
        existing = {self.campaigns.item(i).text() for i in range(self.campaigns.count())}
        for path in paths:
            name = str(Path(path).resolve())
            if name not in existing:
                self.campaigns.addItem(name)
                existing.add(name)
        self.update_controls()

    def remove_selected(self):
        for item in self.campaigns.selectedItems():
            self.campaigns.takeItem(self.campaigns.row(item))
        self.update_controls()

    def update_controls(self):
        editable = not (self.running() or self.training_busy)
        selected = self.selected_models()
        has_snapshot = [p for p in selected if (p / TRAINING_SNAPSHOT_FILENAME).is_file()]
        self.cross_button.setEnabled(editable and bool(has_snapshot))
        self.validation_method.setEnabled(editable)
        self.external_button.setEnabled(
            editable and bool(selected) and bool(self.campaigns.count())
        )
        self.references.setEnabled(
            editable
            and any(self.metadata[p]["model_kind"] in RESIDUAL_MODEL_KINDS for p in has_snapshot)
        )
        for widget in (self.add, self.remove, self.refresh_button, self.models, self.campaigns):
            widget.setEnabled(editable)

    def show_reports(self):
        blocks = []
        paths = self.selected_models()
        models = [self.metadata[path] for path in paths]
        for path, model in zip(paths, models, strict=True):
            kind = FLIP_MODEL_LABELS[model["model_kind"]]
            lines = [f"{model.get('name', kind)} · {model['feature_version']}"]
            duration = model.get("training_seconds")
            if isinstance(duration, (int, float)) and isfinite(duration) and duration >= 0:
                timing = f"Trainingsdauer {format_training_time(duration)}"
                threads = model.get("training_blas_threads")
                if type(threads) is int and threads > 0:
                    timing += f" · {threads} BLAS-Threads"
                lines.append(timing)
            if model["model_kind"] == RESIDUAL_MLP_MODEL_KIND and isinstance(
                weight := model.get("prior_weight"), (int, float)
            ):
                lines.append(f"Physikgewicht λ = {weight:g}".replace(".", ","))
            if isinstance(prior := model.get("physical_prior"), dict) and all(
                isinstance(prior.get(key), (int, float)) and isfinite(prior[key])
                for key in ("a", "b", "c", "epsilon")
            ):
                lines.append(
                    f"Physikalischer Prior · a = {prior['a']:g} · b = {prior['b']:g} mbar"
                    f" · c = {prior['c']:g} · ε = {prior['epsilon']:g}"
                )
            if isinstance(parameters := model.get("hyperparameters"), dict):
                lines.append(
                    "Hyperparameter · "
                    + " · ".join(
                        f"{key} = {value}"
                        for key, value in parameters.items()
                        if not key.startswith("prior_")
                    )
                )
            if not (path / TRAINING_SNAPSHOT_FILENAME).is_file():
                lines.append("Für eine neue Kreuzvalidierung wird ein Trainingsdatensatz benötigt.")
            for key, title in CHECKS.items():
                lines.append(report_text(title, model.get(key, {}), model.get("part_names", {})))
            comparators = model.get("validation", {}).get("comparators", {})
            titles = {
                "zero_mean_probit": "Probit-GP mit m = 0",
                GP_MODEL_KIND: "Bestehender OvR-GP",
                DEEP_MLP_MODEL_KIND: FLIP_MODEL_LABELS[DEEP_MLP_MODEL_KIND],
                RANDOM_FOREST_MODEL_KIND: "Random Forest mit SPS-Referenzdruck",
                RESIDUAL_GP_MODEL_KIND: FLIP_MODEL_LABELS[RESIDUAL_GP_MODEL_KIND],
            }
            for key, result in comparators.items():
                title = titles.get(key)
                if isinstance(weight := result.get("prior_weight"), (int, float)):
                    label = f"{weight:g}".replace(".", ",")
                    title = f"Residual-MLP · λ = {label}"
                if title:
                    lines.append(report_text(title, result, model.get("part_names", {})))
            zero_mean = comparators.get("zero_mean_probit", {}).get("by_angle", {})
            for angle, result in model.get("validation", {}).get("by_angle", {}).items():
                baseline = zero_mean.get(angle, {})
                if result.get("status") == baseline.get("status") == "validated":
                    brier = result["brier_flipped"] - baseline["brier_flipped"]
                    loss = result["log_loss"] - baseline["log_loss"]
                    lines.append(
                        f"{angle}° · Residual-GP gegenüber m = 0 · "
                        f"Δ Brier {brier:+.4f} · Δ Log Loss {loss:+.4f}"
                    )
            blocks.append("\n\n".join(lines))
        blocks.extend(comparison_text(models))
        self.report.setPlainText("\n\n".join(blocks))
        self.update_controls()

    def cross_validate(self):
        if self.cross_button.isEnabled():
            cache = {}
            lowo = self.validation_method.currentData()
            references = self.references.isEnabled() and self.references.isChecked()
            paths = sorted(
                self.selected_models(),
                key=lambda p: self.metadata[p]["model_kind"] != GP_MODEL_KIND,
            )
            self.start(
                paths,
                lambda p, progress: cross_validate_model(
                    p, progress, references=references, gp_cache=cache, lowo=lowo
                ),
            )

    def evaluate_external(self):
        if self.external_button.isEnabled():
            paths = tuple(self.campaigns.item(i).text() for i in range(self.campaigns.count()))
            self.start(
                self.selected_models(),
                lambda p, progress: evaluate_external_model(p, paths, progress),
            )

    def start(self, paths, validate):
        names = {path: self.metadata[path].get("name", path.name) for path in paths}

        def run(progress):
            errors = []
            for path, name in names.items():
                try:
                    validate(path, lambda message, name=name: progress(f"{name} · {message}"))
                except Exception as exc:
                    errors.append(f"{name} · {str(exc) or type(exc).__name__}")
            return len(paths) - len(errors), errors

        worker = self.worker = TrainingWorker(run, self)
        worker.progress.connect(self.status.setText)
        worker.finished.connect(self.finish)
        self.status.setText("Prüfung startet …")
        self.update_controls()
        self.busy_changed.emit(True)
        worker.start()

    def finish(self):
        worker, self.worker = self.worker, None
        if worker.error:
            self.status.setText(f"Prüfung fehlgeschlagen · {worker.error}")
        else:
            finished, errors = worker.result
            self.refresh_models()
            summary = (
                "1 Prüfbericht gespeichert"
                if finished == 1
                else (f"{finished} Prüfberichte gespeichert")
            )
            self.status.setText(f"{summary} · {len(errors)} Fehler" if errors else summary)
            for error in errors:
                self.report.append("")
                self.report.insertPlainText(error)
        self.update_controls()
        self.busy_changed.emit(False)
        worker.deleteLater()
