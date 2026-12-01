"""Pick measured frames and enter reviewed angles in the trial review page."""

from dataclasses import replace

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QGridLayout, QGroupBox, QLabel, QLineEdit, QPushButton

from .classification import evaluate
from .classification_v2 import stable_window, valid
from .review_angles import point_rotation


class ManualAngleEditor(QGroupBox):
    submitted = pyqtSignal(float, float, dict)

    def __init__(self, current_frame):
        super().__init__("Maximal- und Enddrehung manuell festlegen")
        self.current_frame = current_frame
        layout = QGridLayout(self)
        hint = QLabel(
            "Mit dem Schieber ein Bild wählen und übernehmen. Werte können direkt editiert werden. "
            "Bei der Enddrehung steht + für die eingestellte Zielrichtung."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint, 0, 0, 1, 4)
        self.frame_labels = {}
        self.fields = {}
        for row, (key, title) in enumerate(
            (
                ("initial", "Ausgangslage"),
                ("peak", "Maximaldrehung [°]"),
                ("final", "Enddrehung [°]"),
            ),
            1,
        ):
            layout.addWidget(QLabel(title), row, 0)
            if key != "initial":
                field = self.fields[key] = QLineEdit()
                field.setPlaceholderText("Winkel eingeben")
                field.textEdited.connect(lambda _text, k=key: self.record_edit(k))
                layout.addWidget(field, row, 1)
            self.frame_labels[key] = QLabel()
            layout.addWidget(self.frame_labels[key], row, 2)
            select = QPushButton("Reglerbild übernehmen")
            select.clicked.connect(lambda _checked=False, k=key: self.pick(k))
            layout.addWidget(select, row, 3)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status, 4, 0, 1, 4)
        save = QPushButton("Winkel speichern")
        save.clicked.connect(self.submit)
        cancel = QPushButton("Abbrechen")
        cancel.clicked.connect(self.hide)
        layout.addWidget(save, 5, 2)
        layout.addWidget(cancel, 5, 3)
        layout.setColumnStretch(1, 1)
        self.hide()

    def open(self, rows, config, previous, maximum, final):
        self.config = config
        _, self.samples = evaluate(rows, replace(config, algorithm_version=2))
        first = next(
            (
                i
                for i in range(len(rows))
                if stable_window(self.samples, i, 1, config.stable_seconds, config.stable_span_deg)
            ),
            None,
        )
        self.points = {"initial": first, "peak": None, "final": None}
        self.suggested = set()
        self.field_hints = {}
        if previous and previous["usable"] and previous["selection_method"] == "manual_points":
            self.points = dict(previous["point_frames"])
        self.fields["peak"].setText("" if maximum is None else f"{maximum:g}")
        self.fields["final"].setText("" if final is None else f"{final:g}")
        self.update_frames()
        self.status.clear()
        self.show()

    def update_frames(self):
        for key, index in self.points.items():
            label = "Bild " + str(index + 1) if index is not None else "—"
            if key == "initial" and index is not None:
                label += f" · Rohwinkel {self.samples[index]['angle_deg']:.3f}°"
            self.frame_labels[key].setText(label)

    def pick(self, key):
        index = self.current_frame()
        self.status.clear()
        if key == "initial":
            if not valid(self.samples[index]):
                self.status.setText("Für die Ausgangslage ein Bild mit gültigem Winkel wählen.")
                return
            self.points[key] = index
            for target in self.fields:
                if self.points[target] is not None and target in self.suggested:
                    self.fill(target)
        else:
            self.points[key] = index
            self.fill(key)
        self.update_frames()

    def record_edit(self, key):
        self.suggested.discard(key)
        self.field_hints.pop(key, None)
        self.show_hints()

    def show_hints(self):
        self.status.setText(" ".join(dict.fromkeys(self.field_hints.values())))

    def fill(self, key):
        field = self.fields[key]
        reference, index = self.points["initial"], self.points[key]
        self.suggested.add(key)
        self.field_hints.pop(key, None)
        if reference is None or index <= reference:
            field.clear()
            self.field_hints[key] = "Für einen Vorschlag zuerst eine frühere Ausgangslage wählen."
            self.show_hints()
            return
        value, continuous = point_rotation(
            self.samples, reference, index, self.config.camera_direction
        )
        if value is None:
            field.clear()
            self.field_hints[key] = "Kein gültiger Messwinkel in diesem Bild. Winkel eingeben."
            self.show_hints()
            return
        shown = abs(value) if key == "peak" else value
        field.setText(f"{shown:.3f}")
        if not continuous:
            self.field_hints[key] = (
                "Bildlücke. Der Vorschlag nutzt die kürzeste Winkeldifferenz. "
                "Bei einer weiteren Drehung um 180° den Wert anhand des Bilds korrigieren."
            )
        self.show_hints()

    def submit(self):
        try:
            maximum, final = (
                float(self.fields[key].text().strip().replace(",", "."))
                for key in ("peak", "final")
            )
        except ValueError:
            self.status.setText("Maximal- und Enddrehung als Winkel in Grad eingeben.")
            return
        self.submitted.emit(maximum, final, dict(self.points))
