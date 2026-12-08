"""Validated, JSON-serializable experiment plans; no hardware or Qt dependencies."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field
from functools import cached_property
from itertools import chain

from bibazu_autotune.recipes import validate_parameters
from bibazu_autotune.trial_context import validate_context

LABELS = ("not_flipped", "flipped", "overflipped")
DEFAULT_REPEAT_TIMING = "campaign_end"
DEFAULT_SETTLING_SECONDS = 2.0
PRESSURE_FIRST = "pressure_first"
PULSE_FIRST = "pulse_first"
GOOD_REVIEW_REASON = "Nach Sichtprüfung als gut freigegeben"
BAD_REVIEW_REASON = "Als schlechte Daten ausgeschlossen"
AUTOMATIC_REVIEW_REASON = "Automatisch gültige Auswertung gesammelt bestätigt"


def current_review_reason(reason, excluded, *, quick=False):
    """Keep custom notes and only the current generated decision, including legacy chains."""
    parts = [part.strip() for part in reason.split(";") if part.strip()]
    if not quick and not any(part in (GOOD_REVIEW_REASON, BAD_REVIEW_REASON) for part in parts):
        return reason.strip()
    notes = [
        part
        for part in parts
        if part not in (GOOD_REVIEW_REASON, BAD_REVIEW_REASON, AUTOMATIC_REVIEW_REASON)
    ]
    return "; ".join([*notes, BAD_REVIEW_REASON if excluded else GOOD_REVIEW_REASON])


def finite(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: Zahl erforderlich.")
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name}: zulässig {low}–{high}.")


@dataclass(frozen=True)
class SweepRange:
    minimum: int
    maximum: int
    step: int

    def values(self, low, high):
        for value in (self.minimum, self.maximum, self.step):
            if type(value) is not int:
                raise ValueError("Rasterwerte müssen Ganzzahlen sein.")
        if not low <= self.minimum <= self.maximum <= high or self.step <= 0:
            raise ValueError(f"Ungültiger Bereich: {low}–{high}; Schrittweite muss positiv sein.")
        if (self.maximum - self.minimum) % self.step:
            raise ValueError("Der Endwert muss mit der Schrittweite genau erreichbar sein.")
        return tuple(range(self.minimum, self.maximum + 1, self.step))


@dataclass(frozen=True)
class ClassificationConfig:
    target_angle_deg: float
    camera_direction: int = 1
    tolerance_deg: float = 10.0
    stable_seconds: float = 0.05
    stable_span_deg: float = 5.0
    max_gap_seconds: float = 0.1
    observable_confirmed: bool = False
    algorithm_version: int = 3

    def validate(self):
        if type(self.algorithm_version) is not int or self.algorithm_version not in (1, 2, 3):
            raise ValueError("Unbekannte Auswertungsversion.")
        finite(self.target_angle_deg, "Zieldrehung", 0.001, 360)
        finite(self.tolerance_deg, "Zieltoleranz", 0.001, 90)
        finite(self.stable_seconds, "Stabilitätsdauer", 0.001, 10)
        finite(self.stable_span_deg, "Stabilitätsspanne", 0.001, 90)
        finite(self.max_gap_seconds, "Maximale Zeitlücke", 0.001, 1)
        if type(self.camera_direction) is not int or self.camera_direction not in (-1, 1):
            raise ValueError("Kameradrehsinn muss +1 oder −1 sein.")
        if type(self.observable_confirmed) is not bool:
            raise ValueError("Beobachtbarkeit muss ausdrücklich bestätigt werden.")


@dataclass(frozen=True)
class SweepPoint:
    index: int
    pressure_mbar: int
    pulse_duration_ms: int


def sweep_pairs(pressures, durations, *, order=PRESSURE_FIRST):
    if order == PULSE_FIRST:
        for row, duration in enumerate(durations):
            for pressure in pressures if row % 2 == 0 else reversed(pressures):
                yield pressure, duration
    else:
        for row, pressure in enumerate(pressures):
            for duration in durations if row % 2 == 0 else reversed(durations):
                yield pressure, duration


@dataclass(frozen=True)
class ExperimentPlan:
    context: dict
    parameters: dict
    array_index: int
    pressure: SweepRange
    pulse: SweepRange
    classification: ClassificationConfig
    repetitions: int = 5
    settling_seconds: float = DEFAULT_SETTLING_SECONDS
    trial_timeout_seconds: float = 60.0
    snapshot: dict = field(default_factory=dict)
    capture_start_mode: str | None = "presence"
    uncertain_repeat_timing: str = DEFAULT_REPEAT_TIMING
    storage_profile: str = "review_video_v1"
    presence_confirm_seconds: float | None = 0.1
    measure_angular_velocity: bool = False
    measure_shape_features: bool = False
    sweep_order: str = PRESSURE_FIRST
    additional_pressures_mbar: tuple[int, ...] = ()

    def validate(self, *, require_pose=True):
        if type(self.measure_angular_velocity) is not bool:
            raise ValueError("Winkelgeschwindigkeit muss ein- oder ausgeschaltet sein.")
        if type(self.measure_shape_features) is not bool:
            raise ValueError("STL-Formauswertung muss ein- oder ausgeschaltet sein.")
        if self.presence_confirm_seconds is not None:
            finite(self.presence_confirm_seconds, "Bauteilbestätigung", 0.05, 0.5)
        if self.storage_profile not in {"review_video_v1", "legacy_npy"}:
            raise ValueError("Unbekanntes Aufnahmeformat.")
        if self.uncertain_repeat_timing not in {"series_end", "campaign_end"}:
            raise ValueError("Ungültiger Zeitpunkt für unsichere Wiederholungen.")
        if self.capture_start_mode not in {None, "presence", "motion", "hardware", "manual"}:
            raise ValueError("Unbekannter Kamera-Startmodus.")
        if require_pose:
            validate_context(self.context)
        parameters = validate_parameters(self.parameters)
        if type(self.array_index) is not int or self.array_index not in range(1, 5):
            raise ValueError("Genau ein physisches Array 1–4 auswählen.")
        selected = parameters["arrays"][self.array_index - 1]
        if not selected["enabled"] or not any(selected["nozzles_enabled"]):
            raise ValueError("Der Kandidat benötigt aktive Düsen.")
        if any(a["enabled"] for a in parameters["arrays"] if a["index"] != self.array_index):
            raise ValueError("Nur das ausgewählte Versuchsarray darf aktiv sein.")
        if parameters["conveyor_speed_mm_per_sec"] <= 0:
            raise ValueError("Bandgeschwindigkeit größer als 0 mm/s festlegen.")
        if type(self.repetitions) is not int or not 1 <= self.repetitions <= 10000:
            raise ValueError("Wiederholungszahl muss zwischen 1 und 10000 liegen.")
        finite(self.settling_seconds, "Einschwingzeit", 0, 3600)
        finite(self.trial_timeout_seconds, "Versuchszeitlimit", 1, 3600)
        self.classification.validate()
        if self.sweep_order not in (PRESSURE_FIRST, PULSE_FIRST):
            raise ValueError("Unbekannte Rasterreihenfolge.")
        pressures = self.pressure.values(0, 6000)
        durations = self.pulse.values(1, 500)
        additional = self.additional_pressures_mbar
        if not isinstance(additional, tuple) or any(
            type(pressure) is not int or not 0 <= pressure <= 6000 for pressure in additional
        ):
            raise ValueError("Zusätzliche Druckwerte müssen Ganzzahlen von 0 bis 6000 mbar sein.")
        if len(set(pressures + additional)) != len(pressures) + len(additional):
            raise ValueError("Zusätzliche Druckwerte dürfen vorhandene Werte nicht wiederholen.")
        if (len(pressures) + len(additional)) * len(durations) * self.repetitions > 1000000:
            raise ValueError("Eine Kampagne darf höchstens eine Million Versuche enthalten.")

    def points(self):
        return self._sweep_points

    @cached_property
    def _sweep_points(self):
        pressures = self.pressure.values(0, 6000)
        durations = self.pulse.values(1, 500)
        additional = self.additional_pressures_mbar
        # Append pressure blocks so saved trial point and repetition indices retain their meaning.
        if self.sweep_order == PULSE_FIRST:
            pairs = chain(
                sweep_pairs(pressures, durations, order=PULSE_FIRST),
                sweep_pairs(additional, durations[::-1]),
            )
        else:
            pairs = sweep_pairs(pressures + additional, durations)
        return tuple(
            SweepPoint(index, pressure, duration)
            for index, (pressure, duration) in enumerate(pairs)
        )

    def parameters_at(self, point, *, enabled=True):
        result = copy.deepcopy(self.parameters)
        for array in result["arrays"]:
            array["enabled"] = enabled and array["index"] == self.array_index
            if array["index"] != self.array_index:
                array["nozzles_enabled"] = [False] * 6
        array = result["arrays"][self.array_index - 1]
        array.update(pressure_mbar=point.pressure_mbar, pulse_duration_ms=point.pulse_duration_ms)
        return validate_parameters(result)

    def to_dict(self):
        value = asdict(self)
        if not self.additional_pressures_mbar:
            value.pop("additional_pressures_mbar")
        return value

    @classmethod
    def from_dict(cls, value, *, require_pose=True):
        value = copy.deepcopy(value)
        if not require_pose:
            value.setdefault("context", {})
        # Older campaign manifests still contain the retired measurement settings.
        value.pop("measure_belt_lift", None)
        value.pop("belt_lift_threshold_px", None)
        value.setdefault("settling_seconds", 5.0)
        value.setdefault("capture_start_mode", None)  # Preserve legacy campaign trigger semantics.
        value.setdefault("presence_confirm_seconds", None)
        value.setdefault("uncertain_repeat_timing", "series_end")
        value.setdefault("sweep_order", PULSE_FIRST)  # Keep archived point and slot indices.
        additional = value.get("additional_pressures_mbar", ())
        if not isinstance(additional, (list, tuple)):
            raise ValueError("Zusätzliche Druckwerte müssen als Liste vorliegen.")
        value["additional_pressures_mbar"] = tuple(additional)
        value["classification"].setdefault("algorithm_version", 1)
        value["pressure"] = SweepRange(**value["pressure"])
        value["pulse"] = SweepRange(**value["pulse"])
        value["classification"] = ClassificationConfig(**value["classification"])
        result = cls(**value)
        result.validate(require_pose=require_pose)
        return result


@dataclass
class TrialRecord:
    campaign_id: str
    trial_id: str
    point_index: int
    repetition: int
    created_utc: str
    requested_parameters: dict
    status: str = "applying"
    replaces_trial_id: str | None = None


@dataclass(frozen=True)
class ReviewAnnotation:
    label: str | None
    excluded: bool
    reason: str
    created_utc: str

    def validate(self):
        if self.label is not None and self.label not in LABELS:
            raise ValueError("Unbekannte Klasse.")
        if type(self.excluded) is not bool or not self.reason.strip():
            raise ValueError("Eine Begründung ist erforderlich.")
