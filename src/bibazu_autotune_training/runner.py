"""One-shot acquisition state machine. Only explicit conveyor commands start the belt."""

from __future__ import annotations

import copy
import shutil
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from bibazu_autotune.clients import ApiFailure
from bibazu_autotune.recipes import validate_parameters

from .models import TrialRecord
from .storage import CampaignStore, InsufficientSpaceError, read_json, utc_now

CAPTURE_STATES = {"arming", "waiting", "recording", "saving"}
TERMINAL = {"completed", "failed", "aborted"}


@dataclass
class FinalizingTrial:
    record: dict
    deadline: float
    future: Future | None = None
    last_poll: float = float("-inf")


def parameters_match(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            parameters_match(left[key], right[key]) for key in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            parameters_match(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(left - right) <= 1e-4
    return left == right


def camera_signature(state):
    signature = {
        key: copy.deepcopy(state.get(key))
        for key in (
            "processing",
            "camera_geometry",
            "has_background",
            "capture_config",
            "demo",
        )
    }
    capture = signature.get("capture_config")
    if isinstance(capture, dict) and not capture.get("presence_confirm_seconds", 0):
        # Old camera versions did not serialize the disabled optional guard.
        capture.pop("presence_confirm_seconds", None)
    return signature


class ExperimentRunner:
    def __init__(self, pressure, vision, emit=lambda *args: None, clock=time.monotonic):
        self.pressure, self.vision, self.emit, self.clock = pressure, vision, emit, clock
        self.state = "disconnected"
        self.store = None
        self.resumed_camera = None
        self.slot = 0
        self.record = None
        self.operation = self.motor_operation = None
        self.operation_started = self.motor_started = self.last_heartbeat = 0
        self.last_poll = -1
        self.last_live_poll = -1
        self.deadline = 0
        self.settled_pressure_mbar = None
        self.pause_requested = False
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="experiment-archive")
        self.archive = None
        self.previous_trial = None
        self.capture_overlap_supported = False
        self.cursor = 0
        self.replaces = None
        self.external_stop = lambda: False
        self.deferred_disable = None
        self.repeat_queue = []
        self.repeat_active = False
        self.return_slot = 0
        self.repeat_scope = None
        self.pending_repeat_slots = {}
        self.campaign_bytes = 0
        self.pulse_requested = False
        self.after_operation = None

    def change(self, state):
        self.state = state
        self.emit("state", state)
        if self.store:
            try:
                self.store.checkpoint(
                    self.slot,
                    state,
                    scheduler={
                        "repeat_queue": self.repeat_queue,
                        "repeat_active": self.repeat_active,
                        "return_slot": self.return_slot,
                        "repeat_scope": self.repeat_scope,
                    },
                )
            except OSError as exc:
                if state != "disconnected":
                    raise
                self.emit("error", "Fortschritt konnte nicht gespeichert werden: " + str(exc))
            self.emit_progress()

    def emit_progress(self):
        if not self.store:
            return
        total = self.total_slots()
        sweep_slot = self.return_slot if self.repeat_active else self.slot
        if self.previous_trial:
            sweep_slot = self.previous_trial.record["slot"]
        self.emit(
            "progress",
            {
                "slot": self.slot,
                "total": total,
                "point": asdict(self.point()),
                "repetition": self.slot % self.store.plan.repetitions + 1,
                "repetitions": self.store.plan.repetitions,
                "directory": str(self.store.directory),
                "can_skip": bool(self.record and self.record["slot"] == self.slot),
                "sweep_slot": sweep_slot,
                "repeat_active": self.repeat_active,
                "repeat_remaining": len(self.repeat_queue),
                "pending_repeats": len(self.pending_repeat_slots),
            },
        )

    def refresh_pending_repeats(self):
        self.pending_repeat_slots = {r["slot"]: r["trial_id"] for r in self.store.pending_repeats()}

    def prune_repeat_queue(self):
        """Only call between attempts; never remove the head of an active capture."""
        self.repeat_queue = [
            task
            for task in self.repeat_queue
            if self.pending_repeat_slots.get(task["slot"]) == task["trial_id"]
        ]
        if self.repeat_queue:
            self.slot = self.repeat_queue[0]["slot"]
            self.replaces = self.repeat_queue[0]["trial_id"]
        else:
            self.repeat_active = False
            self.slot = self.return_slot
            self.replaces = None

    def refresh_reviews(self, directory):
        if self.store is None or self.store.directory != Path(directory).resolve():
            return
        self.refresh_pending_repeats()
        if self.repeat_active and self.state == "gate":
            previous = list(self.repeat_queue)
            self.prune_repeat_queue()
            if previous != self.repeat_queue:
                self.record = None
                if self.repeat_active:
                    next_state = "gate"
                elif any(
                    self.repeat_scope is None
                    or slot // self.store.plan.repetitions == self.repeat_scope
                    for slot in self.pending_repeat_slots
                ):
                    next_state = "review_pending"
                else:
                    self.repeat_scope = None
                    next_state = "complete" if self.finished() else "gate"
                self.change(next_state)
                return
        if self.state == "review_pending" and not any(
            self.repeat_scope is None or slot // self.store.plan.repetitions == self.repeat_scope
            for slot in self.pending_repeat_slots
        ):
            self.repeat_scope = None
            self.change("complete" if self.finished() else "gate")
        else:
            self.emit_progress()

    def connect(self):
        if self.state != "disconnected":
            raise ApiFailure("Sitzung ist bereits verbunden.")
        response = self.pressure.acquire()
        self.operation = response["snapshot_operation_id"]
        self.operation_started = self.last_heartbeat = self.clock()
        self.change("connecting")

    def live_camera_state(self):
        state = self.vision.state()
        if state.get("stale_seconds", 99) > 1:
            raise ApiFailure("Keine aktuellen Kamerabilder.")
        if state.get("demo") and not getattr(self.pressure, "simulated", False):
            raise ApiFailure("Demo-Kamera ist für eine reale Messkampagne nicht zugelassen.")
        return state

    def check_camera(self):
        state = self.live_camera_state()
        if self.store:
            expected = self.resumed_camera or camera_signature(
                self.store.manifest["metadata"]["camera"]
            )
            if camera_signature(state) != expected:
                raise ApiFailure(
                    "Kamera-/Messkonfiguration hat sich während der Sitzung geändert. "
                    "Kampagne erneut wiederaufnehmen und Kamera prüfen."
                )
        return state

    def check_capture_support(self, plan):
        self.capture_overlap_supported = False
        if plan.capture_start_mode is None and plan.storage_profile != "review_video_v1":
            return
        capabilities = self.vision.capabilities()
        self.capture_overlap_supported = bool(
            capabilities.get("review_video_overlap")
            and plan.storage_profile == "review_video_v1"
            and plan.capture_start_mode == "presence"
            and plan.presence_confirm_seconds is not None
        )
        if plan.capture_start_mode is not None and not capabilities.get(
            "trial_start_mode_override"
        ):
            raise ApiFailure(
                "Kamera-API unterstützt die Durchlauferkennung noch nicht. "
                "Aktualisierte Kamera-GUI neu starten und erneut verbinden."
            )
        if plan.storage_profile == "review_video_v1" and not (
            capabilities.get("review_video_v1") and capabilities.get("direct_trial_output")
        ):
            raise ApiFailure("Kamera-GUI für kompakte Videos aktualisieren und neu starten.")
        if (
            plan.capture_start_mode == "presence"
            and plan.presence_confirm_seconds is not None
            and not capabilities.get("qualified_presence_start")
        ):
            raise ApiFailure(
                "Kamera-GUI für bestätigten Bauteilstart aktualisieren und neu starten."
            )

    def refresh_storage(self, directory):
        if self.store and self.store.directory == Path(directory).resolve():
            self.campaign_bytes = self.store.storage_bytes()

    def check_training_pulse_support(self):
        state = self.pressure.state()
        if not state.get("training_pulse_supported"):
            raise ApiFailure(
                "Für Messkampagnen muss die SPS-Trainingsimpuls-Erweiterung geladen sein."
            )
        return state

    def create(self, root, plan, assets, metadata):
        if self.state not in {"ready", "complete"} or self.operation or self.motor_operation:
            raise ApiFailure("Zuerst verbinden und laufende Operationen abschließen.")
        plc = self.check_training_pulse_support()
        camera = self.live_camera_state()
        self.check_capture_support(plan)
        self.store = CampaignStore.create(
            root,
            plan,
            assets=assets,
            metadata={**metadata, "camera": camera_signature(camera), "plc": plc},
        )
        self.resumed_camera = None
        self.slot, self.record, self.replaces = 0, None, None
        self.repeat_queue, self.repeat_active, self.return_slot, self.repeat_scope = (
            [],
            False,
            0,
            None,
        )
        self.pending_repeat_slots = {}
        self.campaign_bytes = self.store.storage_bytes()
        self.pause_requested = False
        self.settled_pressure_mbar = None
        self.emit("campaign", str(self.store.directory))
        self.disable("gate")

    def resume(self, directory, confirmed_camera=None):
        if self.state not in {"ready", "complete"} or self.operation or self.motor_operation:
            raise ApiFailure("Zuerst verbinden und laufende Operationen abschließen.")
        self.check_training_pulse_support()
        store = CampaignStore(directory)
        store.verify_assets()
        archived_camera = camera_signature(store.manifest["metadata"]["camera"])
        current_camera = camera_signature(self.live_camera_state())
        if bool(archived_camera["demo"]) != bool(current_camera["demo"]):
            raise ApiFailure(
                "Für die Kampagne wieder denselben Kameramodus wählen (Demo oder real)."
            )
        if current_camera != archived_camera and current_camera != confirmed_camera:
            self.emit(
                "camera_resume_confirmation",
                {
                    "directory": str(store.directory),
                    "archived": archived_camera,
                    "current": current_camera,
                },
            )
            return
        self.check_capture_support(store.plan)
        self.store = store
        self.resumed_camera = current_camera
        self.store.interrupt_unfinished()
        self.campaign_bytes = self.store.storage_bytes()
        self.refresh_pending_repeats()
        scheduler = read_json(self.store.directory / "progress.json").get("scheduler", {})
        self.repeat_active = bool(scheduler.get("repeat_active", False))
        self.repeat_queue = scheduler.get("repeat_queue", []) if self.repeat_active else []
        self.repeat_scope = scheduler.get("repeat_scope")
        self.return_slot = self.store.next_slot()
        records = self.store.trials()
        for task in self.repeat_queue:
            if not any(
                r["trial_id"] == task["trial_id"] and r["slot"] == task["slot"] for r in records
            ):
                raise ApiFailure("Wiederholungsauftrag gehört nicht zur Kampagne.")
        while self.repeat_queue and any(
            r.get("replaces_trial_id") == self.repeat_queue[0]["trial_id"]
            and r.get("resolution") in {"accepted", "uncertain", "skipped"}
            for r in records
        ):
            self.repeat_queue.pop(0)
        self.repeat_queue = [
            task
            for task in self.repeat_queue
            if self.pending_repeat_slots.get(task["slot"]) == task["trial_id"]
        ]
        self.slot = self.store.next_slot()
        if self.repeat_queue:
            self.slot = self.repeat_queue[0]["slot"]
        else:
            self.repeat_active = False
        pending = [r for r in self.store.trials() if r["slot"] == self.slot]
        self.replaces = pending[-1]["trial_id"] if pending else None
        if self.repeat_active:
            self.replaces = self.repeat_queue[0]["trial_id"]
        self.record = None
        self.pause_requested = False
        self.settled_pressure_mbar = None
        self.emit("campaign", str(self.store.directory))
        self.disable(
            "review_pending"
            if self.pending_repeat_slots
            and not self.repeat_active
            and (
                self.finished()
                or self.repeat_scope is not None
                and any(
                    slot // self.store.plan.repetitions == self.repeat_scope
                    for slot in self.pending_repeat_slots
                )
            )
            else "complete"
            if self.finished()
            else "gate"
        )

    def total_slots(self):
        return len(self.store.plan.points()) * self.store.plan.repetitions

    def finished(self):
        return self.slot >= self.total_slots()

    def repeating_completed_sweep(self):
        return (
            self.store is not None and self.repeat_active and self.return_slot >= self.total_slots()
        )

    def repeat_uncertain(self):
        if self.state == "gate":
            self.refresh_reviews(self.store.directory)
            self.change(self.state)
            return  # Ignore a stale button click after the series was resolved by review.
        if (
            self.state not in {"review_pending", "complete"}
            or self.operation
            or self.motor_operation
        ):
            raise ApiFailure("Offene Versuche erst nach Abschluss der Reihe wiederholen.")
        scope = None if self.finished() else self.repeat_scope
        self.refresh_reviews(self.store.directory)
        pending = [
            {"slot": slot, "trial_id": trial_id}
            for slot, trial_id in sorted(self.pending_repeat_slots.items())
            if scope is None or slot // self.store.plan.repetitions == scope
        ]
        if not pending:
            self.change(self.state)
            return  # A review may have resolved the last task since the button was displayed.
        self.repeat_scope = scope
        self.return_slot = self.store.next_slot()
        self.repeat_queue = pending
        self.repeat_active = True
        self.slot = self.repeat_queue[0]["slot"]
        self.replaces = self.repeat_queue[0]["trial_id"]
        self.record = None
        self.pause_requested = False
        self.state = "gate"
        self.confirm()

    def defer_uncertain(self):
        if self.state in {"gate", "complete"}:
            return
        if self.state != "review_pending" or self.operation or self.motor_operation:
            raise ApiFailure("Laufende Reihe zuerst abschließen.")
        self.repeat_scope = None
        self.pause_requested = False
        self.change("complete" if self.finished() else "gate")

    def advance(self):
        old_point = self.point().index
        self.record = None
        if self.repeat_active:
            self.refresh_pending_repeats()
            self.repeat_queue.pop(0)
            self.prune_repeat_queue()
            if self.repeat_queue:
                self.slot = self.repeat_queue[0]["slot"]
                self.replaces = self.repeat_queue[0]["trial_id"]
                if self.point().index == old_point:
                    self.begin_attempt(new_combination=False)
                else:
                    self.disable("gate")
                return
            self.repeat_active = False
            self.slot = self.return_slot
            pending = any(
                self.repeat_scope is None
                or slot // self.store.plan.repetitions == self.repeat_scope
                for slot in self.pending_repeat_slots
            )
            if pending:
                self.disable("review_pending")
            else:
                self.repeat_scope = None
                self.disable("complete" if self.finished() else "gate")
            return
        self.slot += 1
        finished = self.finished()
        if not finished and self.point().index == old_point:
            # The just-saved resolution and review events already update the index.
            # Scanning previous trial files here stalls the next capture as campaigns grow.
            self.begin_attempt(new_combination=False)
            return
        self.refresh_pending_repeats()
        if finished:
            self.repeat_scope = None
            self.disable("review_pending" if self.pending_repeat_slots else "complete")
        else:
            self.repeat_scope = old_point
            if self.store.plan.uncertain_repeat_timing == "series_end" and (
                any(
                    slot // self.store.plan.repetitions == old_point
                    for slot in self.pending_repeat_slots
                )
            ):
                self.disable("review_pending")
            else:
                self.repeat_scope = None
                self.disable("gate")

    def end_campaign(self, delete, expected_directory):
        if self.store is None or self.store.directory != Path(expected_directory).resolve():
            raise ApiFailure("Die ausgewählte Kampagne ist nicht mehr aktuell.")
        if self.state not in {
            "paused",
            "ready",
            "complete",
            "review_pending",
            "disconnected",
            "gate",
        } or (self.operation or self.motor_operation or self.archive or self.previous_trial):
            raise ApiFailure("Aufnahme und laufende Operationen zuerst beenden.")
        store = self.store
        self.release(error="Kampagne abgebrochen")
        store.checkpoint(self.slot, "cancelled")
        self.store, self.record, self.replaces = None, None, None
        self.slot = 0
        self.pending_repeat_slots = {}
        self.pause_requested = False
        deleted = False
        try:
            if delete:
                store.delete()
                deleted = True
        finally:
            self.emit(
                "campaign_ended",
                {
                    "directory": str(store.directory),
                    "deleted": deleted,
                    "delete_requested": bool(delete),
                },
            )

    def point(self):
        plan = self.store.plan
        points = plan.points()
        return points[min(self.slot // plan.repetitions, len(points) - 1)]

    def invalidate_settled_pressure(self, parameters):
        if self.settled_pressure_mbar is not None and (
            parameters is None
            or parameters["arrays"][self.store.plan.array_index - 1]["pressure_mbar"]
            != self.settled_pressure_mbar
        ):
            self.settled_pressure_mbar = None

    def apply(self, parameters, next_state):
        if self.operation or self.motor_operation:
            raise ApiFailure("SPS-Operation läuft noch.")
        self.invalidate_settled_pressure(parameters)
        self.operation = self.pressure.apply(parameters)["operation_id"]
        self.expected_parameters = parameters
        self.operation_started = self.clock()
        self.after_operation = next_state
        self.change("applying" if next_state == "settling" else "disabling")

    def disable(self, next_state):
        if self.external_stop():
            self.deferred_disable = next_state
            if self.state != "stopping":
                self.change("stopping")
            return
        parameters = self.store.plan.parameters_at(self.point(), enabled=False)
        self.apply(parameters, next_state)

    def can_confirm_series(self):
        return self.state in {"gate", "review_pending"} and not (
            self.operation or self.motor_operation or self.previous_trial or self.finished()
        )

    def confirm_automatically(self):
        if not (self.pause_requested or self.external_stop()) and self.can_confirm_series():
            self.confirm()

    def confirm(self):
        if not self.can_confirm_series():
            raise ApiFailure("Keine neue Reihe zur Freigabe bereit.")
        if self.repeat_active:
            old_point = self.point().index
            self.refresh_reviews(self.store.directory)
            if not self.repeat_active or self.point().index != old_point:
                return  # A different parameter combination needs a separate release.
        self.check_camera()
        self.check_capture_support(self.store.plan)
        if self.state == "review_pending":
            # Continue with the regular sweep, keeping unresolved attempts for later.
            self.repeat_scope = None
        self.pause_requested = False
        self.begin_attempt(new_combination=True)

    def begin_attempt(self, *, new_combination):
        point = self.point()
        plan = self.store.plan
        parameters = plan.parameters_at(point, enabled=False)
        self.pulse_requested = False
        if new_combination and self.settled_pressure_mbar == point.pressure_mbar:
            self.invalidate_settled_pressure(self.pressure.state().get("parameters"))
        settling_seconds = 0.0
        if new_combination and self.settled_pressure_mbar != point.pressure_mbar:
            settling_seconds = plan.settling_seconds
        self.record = asdict(
            TrialRecord(
                self.store.campaign_id,
                uuid.uuid4().hex,
                point.index,
                self.slot % plan.repetitions + 1,
                utc_now(),
                plan.parameters_at(point),
                replaces_trial_id=self.replaces,
            )
        )
        self.record.update(
            schema_version=1,
            storage_profile=plan.storage_profile,
            slot=self.slot,
            analytical=plan.snapshot.get("analytical_by_duration", {}).get(
                str(point.pulse_duration_ms), {}
            ),
            settling_seconds=settling_seconds,
            training_pulse_completed=None,
            overlaps_previous_video=self.previous_trial is not None,
        )
        self.store.save_trial(self.record)
        try:
            self.store.reserve_capture(self.record)
        except InsufficientSpaceError as exc:
            self.pause_requested = True
            self.record.update(status="interrupted", error=str(exc))
            self.store.save_trial(self.record)
            self.emit("error", str(exc))
            self.disable("paused")
            return
        self.replaces = None
        self.emit("attempt_started", self.record["trial_id"])
        if new_combination:
            self.apply(parameters, "settling")
        else:
            actual = self.pressure.state()["parameters"]
            if not parameters_match(actual, parameters):
                raise ApiFailure("SPS-Parameter wurden außerhalb der Messreihe geändert.")
            self.record["readback_parameters"] = copy.deepcopy(actual)
            self.arm()

    def arm(self):
        if self.pause_requested or self.external_stop():
            self.pause()
            return
        try:
            self.store.check_space()
        except InsufficientSpaceError as exc:
            self.emit("error", str(exc))
            self.pause()
            return
        state = self.check_camera()
        mode = self.store.plan.capture_start_mode
        if mode is not None:
            state = copy.deepcopy(state)
            state["capture_config"]["start_mode"] = mode
            if mode == "presence" and self.store.plan.presence_confirm_seconds is not None:
                seconds = self.store.plan.presence_confirm_seconds
                state["capture_config"].update(
                    presence_confirm_seconds=seconds,
                    pre_roll_seconds=max(
                        state["capture_config"].get("pre_roll_seconds", 0), seconds + 0.05
                    ),
                )
        self.emit("capture_mode", state["capture_config"]["start_mode"])
        self.emit("capture_guard", state["capture_config"].get("presence_confirm_seconds"))
        direction = self.store.capture_camera_direction()
        self.record.update(
            status="arming", camera_state=state, evaluation_camera_direction=direction
        )
        self.store.save_trial(self.record)
        self.change("arming")
        self.vision.start(
            self.store.campaign_id,
            self.record["trial_id"],
            {
                "experiment_schema_version": 1,
                "slot": self.slot,
                "transition": self.store.plan.context,
                "parameters": self.record["requested_parameters"],
                "target_angle_deg": self.store.plan.classification.target_angle_deg,
                "camera_direction": direction,
            },
            self.store.plan.trial_timeout_seconds,
            **({"start_mode": mode} if mode is not None else {}),
            **(
                {"presence_confirm_seconds": self.store.plan.presence_confirm_seconds}
                if mode == "presence" and self.store.plan.presence_confirm_seconds is not None
                else {}
            ),
            **(
                {
                    "storage_profile": "review_video_v1",
                    "output_directory": str(self.store.trial_directory(self.record["trial_id"])),
                }
                if self.store.plan.storage_profile == "review_video_v1"
                else {}
            ),
            **(
                {"overlap_save": True}
                if self.capture_overlap_supported and not self.repeat_active
                else {}
            ),
        )
        self.deadline = self.clock() + self.store.plan.trial_timeout_seconds + 30

    def set_capture_pulse(self, array_index):
        response = self.pressure.set_training_pulse(array_index)
        self.operation = response["operation_id"]
        self.operation_started = self.clock()
        self.after_operation = "pulse_grant" if array_index else "pulse_revoke"
        if array_index:
            self.pulse_requested = True

    def trigger(self):
        if (
            self.state != "waiting"
            or self.record["camera_state"]["capture_config"]["start_mode"] != "manual"
        ):
            raise ApiFailure("Manueller Trigger nur bei scharfer Kamera im manuellen Modus.")
        self.vision.trigger(self.record["trial_id"])

    def pause(self, *, hold_review=False):
        self.settled_pressure_mbar = None
        if hold_review and self.state == "review_pending":
            self.pause_requested = True
        if self.state in {
            "disconnected",
            "connecting",
            "ready",
            "complete",
            "review_pending",
            "paused",
        }:
            return
        self.pause_requested = True
        if self.state in CAPTURE_STATES:
            if self.operation or self.motor_operation or self.external_stop():
                return
            if self.pulse_requested and self.record["training_pulse_completed"] is None:
                self.set_capture_pulse(0)
                return
            try:
                self.vision.abort(self.record["trial_id"])
            except ApiFailure:
                # Completion can race the abort request. Archive that result normally.
                if self.vision.trial(self.record["trial_id"])["status"] not in TERMINAL:
                    raise
        elif self.archive or self.operation or self.motor_operation or self.deferred_disable:
            return
        else:
            if self.record and self.record["status"] not in TERMINAL:
                self.record.update(status="interrupted", error="Manuell pausiert.")
                self.store.save_trial(self.record)
            self.disable("paused")

    def retry(self):
        if self.state != "paused" or self.previous_trial:
            raise ApiFailure("Wiederholung erst nach abgeschlossener Fehlerpause.")
        self.replaces = (
            self.repeat_queue[0]["trial_id"]
            if self.repeat_active
            else self.record["trial_id"]
            if self.record
            else self.replaces
        )
        self.pause_requested = False
        self.state = "gate"
        self.confirm()

    def skip(self):
        if self.state != "paused" or not self.record or self.previous_trial:
            raise ApiFailure("Kein pausierter Einzelversuch vorhanden.")
        self.record["resolution"] = "skipped"
        self.store.save_trial(self.record)
        self.refresh_pending_repeats()
        self.pause_requested = False
        # Return through the series gate with arrays disabled.
        if self.repeat_active:
            self.repeat_queue.pop(0)
            self.prune_repeat_queue()
            if self.repeat_queue:
                self.slot = self.repeat_queue[0]["slot"]
                self.replaces = self.repeat_queue[0]["trial_id"]
            else:
                self.repeat_active = False
                self.slot = self.return_slot
        else:
            self.slot += 1
        self.record = None
        self.change(
            "review_pending"
            if self.finished() and self.pending_repeat_slots
            else "complete"
            if self.finished()
            else "gate"
        )

    def conveyor(self, start):
        if self.state in {"disconnected", "connecting"} or self.motor_operation:
            raise ApiFailure("Keine freie SPS-Verbindung.")
        if start and (
            self.operation
            or self.state
            not in {
                "ready",
                "gate",
                "paused",
                "waiting",
                "recording",
                "complete",
                "review_pending",
            }
        ):
            raise ApiFailure("Bandstart erst nach Abschluss der laufenden Operation.")
        response = self.pressure.start_conveyor() if start else self.pressure.stop_conveyor()
        self.motor_operation = response["operation_id"]
        self.motor_started = self.clock()
        self.emit("motor_pending", True)

    def tick(self):
        if self.state == "disconnected":
            return
        now = self.clock()
        if now - self.last_heartbeat >= 5:
            self.pressure.heartbeat()
            if self.vision.session_id:
                self.vision.heartbeat()
            self.last_heartbeat = now
        if now - self.last_poll >= 0.5:
            plc_state = self.pressure.state()
            self.invalidate_settled_pressure(plc_state.get("parameters"))
            self.emit("pressure_state", plc_state)
            if self.store:
                self.emit(
                    "storage_info",
                    {
                        "free_bytes": shutil.disk_usage(self.store.directory).free,
                        "campaign_bytes": self.campaign_bytes,
                    },
                )
            self.last_poll = now
        if self.previous_trial:
            self.poll_previous_trial(now)
        if self.motor_operation:
            result = self.pressure.operation(self.motor_operation)
            if result["status"] != "pending":
                self.motor_operation = None
                self.emit("motor_pending", False)
                if result["status"] != "succeeded":
                    raise ApiFailure(result.get("error", "Bandoperation fehlgeschlagen."))
            elif now - self.motor_started > 30:
                raise ApiFailure("Bandoperation antwortet nicht.")
        if self.operation:
            result = self.pressure.operation(self.operation)
            if result["status"] == "pending":
                if now - self.operation_started > 15:
                    raise ApiFailure("SPS-Operation antwortet nicht; keine Wiederholung.")
                return
            self.operation = None
            if result["status"] != "succeeded":
                raise ApiFailure(result.get("error", "SPS-Operation fehlgeschlagen."))
            if self.state in CAPTURE_STATES:
                if self.after_operation == "pulse_revoke":
                    self.record["training_pulse_completed"] = result["training_pulse_completed"]
                else:
                    self.record["training_pulse_granted_utc"] = utc_now()
            else:
                self.parameters_applied(result, now)
                if self.state == "ready":
                    return
        if self.deferred_disable:
            if not self.external_stop():
                next_state, self.deferred_disable = self.deferred_disable, None
                self.disable(next_state)
            return
        if self.pause_requested and self.state in CAPTURE_STATES:
            self.pause()
            if self.operation or self.external_stop() or self.motor_operation:
                return
        if self.pause_requested and self.state not in CAPTURE_STATES and not self.archive:
            self.pause()
            if self.state != "paused":
                return
        if self.state == "settling" and now >= self.deadline:
            self.settled_pressure_mbar = self.point().pressure_mbar
            self.arm()
        elif self.state in CAPTURE_STATES:
            self.poll_capture(now)
        elif self.archive and self.archive.done():
            future, self.archive = self.archive, None
            self.record = future.result()
            self.publish_record(self.record, resolve=not self.pause_requested)
            if self.pause_requested:
                self.disable("paused")
            else:
                self.advance()

    def publish_record(self, record, *, resolve):
        self.campaign_bytes += sum(
            path.stat().st_size
            for path in self.store.trial_directory(record["trial_id"]).rglob("*")
            if path.is_file()
        )
        self.emit("result", copy.deepcopy(record))
        if resolve:
            record["resolution"] = (
                "accepted" if record["evaluation"]["quality"] == "valid" else "uncertain"
            )
            self.store.save_trial(record)
            if self.store.needs_repeat(record):
                self.pending_repeat_slots[record["slot"]] = record["trial_id"]
            else:
                self.pending_repeat_slots.pop(record["slot"], None)

    def archive_capture(self, record, trial):
        record.update(
            status="archiving",
            camera_result_status=trial["status"],
            training_pulse_completed=bool(record["training_pulse_completed"]),
        )
        self.store.save_trial(record)
        return self.pool.submit(self.store.finish, record, trial)

    def poll_previous_trial(self, now):
        previous = self.previous_trial
        if previous.future is not None:
            if not previous.future.done():
                return
            record = previous.future.result()
            previous.future = None
            if record is not None:
                self.publish_record(record, resolve=True)
                self.previous_trial = None
                self.emit_progress()
                return
            if now > previous.deadline:
                raise ApiFailure("Speicherung des vorherigen Kamera-Versuchs antwortet nicht mehr.")
        if now - previous.last_poll >= 0.1:
            previous.last_poll = now
            previous.future = self.pool.submit(
                self.finish_previous_trial, self.store, previous.record
            )

    def finish_previous_trial(self, store, record):
        trial = self.vision.trial(record["trial_id"])
        if trial["status"] in TERMINAL:
            return store.finish(dict(record, camera_result_status=trial["status"]), trial)

    def parameters_applied(self, result, now):
        actual = (result.get("snapshot") or self.pressure.state())["parameters"]
        validate_parameters(actual)
        if self.state == "connecting":
            self.vision.acquire()
            self.live_camera_state()
            self.cursor = self.vision.measurements()["latest_cursor"]
            self.change("ready")
            return
        if not parameters_match(actual, self.expected_parameters):
            raise ApiFailure("SPS-Rücklesen stimmt nicht mit dem Versuchsplan überein.")
        next_state = self.after_operation
        if next_state == "settling":
            self.record["readback_parameters"] = copy.deepcopy(actual)
            self.record["parameters_confirmed_utc"] = utc_now()
            self.store.save_trial(self.record)
            self.deadline = now + self.record["settling_seconds"]
        self.change(next_state)

    def poll_capture(self, now):
        trial_id = self.record["trial_id"]
        trial = self.vision.trial(trial_id)
        status = trial["status"]
        if now > self.deadline and status not in TERMINAL:
            raise ApiFailure("Kamera-Versuch antwortet nicht mehr.")
        if status == "armed" and not self.pulse_requested:
            if "training_camera_armed_utc" not in self.record:
                self.record["training_camera_armed_utc"] = utc_now()
            if trial.get("ready_for_pulse") is not False and not (
                self.pause_requested or self.motor_operation or self.external_stop()
            ):
                self.record["training_camera_ready_utc"] = utc_now()
                self.set_capture_pulse(self.store.plan.array_index)
            return
        if status in TERMINAL or status == "saving":
            if self.pulse_requested and self.record["training_pulse_completed"] is None:
                if not (self.motor_operation or self.external_stop()):
                    self.set_capture_pulse(0)
                return
        if status in TERMINAL:
            if self.previous_trial:
                if self.state != "saving":
                    self.change("saving")
                return
            self.archive = self.archive_capture(self.record, trial)
            self.change("archiving")
        elif (
            status == "saving"
            and trial.get("successor_available")
            and self.record["training_pulse_completed"] is True
            and not (self.previous_trial or self.pause_requested or self.repeat_active)
            and not (self.motor_operation or self.external_stop())
            and (self.slot + 1) % self.store.plan.repetitions != 0
        ):
            self.record.update(status="archiving")
            self.store.save_trial(self.record)
            self.previous_trial = FinalizingTrial(self.record, self.deadline)
            self.advance()
        else:
            mapped = {"pending": "arming", "armed": "waiting"}.get(status, status)
            if mapped != self.state:
                self.change(mapped)
            if now - self.last_live_poll >= 0.1:
                batch = self.vision.measurements(self.cursor)
                self.cursor = batch["next_cursor"]
                self.last_live_poll = now
                self.emit(
                    "measurements",
                    [row for row in batch["measurements"] if row.get("trial_id") == trial_id],
                )

    def fail(self, error):
        self.emit("error", str(error))
        self.release(error=str(error))

    def release(self, *, error="Sitzung beendet"):
        self.settled_pressure_mbar = None
        if self.record and self.state in CAPTURE_STATES:
            try:
                self.pressure.release()
            except Exception:
                pass
            try:
                self.vision.abort(self.record["trial_id"])
            except Exception:
                pass
        if self.archive:
            # Preserve pending copies even when the connection is lost.
            try:
                self.record = self.archive.result()
            except Exception as exc:
                error += "; Archivierung: " + str(exc)
            self.archive = None
        if self.previous_trial:
            previous, self.previous_trial = self.previous_trial, None
            try:
                archived = previous.future.result() if previous.future is not None else None
                if archived is not None:
                    self.publish_record(archived, resolve=True)
                else:
                    previous.record.update(status="interrupted", error=error)
                    self.store.save_trial(previous.record)
            except Exception as exc:
                self.emit("error", "Vorheriger Versuch konnte nicht archiviert werden: " + str(exc))
        if self.record and self.record["status"] not in TERMINAL:
            self.record.update(status="interrupted", error=error)
            try:
                self.store.save_trial(self.record)
            except OSError as exc:
                self.emit("error", "Versuchsstatus konnte nicht gespeichert werden: " + str(exc))
        if (
            self.store
            and self.pressure.session_id
            and not self.external_stop()
            and self.state
            not in {
                "disconnected",
                "connecting",
                "ready",
                "complete",
            }
        ):
            try:
                operation = self.pressure.apply(
                    self.store.plan.parameters_at(self.point(), enabled=False)
                )["operation_id"]
                deadline = time.monotonic() + 2
                while True:
                    result = self.pressure.operation(operation)
                    if result["status"] == "succeeded":
                        break
                    if result["status"] != "pending" or time.monotonic() >= deadline:
                        raise ApiFailure("Array-Deaktivierung wurde nicht bestätigt.")
                    time.sleep(0.02)
            except Exception as exc:
                self.emit("error", "Array-Deaktivierung nicht bestätigt: " + str(exc))
        for client in (self.vision, self.pressure):
            try:
                client.release()
            except Exception:
                pass
        self.operation = self.motor_operation = None
        self.deferred_disable = None
        self.emit("motor_pending", False)
        self.change("disconnected")

    def close(self):
        self.release()
        self.pool.shutdown(wait=True)
