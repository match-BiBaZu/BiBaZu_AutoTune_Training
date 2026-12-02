"""Portable campaign folders, atomic records and auditable review annotations."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import re
import shutil
import uuid
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from itertools import count
from pathlib import Path

from bibazu_autotune.engine import atomic_json

from . import SCHEMA_VERSION
from .angular_velocity import angular_velocity
from .belt_lift import evaluate_lift
from .classification import evaluate
from .models import ExperimentPlan, ReviewAnnotation, current_review_reason, finite


class InsufficientSpaceError(OSError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _manual_angle_label(plan):
    angle = f"{plan.classification.target_angle_deg:.3f}".rstrip("0").rstrip(".")
    signed_angle = plan.context.get("signed_angle_deg")
    if signed_angle is None:
        candidate = plan.snapshot.get("candidate") or {}
        signed_angle = (candidate.get("turn") or {}).get("signed_angle_deg")
    if type(signed_angle) in (int, float) and 0 < abs(signed_angle) <= 360:
        sign = "+" if signed_angle > 0 else "-"
        angle = sign + angle
    return f"{angle}Grad"


def _campaign_name(plan, mesh, created_utc):
    part = re.sub(r"[^\w.-]+", "-", Path(mesh).stem)[:48].strip("._-") or "Werkstueck"
    local_time = datetime.fromisoformat(created_utc).astimezone()
    if plan.context.get("kind") == "manual":
        transition = _manual_angle_label(plan)
    else:
        source = plan.context["source_pose_id"]
        target = plan.context["target_pose_id"]
        transition = re.sub(r"[^\w.-]+", "-", f"Pose-{source}-zu-{target}")[:40].rstrip(".-")
    return f"{part}_{local_time:%Y-%m-%d_%H-%M}_{transition}"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Dateipfad verlässt den Datenordner.")
    return path


def write_samples(path, samples, *, include_lift=False):
    fields = [
        "timestamp",
        "frame_id",
        "angle_deg",
        "continuous_angle_deg",
        "segment",
        "gap",
        "valid",
        "present",
        "touching_border",
        "confidence",
        "axis_deg",
        "area",
        "processing_ms",
    ]
    if include_lift:
        fields.extend(("belt_support_px", "belt_gap_px"))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)
    temporary.replace(path)


def evaluate_capture(rows, config, manifest, record, *, measure_angular_velocity=False):
    manifest = manifest or {}
    stop = manifest.get("stop_reason", record.get("stop_reason"))
    completed = (
        bool(manifest)
        and record["status"] == "completed"
        and not manifest.get("aborted")
        and manifest.get("stop_reason") == "part_left"
    )
    if record["status"] == "aborted" or record.get("error"):
        stop = None  # Never treat an external cancellation or IO error as a memory cutoff.
    evaluation, samples = evaluate(
        rows,
        config,
        completed=completed,
        dropped_frames=manifest.get("dropped_frames", 0),
        stop_reason=stop,
    )
    if measure_angular_velocity:
        evaluation.update(angular_velocity(evaluation, samples))
    return evaluation, samples


class CampaignStore:
    def storage_bytes(self):
        return sum(path.stat().st_size for path in self.directory.rglob("*") if path.is_file())

    def reviewed_videos(self):
        result = []
        for record in self.trials():
            if self.annotation(record["trial_id"]) is None:
                continue
            directory = self.trial_directory(record["trial_id"])
            clip = inside(directory, record.get("clip") or "clip")
            manifest_path = clip / "manifest.json"
            if not manifest_path.is_file():
                continue
            manifest = read_json(manifest_path)
            media = manifest.get("media", {})
            if manifest.get("schema_version") != 2 or media.get("file") != "review.mp4":
                continue
            literal = clip / "review.mp4"
            if literal.is_symlink() or getattr(literal, "is_junction", lambda: False)():
                continue
            video = inside(clip, "review.mp4")
            if video != literal:
                continue
            if video.is_file() and media.get("state") in {"available", "deleting", "failed"}:
                result.append(
                    {"trial_id": record["trial_id"], "path": video, "bytes": video.stat().st_size}
                )
        return result

    def delete_review_video(self, trial_id):
        candidates = {v["trial_id"]: v for v in self.reviewed_videos()}
        if trial_id not in candidates:
            raise ValueError("Nur vorhandene Prüfvideos mit gespeicherter Prüfung löschen.")
        video = candidates[trial_id]["path"]
        if video.name != "review.mp4" or video.is_symlink() or video.resolve() != video:
            raise ValueError("Ungültiges Prüfvideo-Löschziel.")
        manifest_path = video.parent / "manifest.json"
        manifest = read_json(manifest_path)
        if manifest.get("metadata", {}).get("trial_id") != trial_id or (
            manifest.get("metadata", {}).get("run_id") != self.campaign_id
        ):
            raise ValueError("Prüfvideo gehört nicht zu dieser Kampagne.")
        # Journal intent first. Recovery distinguishes missing media from missing measurements.
        previous_state = manifest["media"]["state"]
        manifest["media"].update(state="deleting", deletion_requested_utc=utc_now())
        atomic_json(manifest_path, manifest)
        try:
            video.unlink()
        except OSError:
            manifest["media"]["state"] = previous_state
            atomic_json(manifest_path, manifest)
            raise
        manifest["media"].update(state="deleted", deleted_utc=utc_now())
        atomic_json(manifest_path, manifest)
        return candidates[trial_id]["bytes"]

    def delete(self):
        """Delete exactly this identified campaign; never follow linked directories."""
        target = self.directory.resolve(strict=True)
        directory_name = self.manifest.get("campaign_name", self.campaign_id)
        if not re.fullmatch(r"[0-9a-f]{32}", self.campaign_id) or target.name != directory_name:
            raise ValueError("Nur ein eindeutig benannter Kampagnenordner darf gelöscht werden.")
        manifest = read_json(target / "campaign.json")
        if (
            manifest.get("campaign_id") != self.campaign_id
            or manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("campaign_name", self.campaign_id) != directory_name
        ):
            raise ValueError("Kampagnenkennung stimmt nicht mit dem Löschziel überein.")
        for directory, folders, files in os.walk(target, followlinks=False):
            for name in (*folders, *files):
                entry = Path(directory) / name
                if entry.is_symlink() or getattr(entry, "is_junction", lambda: False)():
                    raise ValueError("Verknüpfungen im Kampagnenordner verhindern das Löschen.")
        shutil.rmtree(target)

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.manifest = read_json(self.directory / "campaign.json")
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Nicht unterstützte Kampagnenversion.")
        self.campaign_id = self.manifest["campaign_id"]
        self.plan = ExperimentPlan.from_dict(self.manifest["plan"])

    @classmethod
    def create(cls, root, plan, *, assets=None, metadata=None):
        plan.validate()
        if not assets or assets.get("mesh") is None:
            raise ValueError("Die Kampagne benötigt eine archivierte STL.")
        campaign_id = uuid.uuid4().hex
        created_utc = utc_now()
        campaign_name = _campaign_name(plan, assets["mesh"], created_utc)
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        for index in count(1):
            directory = root / (campaign_name if index == 1 else f"{campaign_name}_{index}")
            try:
                directory.mkdir()
            except FileExistsError:
                continue
            break
        records = []
        for name, source in assets.items():
            source = Path(source).resolve()
            if not re.fullmatch(r"[a-z_]+", name):
                raise ValueError("Ungültiger Assetname.")
            content = source.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if name == "mesh" and digest != plan.snapshot.get("mesh_sha256"):
                raise ValueError("STL wurde seit der Auswertung geändert; erneut auswerten.")
            target = directory / "assets" / (name + source.suffix.lower())
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(content)
            records.append(
                {
                    "kind": name,
                    "path": target.relative_to(directory).as_posix(),
                    "sha256": digest,
                    "source_path": str(source),
                }
            )
        atomic_json(
            directory / "campaign.json",
            {
                "schema_version": SCHEMA_VERSION,
                "campaign_id": campaign_id,
                "campaign_name": directory.name,
                "created_utc": created_utc,
                "plan": plan.to_dict(),
                "assets": records,
                "metadata": metadata or {},
                "units": {
                    "geometry": "SI",
                    "pressure_mbar": "mbar gauge (PLC setpoint)",
                    "pulse_duration_ms": "ms",
                    "angle_deg": "degree",
                    "timestamp": "camera monotonic host seconds; not PLC synchronized",
                },
            },
        )
        store = cls(directory)
        store.checkpoint(0, "gate")
        return store

    def verify_assets(self):
        for asset in self.manifest["assets"]:
            path = inside(self.directory, asset["path"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != asset["sha256"]:
                raise ValueError("Archiviertes Asset fehlt oder wurde verändert.")

    def trial_directory(self, trial_id):
        if not re.fullmatch(r"[0-9a-f]{32}", trial_id):
            raise ValueError("Ungültige Versuchskennung.")
        return self.directory / "trials" / trial_id

    def save_trial(self, record):
        atomic_json(self.trial_directory(record["trial_id"]) / "trial.json", record)

    def reserve_capture(self, record):
        directory = self.trial_directory(record["trial_id"])
        self.check_space()
        if self.plan.storage_profile == "review_video_v1":
            atomic_json(
                directory / "capture-request.json",
                {
                    "format": "review_video_v1",
                    "run_id": self.campaign_id,
                    "trial_id": record["trial_id"],
                },
            )
        return directory

    def check_space(self):
        if shutil.disk_usage(self.directory).free < 1024**3:
            raise InsufficientSpaceError("Weniger als 1 GiB freier Speicher: Aufnahme pausiert.")

    def automatic_reanalysis(self):
        path = self.directory / "automatic_reanalysis.json"
        if not path.is_file():
            return {}
        document = read_json(path)
        if (
            not isinstance(document, dict)
            or document.get("schema_version") != 1
            or document.get("camera_direction") not in (-1, 1)
            or not isinstance(document.get("evaluations"), dict)
        ):
            raise ValueError("Unbekanntes Format der automatischen Neuauswertung.")
        return document

    @staticmethod
    def with_reanalysis(record, analysis):
        result = analysis.get("evaluations", {}).get(record["trial_id"])
        if result is not None:
            record.update(
                evaluation=result,
                reanalysis_camera_direction=analysis["camera_direction"],
                resolution="accepted" if result["quality"] == "valid" else "uncertain",
            )
        return record

    def trial(self, trial_id):
        return self.with_reanalysis(
            read_json(self.trial_directory(trial_id) / "trial.json"), self.automatic_reanalysis()
        )

    def trials(self):
        analysis = self.automatic_reanalysis()
        return sorted(
            (
                self.with_reanalysis(read_json(path), analysis)
                for path in self.directory.glob("trials/*/trial.json")
            ),
            key=lambda row: (row["created_utc"], row["trial_id"]),
        )

    def reanalyse(self, camera_direction):
        config = replace(
            self.plan.classification, algorithm_version=3, camera_direction=camera_direction
        )
        config.validate()
        evaluations, counts = {}, Counter()
        for record in self.trials():
            if (
                record.get("resolution") not in {"accepted", "uncertain"}
                or record["status"] not in {"completed", "failed"}
                or not record.get("clip")
            ):
                continue
            key = record["trial_id"]
            manifest, rows = self.recorded_angles(key)
            evaluation, _ = evaluate_capture(
                rows,
                config,
                manifest,
                record,
                measure_angular_velocity=self.plan.measure_angular_velocity,
            )
            evaluations[key] = evaluation
            counts[evaluation["label"] or "uncertain"] += 1
            annotation = self.annotation(key)
            if (
                annotation
                and not annotation["excluded"]
                and evaluation["label"] is not None
                and annotation["label"] is not None
                and annotation["label"] != evaluation["label"]
            ):
                counts["review_conflicts"] += 1
        if not evaluations:
            raise ValueError(
                "Keine abgeschlossenen Versuche mit gespeicherten Messwerten vorhanden."
            )
        atomic_json(
            self.directory / "automatic_reanalysis.json",
            {
                "schema_version": 1,
                "created_utc": utc_now(),
                "camera_direction": camera_direction,
                "apply_to_capture": True,
                "evaluations": evaluations,
            },
        )
        return counts

    def trial_classification(self, trial_id):
        return self._classification_for(self.trial(trial_id))

    def capture_camera_direction(self):
        analysis = self.automatic_reanalysis()
        # Older reanalyses recorded the selected direction without the capture flag.
        if analysis and analysis.get("apply_to_capture", True) is True:
            return analysis["camera_direction"]
        return self.plan.classification.camera_direction

    def _classification_for(self, record):
        config = self.plan.classification
        direction = record.get(
            "reanalysis_camera_direction",
            record.get("evaluation_camera_direction", config.camera_direction),
        )
        return replace(config, camera_direction=direction)

    def next_slot(self):
        # Trial records are authoritative: a crash between record and checkpoint is harmless.
        resolved = {
            row["slot"]
            for row in self.trials()
            if row.get("resolution") in {"accepted", "skipped", "uncertain"}
        }
        for slot in range(len(self.plan.points()) * self.plan.repetitions):
            if slot not in resolved:
                return slot
        return len(self.plan.points()) * self.plan.repetitions

    def pending_repeats(self, point_index=None):
        latest = {}
        for record in self.trials():
            if record.get("resolution") in {"accepted", "uncertain", "skipped"} and (
                point_index is None or record["point_index"] == point_index
            ):
                latest[record["slot"]] = record
        return [latest[slot] for slot in sorted(latest) if self.needs_repeat(latest[slot])]

    def needs_repeat(self, record):
        annotation = self.annotation(record["trial_id"])
        if annotation:
            if annotation["excluded"]:
                return True
            if annotation["label"] is not None:
                return False
        return record.get("resolution") != "accepted"

    def checkpoint(self, slot, state, *, scheduler=None):
        atomic_json(
            self.directory / "progress.json",
            {
                "schema_version": SCHEMA_VERSION,
                "slot": slot,
                "state": state,
                "updated_utc": utc_now(),
                **({"scheduler": scheduler} if scheduler is not None else {}),
            },
        )

    def interrupt_unfinished(self):
        for record in self.trials():
            if record.get("storage_profile") == "review_video_v1" and not record.get("clip"):
                from .video import recover_pending

                recovered = recover_pending(self.trial_directory(record["trial_id"]))
                if recovered:
                    self.finish(
                        record,
                        {
                            "status": "aborted",
                            "clip_path": str(recovered),
                            "error": "Sitzung vor Abschluss unterbrochen",
                        },
                    )
                    continue
            if record["status"] not in {"completed", "failed", "aborted", "interrupted"}:
                record.update(status="interrupted", error="Anwendung vor Abschluss beendet.")
                self.save_trial(record)

    def finish(self, record, result):
        """Archive a completed camera result on an IO worker; never alter source clips."""
        record = copy.deepcopy(record)
        record.update(
            status=result["status"],
            finished_utc=utc_now(),
            camera_status=result["status"],
            error=result.get("error"),
            stop_reason=result.get("stop_reason"),
        )
        rows = result.get("measurements") or []
        manifest = None
        source_name = result.get("clip_path")
        if source_name:
            source = Path(source_name).resolve()
            manifest = read_json(source / "manifest.json")
            if manifest.get("schema_version") not in (1, 2):
                raise ValueError("Unbekanntes Kamera-Aufnahmeformat.")
            metadata = manifest.get("metadata", {})
            if metadata.get("trial_id") != record["trial_id"] or (
                metadata.get("run_id") != self.campaign_id
            ):
                raise ValueError("Kameraaufnahme gehört nicht zu diesem Versuch.")
            frames = manifest["frames"]
            if len(frames) != manifest["frame_count"] or (
                not frames and manifest["schema_version"] == 1
            ):
                raise ValueError("Kameraaufnahme ist unvollständig.")
            target = self.trial_directory(record["trial_id"]) / "clip"
            if manifest["schema_version"] == 2:
                if source != target and source != target.with_name("clip.tmp"):
                    raise ValueError("Prüfvideo liegt nicht im reservierten Versuchsordner.")
                if source.name == "clip.tmp":
                    from .video import finalize_pending

                    source = finalize_pending(source)
                media = manifest["media"]
                if media.get("file") != "review.mp4":
                    raise ValueError("Ungültiger Prüfvideo-Dateiname.")
                record.update(clip=source.name, storage_profile="review_video_v1", media=media)
            else:
                staging = target.with_name("clip-" + uuid.uuid4().hex + ".tmp")
                staging.mkdir(parents=True, exist_ok=False)
                for frame in frames:
                    source_file = inside(source, frame["file"])
                    destination = inside(staging, frame["file"])
                    if source_file.suffix.lower() != ".npy":
                        raise ValueError("Die Kameraaufnahme enthält ein unbekanntes Bildformat.")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source_file, destination)
                atomic_json(staging / "manifest.json", manifest)
                staging.rename(target)
                record.update(clip="clip", storage_profile="legacy_npy")
            record.update(original_clip_path=str(source))
            rows = [
                {
                    "timestamp": frame["timestamp"],
                    "frame_id": frame.get("frame_id"),
                    **frame["measurement"],
                }
                for frame in frames
            ]
        plan = self.plan
        direction = record.get("evaluation_camera_direction")
        if direction is None:
            direction = self.capture_camera_direction()
        record["evaluation_camera_direction"] = direction
        evaluation, samples = evaluate_capture(
            rows,
            replace(plan.classification, camera_direction=direction),
            manifest,
            record,
            measure_angular_velocity=plan.measure_angular_velocity,
        )
        record["evaluation"] = evaluation
        record["belt_lift"], gaps = evaluate_lift(
            rows,
            plan,
            completed=(
                record["status"] == "completed"
                and not record.get("error")
                and manifest is not None
                and manifest.get("stop_reason") == "part_left"
                and not manifest.get("aborted")
                and not manifest.get("dropped_frames")
            ),
        )
        if plan.measure_belt_lift:
            for row, sample, gap in zip(rows, samples, gaps, strict=True):
                sample.update(belt_support_px=row.get("belt_support_px"), belt_gap_px=gap)
        record["resolution"] = None
        write_samples(
            self.trial_directory(record["trial_id"]) / "measurements.csv",
            samples,
            include_lift=plan.measure_belt_lift,
        )
        self.save_trial(record)
        return record

    def annotate(self, trial_id, label, excluded, reason):
        annotation = ReviewAnnotation(
            label, excluded, current_review_reason(reason, excluded), utc_now()
        )
        annotation.validate()
        directory = self.trial_directory(trial_id)
        read_json(directory / "trial.json")  # Cannot annotate a nonexistent attempt.
        path = directory / "annotations.json"
        document = read_json(path) if path.exists() else {"schema_version": 1, "history": []}
        if document["history"] and all(
            document["history"][-1][key] == getattr(annotation, key)
            for key in ("label", "excluded", "reason")
        ):
            return
        document["history"].append(asdict(annotation))
        atomic_json(path, document)

    def angle_measurements(self, trial_id):
        return self.recorded_angles(trial_id)[1]

    def recorded_angles(self, trial_id):
        directory = self.trial_directory(trial_id)
        record = read_json(directory / "trial.json")
        if not record.get("clip"):
            raise ValueError("Keine gespeicherte Winkelmessreihe für diesen Versuch.")
        manifest = read_json(inside(directory, record["clip"]) / "manifest.json")
        if manifest.get("schema_version") not in (1, 2):
            raise ValueError("Unbekanntes Kamera-Aufnahmeformat.")
        if manifest.get("metadata", {}).get("trial_id") != trial_id or (
            manifest.get("metadata", {}).get("run_id") != self.campaign_id
        ):
            raise ValueError("Messreihe gehört nicht zu diesem Versuch.")
        frames = manifest["frames"]
        if manifest.get("frame_count") != len(frames):
            raise ValueError("Messreihe ist unvollständig.")
        return manifest, [
            {
                **frame["measurement"],
                "timestamp": frame["timestamp"],
                "frame_id": frame.get("frame_id"),
            }
            for frame in frames
        ]

    def save_angle_review(
        self,
        trial_id,
        first,
        last,
        reason,
        *,
        selection_method="manual_interval",
        reviewed_label=None,
    ):
        from .review_angles import fingerprint, interval_evaluation

        if not reason.strip():
            raise ValueError("Eine Begründung für den Auswertebereich ist erforderlich.")
        if selection_method not in {"manual_interval", "automatic_after_label_review"}:
            raise ValueError("Unbekannte Messbereichsauswahl.")
        rows = self.angle_measurements(trial_id)
        config = self.trial_classification(trial_id)
        evaluation = interval_evaluation(
            rows, config, first, last, measure_angular_velocity=self.plan.measure_angular_velocity
        )
        entry = {
            "first_frame_index": first,
            "last_frame_index": last,
            "first_timestamp": rows[first]["timestamp"],
            "last_timestamp": rows[last]["timestamp"],
            "measurement_sha256": fingerprint(rows),
            "evaluation": evaluation,
            "reason": reason.strip(),
            "cleared": False,
            "classification": asdict(config),
            "complete_event_confirmed": selection_method == "manual_interval",
            "selection_method": selection_method,
            "reviewed_label": reviewed_label,
        }
        self._save_angle_review(trial_id, entry)

    def save_manual_angles(self, trial_id, maximum, final, points):
        from .classification_v2 import valid
        from .review_angles import fingerprint, manual_angles

        evaluation = manual_angles(maximum, final)
        rows = self.angle_measurements(trial_id)
        reference, peak, end = (points[key] for key in ("initial", "peak", "final"))
        frames = [index for index in (reference, peak, end) if index is not None]
        if any(type(index) is not int or not 0 <= index < len(rows) for index in frames):
            raise ValueError("Ausgewähltes Bild liegt außerhalb der Messreihe.")
        if reference is not None and not valid(rows[reference]):
            raise ValueError("Ausgewählte Ausgangslage hat keinen gültigen Winkel.")
        if reference is not None and any(i <= reference for i in (peak, end) if i is not None):
            raise ValueError("Maximal- und Endpunkt müssen nach der Ausgangslage liegen.")
        if peak is not None and end is not None and peak > end:
            raise ValueError("Der Maximalpunkt muss vor oder am Endpunkt liegen.")
        self._save_angle_review(
            trial_id,
            {
                "point_frames": {"initial": reference, "peak": peak, "final": end},
                "measurement_sha256": fingerprint(rows),
                "evaluation": evaluation,
                "classification": asdict(self.trial_classification(trial_id)),
                "reason": "Maximal- und Enddrehung manuell festgelegt",
                "cleared": False,
                "complete_event_confirmed": False,
                "selection_method": "manual_points",
            },
        )

    def ensure_review_angles(self, trial_id):
        from .review_angles import automatic_interval, complete_angles, interval_evaluation

        annotation = self.annotation(trial_id)
        if not annotation or annotation["excluded"] or annotation["label"] is None:
            return
        existing = self.angle_review(trial_id)
        if existing and existing["usable"]:
            return
        record = self.trial(trial_id)
        evaluation = record.get("evaluation", {})
        if not existing and evaluation.get("quality") == "valid" and complete_angles(evaluation):
            return
        try:
            rows = self.angle_measurements(trial_id)
            config = self.trial_classification(trial_id)
            first, last = automatic_interval(rows, config)
            result = interval_evaluation(rows, config, first, last)
            if result["label"] != annotation["label"]:
                raise ValueError(
                    "Winkel im gefundenen Bereich passen nicht zur bestätigten Flipklasse."
                )
        except (OSError, ValueError, KeyError) as exc:
            self._save_angle_review(
                trial_id,
                {
                    "cleared": False,
                    "search_error": str(exc),
                    "selection_method": "automatic_after_label_review",
                    "reviewed_label": annotation["label"],
                },
            )
            return
        self.save_angle_review(
            trial_id,
            first,
            last,
            "Messbereich nach manueller Klassenbestätigung automatisch ermittelt",
            selection_method="automatic_after_label_review",
            reviewed_label=annotation["label"],
        )

    def clear_angle_review(self, trial_id):
        self._save_angle_review(
            trial_id, {"cleared": True, "reason": "Auswertebereich zurückgesetzt"}
        )

    def _save_angle_review(self, trial_id, entry):
        directory = self.trial_directory(trial_id)
        read_json(directory / "trial.json")
        path = directory / "angle_reviews.json"
        document = read_json(path) if path.exists() else {"schema_version": 1, "history": []}
        if (
            document["history"]
            and {
                key: value for key, value in document["history"][-1].items() if key != "created_utc"
            }
            == entry
        ):
            return
        document["history"].append({**entry, "created_utc": utc_now()})
        atomic_json(path, document)

    def angle_review(self, trial_id):
        from .review_angles import complete_angles, fingerprint, interval_evaluation, manual_angles

        path = self.trial_directory(trial_id) / "angle_reviews.json"
        if not path.exists():
            return None
        entry = read_json(path)["history"][-1]
        if entry.get("cleared"):
            return None
        if entry.get("search_error"):
            record = self.trial(trial_id)
            evaluation = record.get("evaluation", {})
            if (
                "reanalysis_camera_direction" in record
                and evaluation.get("quality") == "valid"
                and complete_angles(evaluation)
            ):
                return None
            return {**entry, "usable": False, "error": entry["search_error"]}
        try:
            if entry.get("selection_method") == "automatic_after_label_review":
                annotation = self.annotation(trial_id)
                if not annotation or annotation["label"] != entry["reviewed_label"]:
                    raise ValueError(
                        "Flipklasse wurde seit der automatischen Bereichssuche geändert."
                    )
            record = self.trial(trial_id)
            config = self._classification_for(record)
            stored_config = entry["classification"]
            manual_points = entry.get("selection_method") == "manual_points"
            stored_direction = stored_config["camera_direction"]
            matching_config = stored_config in (asdict(config), asdict(self.plan.classification))
            if manual_points or "reanalysis_camera_direction" in record:
                matching_config = stored_direction in (-1, 1) and stored_config == asdict(
                    replace(config, camera_direction=stored_direction)
                )
            if not matching_config:
                raise ValueError("Auswertekonfiguration wurde seit der Bereichsprüfung geändert.")
            rows = self.angle_measurements(trial_id)
            if fingerprint(rows) != entry["measurement_sha256"]:
                raise ValueError("Winkelmessreihe wurde seit der Bereichsprüfung geändert.")
            if manual_points:
                saved = entry["evaluation"]
                change = stored_direction * config.camera_direction
                entry = {
                    **entry,
                    "evaluation": manual_angles(
                        saved["max_rotation_deg"],
                        saved["rotation_deg"] * change,
                    ),
                }
            elif (
                stored_direction != config.camera_direction
                or "max_target_rotation_deg" not in entry["evaluation"]
            ):
                evaluation = interval_evaluation(
                    rows,
                    config,
                    entry["first_frame_index"],
                    entry["last_frame_index"],
                    measure_angular_velocity=self.plan.measure_angular_velocity,
                )
                entry = {**entry, "evaluation": evaluation}
        except (OSError, ValueError, KeyError) as exc:
            return {**entry, "usable": False, "error": str(exc)}
        return {**entry, "usable": True}

    def annotation(self, trial_id):
        path = self.trial_directory(trial_id) / "annotations.json"
        if not path.exists():
            return None
        annotation = read_json(path)["history"][-1]
        annotation["reason"] = current_review_reason(annotation["reason"], annotation["excluded"])
        return annotation

    def save_lift_review(self, trial_id, status, *, height_px=None, peak_frame=None):
        self.trial(trial_id)
        if status not in (None, "unknown", "contact", "lifted"):
            raise ValueError("Ungültige Bewertung für Abheben.")
        if height_px is not None:
            if status != "lifted":
                raise ValueError("Eine Abhebehöhe ist nur bei Abheben zulässig.")
            finite(height_px, "Abhebehöhe [px]", 0.1, 100000)
        if peak_frame is not None:
            if status != "lifted" or type(peak_frame) is not int:
                raise ValueError("Ungültiges Bild für die maximale Abhebehöhe.")
            _, rows = self.recorded_angles(trial_id)
            if not 0 <= peak_frame < len(rows):
                raise ValueError("Bild liegt außerhalb des Versuchs.")
        path = self.trial_directory(trial_id) / "lift_reviews.json"
        document = read_json(path) if path.exists() else {"schema_version": 1, "history": []}
        entry = {
            "status": status,
            "height_px": 0.0 if status == "contact" else height_px,
            "peak_frame": peak_frame,
        }
        history = document["history"]
        if history and all(history[-1][key] == value for key, value in entry.items()):
            return
        history.append({**entry, "created_utc": utc_now()})
        atomic_json(path, document)

    def lift_review(self, trial_id):
        path = self.trial_directory(trial_id) / "lift_reviews.json"
        if path.exists():
            entry = read_json(path)["history"][-1]
            if entry["status"] is not None:
                return entry
        return None
