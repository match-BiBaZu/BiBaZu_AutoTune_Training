"""Reconstruct the initial material distribution from recorded campaign evidence."""

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from bibazu_autotune.analytical_model import ModelConfiguration, NozzleMount, resolve_turn
from bibazu_autotune.geometry import analyze_stl
from bibazu_autotune.ml.material_fill import material_fills
from bibazu_autotune.ml.offset_coverage import is_20x20_support, offset_training_setup
from bibazu_autotune.orientation_animation import rotate
from bibazu_autotune.trial_context import normalize_quaternion

from ..storage import inside


def _asset(store, kind):
    assets = [a for a in store.manifest.get("assets", ()) if a["kind"] == kind]
    if len(assets) != 1:
        raise ValueError(f"Archiviertes Asset {kind} fehlt oder ist mehrdeutig.")
    asset = assets[0]
    path = inside(store.directory, asset["path"])
    if not path.is_file() and asset.get("source_path"):
        original = Path(asset["source_path"])
        if original.is_absolute() and original.is_file():
            path = original
    return path, asset["sha256"]


def _roadmap_source(store, context):
    path, digest = _asset(store, "roadmap")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Inhaltshash der archivierten Roadmap stimmt nicht.")
    document = yaml.safe_load(data)
    if not isinstance(document, dict):
        raise ValueError("Archivierte Roadmap enthält keine Posen.")
    if member := context.get("member_context"):
        ids = member.get("source_member_ids", [])
        member_id = member.get("preview_source_member_id") or (ids[0] if len(ids) == 1 else None)
        if not member_id or member_id not in ids:
            raise ValueError("Ausgangslage der Roadmap-Gruppe ist mehrdeutig.")
        poses = [
            s.get("quaternion_xyzw")
            for s in document.get("member_states", [])
            if s.get("member_id") == member_id and s.get("group_id") == context["source_pose_id"]
        ]
    else:
        poses = [
            node.get("orientation_quaternion_xyzw", node.get("representative_quaternion_xyzw"))
            for node in document.get("poses", document.get("nodes", []))
            if node.get("id", node.get("node_id")) == context["source_pose_id"]
        ]
    if len(poses) != 1 or poses[0] is None:
        raise ValueError("Ausgangspose in der archivierten Roadmap nicht eindeutig belegt.")
    return normalize_quaternion(poses[0])


def _recorded_mount(plan):
    snapshot = plan.snapshot
    candidate = snapshot["candidate"]
    mounts = [m for m in (candidate.get("mount"), snapshot.get("candidate_mount")) if m]
    if any(m.get("array_index", plan.array_index) != plan.array_index for m in mounts):
        raise ValueError("Kandidatenmontage widerspricht dem Versuchsarray.")
    indices = {m["nozzle_index"] for m in mounts if "nozzle_index" in m}
    if len(indices) > 1:
        raise ValueError("Widersprüchliche Referenzdüse im Kandidaten.")
    if not indices:
        array = plan.parameters["arrays"][plan.array_index - 1]
        indices = {i for i, enabled in enumerate(array["nozzles_enabled"], 1) if enabled}
    mounts.extend(
        m
        for m in snapshot["configuration"].get("mounts", [])
        if m["array_index"] == plan.array_index and m["nozzle_index"] in indices
    )
    normals = {m["normal_axis"] for m in mounts if m.get("normal_axis")}
    axes = {m["rotation_axis"] for m in mounts if m.get("rotation_axis")}
    if len(normals) != 1 or len(axes) > 1:
        raise ValueError("Bandfläche oder Kippachsenausrichtung der Montage nicht eindeutig.")
    return normals.pop(), next(iter(axes), None)


def _recorded_turn(context, candidate, mount_axis, config):
    # Edge endpoints in the analytical model are sorted by coordinate, not by turn sign.
    raw = candidate.get("turn") or {}
    axis = raw.get("axis") or mount_axis
    edge = (candidate.get("mechanics") or {}).get("edge_m")
    if edge is not None:
        edge = np.asarray(edge, dtype=float)
        if edge.shape != (2, 3) or not np.isfinite(edge).all():
            raise ValueError("Ungültige archivierte Kippkante.")
        delta = edge[1] - edge[0]
        directions = np.flatnonzero(abs(delta) > np.linalg.norm(delta) * 1e-6)
        if len(directions) != 1:
            raise ValueError("Kippkante hat keine eindeutige Anlagenachse.")
        edge_axis = "xyz"[directions[0]]
        if axis and axis != edge_axis:
            raise ValueError("Archivierte Kippkante und Kippachse widersprechen sich.")
        axis = edge_axis
    angle = raw.get("signed_angle_deg")
    # A recorded manual command is sufficient even in archives lacking a target pose.
    if context.get("kind") == "manual" and not context.get("target_quaternion_xyzw"):
        manual_axis = context.get("rotation_axis") or config.manual_axis
        if manual_axis:
            manual_angle = (
                context.get("signed_angle_deg")
                if context.get("rotation_axis")
                else config.manual_angle_deg
            )
            context = dict(
                context,
                kind="archived",
                commands=[{"axis": manual_axis, "signed_angle_deg": manual_angle}],
            )
    free_command = (
        context.get("actuation") in ("free_x", "free_y", "free_z")
        and context.get("signed_angle_deg") is not None
    )
    if axis and angle is not None and not context.get("commands") and not free_command:
        context = dict(context, commands=[dict(raw, axis=axis)])
    turn = resolve_turn(context, config)
    if angle is not None and (
        isinstance(angle, bool) or not math.isclose(turn.signed_angle_deg, angle)
    ):
        raise ValueError("Drehsinn von Kandidat und Drehbefehl widersprechen sich.")
    if any(a and a != turn.axis for a in (axis, mount_axis)):
        raise ValueError("Kippachse widerspricht der archivierten Montage.")
    return turn


def _campaign_mesh(store):
    snapshot = store.plan.snapshot
    context = store.plan.context or {}
    mesh_path, digest = _asset(store, "mesh")
    analysis = analyze_stl(mesh_path, snapshot.get("import_unit", "mm"))
    if (
        analysis.sha256 != digest
        or snapshot.get("mesh_sha256") not in (None, "", digest)
        or context.get("mesh_sha256") not in (None, "", digest)
    ):
        raise ValueError("STL-Inhaltshash widerspricht der archivierten Konfiguration.")
    return analysis


def campaign_fills(store, config):
    plan = store.plan
    snapshot = plan.snapshot
    if config.manual_axis and snapshot["configuration"].get("manual_angle_deg") is None:
        config = replace(config, manual_axis=None)
    context = dict(plan.context or {})
    analysis = _campaign_mesh(store)
    normal, mount_axis = _recorded_mount(plan)
    source = context.get("source_quaternion_xyzw")
    if source is None:
        commands = context.get("commands") or []
        if len(commands) == 1 and not context.get("member_context"):
            source = commands[0].get("start_quaternion_xyzw")
        if source is None and context.get("source_pose_id") is not None:
            source = _roadmap_source(store, context)
        if (
            source is None
            and context.get("kind") == "manual"
            and context.get("target_quaternion_xyzw")
        ):
            recorded = snapshot["candidate"].get("turn") or {}
            axis = (
                context.get("rotation_axis")
                or recorded.get("axis")
                or config.manual_axis
                or mount_axis
            )
            angle = context.get("signed_angle_deg", recorded.get("signed_angle_deg"))
            if angle is None and config.manual_axis:
                angle = config.manual_angle_deg
            if axis and angle is not None:
                source = rotate(
                    normalize_quaternion(context["target_quaternion_xyzw"]), axis, -angle
                )
    if source is None:
        raise ValueError("Ausgangspose fehlt.")
    context["source_quaternion_xyzw"] = list(normalize_quaternion(source))
    turn = _recorded_turn(context, snapshot["candidate"], mount_axis, config)
    return material_fills(analysis, context["source_quaternion_xyzw"], normal, turn)


def campaign_offset_setup(store, part_hash):
    plan = store.plan
    snapshot = plan.snapshot
    settings = snapshot["configuration"]
    candidate = snapshot["candidate"]
    impact = candidate["impact"]
    if impact.get("offset_strategy", settings.get("offset_strategy")) != "relative":
        return None
    fraction = impact.get("offset_inset_fraction", settings.get("offset_inset_fraction"))
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not 0 <= fraction <= 0.5
    ):
        return None
    config = ModelConfiguration(
        contact_tolerance_m=settings.get("contact_tolerance_m", 1e-6),
        manual_axis=settings.get("manual_axis"),
        manual_angle_deg=settings.get("manual_angle_deg") or 90.0,
    )
    context = plan.context
    source = normalize_quaternion(context["source_quaternion_xyzw"])
    mount = NozzleMount(**(candidate.get("mount") or snapshot["candidate_mount"]))
    normal, mount_axis = _recorded_mount(plan)
    turn = _recorded_turn(context, candidate, mount_axis, config)
    if turn.axis not in ("y", "z") or mount.normal_axis != normal:
        return None
    array = plan.parameters["arrays"][plan.array_index - 1]
    active = tuple(i for i, enabled in enumerate(array["nozzles_enabled"], 1) if enabled)
    standing = False
    if turn.axis == "y" and turn.signed_angle_deg < 0:
        try:
            vertices_m = _campaign_mesh(store).vertices_m
            standing = is_20x20_support(vertices_m, source, normal, config.contact_tolerance_m)
        except (OSError, ValueError, TypeError):
            pass  # The archived pose can still support the exact part.
    return offset_training_setup(
        part_hash,
        source,
        turn,
        mount,
        active,
        fraction,
        offset_mm=array["offset_mm"],
        standing_20x20=standing,
    )
