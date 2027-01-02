"""Reconstruct the initial material distribution from recorded campaign evidence."""

import hashlib
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml
from bibazu_autotune.analytical_model import (
    ModelConfiguration,
    NozzleMount,
    Turn,
    orient_body,
    resolve_turn,
    tipping_mechanics,
)
from bibazu_autotune.geometry import MeshAnalysis, analyze_stl, material_properties
from bibazu_autotune.ml.features import (
    FIXED_SETUP_METHOD,
    context_for_fixed_setup,
    finite_number,
    geometry_features,
    with_model_coefficients,
)
from bibazu_autotune.ml.material_fill import material_fills
from bibazu_autotune.ml.offset_coverage import is_20x20_support, offset_training_setup
from bibazu_autotune.model_defaults import validate_density
from bibazu_autotune.orientation_animation import rotate
from bibazu_autotune.pressure_scaling import archived_pressure_scaling
from bibazu_autotune.trial_context import normalize_quaternion

from ..storage import inside


@dataclass(frozen=True)
class ArchivedSetup:
    analysis: MeshAnalysis
    source: list[float]
    turn: Turn
    mount: NozzleMount
    configuration: ModelConfiguration

    def feature_context(self, parameters, *, setup_method=FIXED_SETUP_METHOD):
        return context_for_fixed_setup(
            self.analysis,
            self.source,
            self.turn,
            self.mount,
            self.configuration,
            parameters,
            setup_method=setup_method,
        )

    def geometry_values(self):
        body = orient_body(self.analysis, {"source_quaternion_xyzw": self.source})
        mechanics = tipping_mechanics(body, self.turn, self.mount, self.configuration)
        return geometry_features(body, mechanics)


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


def _recorded_mount(plan, *, require_normal=True):
    snapshot = plan.snapshot
    candidate = snapshot.get("candidate") or {}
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
        for m in (snapshot.get("configuration") or {}).get("mounts", [])
        if m["array_index"] == plan.array_index and m["nozzle_index"] in indices
    )
    normals = {m["normal_axis"] for m in mounts if m.get("normal_axis")}
    axes = {m["rotation_axis"] for m in mounts if m.get("rotation_axis")}
    if len(normals) > 1 or (require_normal and not normals) or len(axes) > 1:
        raise ValueError("Bandfläche oder Kippachsenausrichtung der Montage nicht eindeutig.")
    return next(iter(normals), None), next(iter(axes), None)


def _recorded_axis(candidate, mount_axis):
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
    if axis and mount_axis and axis != mount_axis:
        raise ValueError("Kippachse widerspricht der archivierten Montage.")
    return axis


def _recorded_turn(context, candidate, mount_axis, config):
    raw = candidate.get("turn") or {}
    axis = _recorded_axis(candidate, mount_axis)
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


def _source_and_turn(store, config, mount_axis, *, check_edge=True):
    plan = store.plan
    snapshot = plan.snapshot
    if config.manual_axis and snapshot["configuration"].get("manual_angle_deg") is None:
        config = replace(config, manual_axis=None)
    context = dict(plan.context or {})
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
            recorded = (snapshot.get("candidate") or {}).get("turn") or {}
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
    candidate = snapshot.get("candidate") or {}
    if not check_edge:
        candidate = {"turn": candidate.get("turn")}
    turn = _recorded_turn(context, candidate, mount_axis, config)
    return context["source_quaternion_xyzw"], turn


def campaign_fills(store, config, *, legacy=False):
    analysis = _campaign_mesh(store)
    normal, mount_axis = _recorded_mount(store.plan)
    source, turn = _source_and_turn(store, config, mount_axis)
    return material_fills(analysis, source, normal, turn, legacy=legacy)


def campaign_rotation_axis(store):
    plan = store.plan
    snapshot = plan.snapshot
    context = plan.context or {}
    candidate = snapshot.get("candidate") or {}
    _, mount_axis = _recorded_mount(plan, require_normal=False)
    commands = context.get("commands") or []
    actuation = context.get("actuation")
    axes = {
        axis
        for axis in (
            _recorded_axis(candidate, mount_axis),
            context.get("rotation_axis"),
            commands[0].get("axis") if len(commands) == 1 else None,
            actuation[-1] if actuation in ("free_x", "free_y", "free_z") else None,
        )
        if axis is not None
    }
    if len(axes) > 1:
        raise ValueError("Widersprüchliche archivierte Kippachse.")
    if axes:
        return axes.pop()
    raw_config = snapshot.get("configuration") or {}
    config = ModelConfiguration(
        manual_axis=raw_config.get("manual_axis") if raw_config.get("manual_angle_deg") else None,
        manual_angle_deg=raw_config.get("manual_angle_deg") or 90.0,
    )
    return _recorded_turn(context, candidate, mount_axis, config).axis


def campaign_setup(store, coefficients=None):
    """Recover the physical inputs independently of the archived model results."""
    plan = store.plan
    snapshot = plan.snapshot
    raw_config = dict(snapshot["configuration"])
    for name in (
        "opening_count",
        "diameter_m",
        "pitch_m",
        "distance_m",
        "ambient_pa",
        "gravity_m_s2",
        "uphill_deg",
        "cross_slope_deg",
    ):
        finite_number(raw_config.get(name), name)
    raw_config["mounts"] = tuple(NozzleMount(**m) for m in raw_config["mounts"])
    raw_config.update(archived_pressure_scaling(raw_config))
    config = ModelConfiguration(**raw_config)
    if coefficients is not None:
        config = with_model_coefficients(config, coefficients)
    candidate = snapshot.get("candidate") or {}
    raw_mount = candidate.get("mount") or snapshot.get("candidate_mount")
    if candidate.get("mount") and snapshot.get("candidate_mount"):
        if NozzleMount(**candidate["mount"]) != NozzleMount(**snapshot["candidate_mount"]):
            raise ValueError("Widersprüchliche archivierte Referenzdüsen.")
    if raw_mount is None:
        active = [
            i
            for i, enabled in enumerate(
                plan.parameters["arrays"][plan.array_index - 1]["nozzles_enabled"], 1
            )
            if enabled
        ]
        groups = {1 if index <= 3 else 4 for index in active}
        if len(groups) != 1:
            raise ValueError("Referenzdüse des Versuchs nicht eindeutig.")
        mount = next(
            (
                m
                for m in config.mounts
                if m.array_index == plan.array_index and m.nozzle_index in groups
            ),
            None,
        )
        if mount is None:
            raise ValueError("Montageposition der Referenzdüse fehlt.")
    else:
        mount = NozzleMount(**raw_mount)
    normal, mount_axis = _recorded_mount(plan)
    if mount.array_index != plan.array_index or mount.nozzle_index not in (1, 4):
        raise ValueError("Ungültige Referenzdüse im Versuchsaufbau.")
    if normal != mount.normal_axis or (mount_axis and mount_axis != mount.rotation_axis):
        raise ValueError("Widersprüchliche Montage des Versuchs.")
    recorded_mount = next(
        (
            m
            for m in config.mounts
            if (m.array_index, m.nozzle_index) == (mount.array_index, mount.nozzle_index)
        ),
        None,
    )
    if recorded_mount is not None and recorded_mount != mount:
        raise ValueError("Widersprüchliche Montageposition der Referenzdüse.")
    if recorded_mount is None:
        config = replace(config, mounts=(*config.mounts, mount))
        config.validate()
    source, turn = _source_and_turn(store, config, mount.rotation_axis, check_edge=False)
    analysis = _campaign_mesh(store)
    density = (snapshot.get("material") or {}).get("density_kg_m3")
    if density is None:
        raise ValueError("Materialdichte fehlt.")
    analysis = replace(
        analysis, material=material_properties(analysis.geometry, validate_density(density))
    )
    return ArchivedSetup(analysis, source, turn, mount, config)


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
