"""Measure STL shape deviations from a fitted extrusion and locate them around the pivot."""

from dataclasses import dataclass
from functools import reduce
from operator import xor

import numpy as np
import trimesh
from bibazu_autotune.analytical_model import quaternion_matrix
from bibazu_autotune.geometry import analyze_stl
from scipy.spatial import QhullError
from shapely import (
    Point,
    Polygon,
    area,
    constrained_delaunay_triangles,
    convex_hull,
    distance,
    get_coordinates,
    get_parts,
    intersection,
    linestrings,
    multipoints,
    polygonize,
    union_all,
)
from shapely.errors import GEOSException

from .storage import inside

SLICE_COUNT = 48
PROFILE_COUNT = 12
MIN_VOLUME_MM3 = 0.001
METHOD = "extruded-section-v1"
DEVIATIONS = ("removed", "added")
EMPTY_FIELDS = {
    "method": METHOD,
    "status": "unavailable",
    "reference_volume_mm3": None,
    "reference_iou": None,
    **{
        f"{name}_{measure}": None
        for name in DEVIATIONS
        for measure in ("volume_mm3", "volume_fraction", "axis_min_mm", "axis_rms_mm")
    },
}


@dataclass(frozen=True)
class Sections:
    shapes: np.ndarray
    frames: np.ndarray
    widths: np.ndarray


def section_shape(lines):
    # Polygonize produces bounded faces including the faces inside closed holes.
    # Toggling each exterior implements the even-odd fill of nested mesh contours.
    linework = union_all(linestrings(np.round(lines, 6)), grid_size=1e-5)
    faces = get_parts(polygonize(get_parts(linework)))
    return reduce(xor, (Polygon(face.exterior) for face in faces), Polygon())


def slice_mesh(mesh, direction):
    levels = np.unique(np.round(mesh.vertices @ direction, 6))
    if len(levels) < 2:
        return None
    boundaries = np.linspace(levels[0], levels[-1], SLICE_COUNT + 1)
    if len(levels) <= SLICE_COUNT:
        # Include exact breakpoints for prisms, steps and pockets with few face levels.
        boundaries = np.unique(np.concatenate((np.round(boundaries, 6), levels)))
    widths = np.diff(boundaries)
    heights = boundaries[:-1] + widths / 2
    lines, frames, _ = trimesh.intersections.mesh_multiplane(mesh, np.zeros(3), direction, heights)
    shapes = np.array([section_shape(section) for section in lines], dtype=object)
    sliced_volume = np.dot(area(shapes), widths)
    if not np.isclose(sliced_volume, mesh.volume, rtol=0.03):
        return None
    return Sections(shapes, frames, widths)


def best_span(gains):
    """Find the contiguous slice range giving the largest reduction in unmatched volume."""
    prefix = np.r_[0.0, np.cumsum(gains)]
    scores = prefix[1:] - np.minimum.accumulate(prefix[:-1])
    end = int(np.argmax(scores)) + 1
    start = int(np.argmin(prefix[:end]))
    return scores[end - 1], start, end


def section_directions(mesh):
    frame, _ = trimesh.bounds.oriented_bounds(mesh)
    directions = list(frame[:3, :3])
    # A protrusion can tilt the bounding box away from the workpiece's main faces.
    normals = mesh.face_normals
    major = np.argmax(abs(normals), axis=1)
    canonical = normals * np.sign(normals[np.arange(len(normals)), major])[:, None]
    unique, inverse = np.unique(np.round(canonical, 5), axis=0, return_inverse=True)
    weights = np.bincount(inverse, weights=mesh.area_faces)
    for candidate in unique[np.argsort(-weights)[:6]]:
        length = np.linalg.norm(candidate)
        if length > 0 and not np.any(abs(np.asarray(directions) @ candidate) / length > 0.99999):
            directions.append(candidate / length)
        if len(directions) == 6:
            break
    return directions


@dataclass(frozen=True)
class ShapeComparison:
    reference_volume_mm3: float
    fit: float
    removed: tuple
    added: tuple

    def fields(self, axis=None):
        result = {
            "method": METHOD,
            "status": "measured",
            "reference_volume_mm3": self.reference_volume_mm3,
            "reference_iou": self.fit,
        }
        for key in DEVIATIONS:
            slices = getattr(self, key)
            volume = float(sum(shape.area * width for shape, _, width in slices))
            result[f"{key}_volume_mm3"] = volume
            result[f"{key}_volume_fraction"] = volume / self.reference_volume_mm3
            nearest, rms = radial_distances(slices, volume, axis) if axis else (None, None)
            result[f"{key}_axis_min_mm"] = nearest
            result[f"{key}_axis_rms_mm"] = rms
        return result


def compare_shape(analysis):
    """Fit the convex profile and extrusion interval with the least unmatched volume."""
    if not analysis.geometry.valid_volume:
        return None
    mesh = trimesh.Trimesh(analysis.vertices_m * 1000, analysis.faces, process=False)
    best = None
    best_score = 0.0
    for direction in section_directions(mesh):
        sliced = slice_mesh(mesh, direction)
        if sliced is None:
            continue
        # Fit both material and outer contours so deep holes do not shrink the reference.
        outlines = np.array([shape.convex_hull for shape in sliced.shapes], dtype=object)
        shape_volume = np.dot(area(sliced.shapes), sliced.widths)
        outline_areas = area(outlines)
        outline_volume = np.dot(outline_areas, sliced.widths)
        cumulative = np.cumsum(sliced.widths)
        candidates = np.searchsorted(
            cumulative, cumulative[-1] * (np.arange(PROFILE_COUNT) + 0.5) / PROFILE_COUNT
        )
        for index in np.unique(candidates):
            profile = outlines[index]
            if profile.is_empty:
                continue
            material = area(intersection(sliced.shapes, profile)) * sliced.widths
            outline = area(intersection(outlines, profile)) * sliced.widths
            section_scale = profile.area / np.maximum(profile.area, outline_areas)
            gain, start, end = best_span(
                (material + outline) * section_scale - profile.area * sliced.widths
            )
            if gain <= 0:
                continue
            reference = profile.area * sliced.widths[start:end].sum()
            shared = material[start:end].sum()
            shared_outline = outline[start:end].sum()
            fit = shared / (shape_volume + reference - shared)
            outline_fit = shared_outline / (outline_volume + reference - shared_outline)
            score = 0.65 * fit + 0.35 * outline_fit
            if score > best_score:
                best_score = score
                best = sliced, profile, start, end, reference, fit
    if best is None:
        return None

    sliced, profile, start, end, reference_volume, fit = best
    missing, extra = [], []
    for index, (shape, frame, width) in enumerate(
        zip(sliced.shapes, sliced.frames, sliced.widths, strict=True)
    ):
        reference = profile if start <= index < end else Polygon()
        for group, difference in (
            (missing, reference.difference(shape)),
            (extra, shape.difference(reference)),
        ):
            for component in get_parts(difference):
                # Isolated round-off slivers can dominate the nearest-distance measure.
                if component.area * width > MIN_VOLUME_MM3:
                    group.append((component, frame, width))
    return ShapeComparison(
        float(reference_volume),
        float(min(1.0, fit)),
        tuple(missing),
        tuple(extra),
    )


def radial_distances(slices, volume, axis):
    """Measure distances on the plane perpendicular to the rotation axis."""
    if not volume:
        return None, None
    origin, unit = axis
    perpendicular = np.cross(unit, np.eye(3)[np.argmin(np.abs(unit))])
    perpendicular /= np.linalg.norm(perpendicular)
    radial_plane = np.column_stack((perpendicular, np.cross(unit, perpendicular)))
    radial_origin = Point(0, 0)
    nearest = float("inf")
    total = 0.0
    for shape, frame, width in slices:
        triangles = get_parts(constrained_delaunay_triangles(shape))
        xy = get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]
        points = xy @ frame[:3, :2].T + frame[:3, 3] - origin
        radial = points @ radial_plane
        half_step = width / 2 * (frame[:3, 2] @ radial_plane)
        footprints = convex_hull(
            multipoints(np.concatenate((radial - half_step, radial + half_step), axis=1))
        )
        nearest = min(nearest, float(distance(radial_origin, footprints).min()))
        # A uniformly sampled triangle has barycentric second moments 1/6 and 1/12.
        per_triangle = (
            np.sum(radial**2, axis=(1, 2)) + np.sum(radial.sum(axis=1) ** 2, axis=1)
        ) / 12
        slab_term = half_step @ half_step / 3
        total += width * np.dot(area(triangles), per_triangle + slab_term)
    return nearest, float(np.sqrt(total / volume))


def mesh_axis(analysis, context, candidate):
    mechanics = candidate.get("mechanics") or {}
    center = np.asarray(candidate.get("center_m"), dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        return None
    if mechanics.get("edge_m") is None:
        pivot = np.asarray(mechanics.get("pivot_m"), dtype=float)
        axis = (candidate.get("turn") or {}).get("axis")
        if pivot.shape != (3,) or not np.isfinite(pivot).all() or axis not in ("x", "y", "z"):
            return None
        axis_direction = np.eye(3)["xyz".index(axis)]
    else:
        edge = np.asarray(mechanics["edge_m"], dtype=float)
        if edge.shape != (2, 3) or not np.isfinite(edge).all():
            return None
        pivot = edge[0]
        direction = edge[1] - pivot
        length = np.linalg.norm(direction)
        if length <= 0:
            return None
        axis_direction = direction / length
    rotation = quaternion_matrix(context.get("source_quaternion_xyzw"))
    # The archived pivot and center share the oriented chute frame.
    pivot_mm = ((pivot - center) @ rotation + analysis.geometry.center_m) * 1000
    return pivot_mm, axis_direction @ rotation


def campaign_shape_features(store):
    snapshot = store.plan.snapshot
    mesh_asset = next((item for item in store.manifest["assets"] if item["kind"] == "mesh"), None)
    if mesh_asset is None:
        return EMPTY_FIELDS
    try:
        analysis = analyze_stl(
            inside(store.directory, mesh_asset["path"]), snapshot.get("import_unit", "mm")
        )
        if analysis.sha256 != mesh_asset["sha256"] or analysis.sha256 != snapshot.get(
            "mesh_sha256"
        ):
            return EMPTY_FIELDS
        comparison = compare_shape(analysis)
    except (OSError, ValueError, GEOSException, QhullError, np.linalg.LinAlgError):
        return EMPTY_FIELDS
    if comparison is None:
        return EMPTY_FIELDS
    try:
        axis = mesh_axis(analysis, store.plan.context, snapshot.get("candidate") or {})
        return comparison.fields(axis)
    except (TypeError, ValueError, GEOSException):
        return comparison.fields()
