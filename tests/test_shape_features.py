import math

import numpy as np
import pytest
import trimesh
from bibazu_autotune.geometry import analyze_stl
from shapely import Polygon, constrained_delaunay_triangles, get_coordinates, get_parts

from bibazu_autotune_training.shape_features import compare_shape


def compare_stl(tmp_path, mesh):
    path = tmp_path / "imported.stl"
    mesh.export(path)
    comparison = compare_shape(analyze_stl(path))
    assert comparison is not None
    return comparison


def axis(point, direction):
    return np.array(point, dtype=float), np.array(direction, dtype=float)


def test_plain_box_has_no_shape_deviations(tmp_path):
    comparison = compare_stl(tmp_path, trimesh.creation.box(extents=(20, 20, 65)))
    fields = comparison.fields(axis((0, 0, 0), (1, 0, 0)))
    assert fields["reference_iou"] == pytest.approx(1)
    assert fields["removed_volume_mm3"] == fields["added_volume_mm3"] == 0
    assert fields["removed_axis_min_mm"] is None
    assert fields["added_axis_rms_mm"] is None


def test_hole_has_an_axis_distance_without_any_catalog_metadata(tmp_path):
    mesh = trimesh.creation.annulus(r_min=3, r_max=10, height=15, sections=64)
    comparison = compare_stl(tmp_path, mesh)
    close = comparison.fields(axis((0, 0, 0), (0, 0, 1)))
    far = comparison.fields(axis((10, 0, 0), (0, 0, 1)))
    assert close["removed_volume_mm3"] == pytest.approx(15 * math.pi * 3**2, rel=0.005)
    assert close["added_volume_mm3"] == far["added_volume_mm3"] == 0
    assert close["removed_axis_min_mm"] == 0
    assert close["removed_axis_rms_mm"] == pytest.approx(3 / math.sqrt(2), rel=0.005)
    assert far["removed_axis_min_mm"] == pytest.approx(7)
    assert far["removed_axis_rms_mm"] == pytest.approx(math.sqrt(100 + 4.5), rel=0.005)


def test_tab_protrudes_and_can_touch_the_axis(tmp_path):
    outline = Polygon([(0, 0), (50, 0), (50, 10), (12, 10), (12, 13), (10, 13), (10, 10), (0, 10)])
    triangles = get_parts(constrained_delaunay_triangles(outline))
    coordinates = get_coordinates(triangles).reshape(-1, 4, 2)[:, :3]
    vertices, faces = np.unique(coordinates.reshape(-1, 2), axis=0, return_inverse=True)
    mesh = trimesh.creation.extrude_triangulation(vertices, faces.reshape(-1, 3), height=8)
    comparison = compare_stl(tmp_path, mesh)
    close = comparison.fields(axis((0, 10, 0), (1, 0, 0)))
    far = comparison.fields(axis((0, 0, 0), (1, 0, 0)))
    assert far["added_volume_mm3"] == pytest.approx(2 * 3 * 8)
    assert close["removed_volume_mm3"] == 0
    assert close["added_axis_min_mm"] == pytest.approx(0, abs=1e-6)
    assert far["added_axis_min_mm"] == pytest.approx(10)
    assert far["added_axis_rms_mm"] > close["added_axis_rms_mm"]
