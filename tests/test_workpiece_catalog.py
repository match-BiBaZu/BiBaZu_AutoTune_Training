import pytest

from bibazu_autotune_training.workpiece_catalog import catalog_features

QL1I_MESH = "987c1187181172a4bd0b02265dd90c29c95f9ec8839a0515d2fbd5cc2245544c"
QK1A_MESH = "d9ecf28b323ede64356d933d0f7b91f69848c4f6ba34b742888bbbc1c90461f0"


def test_catalog_keeps_inside_and_outside_volume_distinct():
    internal = catalog_features({"mesh_sha256": QL1I_MESH, "import_unit": "mm"})
    assert internal["id"] == "Ql1i"
    assert internal["feature_position"] == "internal"
    assert internal["base_volume_mm3"] == 32_000
    assert internal["removed_volume_mm3"] == pytest.approx(6283.185)
    assert internal["added_volume_mm3"] == 0

    external = catalog_features({"mesh_sha256": QK1A_MESH, "import_unit": "mm"})
    assert external["id"] == "Qk1a"
    assert external["feature_position"] == "external"
    assert external["removed_volume_mm3"] == 0
    assert external["added_volume_mm3"] == pytest.approx(235.619)
    assert external["max_axial_overhang_mm"] == 3


@pytest.mark.parametrize("snapshot", [{}, {"mesh_sha256": QL1I_MESH, "import_unit": "cm"}])
def test_catalog_does_not_assign_unknown_geometries_or_units(snapshot):
    row = catalog_features(snapshot)
    assert "id" in row
    assert all(value is None for value in row.values())
