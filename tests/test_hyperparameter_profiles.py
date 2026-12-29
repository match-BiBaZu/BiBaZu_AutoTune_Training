import pytest
from bibazu_autotune.ml.artifacts import (
    DEEP_MLP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_MLPR_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
)
from bibazu_autotune.ml.features import (
    AXIS_GEOMETRY_FILL_VERSION,
    AXIS_RESIDUAL_GEOMETRY_FILL_VERSION,
)

from bibazu_autotune_training.hyperparameter_profiles import (
    BALANCED_PARAMETERS,
    BALANCED_PROFILE,
    BRIER_PARAMETERS,
    BRIER_PROFILE,
    STANDARD_PROFILE,
    profile_factory,
)
from bibazu_autotune_training.model_validation import _file_sha256, _verified_precomputed_report
from bibazu_autotune_training.physics_informed_features.training import model_factory


@pytest.mark.parametrize(
    "kind,version",
    [
        (RANDOM_FOREST_MODEL_KIND, AXIS_GEOMETRY_FILL_VERSION),
        (DEEP_MLP_MODEL_KIND, AXIS_GEOMETRY_FILL_VERSION),
        (RESIDUAL_RF_MODEL_KIND, AXIS_RESIDUAL_GEOMETRY_FILL_VERSION),
    ],
)
def test_balanced_factory_preserves_other_parameters(kind, version):
    create = model_factory(kind, version)
    baseline = profile_factory(create, kind, BRIER_PROFILE)().get_params()
    balanced = profile_factory(create, kind, BALANCED_PROFILE)().get_params()
    names = BALANCED_PARAMETERS[kind]
    standard = profile_factory(create, kind, STANDARD_PROFILE)().get_params()
    for key, value in balanced.items():
        leaf = key.rsplit("__", 1)[-1]
        if leaf in names or isinstance(value, (str, int, float, bool, type(None), tuple)):
            assert value == names.get(leaf, baseline[key])
            assert value == standard[key]
        if leaf in BRIER_PARAMETERS[kind]:
            assert baseline[key] == BRIER_PARAMETERS[kind][leaf]
    assert {
        k: repr(v) for k, v in profile_factory(create, kind, BRIER_PROFILE)().get_params().items()
    } == {k: repr(v) for k, v in baseline.items()}


def test_identical_residual_mlp_does_not_get_balanced_factory():
    create = model_factory(RESIDUAL_MLPR_MODEL_KIND, AXIS_RESIDUAL_GEOMETRY_FILL_VERSION)
    with pytest.raises(ValueError, match="keine separate ausgewogene Konfiguration"):
        profile_factory(create, RESIDUAL_MLPR_MODEL_KIND, BALANCED_PROFILE)


def test_precomputed_validation_requires_identical_bundle(tmp_path):
    snapshot = tmp_path / "training_snapshot.npz"
    model = tmp_path / "model.skops"
    snapshot.write_bytes(b"snapshot")
    model.write_bytes(b"model")
    metadata = {
        "lowo_validation": {
            "status": "validated",
            "method": "leave_one_workpiece_out",
            "precomputed_provenance": {
                "study": "frozen_development_validation",
                "snapshot_sha256": _file_sha256(snapshot),
                "model_sha256": _file_sha256(model),
            },
        }
    }
    assert (
        _verified_precomputed_report(tmp_path, metadata, lowo=True) == metadata["lowo_validation"]
    )
    assert _verified_precomputed_report(tmp_path, metadata, lowo=False) is None
    model.write_bytes(b"different model")
    assert _verified_precomputed_report(tmp_path, metadata, lowo=True) is None
