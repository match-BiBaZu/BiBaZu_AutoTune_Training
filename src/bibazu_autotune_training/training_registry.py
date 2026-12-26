"""Classifiers available to the shared training workflow."""

from bibazu_autotune.ml.artifacts import (
    RESIDUAL_GP_MODEL_KIND,
    RESIDUAL_GPR_MODEL_KIND,
    RESIDUAL_MLP_MODEL_KIND,
    RESIDUAL_MLPR_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
)

from .physics_informed_features import CLASSIFIERS as PHYSICS_CLASSIFIERS
from .physics_informed_features import MAX_GP_TRIALS, ClassifierSpec
from .residual_learning import (
    create_residual_gp,
    create_residual_gpr,
    create_residual_mlp,
    create_residual_mlpr,
    create_residual_rf,
)

CLASSIFIERS = {
    **PHYSICS_CLASSIFIERS,
    RESIDUAL_GP_MODEL_KIND: ClassifierSpec(create_residual_gp, max_trials=MAX_GP_TRIALS),
    RESIDUAL_MLP_MODEL_KIND: ClassifierSpec(create_residual_mlp),
    RESIDUAL_RF_MODEL_KIND: ClassifierSpec(create_residual_rf),
    RESIDUAL_GPR_MODEL_KIND: ClassifierSpec(create_residual_gpr, max_trials=MAX_GP_TRIALS),
    RESIDUAL_MLPR_MODEL_KIND: ClassifierSpec(create_residual_mlpr),
}
