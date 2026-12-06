"""Classifiers available to the shared training workflow."""

from bibazu_autotune.ml.artifacts import RESIDUAL_GP_MODEL_KIND

from .physics_informed_features import CLASSIFIERS as PHYSICS_CLASSIFIERS
from .physics_informed_features import MAX_GP_TRIALS, ClassifierSpec
from .residual_learning import create_residual_gp

CLASSIFIERS = {
    **PHYSICS_CLASSIFIERS,
    RESIDUAL_GP_MODEL_KIND: ClassifierSpec(create_residual_gp, max_trials=MAX_GP_TRIALS),
}
