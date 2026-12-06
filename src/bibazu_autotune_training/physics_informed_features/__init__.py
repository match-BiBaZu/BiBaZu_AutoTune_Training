"""Register flip classifiers trained with physics-informed features."""

from collections.abc import Callable
from dataclasses import dataclass

from bibazu_autotune.ml.artifacts import (
    DEEP_MLP_MODEL_KIND,
    FOUR_LAYER_MLP_MODEL_KIND,
    GP_MODEL_KIND,
    MLP_MODEL_KIND,
    ORDINAL_GP_MODEL_KIND,
    ORDINAL_MLP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
)

from .gaussian_process import MAX_GP_TRIALS, create_gp, create_ordinal_gp
from .neural_network import create_deep_mlp, create_four_layer_mlp, create_mlp, create_ordinal_mlp
from .random_forest import create_random_forest


@dataclass(frozen=True)
class ClassifierSpec:
    create: Callable
    max_trials: int | None = None


CLASSIFIERS = {
    GP_MODEL_KIND: ClassifierSpec(create_gp, max_trials=MAX_GP_TRIALS),
    ORDINAL_GP_MODEL_KIND: ClassifierSpec(create_ordinal_gp, max_trials=MAX_GP_TRIALS),
    RANDOM_FOREST_MODEL_KIND: ClassifierSpec(create_random_forest),
    MLP_MODEL_KIND: ClassifierSpec(create_mlp),
    DEEP_MLP_MODEL_KIND: ClassifierSpec(create_deep_mlp),
    FOUR_LAYER_MLP_MODEL_KIND: ClassifierSpec(create_four_layer_mlp),
    ORDINAL_MLP_MODEL_KIND: ClassifierSpec(create_ordinal_mlp),
}
