"""Fixed hyperparameter profiles for the experimental model comparison."""

from functools import partial

from bibazu_autotune.ml.artifacts import (
    DEEP_MLP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
)

BRIER_PROFILE = "brier"
BALANCED_PROFILE = "balanced"
PROFILE_LABELS = {BRIER_PROFILE: "Brier-optimiert", BALANCED_PROFILE: "Ausgewogen"}

BALANCED_PARAMETERS = {
    RANDOM_FOREST_MODEL_KIND: {
        "n_estimators": 150,
        "max_depth": 5,
        "min_samples_leaf": 10,
        "max_features": 0.5,
    },
    DEEP_MLP_MODEL_KIND: {"hidden_layer_sizes": (32, 16), "alpha": 300.0},
    RESIDUAL_RF_MODEL_KIND: {
        "n_estimators": 150,
        "max_depth": 20,
        "min_samples_leaf": 40,
        "max_features": "sqrt",
    },
}


def _configured_estimator(create, parameters):
    estimator = create()
    keys = estimator.get_params()
    configured = {}
    for name, value in parameters.items():
        matches = [key for key in keys if key == name or key.endswith("__" + name)]
        if len(matches) != 1:
            raise ValueError(f"Hyperparameter {name} ist nicht eindeutig.")
        configured[matches[0]] = value
    return estimator.set_params(**configured)


def profile_factory(create, model_kind, profile):
    if profile == BRIER_PROFILE:
        return create
    if profile != BALANCED_PROFILE or model_kind not in BALANCED_PARAMETERS:
        raise ValueError("Für diesen Modelltyp existiert keine separate ausgewogene Konfiguration.")
    return partial(_configured_estimator, create, BALANCED_PARAMETERS[model_kind])
