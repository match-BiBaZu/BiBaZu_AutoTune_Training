"""Fixed hyperparameter profiles for the experimental model comparison."""

from functools import partial

from bibazu_autotune.ml.artifacts import (
    DEEP_MLP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
)

BRIER_PROFILE = "brier"
BALANCED_PROFILE = "balanced"
STANDARD_PROFILE = "standard"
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

BRIER_PARAMETERS = {
    RANDOM_FOREST_MODEL_KIND: {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 20,
        "max_features": 0.5,
    },
    DEEP_MLP_MODEL_KIND: {"hidden_layer_sizes": (32, 16), "alpha": 100.0},
    RESIDUAL_RF_MODEL_KIND: {
        "n_estimators": 600,
        "max_depth": 10,
        "min_samples_leaf": 2,
        "max_features": 0.25,
    },
}


def resolve_profile(model_kind, profile):
    if profile == STANDARD_PROFILE:
        return BALANCED_PROFILE if model_kind in BALANCED_PARAMETERS else BRIER_PROFILE
    return profile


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
    if profile == STANDARD_PROFILE:
        return create
    if profile == BRIER_PROFILE:
        parameters = BRIER_PARAMETERS.get(model_kind)
        return partial(_configured_estimator, create, parameters) if parameters else create
    if profile != BALANCED_PROFILE or model_kind not in BALANCED_PARAMETERS:
        raise ValueError("Für diesen Modelltyp existiert keine separate ausgewogene Konfiguration.")
    return partial(_configured_estimator, create, BALANCED_PARAMETERS[model_kind])
