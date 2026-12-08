"""Neural-network flip classifiers for physics-informed features."""


def create_mlp():
    return _create_mlp((16,), alpha=0.01, max_iter=500)


def create_deep_mlp():
    return _create_mlp((32, 16), alpha=0.1, max_iter=1000)


def create_four_layer_mlp():
    return _create_mlp((32, 16, 8, 4), alpha=0.1, max_iter=1500)


def create_ordinal_mlp():
    from bibazu_autotune.ml.ordinal_mlp import OrdinalMLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), OrdinalMLPClassifier())


def _create_mlp(hidden_layer_sizes, *, alpha, max_iter):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="tanh",
            solver="lbfgs",
            alpha=alpha,
            max_iter=max_iter,
            random_state=0,
        ),
    )
