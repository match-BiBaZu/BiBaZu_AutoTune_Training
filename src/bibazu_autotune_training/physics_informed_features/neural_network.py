"""Neural-network flip classifier for physics-informed features."""


def create_mlp():
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(16,),
            activation="tanh",
            solver="lbfgs",
            alpha=0.01,
            max_iter=500,
            random_state=0,
        ),
    )
