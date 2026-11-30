"""Gaussian-process classifier for physics-informed features."""

MAX_GP_TRIALS = 1_500


def create_gp():
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        GaussianProcessClassifier(
            kernel=ConstantKernel(1.0, (0.01, 100)) * RBF(1.0, (0.01, 100)),
            multi_class="one_vs_rest",
            random_state=0,
            n_jobs=1,
        ),
    )
