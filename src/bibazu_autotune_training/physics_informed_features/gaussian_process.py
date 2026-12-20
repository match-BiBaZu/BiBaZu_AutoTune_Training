"""Gaussian-process classifiers for physics-informed features."""

MAX_GP_TRIALS = 10_000


def _gp_kernel():
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel

    return ConstantKernel(1.0, (0.01, 100)) * RBF(1.0, (0.01, 100))


def create_gp():
    from sklearn.gaussian_process import GaussianProcessClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(
        StandardScaler(),
        GaussianProcessClassifier(
            kernel=_gp_kernel(),
            multi_class="one_vs_rest",
            random_state=0,
            n_jobs=1,
        ),
    )


def create_ordinal_gp():
    from bibazu_autotune.ml.ordinal_gaussian_process import OrdinalGaussianProcessClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), OrdinalGaussianProcessClassifier(kernel=_gp_kernel()))
