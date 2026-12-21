"""Gaussian-process classifiers for physics-informed features."""

import warnings
from contextlib import contextmanager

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


@contextmanager
def observe_gp_optimizer(estimator, class_count):
    """Use sklearn's optimizer interface and restore its serializable default after fitting."""
    from bibazu_autotune.ml.fit_progress import optimization_callback
    from scipy.optimize import minimize
    from sklearn.exceptions import ConvergenceWarning

    classifier = estimator[-1]
    original = classifier.optimizer
    if original != "fmin_l_bfgs_b":
        yield
        return
    class_count = 1 if class_count == 2 else class_count
    current_class = 0

    def optimizer(objective, initial_theta, bounds):
        nonlocal current_class
        current_class += 1
        result = minimize(
            objective,
            initial_theta,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            callback=optimization_callback(f"Klasse {current_class}/{class_count}"),
        )
        if not result.success:
            warnings.warn(f"L-BFGS-B: {result.message}", ConvergenceWarning, stacklevel=2)
        return result.x, result.fun

    classifier.optimizer = optimizer
    try:
        yield
    finally:
        classifier.optimizer = original
        binary = getattr(classifier, "base_estimator_", None)
        if hasattr(binary, "estimator"):
            for submodel in [binary.estimator, *getattr(binary, "estimators_", ())]:
                submodel.optimizer = original
        elif binary is not None:
            binary.optimizer = original
