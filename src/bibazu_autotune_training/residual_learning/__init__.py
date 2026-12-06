"""Training of corrections to the analytical tipping reference."""


def create_residual_gp(*, use_physics_prior=True):
    from bibazu_autotune.ml.residual_learning.gaussian_process import (
        ResidualGaussianProcessClassifier,
    )

    return ResidualGaussianProcessClassifier(use_physics_prior=use_physics_prior)
