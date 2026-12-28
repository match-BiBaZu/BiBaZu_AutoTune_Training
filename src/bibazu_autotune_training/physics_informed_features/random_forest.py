"""Random-forest classifier for physics-informed features."""


def create_random_forest(*, use_reference_transform=True):
    from bibazu_autotune.ml.forest_features import PressureReferenceFeatures
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline

    forest = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=20,
        max_features=0.5,
        max_depth=None,
        criterion="gini",
        bootstrap=True,
        random_state=0,
        n_jobs=1,
    )
    if use_reference_transform:
        return make_pipeline(PressureReferenceFeatures(), forest)
    return forest
