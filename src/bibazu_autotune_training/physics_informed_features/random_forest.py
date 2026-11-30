"""Random-forest classifier for physics-informed features."""


def create_random_forest():
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=0, n_jobs=1)
