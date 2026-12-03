"""Nonlinear root-continuation scoring with portable, checksum-bound parameters."""

import numpy as np
from scipy.special import expit
from .continuity import FEATURES

CANDIDATE_CONFIG = dict(max_distance=32, min_alignment=0.5, min_facing=0.25, min_axis_samples=6)


def tree_values(x, tree):
    """Evaluate numeric decision nodes without loading pickled estimator code."""
    nodes = np.asarray(tree, dtype=float)
    current = np.zeros(len(x), int)
    values = np.zeros(len(x))
    active = np.arange(len(x))
    while len(active):
        n = nodes[current[active]]
        leaf = n[:, 5] > 0.5
        values[active[leaf]] = n[leaf, 0]
        pending = active[~leaf]
        n = n[~leaf]
        if len(pending):
            feature = x[pending, n[:, 1].astype(int)]
            left = np.where(np.isnan(feature), n[:, 6] > 0.5, feature <= n[:, 2])
            current[pending] = np.where(left, n[:, 3], n[:, 4]).astype(int)
        active = pending
    return values


def predict(x, model):
    """Return a balanced association score, not a population-calibrated probability."""
    if model["features"] != FEATURES:
        raise ValueError("Association feature schema mismatch.")
    value = np.full(len(x), model["baseline_logit"], dtype=float)
    for tree in model["trees"]:
        value += tree_values(x, tree)
    return expit(value)


def fit(x, target, split):
    """Learn 100 shallow boosting iterations from training root-ID pairs only."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import log_loss

    train, valid = (split == 0) & (target >= 0), (split == 1) & (target >= 0)
    estimator = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=7,
        min_samples_leaf=15,
        l2_regularization=10,
        learning_rate=0.05,
        class_weight="balanced",
        early_stopping=False,
        random_state=20261203,
    ).fit(x[train], target[train])
    trees = []
    for iteration in estimator._predictors:
        n = iteration[0].nodes
        trees.append(
            [
                [
                    float(v["value"]),
                    int(v["feature_idx"]),
                    float(v["num_threshold"]),
                    int(v["left"]),
                    int(v["right"]),
                    int(v["is_leaf"]),
                    int(v["missing_go_to_left"]),
                ]
                for v in n
            ]
        )
    model = dict(
        family="histogram_gradient_boosting",
        features=FEATURES,
        baseline_logit=float(estimator._baseline_prediction.ravel()[0]),
        trees=trees,
        candidate_config=CANDIDATE_CONFIG,
        training_candidates=int(train.sum()),
        training_positive=int(target[train].sum()),
        iterations=100,
        max_leaf_nodes=7,
        min_samples_leaf=15,
        l2_regularization=10,
        learning_rate=0.05,
        class_weight="balanced",
        seed=20261203,
        score_interpretation="Balanced association score, not a calibrated population probability.",
    )
    expected = estimator.predict_proba(x)[:, 1]
    np.testing.assert_allclose(predict(x, model), expected, rtol=1e-12, atol=1e-12)
    curves = []
    for i, probabilities in enumerate(estimator.staged_predict_proba(x), 1):
        curves.append(
            dict(
                iteration=i,
                training_log_loss=float(
                    log_loss(target[train], probabilities[train], labels=[0, 1])
                ),
                validation_log_loss=float(
                    log_loss(target[valid], probabilities[valid], labels=[0, 1])
                ),
            )
        )
    return model, curves
