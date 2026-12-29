"""Prediction diagnostics and restricted recommendation for frozen LOWO grids."""

from time import perf_counter

import numpy as np
from bibazu_autotune.ml.residual_learning.probability_regression import (
    reconstruct_probabilities,
)
from bibazu_autotune.ml.search import _selection_scores
from sklearn.metrics import confusion_matrix, log_loss

from .prevalidation_data import CLASSES

FLIP = CLASSES.index("flipped")


def predict_components(estimator, features):
    """Predict in a fixed class order, in batches small enough for dense GPs."""
    result = {"probabilities": [], "projection_distance": []}
    cols = [list(estimator.classes_).index(label) for label in CLASSES]
    residual = hasattr(estimator, "_prediction_components")
    if residual:
        result.update(prior=[], residual=[], raw=[])
    for start in range(0, len(features), 128):
        batch = features[start : start + 128]
        if residual:
            prior, correction = estimator._prediction_components(batch)
            raw = prior + correction
            probability = reconstruct_probabilities(prior, correction)
            result["prior"].append(prior[:, cols])
            result["residual"].append(correction[:, cols])
            result["raw"].append(raw[:, cols])
            distance = np.linalg.norm(probability - raw, axis=1)
        else:
            probability = estimator.predict_proba(batch)
            distance = np.zeros(len(batch))
        result["probabilities"].append(probability[:, cols])
        result["projection_distance"].append(distance)
    result = {key: np.concatenate(values) for key, values in result.items()}
    probabilities = result["probabilities"]
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError("Invalid probabilities.")
    return result


def metrics(labels, probabilities, distance):
    labels = np.asarray(labels)
    one_hot = labels[:, None] == CLASSES
    predicted = np.asarray(CLASSES)[probabilities.argmax(axis=1)]
    return {
        "trials": len(labels),
        "brier_flipped": float(np.mean((probabilities[:, FLIP] - one_hot[:, FLIP]) ** 2)),
        "brier_multiclass": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "log_loss": float(log_loss(labels, probabilities, labels=CLASSES)),
        "accuracy": float(np.mean(predicted == labels)),
        "true_probability_zero": float(np.mean(probabilities[one_hot] == 0)),
        "projection_fraction": float(np.mean(distance > 1e-12)),
        "projection_mean": float(distance.mean()),
        "projection_max": float(distance.max()),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=CLASSES).tolist(),
    }


def rank_restricted(pressures, durations, probabilities, measured):
    """Use the production score and tie-break, with a measured-only selection mask.

    Top 3 greedily excludes the immediate 8-neighborhood of earlier selections.
    A task with fewer sufficiently separated settings returns fewer recommendations.
    """
    scores = np.asarray(_selection_scores(pressures, durations, probabilities[:, FLIP]))
    width = len(pressures)
    order = sorted(
        np.flatnonzero(measured),
        key=lambda i: (-scores[i], pressures[i % width], durations[i // width]),
    )
    selected = []
    for index in order:
        row, col = divmod(int(index), width)
        if all(max(abs(row - r), abs(col - c)) > 1 for r, c in selected):
            selected.append((row, col))
            if len(selected) == 3:
                break
    return [r * width + c for r, c in selected], scores


def evaluate_recommendations(indices, features, probability, counts, scores):
    """Join the fixed recommendations to measured outcomes only after ranking."""
    total = counts.sum(axis=1)
    rates = np.divide(counts[:, FLIP], total, out=np.zeros(len(counts)), where=total > 0)
    if not np.any(total > 0):
        return [], {"status": "no_recommendation", "reason": "No valid measured settings"}
    best = float(rates[total > 0].max())
    rows = []
    for rank, index in enumerate(indices, 1):
        if not total[index]:
            raise ValueError("Unmeasured recommendation.")
        rows.append(
            {
                "rank": rank,
                "pressure_mbar": int(features[index, 0]),
                "pulse_duration_ms": int(features[index, 1]),
                "analytical_gauge_mbar": float(features[index, 2]),
                "reference_sps_mbar": float(features[index, -1]),
                "offset_mm": float(features[index, 9]),
                "analytical_offset_mm": float(features[index, 9]),
                **{
                    f"p_{label}": float(p)
                    for label, p in zip(CLASSES, probability[index], strict=True)
                },
                "score": float(scores[index]),
                "trials": int(total[index]),
                **{f"n_{label}": int(n) for label, n in zip(CLASSES, counts[index], strict=True)},
                "success_rate": float(rates[index]),
                "best_observed": best,
                "regret": float(best - rates[index]),
                "absolute_error": float(abs(probability[index, FLIP] - rates[index])),
            }
        )
    if not rows:
        return rows, {"status": "no_recommendation", "reason": "No eligible candidate"}
    top3 = max(row["success_rate"] for row in rows)
    return rows, {
        "status": "ok" if len(rows) == 3 else "partial_top3",
        "reason": "" if len(rows) == 3 else "Fewer than three separated settings",
        "recommendations": len(rows),
        "best_observed": best,
        "top1_success": rows[0]["success_rate"],
        "top1_regret": rows[0]["regret"],
        "top3_best_success": top3,
        "top3_regret": best - top3,
        "top1_hit": float(rows[0]["regret"] == 0),
        "top3_hit": float(best == top3),
        "top1_absolute_error": rows[0]["absolute_error"],
        "mean_absolute_error": float(np.mean([row["absolute_error"] for row in rows])),
    }


def evaluate_task(estimator, grid, columns, destination):
    started = perf_counter()
    components = predict_components(estimator, grid["features"][:, columns])
    indices, scores = rank_restricted(
        grid["pressures"], grid["durations"], components["probabilities"], grid["measured"]
    )
    seconds = perf_counter() - started
    plot = predict_components(estimator, grid["plot_features"][:, columns])
    np.savez_compressed(
        destination,
        **components,
        **{f"plot_{key}": values for key, values in plot.items()},
        selection_scores=scores,
        recommendation_indices=indices,
    )
    rows, summary = evaluate_recommendations(
        indices, grid["features"], components["probabilities"], grid["counts"], scores
    )
    return rows, {**summary, "recommendation_seconds": seconds}
