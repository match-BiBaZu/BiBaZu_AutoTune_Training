"""Read-only aggregation and example charts from completed prevalidation exports."""

import csv
from collections import defaultdict

import cv2
import numpy as np
from bibazu_autotune.engine import atomic_json

from .prevalidation_data import CLASSES, read_json, write_csv
from .prevalidation_metrics import FLIP, metrics

PREDICTION_METRICS = (
    "brier_flipped",
    "brier_multiclass",
    "log_loss",
    "accuracy",
    "true_probability_zero",
    "projection_fraction",
    "projection_mean",
    "projection_max",
)
RECOMMENDATION_METRICS = (
    "top1_success",
    "top1_regret",
    "top3_best_success",
    "top3_regret",
    "top1_hit",
    "top3_hit",
    "top1_absolute_error",
    "mean_absolute_error",
    "recommendation_seconds",
)


def means(rows, keys, *, deviation=None):
    result = {}
    for key in keys:
        values = [row[key] for row in rows if key in row and row[key] is not None]
        if values:
            result[key] = float(np.mean(values))
            if deviation:
                result[f"{key}_{deviation}"] = float(np.std(values))
    return result


def group_rows(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    return grouped


def recommendation_summary(rows):
    return {
        **means(rows, RECOMMENDATION_METRICS),
        "tasks": len(rows),
        "successful_tasks": sum("top1_success" in row for row in rows),
        "complete_top3_tasks": sum(row.get("status") == "ok" for row in rows),
        "recommendations": sum(row.get("recommendations", 0) for row in rows),
        "failed_tasks": sum("top1_success" not in row for row in rows),
    }


def seed_aggregates(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["scope"], row["group"])].append(row)
    output = []
    for (model, scope, group), members in grouped.items():
        fields = (
            *keys,
            "trials",
            "tasks",
            "successful_tasks",
            "complete_top3_tasks",
            "recommendations",
            "failed_tasks",
        )
        fields += tuple(f"{key}_workpiece_std" for key in keys)
        output.append(
            {
                "model": model,
                "scope": scope,
                "group": group,
                "seeds": len(members),
                **means(members, fields, deviation="seed_std"),
            }
        )
    return output


def prediction_rows(data, probabilities, distance, identity):
    rows = []
    angles = data["features"][:, 8]
    for scope, values in (
        ("all", np.full(len(angles), "all")),
        ("workpiece", data["groups"]),
        ("angle", angles),
        ("task", data["tasks"]),
        ("campaign", data["trial_ids"][:, 0]),
    ):
        for value in np.unique(values):
            mask = values == value
            rows.append(
                {
                    **identity,
                    "scope": scope,
                    "group": str(value),
                    **metrics(data["labels"][mask], probabilities[mask], distance[mask]),
                }
            )
    parts = [row for row in rows if row["scope"] == "workpiece"]
    rows.append(
        {
            **identity,
            "scope": "workpiece_mean",
            "group": "all",
            "workpieces": len(parts),
            **means(parts, PREDICTION_METRICS, deviation="workpiece_std"),
        }
    )
    return rows


def recommendation_rows(rows, identity):
    result = [{**identity, "scope": "all", "group": "all", **recommendation_summary(rows)}]
    for field in ("part", "angle", "task"):
        for key, members in group_rows(rows, field).items():
            result.append(
                {
                    **identity,
                    "scope": "workpiece" if field == "part" else field,
                    "group": str(key),
                    **recommendation_summary(members),
                }
            )
    parts = [row for row in result if row["scope"] == "workpiece"]
    result.append(
        {
            **identity,
            "scope": "workpiece_mean",
            "group": "all",
            "workpieces": len(parts),
            **means(parts, RECOMMENDATION_METRICS, deviation="workpiece_std"),
            "workpieces_with_recommendations": sum("top1_success" in row for row in parts),
            **{
                key: sum(row[key] for row in parts)
                for key in (
                    "tasks",
                    "successful_tasks",
                    "complete_top3_tasks",
                    "recommendations",
                    "failed_tasks",
                )
            },
        }
    )
    return result


def aggregate(run, *, smoke=False):
    from .prevalidation import MODELS, job_path, tasks

    output = run / "smoke" / "summary" if smoke else run / "summary"
    output.mkdir(exist_ok=True)
    with np.load(run / "data" / "trials.npz") as archive:
        data = dict(archive)
    info = read_json(run / "data" / "dataset.json")
    definitions = {task["id"]: task for task in info["tasks"]}
    completed = [
        task for task in tasks() if (job_path(run, task, smoke=smoke) / "result.json").exists()
    ]
    fit_stats = [read_json(job_path(run, task, smoke=smoke) / "result.json") for task in completed]
    write_csv(output / "fit_statistics.csv", fit_stats)
    atomic_json(output / "fit_statistics.json", fit_stats)
    pred_metrics, rec_metrics, all_recs, all_task_results = [], [], [], []
    columns = [
        "model",
        "seed",
        "fold",
        "part",
        "part_name",
        "campaign",
        "task",
        "trial",
        "angle",
        "pressure_mbar",
        "pulse_duration_ms",
        "offset_mm",
        "actual",
        "predicted",
        *[f"p_{label}" for label in CLASSES],
        "projection_distance",
        *[
            f"{component}_{label}"
            for component in ("prior", "residual", "raw")
            for label in CLASSES
        ],
    ]
    with (output / "oof_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for name in MODELS:
            for seed in range(3):
                jobs = [
                    t
                    for t in completed
                    if t["model"] == name and t["seed"] == seed and t["fold"] is not None
                ]
                if not jobs:
                    continue
                identity = {"model": name, "seed": seed}
                coverage = np.zeros(len(data["labels"]), dtype=int)
                probabilities = np.full((len(coverage), len(CLASSES)), np.nan)
                distance = np.full(len(coverage), np.nan)
                recs, task_results = [], []
                for job in jobs:
                    directory = job_path(run, job, smoke=smoke)
                    with np.load(directory / "oof.npz") as compressed:
                        archive = dict(compressed)
                        indices = archive["indices"]
                        coverage[indices] += 1
                        probabilities[indices] = archive["probabilities"]
                        distance[indices] = archive["projection_distance"]
                        for i, index in enumerate(indices):
                            group = data["groups"][index]
                            writer.writerow(
                                {
                                    **identity,
                                    "fold": job["fold"],
                                    "part": group,
                                    "part_name": info["parts"][group]["name"],
                                    "campaign": data["trial_ids"][index, 0],
                                    "task": data["tasks"][index],
                                    "trial": data["trial_ids"][index, 1],
                                    "angle": data["features"][index, 8],
                                    "pressure_mbar": data["features"][index, 0],
                                    "pulse_duration_ms": data["features"][index, 1],
                                    "offset_mm": data["features"][index, 9],
                                    "actual": data["labels"][index],
                                    "predicted": CLASSES[probabilities[index].argmax()],
                                    **{
                                        f"p_{c}": p
                                        for c, p in zip(CLASSES, probabilities[index], strict=True)
                                    },
                                    "projection_distance": distance[index],
                                    **{
                                        f"{key}_{c}": value
                                        for key in ("prior", "residual", "raw")
                                        if key in archive
                                        for c, value in zip(CLASSES, archive[key][i], strict=True)
                                    },
                                }
                            )
                    recs.extend(
                        {**identity, "fold": job["fold"], **r}
                        for r in read_json(directory / "recommendations.json")
                    )
                    task_results.extend(
                        {**identity, "fold": job["fold"], **r}
                        for r in read_json(directory / "tasks.json")
                    )
                all_recs.extend(recs)
                all_task_results.extend(task_results)
                if len(jobs) == 10:
                    if not np.all(coverage == 1) or set(r["task"] for r in task_results) != set(
                        definitions
                    ):
                        raise ValueError(f"Incomplete or duplicate OOF/task results for {identity}")
                    pred_metrics.extend(prediction_rows(data, probabilities, distance, identity))
                    rec_metrics.extend(recommendation_rows(task_results, identity))

    pred_mean = seed_aggregates(pred_metrics, PREDICTION_METRICS)
    rec_mean = seed_aggregates(rec_metrics, RECOMMENDATION_METRICS)
    for rows in (pred_metrics, pred_mean):
        baseline = {}
        for row in rows:
            if row["model"].startswith("Pure_ML"):
                baseline[
                    (row["model"].split("_")[-1][:2], row.get("seed"), row["scope"], row["group"])
                ] = row["brier_flipped"]
        for row in rows:
            key = (row["model"].split("_")[-1][:2], row.get("seed"), row["scope"], row["group"])
            if key in baseline and baseline[key] > 0:
                row["relative_brier_improvement"] = 1 - row["brier_flipped"] / baseline[key]
    for filename, rows in (
        ("prediction_by_seed", pred_metrics),
        ("prediction_seed_mean", pred_mean),
        ("recommendation_by_seed", rec_metrics),
        ("recommendation_seed_mean", rec_mean),
        ("recommendations", all_recs),
        ("recommendation_tasks", all_task_results),
    ):
        write_csv(output / f"{filename}.csv", rows)
        atomic_json(output / f"{filename}.json", rows)
    primary = {row["model"]: row for row in pred_mean if row["scope"] == "all"}
    rec_primary = {row["model"]: row for row in rec_mean if row["scope"] == "all"}
    macro = {row["model"]: row for row in pred_mean if row["scope"] == "workpiece_mean"}
    rec_macro = {row["model"]: row for row in rec_mean if row["scope"] == "workpiece_mean"}
    overview = []
    for name in MODELS:
        if name in primary:
            prediction, rec = primary[name], rec_primary[name]
            stats = [r for r in fit_stats if r["model"] == name and r["fold"] is not None]
            overview.append(
                {
                    "model": name,
                    "seeds": prediction["seeds"],
                    **{key: prediction[key] for key in PREDICTION_METRICS},
                    "brier_seed_std": prediction["brier_flipped_seed_std"],
                    "brier_workpiece_mean": macro[name]["brier_flipped"],
                    "brier_workpiece_std": macro[name]["brier_flipped_workpiece_std"],
                    "relative_brier_improvement": prediction.get("relative_brier_improvement"),
                    **{key: rec.get(key) for key in RECOMMENDATION_METRICS},
                    "top1_workpiece_mean": rec_macro[name].get("top1_success"),
                    "top1_regret_workpiece_mean": rec_macro[name].get("top1_regret"),
                    "failed_tasks": rec["failed_tasks"],
                    "complete_top3_tasks": rec["complete_top3_tasks"],
                    "training_seconds": sum(r["training_seconds"] for r in stats),
                    "prediction_seconds": sum(r["prediction_seconds"] for r in stats),
                    "mean_model_bytes": float(np.mean([r["model_bytes"] for r in stats])),
                    "warnings": sum(len(r["warnings"]) for r in stats),
                }
            )
    write_csv(output / "overview.csv", overview)
    atomic_json(output / "overview.json", overview)
    lines = [
        "# Finale LOWO-Vorvalidierung",
        "",
        f"Abgeschlossene Fits: {len(completed)}/{len(tasks())}.",
        "Mittelwerte über vollständige Seeds. Experimentelle Quoten beruhen auf "
        "begrenzten Wiederholungen.",
        "Top 3 ist die retrospektiv beste der bis zu drei Empfehlungen.",
        "",
        "| Modell | Seeds | Flip-Brier | Log Loss | Accuracy | Top 1 | Regret 1 |"
        " Top 3 | Regret 3 | Warnungen |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(overview, key=lambda x: x["brier_flipped"]):

        def fmt(key, row=row):
            value = row.get(key)
            return "—" if value is None else f"{value:.4f}"

        fields = (
            "brier_flipped",
            "log_loss",
            "accuracy",
            "top1_success",
            "top1_regret",
            "top3_best_success",
            "top3_regret",
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    row["model"],
                    str(row["seeds"]),
                    *(fmt(key) for key in fields),
                    str(row["warnings"]),
                ]
            )
            + " |"
        )
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    control_graphics(run, smoke=smoke)


def heatmap(image, values, x, y, title, *, signed=False, recommendations=()):
    """Simple labeled QC plot using the existing OpenCV dependency."""
    h, w = 260, 440
    finite = np.isfinite(values)
    scale = np.clip((values + 1) / 2 if signed else values, 0, 1)
    pixels = cv2.applyColorMap(np.uint8(np.nan_to_num(scale) * 255), cv2.COLORMAP_TURBO)
    pixels[~finite] = (220, 220, 220)
    image[y : y + h, x : x + w] = cv2.resize(pixels[::-1], (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.putText(image, title, (x, y - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    for row, col in recommendations:
        pt = (
            int(x + (col + 0.5) * w / values.shape[1]),
            int(y + h - (row + 0.5) * h / values.shape[0]),
        )
        cv2.circle(image, pt, 6, (255, 255, 255), 2)
        cv2.circle(image, pt, 8, (0, 0, 0), 1)


def control_graphics(run, *, smoke=False):
    """Render one residual-model example only; all data come from NPZ archives."""
    base = run / ("smoke" if smoke else "fits") / "lowo"
    candidates = sorted(base.glob("Residual_PI_RFR/seed-0-fold-*/grids/*.npz"))
    if not candidates:
        return
    path = candidates[0]
    with np.load(path) as grid, np.load(run / "data" / "tasks" / path.name) as experiment:
        shape = (len(experiment["durations"]), len(experiment["pressures"]))
        counts = experiment["counts"]
        total = counts.sum(axis=1)
        rate = np.divide(counts[:, FLIP], total, out=np.full(len(total), np.nan), where=total > 0)
        indices = [divmod(int(i), shape[1]) for i in grid["recommendation_indices"]]
        image = np.full((650, 1040, 3), 255, dtype=np.uint8)
        heatmap(
            image, rate.reshape(shape), 30, 40, "Experimental P(flipped)", recommendations=indices
        )
        heatmap(
            image,
            grid["probabilities"][:, FLIP].reshape(shape),
            550,
            40,
            "LOWO P(flipped)",
            recommendations=indices,
        )
        heatmap(image, grid["prior"][:, FLIP].reshape(shape), 30, 365, "Physical prior")
        heatmap(
            image,
            grid["residual"][:, FLIP].reshape(shape),
            550,
            365,
            "Learned residual (-1 to 1)",
            signed=True,
        )
        output = run / ("smoke" if smoke else "summary") / "control_graphics"
        output.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output / f"{path.stem}_heatmaps.png"), image)
        t = shape[0] // 2
        lines = np.full((420, 780, 3), 255, dtype=np.uint8)
        ps = experiment["pressures"]
        cv2.rectangle(lines, (55, 45), (740, 350), (80, 80, 80), 1)
        for values, color in (
            (rate, (20, 20, 20)),
            (grid["probabilities"][:, FLIP], (220, 60, 30)),
            (grid["prior"][:, FLIP], (40, 155, 40)),
        ):
            values = values.reshape(shape)[t]
            previous = None
            for p, q in zip(ps, values, strict=True):
                if not np.isfinite(q):
                    previous = None
                    continue
                point = (int(55 + 685 * (p - ps.min()) / max(1, np.ptp(ps))), int(350 - 305 * q))
                cv2.circle(lines, point, 3, color, -1)
                if previous is not None:
                    cv2.line(lines, previous, point, color, 1)
                previous = point
        cv2.putText(
            lines,
            f"Pressure cut at {experiment['durations'][t]} ms",
            (55, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            1,
        )
        cv2.putText(
            lines,
            f"{ps.min()} - {ps.max()} mbar | black: measured, blue: model, green: prior",
            (55, 390),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            1,
        )
        cv2.imwrite(str(output / f"{path.stem}_pressure_cut.png"), lines)
