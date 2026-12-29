"""Run the final, fixed-configuration development fits with durable per-fit checkpoints."""

import argparse
import gc
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from bibazu_autotune.engine import atomic_json
from bibazu_autotune.ml.artifacts import (
    DEEP_MLP_MODEL_KIND,
    GP_MODEL_KIND,
    RANDOM_FOREST_MODEL_KIND,
    RESIDUAL_GPR_MODEL_KIND,
    RESIDUAL_MLPR_MODEL_KIND,
    RESIDUAL_RF_MODEL_KIND,
    save_model,
)
from bibazu_autotune.ml.features import (
    AXIS_GEOMETRY_FILL_VERSION,
    ML_GEOMETRY_FILL_VERSION,
    SEMI_PI_GEOMETRY_FILL_VERSION,
    feature_indices,
)
from threadpoolctl import threadpool_limits

from .physics_informed_features.gaussian_process import observe_gp_optimizer
from .physics_informed_features.training import model_factory
from .prevalidation_data import CLASSES, VERSION, prepare, read_json
from .prevalidation_metrics import evaluate_task, predict_components

DIRECT = {"GPC": GP_MODEL_KIND, "MLPC": DEEP_MLP_MODEL_KIND, "RFC": RANDOM_FOREST_MODEL_KIND}
RESIDUAL = {
    "GPR": RESIDUAL_GPR_MODEL_KIND,
    "MLPR": RESIDUAL_MLPR_MODEL_KIND,
    "RFR": RESIDUAL_RF_MODEL_KIND,
}
MODELS = {
    f"{approach}_{family}": (kind, version, family)
    for approach, version in (
        ("Pure_ML", ML_GEOMETRY_FILL_VERSION),
        ("Semi_PI", SEMI_PI_GEOMETRY_FILL_VERSION),
        ("Full_PI", AXIS_GEOMETRY_FILL_VERSION),
        ("Residual_PI", VERSION),
    )
    for family, kind in (RESIDUAL if approach == "Residual_PI" else DIRECT).items()
}


def tasks():
    return [
        {"model": name, "seed": seed, "fold": fold}
        for name, (_, _, family) in MODELS.items()
        for seed in ([0] if family.startswith("GP") else range(3))
        for fold in range(10)
    ] + [{"model": name, "seed": 0, "fold": None} for name in MODELS]


def job_path(run, task, *, smoke=False):
    base = run / ("smoke" if smoke else "fits")
    fold = task["fold"]
    return (
        base
        / ("final" if fold is None else "lowo")
        / task["model"]
        / (f"seed-{task['seed']}" if fold is None else f"seed-{task['seed']}-fold-{fold:02}")
    )


def fresh_estimator(name, seed):
    kind, version, _ = MODELS[name]
    estimator = model_factory(kind, version)()
    seed_params = {
        key: seed
        for key in estimator.get_params()
        if key == "random_state" or key.endswith("__random_state")
    }
    return estimator.set_params(**seed_params)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message):
    print(f"{now()} {message}", flush=True)


def optimizer_details(estimator):
    target = getattr(estimator, getattr(estimator, "_regressor_attribute", ""), estimator)
    if hasattr(target, "steps"):
        target = target[-1]
    sub = getattr(getattr(target, "base_estimator_", None), "estimators_", None)
    if sub is not None:
        return [
            {
                "kernel": str(model.kernel_),
                "log_marginal_likelihood": float(model.log_marginal_likelihood_value_),
            }
            for model in sub
        ]
    details = {}
    if hasattr(target, "kernel_"):
        details.update(
            kernel=str(target.kernel_),
            log_marginal_likelihood=float(target.log_marginal_likelihood_value_),
        )
    for attr in ("n_iter_", "loss_"):
        if hasattr(target, attr):
            details[attr] = float(getattr(target, attr))
    return details


def checkpoint_model(estimator, destination):
    temporary = destination.with_suffix(".tmp")
    joblib.dump(estimator, temporary, compress=1)
    os.replace(temporary, destination)


def fit_job(run, task, smoke=False):
    directory = job_path(run, task, smoke=smoke)
    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / "result.json"
    if completed.exists():
        return read_json(completed)
    info = read_json(run / "data" / "dataset.json")
    with np.load(run / "data" / "trials.npz", allow_pickle=False) as archive:
        data = dict(archive)
    name, seed, fold = task["model"], task["seed"], task["fold"]
    kind, version, family = MODELS[name]
    columns = feature_indices(VERSION, version)
    features = data["features"][:, columns]
    labels, groups = data["labels"], data["groups"]
    train = np.flatnonzero(data["folds"] != fold) if fold is not None else np.arange(len(labels))
    test = np.flatnonzero(data["folds"] == fold) if fold is not None else np.array([], dtype=int)
    if smoke:
        rng = np.random.default_rng(42)
        train = np.sort(
            np.concatenate(
                [rng.choice(train[labels[train] == label], 20, replace=False) for label in CLASSES]
            )
        )
    if fold is not None and set(groups[train]) & set(groups[test]):
        raise ValueError("Held-out part found in training.")
    threads = (
        min(os.cpu_count() or 1, 8 if family == "GPC" else 4) if family.startswith("GP") else 1
    )
    checkpoint = directory / "model.joblib"
    stats_path = directory / "fit.json"
    with threadpool_limits(limits=1), threadpool_limits(limits=threads, user_api="blas"):
        if checkpoint.exists() and stats_path.exists():
            estimator = joblib.load(checkpoint)
            stats = read_json(stats_path)
        else:
            estimator = fresh_estimator(name, seed)
            config = {key: repr(value) for key, value in estimator.get_params().items()}
            started = perf_counter()
            observer = (
                observe_gp_optimizer(estimator, len(CLASSES)) if family == "GPC" else nullcontext()
            )
            with warnings.catch_warnings(record=True) as caught, observer:
                warnings.simplefilter("always")
                estimator.fit(features[train], labels[train])
            stats = {
                **task,
                "train_trials": len(train),
                "test_trials": len(test),
                "feature_version": version,
                "configuration": config,
                "training_seconds": perf_counter() - started,
                "blas_threads": threads,
                "warnings": [
                    {"category": w.category.__name__, "message": str(w.message)} for w in caught
                ],
                "optimizer_details": optimizer_details(estimator),
                "train_parts": sorted(set(groups[train])),
                "created_utc": now(),
            }
            atomic_json(stats_path, stats)
            checkpoint_model(estimator, checkpoint)
        stats["model_bytes"] = checkpoint.stat().st_size
        if fold is None:
            bundles = list(directory.glob("*/metadata.json"))
            if not bundles:
                bundle = save_model(
                    estimator,
                    {
                        "name": name,
                        "campaign_ids": sorted(set(data["trial_ids"][train, 0])),
                        "part_groups": sorted(set(groups[train])),
                        "part_names": {
                            part: info["parts"][part]["name"] for part in set(groups[train])
                        },
                        "class_counts": {
                            label: int(np.sum(labels[train] == label)) for label in CLASSES
                        },
                        "trials": len(train),
                        "random_state": seed,
                        "training_seconds": stats["training_seconds"],
                        "training_blas_threads": threads,
                        "feature_bounds": np.column_stack(
                            (features[train].min(axis=0), features[train].max(axis=0))
                        ).tolist(),
                        "validation": {"status": "unvalidated", "folds": 0},
                        "analytical_training": info["analytical_training"],
                        "offset_training_setups": info["offset_training_setups"],
                        "training_material_densities": info["density_records"],
                    },
                    directory,
                    model_kind=kind,
                    feature_version=version,
                    training_snapshot={
                        "schema_version": np.asarray(1),
                        "feature_version": np.asarray(version),
                        "features": features[train],
                        "labels": labels[train],
                        "groups": groups[train],
                        "trial_ids": data["trial_ids"][train],
                    },
                )
            else:
                bundle = bundles[0].parent
            stats["artifact"] = str(bundle.relative_to(run))
            stats["production_model_bytes"] = (bundle / "model.skops").stat().st_size
        else:
            started = perf_counter()
            predictions = predict_components(estimator, features[test])
            stats["prediction_seconds"] = perf_counter() - started
            np.savez_compressed(directory / "oof.npz", indices=test, **predictions)
            recommendations, task_results = [], []
            grids = directory / "grids"
            grids.mkdir(exist_ok=True)
            for definition in info["tasks"]:
                if definition["part"] != groups[test[0]]:
                    continue
                identifier = definition["id"]
                identity = {
                    "task": identifier,
                    "part": definition["part"],
                    "angle": definition["angle"],
                }
                try:
                    with np.load(run / "data" / "tasks" / f"{identifier}.npz") as grid:
                        rows, summary = evaluate_task(
                            estimator, grid, columns, grids / f"{identifier}.npz"
                        )
                    recommendations.extend({**identity, **row} for row in rows)
                    task_results.append({**identity, **summary})
                except (ValueError, FloatingPointError) as exc:
                    task_results.append(
                        {
                            **identity,
                            "status": "no_recommendation",
                            "reason": str(exc),
                            "recommendations": 0,
                        }
                    )
            atomic_json(directory / "recommendations.json", recommendations)
            atomic_json(directory / "tasks.json", task_results)
    atomic_json(completed, stats)
    if fold is None:
        checkpoint.unlink(missing_ok=True)
    gc.collect()
    return stats


def execute_job(run, task, smoke=False):
    directory = job_path(run, task, smoke=smoke)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with run_lock(directory):
            atomic_json(directory / "active.json", {"pid": os.getpid(), "started": now()})
            try:
                log(f"START {task}")
                result = fit_job(run, task, smoke)
                log(f"DONE {task} ({result['training_seconds']:.1f}s fitting)")
            finally:
                (directory / "active.json").unlink(missing_ok=True)
        return True
    except Exception:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "errors.log").open("a", encoding="utf-8") as file:
            file.write(now() + "\n" + traceback.format_exc() + "\n")
        log(f"ERROR {task}: {traceback.format_exc()}")
        return False


def status(run, active=()):
    completed = [t for t in tasks() if (job_path(run, t) / "result.json").exists()]
    pending = [t for t in tasks() if t not in completed]
    failed = [t for t in pending if (job_path(run, t) / "errors.log").exists()]
    atomic_json(
        run / "status.json",
        {
            "updated": now(),
            "pid": os.getpid(),
            "total": len(tasks()),
            "completed": len(completed),
            "lowo_completed": sum(t["fold"] is not None for t in completed),
            "final_completed": sum(t["fold"] is None for t in completed),
            "pending": len(pending),
            "failed": len(failed),
            "active": list(active),
            "completed_tasks": completed,
            "pending_tasks": pending,
            "failed_tasks": failed,
        },
    )


@contextmanager
def run_lock(run):
    with (run / "batch.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def snapshot(run):
    """Record both repositories and freeze their source for subsequent invocations."""
    manifest = run / "environment.json"
    if manifest.exists():
        return
    training = Path(__file__).resolve().parents[2]
    repos = {"Training": training, "AutoTune": training.parent / "BiBaZu_AutoTune"}
    states = {}
    for name, repo in repos.items():
        cmd = ["git", "-c", f"safe.directory={repo.as_posix()}", "-C", str(repo)]
        states[name] = {
            "commit": subprocess.check_output(cmd + ["rev-parse", "HEAD"], text=True).strip(),
            "status": subprocess.check_output(cmd + ["status", "--short"], text=True),
        }
        (run / f"{name}.patch").write_bytes(
            subprocess.check_output(cmd + ["diff", "HEAD", "--", "src"])
        )
        shutil.copytree(
            repo / "src",
            run / "source" / name,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    atomic_json(
        manifest,
        {
            "created": now(),
            "repositories": states,
            "python": sys.version,
            "platform": platform.platform(),
            "libraries": {
                name: importlib.metadata.version(name)
                for name in (
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "skops",
                    "joblib",
                    "threadpoolctl",
                    "PyQt6",
                )
            },
            "cpu_count": os.cpu_count(),
            "disk_free_bytes": shutil.disk_usage(run).free,
            "models": {
                name: {
                    key: repr(value) for key, value in fresh_estimator(name, 0).get_params().items()
                }
                for name in MODELS
            },
            "tasks": tasks(),
        },
    )


def run_batch(run):
    from .prevalidation_report import aggregate

    os.environ["PYTHONPATH"] = os.pathsep.join(
        str(run / "source" / name) for name in ("Training", "AutoTune")
    )
    with run_lock(run):
        snapshot(run)
        sys.path[:0] = os.environ["PYTHONPATH"].split(os.pathsep)
        pending = [t for t in tasks() if not (job_path(run, t) / "result.json").exists()]
        # Keep dense GP fits isolated. Fast RF/MLP jobs use at most three single-thread workers.
        fast = [t for t in pending if not MODELS[t["model"]][2].startswith("GP")]
        gp = [t for t in pending if MODELS[t["model"]][2].startswith("GP")]
        with ProcessPoolExecutor(max_workers=min(3, os.cpu_count() or 1)) as pool:
            futures = {pool.submit(execute_job, run, task): task for task in fast}
            status(run)
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception:
                    log(f"Worker interrupted for {futures[future]}: {traceback.format_exc()}")
                status(run, [t for t in fast if (job_path(run, t) / "active.json").exists()])
        try:
            aggregate(run)
        except Exception:
            log(f"Intermediate report failed: {traceback.format_exc()}")
        for task in gp:
            if shutil.disk_usage(run).free < 5 * 1024**3:
                log("Stopping GP queue because less than 5 GiB is available for model storage.")
                break
            status(run, [task])
            # A fresh process releases all GP allocations between fits.
            try:
                with ProcessPoolExecutor(max_workers=1) as pool:
                    pool.submit(execute_job, run, task).result()
            except Exception:
                log(f"Worker interrupted for {task}: {traceback.format_exc()}")
                directory = job_path(run, task)
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / "errors.log").open("a", encoding="utf-8") as file:
                    file.write(traceback.format_exc())
            status(run)
        aggregate(run)
        status(run)
        log("Batch finished. See status.json and summary/.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--prepare", type=Path, help="Local verified optimization result folder")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if args.prepare and not (run / "data" / "dataset.json").exists():
        prepare(run, args.prepare.resolve())
    if not (run / "data" / "dataset.json").exists():
        parser.error("Prepare and verify the data first.")
    if args.smoke:
        smoke_tasks = [("Pure_ML_GPC", 0), ("Pure_ML_RFC", None)] + [
            ("Residual_PI_RFR", fold) for fold in range(10)
        ]
        for name, fold in smoke_tasks:
            if not execute_job(run, {"model": name, "seed": 0, "fold": fold}, True):
                raise SystemExit(1)
        from .prevalidation_report import aggregate

        aggregate(run, smoke=True)
    elif args.report:
        from .prevalidation_report import aggregate

        aggregate(run)
    else:
        run_batch(run)


if __name__ == "__main__":
    main()
