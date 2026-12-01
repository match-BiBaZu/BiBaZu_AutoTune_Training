"""Run independent training jobs without involving Qt in child processes."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from bibazu_autotune.ml.artifacts import FLIP_MODEL_LABELS

from .physics_informed_features.training import train_and_save


@dataclass(frozen=True)
class TrainingResult:
    model_kind: str
    path: Path | None = None
    error: str = ""


def _result(model_kind, get_path):
    try:
        return TrainingResult(model_kind, path=get_path())
    except Exception as exc:
        return TrainingResult(model_kind, error=str(exc) or type(exc).__name__)


def run_training_jobs(dataset, names, directory, progress):
    if len(names) == 1:
        model_kind, name = next(iter(names.items()))
        return [
            _result(
                model_kind,
                lambda: train_and_save(dataset, name, directory, progress, model_kind=model_kind),
            )
        ]

    cpu_count = getattr(os, "process_cpu_count", os.cpu_count)()
    results = {}
    with ProcessPoolExecutor(
        max_workers=min(6, len(names), cpu_count or 1),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        jobs = {
            pool.submit(train_and_save, dataset, name, directory, model_kind=model_kind): model_kind
            for model_kind, name in names.items()
        }
        for future in as_completed(jobs):
            model_kind = jobs[future]
            result = _result(model_kind, future.result)
            results[model_kind] = result
            status = "fehlgeschlagen" if result.error else "gespeichert"
            progress(f"{FLIP_MODEL_LABELS[model_kind]} {status} ({len(results)}/{len(jobs)}).")
    return [results[model_kind] for model_kind in names]
