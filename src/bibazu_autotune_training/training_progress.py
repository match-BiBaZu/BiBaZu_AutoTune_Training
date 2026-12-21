"""Transfer fit status and timing between training processes and the GUI."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingUpdate:
    model_kind: str
    feature_version: str
    phase: str
    message: str
    started_at: float | None = None
    training_seconds: float | None = None
    blas_threads: int | None = None


def format_training_time(seconds):
    if seconds is None:
        return "—"
    hours, remainder = divmod(round(max(0, seconds) * 10), 36000)
    minutes, remainder = divmod(remainder, 600)
    second, tenths = divmod(remainder, 10)
    return f"{hours:02d}:{minutes:02d}:{second:02d}.{tenths}"
