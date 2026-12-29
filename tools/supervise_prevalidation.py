"""Supervise a prevalidation run independently of the initiating terminal."""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from bibazu_autotune_training.prevalidation import run_lock
from bibazu_autotune_training.prevalidation_data import read_json


def log(message):
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def supervise(run):
    attempts = 0
    while True:
        try:
            with run_lock(run):
                status = read_json(run / "status.json")
                stats = run / "summary" / "fit_statistics.json"
                overview = run / "summary" / "overview.json"
                if (
                    status["completed"] == status["total"]
                    and stats.exists()
                    and len(read_json(stats)) == status["total"]
                    and overview.exists()
                    and len(read_json(overview)) == 12
                ):
                    log("All fits completed and final report is available.")
                    return 0
        except OSError:
            # The active batch holds an OS lock, including during hours-long GP fits.
            time.sleep(60)
            continue

        if attempts >= 3:
            log("Three recovery attempts have finished; see status.json and error logs.")
            return 1
        attempts += 1
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            str(run / "source" / name) for name in ("Training", "AutoTune")
        )
        log(f"Resuming remaining work, attempt {attempts}.")
        with (
            (run / f"progress-resume-{timestamp}.log").open("a", encoding="utf-8") as stdout,
            (run / f"errors-resume-{timestamp}.log").open("a", encoding="utf-8") as stderr,
        ):
            process = subprocess.run(
                [sys.executable, "-u", "-m", "bibazu_autotune_training.prevalidation", str(run)],
                env=environment,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        log(f"Batch invocation exited with return code {process.returncode}.")
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    raise SystemExit(supervise(args.run.resolve()))
