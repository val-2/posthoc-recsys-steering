"""Run the CPU reconstruction, then the separate post-hoc analysis."""

import fcntl
from pathlib import Path
import subprocess
import sys
import traceback

from scripts.common.softmax_gpu_common import ROOT, save
from scripts.training.run_softmax_selected_cpu import OUT, now


if __name__ == "__main__":
    with (OUT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for phase, module in (
                ("training", "scripts.training.run_softmax_selected_cpu"),
                ("analysis", "scripts.steering.run_residual_stationarity_local"),
            ):
                save(
                    OUT / "pipeline.json",
                    dict(status="running", phase=phase, updated_utc=now()),
                )
                subprocess.run(
                    [sys.executable, "-m", module, "run"], cwd=ROOT, check=True
                )
            save(OUT / "pipeline.json", dict(status="complete", updated_utc=now()))
        except BaseException:
            save(
                OUT / "pipeline_failure.json",
                dict(utc=now(), traceback=traceback.format_exc()),
            )
            raise
