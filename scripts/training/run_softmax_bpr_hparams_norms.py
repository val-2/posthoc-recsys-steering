#!/usr/bin/env python3
"""Fixed BPR-hyperparameter softmax fits and residual norms, on CUDA only.

Reuse the frozen softmax training loop and norm definitions. No HPO or steering
sweep is introduced; existing experiments are read-only sources.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import gc
import multiprocessing
from pathlib import Path
import time
import traceback

import pandas as pd
import torch
from scripts.training import run_softmax_grid32_gpu as training
from scripts.training import run_norms_popdcl_gpu as geometry
from scripts.common import softmax_gpu_common as common

OUT = common.ROOT / "experiments/steering/softmax_bpr_hparams_norms_20261031"


def now():
    return datetime.now(timezone.utc).isoformat()


def initialize():
    training.OUT = OUT
    training.initialize()
    plan = common.read(OUT / "plan.json")
    assert training.RUNTIME["commit"] == plan["framework_commit"]
    for name, digest in plan["source_hashes"].items():
        assert common.sha(common.ROOT / name) == digest, name


def identity():
    return dict(
        plan_sha256=common.sha(OUT / "plan.json"),
        runner_sha256=common.sha(__file__),
        runtime=training.RUNTIME,
    )


def task(job):
    tag = f"{job['group']}/{job['model']}/s{job['seed']}"
    record_path = OUT / "records" / tag / "complete.json"
    signature = identity()
    if record_path.exists():
        previous = common.read(record_path)
        assert previous["identity"] == signature
        assert common.sha(previous["checkpoint"]) == previous["checkpoint_sha256"]
        for name, digest in previous["files"].items():
            assert common.sha(OUT / name) == digest
        return previous
    print("START", tag, job["kind"], flush=True)
    if job["kind"] == "reused":
        original = Path(job["origin_directory"])
        assert common.sha(original / "complete.json") == job["origin_receipt_sha256"]
        receipt = common.read(original / "complete.json")
        checkpoint = original / "checkpoint.pt"
        assert (
            common.sha(checkpoint)
            == job["checkpoint_sha256"]
            == receipt["checkpoint_sha256"]
        )
        assert receipt["spec"]["setting"] == job["setting"]
        assert receipt["spec"]["seed"] == job["seed"]
        assert receipt["spec"]["epochs"] == job["epochs"]
        assert not receipt["test_used"]
    else:
        training.fit(job["group"], job["model"], job["index"], job["seed"])
        original = training.fit_directory(
            job["group"], job["model"], job["index"], job["seed"]
        )
        checkpoint = original / "checkpoint.pt"
        receipt = common.read(original / "complete.json")
    plan, frames, train, _, mask, context = training.prepared(
        job["group"], job["model"]
    )
    state = torch.load(checkpoint, map_location="cuda", weights_only=False)
    users, items = state["users"], state["items"]
    assert users.dtype == items.dtype == torch.float32
    assert tuple(users.shape) == (train.shape[0], job["setting"]["dim"])
    assert tuple(items.shape) == (train.shape[1], job["setting"]["dim"])
    assert state["setting"] == job["setting"] and state["seed"] == job["seed"]
    replay = common.validation_ndcg(users, items, mask, context)
    assert abs(replay - receipt["row"]["validation_ndcg"]) < 1e-12
    directory = record_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    rows, names = [], []
    for candidate_context in ("validation", "test"):
        observed = (
            train
            if candidate_context == "validation"
            else train + common.matrix(frames["validation"], train.shape)
        )
        values = geometry.norm_values(users, items, train, observed)
        name = directory / f"{candidate_context}.tsv.gz"
        frame = pd.DataFrame(
            values.cpu().numpy(), columns=["user_norm", "residual_norm", "ratio"]
        )
        frame.insert(0, "user_index", range(len(frame)))
        frame.to_csv(name, sep="\t", index=False, compression="gzip")
        rows.append(
            dict(
                group=job["group"],
                model=job["base_model"],
                loss="softmax_bpr_hp",
                seed=job["seed"],
                context=candidate_context,
                **geometry.summarize(values),
                users_file=str(name.relative_to(OUT)),
                checkpoint_sha256=common.sha(checkpoint),
            )
        )
        names.append(name)
    summary = directory / "summary.tsv"
    pd.DataFrame(rows).to_csv(summary, sep="\t", index=False)
    result = dict(
        passed=True,
        identity=signature,
        kind=job["kind"],
        job=job,
        checkpoint=str(checkpoint),
        checkpoint_sha256=common.sha(checkpoint),
        source_receipt=str(original / "complete.json"),
        source_receipt_sha256=common.sha(original / "complete.json"),
        validation_replay=replay,
        no_test_targets_loaded=True,
        files={str(p.relative_to(OUT)): common.sha(p) for p in [*names, summary]},
    )
    common.save(record_path, result)
    print("COMPLETE", tag, job["kind"], flush=True)
    del state, users, items, values
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = common.read(OUT / "plan.json")
        assert len(plan["jobs"]) == 45
        assert sum(j["kind"] == "trained" for j in plan["jobs"]) == 36
        assert common.sha(OUT / "plans.json") == plan["plans_sha256"]
        for job in plan["jobs"]:
            if job["kind"] == "reused":
                origin = Path(job["origin_directory"])
                assert (
                    common.sha(origin / "complete.json") == job["origin_receipt_sha256"]
                )
                assert common.sha(origin / "checkpoint.pt") == job["checkpoint_sha256"]
        for record in plan["bpr_checkpoints"]:
            assert common.sha(record["checkpoint"]) == record["checkpoint_sha256"]
        started = time.monotonic()
        common.save(
            OUT / "execution.json",
            dict(
                status="running",
                pid=os.getpid(),
                launched_utc=now(),
                workers=4,
                fits_expected=45,
                new_fits_expected=36,
                reused_fits_expected=9,
                norm_contexts_expected=90,
            ),
        )
        futures = {}
        failures = []
        with ProcessPoolExecutor(
            max_workers=4,
            initializer=initialize,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            # The nine reused models validate the full diagnostic path before
            # any new training starts; no redundant smoke fit is required.
            for kind in ("reused", "trained"):
                futures = {
                    executor.submit(task, job): job
                    for job in plan["jobs"]
                    if job["kind"] == kind
                }
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as error:
                        failures.append(
                            dict(
                                job=futures[future],
                                error=repr(error),
                                traceback=traceback.format_exc(),
                            )
                        )
                        common.save(OUT / "failure.json", failures)
                if failures:
                    raise RuntimeError(
                        "Production failures recorded; valid results preserved"
                    )
        if failures:
            raise RuntimeError("Production failures recorded; valid results preserved")
        summaries = sorted(OUT.glob("records/*/*/*/summary.tsv"))
        assert len(summaries) == 45
        combined = pd.concat(
            [pd.read_csv(p, sep="\t", float_precision="round_trip") for p in summaries]
        )
        assert len(combined) == 90 and not combined.undefined.any()
        combined.to_csv(OUT / "softmax_norms.tsv", sep="\t", index=False)
        common.save(
            OUT / "run_complete.json",
            dict(
                passed=True,
                all_gpu_phases_complete=True,
                completed_utc=now(),
                seconds=time.monotonic() - started,
                models=45,
                new_fits=36,
                reused_fits=9,
                norm_contexts=90,
                summary_sha256=common.sha(OUT / "softmax_norms.tsv"),
                plan_sha256=common.sha(OUT / "plan.json"),
                no_test_selection=True,
            ),
        )


if __name__ == "__main__":
    main()
