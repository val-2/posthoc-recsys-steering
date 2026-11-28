#!/usr/bin/env python3
"""Share eight CPU fit slots across the frozen grid32 groups.

Only scheduling changes. Reuse the original trainer, four-thread runtime,
checkpoint cache and validation-only selection; never edit the frozen plans.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import fcntl
from functools import lru_cache
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

from scripts.training import run_grid32_backbone_search as search

base, matched = search.base, search.matched


def initialize_worker():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    search.torch.set_num_threads(4)
    search.torch.set_num_interop_threads(1)


@lru_cache(maxsize=2)
def prepared_data(case, model):
    return search.cache.PreparedData(base.source_path(case), model)


def fit_path(plan, index, seed, group):
    name = (
        f"{base.source_path(plan['case']).name}_tuned_{plan['model']}_g{index}_s{seed}"
    )
    return group / "attempts" / f"cap{plan['epoch_budget']}" / name


def verify_cached_fit(plan, index, seed, group):
    """The trainer may resume completed fits, never a corrupted checkpoint."""
    path = fit_path(plan, index, seed, group)
    checkpoint, selection = path / "checkpoint.pt", path / "training_selection.json"
    if not (checkpoint.exists() and selection.exists()):
        return False
    selected = json.loads(selection.read_text())
    hp = json.loads((path / "hyperparameters.json").read_text())
    expected = dict(
        plan["settings"][index],
        model=plan["model"],
        seed=seed,
        max_epochs=plan["epoch_budget"],
        patience=plan["historical_policy"]["patience"],
        min_epochs=plan["historical_policy"]["min_epochs"],
    )
    if (
        selected["test_used"]
        or selected["checkpoint_sha256"] != base.backbone.old.digest(checkpoint)
        or any(hp.get(key) != value for key, value in expected.items())
    ):
        raise ValueError(f"Cached fit hash or hyperparameters differ: {path}")
    return True


def run_fit(plan, index, seed, group):
    group = Path(group)
    locks = group / "fit_locks"
    locks.mkdir(exist_ok=True)
    with (locks / f"g{index}_s{seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reused = verify_cached_fit(plan, index, seed, group)
        if (
            search.torch.get_num_threads() != 4
            or search.torch.get_num_interop_threads() != 1
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ""
        ):
            raise ValueError("CPU fit runtime differs from the frozen plan")
        old_status = dict(
            case=plan["case"],
            model=plan["model"],
            index=index,
            seed=seed,
            pid=os.getpid(),
            device="cpu",
            threads=4,
            reused=reused,
        )
        status = group / "fit_status" / f"g{index}_s{seed}.json"
        base.save_json(
            status, dict(old_status, stage="training", started_at=time.time())
        )
        row = matched.fit(
            plan, index, seed, group, prepared_data(plan["case"], plan["model"])
        )
        if not verify_cached_fit(plan, index, seed, group):
            raise ValueError("Training returned without a verified checkpoint")
        base.save_json(
            status,
            dict(
                old_status,
                stage="complete",
                completed_at=time.time(),
                checkpoint_sha256=base.backbone.old.digest(
                    Path(row["path"]) / "checkpoint.pt"
                ),
            ),
        )
        return row


def evaluate(plan, rows):
    return base.evaluate_final(plan, rows)


def parallel_fits(plan, pairs, group, pool, stage, existing=()):
    rows = list(existing)
    futures = {
        pool.submit(run_fit, plan, index, seed, str(group)): (index, seed)
        for index, seed in pairs
    }
    try:
        for future in as_completed(futures):
            rows.append(future.result())
            base.save_rows(
                group / f"{stage}.tsv",
                sorted(rows, key=lambda row: (row["index"], row["seed"])),
            )
            base.save_json(
                group / "status.json",
                dict(
                    case=plan["case"],
                    model=plan["model"],
                    pid=os.getpid(),
                    stage=stage if stage != "final_training" else "final_replicas",
                    completed_trials=len(rows) if stage == "screening" else 32,
                    total_trials=32,
                    completed_stage_fits=len(rows),
                    device="cpu",
                    pending_fits=[
                        dict(index=i, seed=s)
                        for f, (i, s) in futures.items()
                        if not f.done()
                    ],
                ),
            )
    except Exception:
        for future in futures:
            future.cancel()
        raise
    return rows


def run_group(spec, output, pool):
    group = output / spec["group"] / spec["model"]
    with (group / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = search.freeze_plan(spec, output, 4)
        if (group / "complete.json").exists():
            return
        previous_status = json.loads((group / "status.json").read_text())
        started = previous_status.get("started_at", time.time())
        try:
            screened = parallel_fits(
                plan, [(i, 42) for i in range(32)], group, pool, "screening"
            )
            # Restore the reference order before tie-breaking and floating sums.
            screened.sort(key=lambda row: row["index"])
            indices = base.shortlist(screened)
            base.save_json(
                group / "shortlist.json", dict(indices=indices, test_used=False)
            )
            finalists = parallel_fits(
                plan,
                [(i, s) for i in indices for s in (123, 2026)],
                group,
                pool,
                "finalists",
                [r for r in screened if r["index"] in indices],
            )
            finalists.sort(
                key=lambda row: (row["index"], search.SEEDS.index(row["seed"]))
            )
            winner, summary = base.select_finalist(finalists, indices)
            base.save_rows(group / "finalist_summary.tsv", summary)
            chosen = dict(
                index=winner,
                hyperparameters=plan["settings"][winner],
                criterion="mean validation binary nDCG@10 on seeds42,123,2026",
                selection_seeds=[42, 123, 2026],
                epoch_budget=plan["epoch_budget"],
                test_used=False,
            )
            selection = group / "selection.json"
            if selection.exists() and json.loads(selection.read_text()) != chosen:
                raise ValueError("Refusing to alter a previous validation selection")
            base.save_json(selection, chosen)
            final = parallel_fits(
                plan,
                [(winner, seed) for seed in (7, 99)],
                group,
                pool,
                "final_training",
                [r for r in finalists if r["index"] == winner],
            )
            final.sort(key=lambda row: search.SEEDS.index(row["seed"]))
            base.save_rows(group / "final_training.tsv", final)
            search.freeze_plan(spec, output, 4)
            base.save_json(
                group / "status.json",
                dict(
                    case=plan["case"],
                    model=plan["model"],
                    stage="test_evaluation",
                    completed_trials=32,
                    total_trials=32,
                    device="cpu",
                ),
            )
            results = pool.submit(evaluate, plan, final).result()
            for row in results:
                row.update(
                    epoch_budget=plan["epoch_budget"], convergence_assessed=False
                )
            base.save_rows(group / "test_baselines.tsv", results)
            base.save_json(
                group / "complete.json",
                dict(
                    selection=chosen,
                    results=results,
                    seconds=time.time() - started,
                    all_five_seeds=True,
                    test_used_for_selection=False,
                    epoch_budget=plan["epoch_budget"],
                    historical_policy=plan["historical_policy"],
                    test_sha256=base.backbone.old.digest(
                        base.source_path(plan["case"]) / "test.tsv"
                    ),
                    grid_sha256=plan["grid_sha256"],
                    device="cpu",
                    automatic_extensions=False,
                ),
            )
            base.save_json(
                group / "status.json",
                dict(
                    case=plan["case"],
                    model=plan["model"],
                    stage="complete",
                    completed_trials=32,
                    total_trials=32,
                    device="cpu",
                ),
            )
        except Exception as error:
            base.save_json(
                group / "status.json",
                dict(
                    case=plan["case"],
                    model=plan["model"],
                    stage="failed",
                    total_trials=32,
                    device="cpu",
                    error=f"{type(error).__name__}: {error}",
                ),
            )
            raise


def orchestrate(output, workers):
    search.check_output(output)
    if workers != 8 or workers * 4 > (os.cpu_count() or 1):
        raise ValueError("Expected eight workers with four CPU threads each")
    with (output / ".orchestrator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        specs = search.prepare(output, 4)
        changes = output / "runtime_changes"
        changes.mkdir(exist_ok=True)
        path = output / "execution_plan.json"
        previous = json.loads(path.read_text())
        if previous.get("scheduler") != "shared_fit_queue":
            base.save_json(changes / "group_scheduler_execution_plan.json", previous)
        execution = dict(
            previous,
            orchestrator_pid=os.getpid(),
            scheduler="shared_fit_queue",
            workers=workers,
            threads_per_worker=4,
            command=sys.argv,
            resumed_at=time.time(),
            scheduler_sha256=base.backbone.old.digest(Path(__file__)),
            group_coordinator_threads=len(specs),
        )
        base.save_json(path, execution)
        failures = []
        # Coordinators only wait and select on validation. All CPU fits and test
        # evaluations use the same bounded process pool, including large groups.
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize_worker,
        ) as pool:
            with ThreadPoolExecutor(max_workers=len(specs)) as coordinators:
                groups = {
                    coordinators.submit(run_group, spec, output, pool): spec
                    for spec in specs
                }
                while groups:
                    for future in list(groups):
                        if not future.done():
                            continue
                        spec = groups.pop(future)
                        try:
                            future.result()
                        except Exception as error:
                            failures.append(
                                dict(
                                    case=spec["group"],
                                    model=spec["model"],
                                    exit_code=1,
                                    error=f"{type(error).__name__}: {error}",
                                )
                            )
                            print("FAILED", failures[-1], flush=True)
                    base.consolidate(output)
                    if groups:
                        time.sleep(2)
        base.save_json(
            output / "execution_complete.json",
            dict(
                failures=failures,
                completed_at=time.time(),
                device="cpu",
                trials_per_group=32,
                scheduler="shared_fit_queue",
            ),
        )
        if failures:
            raise RuntimeError(
                f"{len(failures)} groups failed; unrelated groups were allowed to finish"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=search.OUT)
    parser.add_argument("--workers", type=int, choices=(8,), default=8)
    args = parser.parse_args()
    orchestrate(args.output, args.workers)
