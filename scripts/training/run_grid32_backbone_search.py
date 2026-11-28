#!/usr/bin/env python3
"""Exhaustive uniform grids, validation-only selection and matched CPU budgets.

Keep previous searches immutable. Reuse their verified trainer, CPU input cache,
seed selection and evaluator, but never reuse a fit by its old grid index.
"""

from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

from scripts.training import cpu_backbone_cache as cache
from scripts.training import run_matched_backbone_search as matched

base = matched.base
ROOT = matched.ROOT
OUT = ROOT / "experiments/steering/grid32_backbone_search"
GRID = ROOT / "config/backbone_grid32.json"
SEEDS = (42, 123, 2026, 7, 99)


def grid_settings(model: str) -> list[dict]:
    definition = json.loads(GRID.read_text())
    if definition["version"] != 1 or model not in ("bpr", "lightgcn"):
        raise ValueError("Unknown grid version or model")
    grid = definition["grids"][model]
    required = {"dim", "lr", "reg", "negative"} | (
        {"layers"} if model == "lightgcn" else set()
    )
    if set(grid) != required or grid["negative"] != ["uniform"]:
        raise ValueError("Unexpected hyperparameters or negative sampler")
    for name, values in grid.items():
        if not values or len(values) != len(set(values)):
            raise ValueError("Empty or duplicate grid values")
        if name != "negative" and any(
            not isinstance(v, (int, float)) or v <= 0 for v in values
        ):
            raise ValueError("Grid values must be positive numbers")
        if name in ("dim", "layers") and any(type(v) is not int for v in values):
            raise ValueError("Embedding dimensions and layers must be integers")
    settings = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    if len(settings) != 32:
        raise ValueError("Each model must have exactly 32 Cartesian combinations")
    return settings


def implementation_hashes() -> dict:
    modules = (
        matched,
        base,
        base.backbone,
        base.backbone.old,
        cache,
        base.backbone.old.original,
    )
    paths = [Path(__file__), *(Path(module.__file__) for module in modules)]
    paths.extend(
        Path(sys.modules[function.__module__].__file__)
        for function in (
            base.backbone.old.sparse_eval_context,
            base.backbone.old.popularity_axis,
        )
    )
    return {path.name: base.backbone.old.digest(path) for path in paths}


def check_output(output: Path) -> None:
    output = output.resolve()
    for protected in (
        matched.OUT,
        base.OUT,
        ROOT / "experiments/steering/max100_backbone_search",
    ):
        if output == protected.resolve() or protected.resolve() in output.parents:
            raise ValueError("Previous searches are read-only")


def freeze_plan(spec: dict, output: Path, threads: int) -> dict:
    check_output(output)
    case, model = spec["group"], spec["model"]
    previous = (
        ROOT
        / "experiments/steering/matched_backbone_search"
        / case
        / model
        / "plan.json"
    )
    original = json.loads(previous.read_text())
    source = base.source_path(case)
    inputs = {
        part: base.backbone.old.digest(source / f"{part}.tsv")
        for part in ("train", "validation")
    }
    manifest_hash = base.backbone.old.digest(source / "manifest.json")
    if inputs != original["inputs"] or manifest_hash != original["manifest_sha256"]:
        raise ValueError(
            "Frozen train/validation data differ from the matched experiment"
        )
    cap = 150 if (case, model) == ("ml1m_temporal", "bpr") else 300
    policy = spec["policy"]
    if policy["epoch_budget"] != cap or policy["patience"] != (
        cap + 1 if model == "bpr" else 60
    ):
        raise ValueError("Historical epoch budget or stopping policy differs")
    if policy["min_epochs"] != 0 or threads != 4:
        raise ValueError("Expected the agreed stopping policy and four CPU threads")
    plan = dict(
        case=case,
        model=model,
        dataset=original["dataset"],
        split=original["split"],
        source=original["source"],
        inputs=inputs,
        manifest_sha256=manifest_hash,
        settings=grid_settings(model),
        grid_sha256=base.backbone.old.digest(GRID),
        search="exhaustive_cartesian_grid",
        historical_policy=policy,
        epoch_budget=cap,
        validation_every_epochs=5,
        screening_seeds=[42],
        finalist_seeds=[42, 123, 2026],
        final_seeds=list(SEEDS),
        finalists=3,
        test_used_for_selection=False,
        automatic_extensions=False,
        device="cpu",
        threads_per_worker=threads,
        runtime=dict(
            python=sys.version.split()[0],
            torch=str(torch.__version__),
            numpy=base.np.__version__,
            pandas=base.pd.__version__,
            platform=sys.platform,
        ),
        implementation_sha256=implementation_hashes(),
    )
    path = output / case / model / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError(f"Refusing to alter a frozen grid32 plan: {path}")
    base.save_json(path, plan)
    return plan


def run_group(spec: dict, output: Path, threads: int) -> None:
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    group = output / spec["group"] / spec["model"]
    group.mkdir(parents=True, exist_ok=True)
    with (group / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze_plan(spec, output, threads)
        if (group / "complete.json").exists():
            return
        start = time.time()
        status = dict(
            case=plan["case"],
            model=plan["model"],
            pid=os.getpid(),
            started_at=start,
            total_trials=32,
            completed_trials=0,
            device="cpu",
        )
        try:
            prepared = cache.PreparedData(base.source_path(plan["case"]), plan["model"])
            screened = []
            for index in range(32):
                base.save_json(
                    group / "status.json",
                    dict(
                        status,
                        stage="screening",
                        index=index,
                        completed_trials=len(screened),
                    ),
                )
                screened.append(matched.fit(plan, index, 42, group, prepared))
                base.save_rows(group / "screening.tsv", screened)
            indices = base.shortlist(screened)
            base.save_json(
                group / "shortlist.json", dict(indices=indices, test_used=False)
            )
            finalists = [row for row in screened if row["index"] in indices]
            for index in indices:
                for seed in (123, 2026):
                    base.save_json(
                        group / "status.json",
                        dict(
                            status,
                            stage="finalists",
                            index=index,
                            seed=seed,
                            completed_trials=32,
                        ),
                    )
                    finalists.append(matched.fit(plan, index, seed, group, prepared))
                    base.save_rows(group / "finalists.tsv", finalists)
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
            base.save_json(group / "selection.json", chosen)
            final = [row for row in finalists if row["index"] == winner]
            for seed in (7, 99):
                base.save_json(
                    group / "status.json",
                    dict(
                        status,
                        stage="final_replicas",
                        index=winner,
                        seed=seed,
                        completed_trials=32,
                    ),
                )
                final.append(matched.fit(plan, winner, seed, group, prepared))
            base.save_rows(group / "final_training.tsv", final)
            freeze_plan(spec, output, threads)
            base.save_json(
                group / "status.json",
                dict(status, stage="test_evaluation", completed_trials=32),
            )
            results = base.evaluate_final(plan, final)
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
                    seconds=time.time() - start,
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
                dict(status, stage="complete", completed_trials=32),
            )
        except Exception as error:
            base.save_json(
                group / "status.json",
                dict(status, stage="failed", error=f"{type(error).__name__}: {error}"),
            )
            raise


def prepare(output: Path, threads: int) -> list[dict]:
    specs = matched.specifications()
    for spec in specs:
        freeze_plan(spec, output, threads)
        path = output / spec["group"] / spec["model"] / "status.json"
        if not path.exists():
            base.save_json(
                path,
                dict(
                    case=spec["group"],
                    model=spec["model"],
                    stage="pending",
                    completed_trials=0,
                    total_trials=32,
                    device="cpu",
                ),
            )
    return specs


def orchestrate(output: Path, workers: int, threads: int) -> None:
    check_output(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".orchestrator.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = prepare(output, threads)
        base.save_json(
            output / "execution_plan.json",
            dict(
                groups=len(jobs),
                screening_fits=32 * len(jobs),
                maximum_total_fits=40 * len(jobs),
                trials_per_group=32,
                workers=workers,
                threads_per_worker=threads,
                orchestrator_pid=os.getpid(),
                created_at=time.time(),
                host=platform.node(),
                device="cpu",
                command=sys.argv,
                grid_sha256=base.backbone.old.digest(GRID),
                group_budgets=[
                    dict(case=s["group"], model=s["model"], **s["policy"]) for s in jobs
                ],
            ),
        )
        running, failures = [], []
        try:
            while jobs or running:
                while jobs and len(running) < workers:
                    spec = jobs.pop(0)
                    group = output / spec["group"] / spec["model"]
                    if (group / "complete.json").exists():
                        continue
                    command = [
                        sys.executable,
                        "-u",
                        "-m",
                        "scripts.training.run_grid32_backbone_search",
                        "--group-only",
                        spec["group"],
                        spec["model"],
                        "--threads",
                        str(threads),
                        "--output",
                        str(output),
                    ]
                    with (group / "worker.log").open("a") as log:
                        process = subprocess.Popen(
                            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
                        )
                    running.append((spec, process))
                remaining = []
                for spec, process in running:
                    code = process.poll()
                    if code is None:
                        remaining.append((spec, process))
                    elif code:
                        failures.append(
                            dict(
                                case=spec["group"], model=spec["model"], exit_code=code
                            )
                        )
                running = remaining
                base.consolidate(output)
                if jobs or running:
                    time.sleep(10)
        finally:
            for _, process in running:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        base.save_json(
            output / "execution_complete.json",
            dict(
                failures=failures,
                completed_at=time.time(),
                device="cpu",
                trials_per_group=32,
            ),
        )
        if failures:
            raise RuntimeError(
                f"{len(failures)} grid32 groups failed; other groups were allowed to finish"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--threads", type=int, choices=(4,), default=4)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--group-only", nargs=2, metavar=("CASE", "MODEL"))
    args = parser.parse_args()
    if args.workers * args.threads > (os.cpu_count() or 1) and not args.prepare_only:
        parser.error("Invalid CPU resource budget")
    check_output(args.output)
    if args.prepare_only:
        prepare(args.output, args.threads)
    elif args.group_only:
        spec = next(
            s
            for s in matched.specifications()
            if (s["group"], s["model"]) == tuple(args.group_only)
        )
        run_group(spec, args.output, args.threads)
    else:
        orchestrate(args.output, args.workers, args.threads)


if __name__ == "__main__":
    main()
