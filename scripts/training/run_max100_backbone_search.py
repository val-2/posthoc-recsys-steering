#!/usr/bin/env python3
"""Repeat the frozen forty-trial baseline search with a fixed 100-epoch budget.

This is a separate, budget-limited experiment, not a convergence certificate.
It reuses the original splits, grids, trainer, selection and evaluator without
altering the archived extended search or importing its trained checkpoints.
"""

from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from scripts.training import run_extended_backbone_search as base

ROOT = base.ROOT
OUT = ROOT / "experiments/steering/max100_backbone_search"
EPOCHS = 100
POLICY = {
    key: value for key, value in base.POLICY.items() if key != "boundary_fraction"
}
POLICY.update(
    version=2,
    epoch_budget=EPOCHS,
    minimum_epochs=EPOCHS,
    initial_caps={"bpr": EPOCHS, "lightgcn": EPOCHS},
    hard_caps={"bpr": EPOCHS, "lightgcn": EPOCHS},
    automatic_extensions=False,
    convergence_assessed=False,
)


def freeze_plan(case: str, model: str, output: Path) -> dict:
    source = base.source_path(case)
    original_path = (
        ROOT
        / "experiments/steering/extended_backbone_search"
        / case
        / model
        / "plan.json"
    )
    original = json.loads(original_path.read_text())
    inputs = {
        split: base.backbone.old.digest(source / f"{split}.tsv")
        for split in ("train", "validation")
    }
    settings = base.search_settings(model, case, original["dataset"])
    manifest_hash = base.backbone.old.digest(source / "manifest.json")
    if (
        inputs != original["inputs"]
        or settings != original["settings"]
        or manifest_hash != original["manifest_sha256"]
    ):
        raise ValueError(
            "Source data or forty-trial grid differ from the original frozen search"
        )
    modules = (sys.modules[__name__], base, base.backbone, base.backbone.old)
    plan = dict(
        case=case,
        model=model,
        dataset=original["dataset"],
        split=original["split"],
        source=str(source.relative_to(ROOT)),
        inputs=inputs,
        manifest_sha256=manifest_hash,
        original_plan_sha256=base.backbone.old.digest(original_path),
        implementation_sha256={
            Path(module.__file__).name: base.backbone.old.digest(Path(module.__file__))
            for module in modules
        },
        min_epochs=EPOCHS,
        policy=POLICY,
        settings=settings,
    )
    path = output / case / model / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError(f"Fixed-budget plan changed: {path}")
    base.save_json(path, plan)
    return plan


def fit(
    case: str,
    model: str,
    setting: dict,
    index: int,
    seed: int,
    group: Path,
    trainer=base.backbone.train,
) -> dict:
    hp = dict(setting, patience=POLICY["patience_epochs"], min_epochs=EPOCHS)
    path, value = trainer(
        base.source_path(case),
        model,
        hp,
        index,
        seed,
        EPOCHS,
        output_root=group / "attempts" / "cap100",
    )
    selection = json.loads((path / "training_selection.json").read_text())
    history = pd.read_csv(path / "training.tsv", sep="\t")
    best, last = int(selection["epoch"]), int(history.epoch.iloc[-1])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid validation nDCG")
    if not 1 <= best <= last <= EPOCHS:
        raise ValueError("Training or selected checkpoint exceeds the 100-epoch budget")
    return dict(
        index=index,
        seed=seed,
        **setting,
        validation_ndcg=float(value),
        best_epoch=best,
        last_epoch=last,
        max_epochs=EPOCHS,
        # The fixed budget deliberately does not require convergence.
        cap_censored=False,
        convergence_assessed=False,
        best_in_last_20pct=best >= 0.8 * EPOCHS,
        seconds=selection["seconds"],
        path=str(path),
        attempts=1,
    )


def run_group(case: str, model: str, output: Path, threads: int) -> None:
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    group = output / case / model
    group.mkdir(parents=True, exist_ok=True)
    with (group / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze_plan(case, model, output)
        if (group / "complete.json").exists():
            return
        start = time.time()
        status = dict(
            case=case,
            model=model,
            pid=os.getpid(),
            started_at=start,
            epoch_budget=EPOCHS,
            total_trials=40,
        )
        try:
            screened = []
            for index, setting in enumerate(plan["settings"]):
                base.save_json(
                    group / "status.json",
                    dict(
                        status,
                        stage="screening",
                        completed_trials=len(screened),
                        index=index,
                    ),
                )
                screened.append(fit(case, model, setting, index, 42, group))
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
                            completed_trials=40,
                            index=index,
                            seed=seed,
                        ),
                    )
                    finalists.append(
                        fit(case, model, plan["settings"][index], index, seed, group)
                    )
                    base.save_rows(group / "finalists.tsv", finalists)
            winner, summary = base.select_finalist(finalists, indices)
            base.save_rows(group / "finalist_summary.tsv", summary)
            chosen = dict(
                index=winner,
                hyperparameters=plan["settings"][winner],
                criterion="mean validation binary nDCG@10 on seeds42,123,2026",
                selection_seeds=[42, 123, 2026],
                epoch_budget=EPOCHS,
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
                        completed_trials=40,
                        index=winner,
                        seed=seed,
                    ),
                )
                final.append(
                    fit(case, model, plan["settings"][winner], winner, seed, group)
                )
            base.save_rows(group / "final_training.tsv", final)
            freeze_plan(case, model, output)
            base.save_json(
                group / "status.json",
                dict(status, stage="test_evaluation", completed_trials=40),
            )
            results = base.evaluate_final(plan, final)
            for row in results:
                row.update(epoch_budget=EPOCHS, convergence_assessed=False)
            base.save_rows(group / "test_baselines.tsv", results)
            base.save_json(
                group / "complete.json",
                dict(
                    selection=chosen,
                    results=results,
                    test_sha256=base.backbone.old.digest(
                        base.source_path(case) / "test.tsv"
                    ),
                    seconds=time.time() - start,
                    all_five_seeds=True,
                    test_used_for_selection=False,
                    epoch_budget=EPOCHS,
                    automatic_extensions=False,
                    convergence_assessed=False,
                    budget_boundary_indices=[
                        row["index"] for row in screened if row["best_in_last_20pct"]
                    ],
                ),
            )
            base.save_json(
                group / "status.json",
                dict(status, stage="complete", completed_trials=40),
            )
        except Exception as error:
            base.save_json(
                group / "status.json",
                dict(status, stage="failed", error=f"{type(error).__name__}: {error}"),
            )
            raise


def orchestrate(
    cases: list[str], models: list[str], output: Path, workers: int, threads: int
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".orchestrator.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = list(itertools.product(cases, models))
        for case, model in jobs:
            freeze_plan(case, model, output)
        base.save_json(
            output / "execution_plan.json",
            dict(
                policy=POLICY,
                cases=cases,
                models=models,
                groups=len(jobs),
                screening_fits=40 * len(jobs),
                workers=workers,
                threads_per_worker=threads,
                command=sys.argv,
                orchestrator_pid=os.getpid(),
                created_at=time.time(),
                host=platform.node(),
                fixed_epoch_budget=EPOCHS,
            ),
        )
        running, failures = [], []
        while jobs or running:
            while jobs and len(running) < workers:
                case, model = jobs.pop(0)
                if (output / case / model / "complete.json").exists():
                    continue
                with (output / case / model / "worker.log").open("a") as log:
                    command = [
                        sys.executable,
                        "-u",
                        "-m",
                        "scripts.training.run_max100_backbone_search",
                        "--group-only",
                        "--cases",
                        case,
                        "--models",
                        model,
                        "--threads",
                        str(threads),
                        "--output",
                        str(output),
                    ]
                    process = subprocess.Popen(
                        command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
                    )
                running.append((case, model, process))
            remaining = []
            for case, model, process in running:
                code = process.poll()
                if code is None:
                    remaining.append((case, model, process))
                elif code:
                    failures.append(dict(case=case, model=model, exit_code=code))
            running = remaining
            base.consolidate(output)
            if jobs or running:
                time.sleep(10)
        base.save_json(
            output / "execution_complete.json",
            dict(failures=failures, completed_at=time.time(), epoch_budget=EPOCHS),
        )
        if failures:
            raise RuntimeError(f"{len(failures)} fixed-budget groups failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=tuple(base.CASE_PATHS),
        default=list(base.CASE_PATHS),
    )
    parser.add_argument(
        "--models", nargs="+", choices=("bpr", "lightgcn"), default=["bpr", "lightgcn"]
    )
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--group-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or args.workers * args.threads > (os.cpu_count() or 1):
        parser.error("Invalid CPU thread budget")
    if args.status:
        print(json.dumps(base.consolidate(args.output), indent=2))
    elif args.prepare_only:
        for case, model in itertools.product(args.cases, args.models):
            freeze_plan(case, model, args.output)
        print("Frozen fixed-budget plans; no training/test access.")
    elif args.group_only:
        if len(args.cases) != 1 or len(args.models) != 1:
            parser.error("--group-only requires one case and model")
        run_group(args.cases[0], args.models[0], args.output, args.threads)
    else:
        orchestrate(args.cases, args.models, args.output, args.workers, args.threads)


if __name__ == "__main__":
    main()
