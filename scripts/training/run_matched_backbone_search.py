#!/usr/bin/env python3
"""CPU-only tuning with the epoch/early-stop policy of each historical series.

Retain the frozen forty configurations and validation-only selection. Cache
invariant CPU inputs, never change sampling, batches, loss or precision. Output
is separate; current max100 artifacts are not deleted before publication.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import pandas as pd
import torch

from scripts.training import run_extended_backbone_search as base
from scripts.training.cpu_backbone_cache import PreparedData

ROOT = base.ROOT
OUT = ROOT / "experiments/steering/matched_backbone_search"
BUDGETS = OUT / "historical_budgets.json"


def specifications() -> list[dict]:
    data = json.loads(BUDGETS.read_text())
    if data["test_used"] or len(data["groups"]) != 9:
        raise ValueError(
            "Expected nine train-policy specifications, not test-selected budgets"
        )
    return data["groups"]


def freeze_plan(spec: dict, output: Path) -> dict:
    case, model = spec["group"], spec["model"]
    original_path = (
        ROOT
        / "experiments/steering/max100_backbone_search"
        / case
        / model
        / "plan.json"
    )
    original = json.loads(original_path.read_text())
    source = base.source_path(case)
    inputs = {
        part: base.backbone.old.digest(source / f"{part}.tsv")
        for part in ("train", "validation")
    }
    if (
        inputs != original["inputs"]
        or base.backbone.old.digest(source / "manifest.json")
        != original["manifest_sha256"]
    ):
        raise ValueError("Data differ from the original frozen search")
    settings = base.search_settings(model, case, original["dataset"])
    if settings != original["settings"]:
        raise ValueError("The forty configurations must remain unchanged")
    cap, patience = spec["policy"]["epoch_budget"], spec["policy"]["patience"]
    if cap != (150 if (case, model) == ("ml1m_temporal", "bpr") else 300):
        raise ValueError("Unexpected historical epoch budget")
    if patience != (cap + 1 if model == "bpr" else 60):
        raise ValueError("Historical stopping rule changed")
    plan = dict(
        case=case,
        model=model,
        dataset=original["dataset"],
        split=original["split"],
        source=original["source"],
        inputs=inputs,
        manifest_sha256=original["manifest_sha256"],
        settings=settings,
        historical_policy=spec["policy"],
        historical_runs=spec["historical_runs"],
        epoch_budget=cap,
        validation_every_epochs=5,
        screening_seeds=[42],
        finalist_seeds=[42, 123, 2026],
        final_seeds=list(base.TRAINING_SEEDS),
        finalists=3,
        test_used_for_selection=False,
        automatic_extensions=False,
        device="cpu",
        implementation_sha256={
            Path(module.__file__).name: base.backbone.old.digest(Path(module.__file__))
            for module in (
                sys.modules[__name__],
                base,
                base.backbone,
                sys.modules[PreparedData.__module__],
            )
        },
    )
    path = output / case / model / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Refusing to change an existing matched-budget plan")
    base.save_json(path, plan)
    return plan


def fit(
    plan: dict, index: int, seed: int, output: Path, prepared: PreparedData
) -> dict:
    cap, policy = plan["epoch_budget"], plan["historical_policy"]
    setting = plan["settings"][index]
    hp = dict(setting, patience=policy["patience"], min_epochs=policy["min_epochs"])
    path, value = base.backbone.train(
        base.source_path(plan["case"]),
        plan["model"],
        hp,
        index,
        seed,
        cap,
        output_root=output / "attempts" / f"cap{cap}",
        prepared=prepared,
    )
    selected = json.loads((path / "training_selection.json").read_text())
    history = pd.read_csv(path / "training.tsv", sep="\t")
    best, last = int(selected["epoch"]), int(history.epoch.iloc[-1])
    if not (0 <= value <= 1 and 1 <= best <= last <= cap):
        raise ValueError("Invalid validation score or over-budget training")
    if plan["model"] == "bpr" and last != cap:
        raise ValueError("Historical BPR did not use early stopping")
    return dict(
        index=index,
        seed=seed,
        **setting,
        validation_ndcg=value,
        best_epoch=best,
        last_epoch=last,
        max_epochs=cap,
        path=str(path),
        seconds=selected["seconds"],
        cap_censored=False,
        convergence_assessed=False,
        attempts=1,
    )


def run_group(spec: dict, output: Path, threads: int) -> None:
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    group = output / spec["group"] / spec["model"]
    group.mkdir(parents=True, exist_ok=True)
    with (group / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze_plan(spec, output)
        if (group / "complete.json").exists():
            return
        started = time.time()
        status = dict(
            case=plan["case"],
            model=plan["model"],
            pid=os.getpid(),
            started_at=started,
            epoch_budget=plan["epoch_budget"],
            device="cpu",
            total_trials=40,
        )
        try:
            prepared = PreparedData(base.source_path(plan["case"]), plan["model"])
            screened = []
            for index in range(40):
                base.save_json(
                    group / "status.json",
                    dict(
                        status,
                        stage="screening",
                        index=index,
                        completed_trials=len(screened),
                    ),
                )
                screened.append(fit(plan, index, 42, group, prepared))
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
                            completed_trials=40,
                        ),
                    )
                    finalists.append(fit(plan, index, seed, group, prepared))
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
                        status, stage="final_replicas", seed=seed, completed_trials=40
                    ),
                )
                final.append(fit(plan, winner, seed, group, prepared))
            base.save_rows(group / "final_training.tsv", final)
            freeze_plan(spec, output)
            base.save_json(
                group / "status.json",
                dict(status, stage="test_evaluation", completed_trials=40),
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
                    seconds=time.time() - started,
                    all_five_seeds=True,
                    test_used_for_selection=False,
                    epoch_budget=plan["epoch_budget"],
                    historical_policy=plan["historical_policy"],
                    test_sha256=base.backbone.old.digest(
                        base.source_path(plan["case"]) / "test.tsv"
                    ),
                    device="cpu",
                    automatic_extensions=False,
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


def orchestrate(output: Path, workers: int, threads: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".orchestrator.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = specifications()
        for spec in jobs:
            freeze_plan(spec, output)
        base.save_json(
            output / "execution_plan.json",
            dict(
                groups=9,
                screening_fits=360,
                workers=workers,
                threads_per_worker=threads,
                orchestrator_pid=os.getpid(),
                created_at=time.time(),
                host=platform.node(),
                device="cpu",
                group_budgets=[
                    dict(case=s["group"], model=s["model"], **s["policy"]) for s in jobs
                ],
            ),
        )
        running, failures = [], []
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
                    "scripts.training.run_matched_backbone_search",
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
                        dict(case=spec["group"], model=spec["model"], exit_code=code)
                    )
            running = remaining
            base.consolidate(output)
            if jobs or running:
                time.sleep(10)
        base.save_json(
            output / "execution_complete.json",
            dict(failures=failures, completed_at=time.time(), device="cpu"),
        )
        if failures:
            raise RuntimeError(f"{len(failures)} matched groups failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--group-only", nargs=2, metavar=("CASE", "MODEL"))
    args = parser.parse_args()
    if args.threads < 1 or args.workers * args.threads > (os.cpu_count() or 1):
        parser.error("Invalid CPU resource budget")
    specs = specifications()
    if args.prepare_only:
        for spec in specs:
            freeze_plan(spec, args.output)
    elif args.group_only:
        spec = next(
            s for s in specs if (s["group"], s["model"]) == tuple(args.group_only)
        )
        run_group(spec, args.output, args.threads)
    else:
        orchestrate(args.output, args.workers, args.threads)


if __name__ == "__main__":
    main()
