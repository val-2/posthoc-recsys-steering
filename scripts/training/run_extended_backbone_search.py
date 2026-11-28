#!/usr/bin/env python3
"""Extended, validation-only BPR/LightGCN tuning; historical runs stay immutable.

The experiment freezes forty unique settings per model and split, verifies the
top three on three training seeds, then evaluates five final baseline replicas.
Completed training attempts are reusable; interrupted attempts restart from the
same RNG seed. No steering or report generation is part of this experiment.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.training import train_publication_backbones as backbone

ROOT = backbone.old.ROOT
OUT = ROOT / "experiments/steering/extended_backbone_search"
SEARCH_SEED = 20261015
TRAINING_SEEDS = (42, 123, 2026, 7, 99)
CASE_PATHS = {
    "lastfm_provided": "publication_study/transfer_sources/lastfm_official_random_validation20261006",
    "ml100k_temporal": "posthoc_discovery/movielens_100k_temporal_split20261006_seed42_paired_epochs300",
    "ml100k_random": "posthoc_discovery/movielens_100k_random_split20261006_seed42_paired",
    "ml100k_global": "publication_study/transfer_sources/movielens_100k_global_time_75_85",
    "ml1m_temporal": "posthoc_discovery/movielens_1m_temporal_split20261006_seed42_paired",
    "ml1m_random": "posthoc_discovery/movielens_1m_random_split20261006_seed42_paired",
    "amazon_temporal": "posthoc_discovery/amazon_video_games_2014_5core_temporal_split20261006_seed42_paired",
}
POLICY = {
    "version": 1,
    "search_seed": SEARCH_SEED,
    "trials": 40,
    "screening_seeds": [42],
    "finalist_seeds": [42, 123, 2026],
    "final_seeds": list(TRAINING_SEEDS),
    "finalists": 3,
    "checkpoint_metric": "validation binary nDCG@10",
    "validation_every_epochs": 5,
    "patience_epochs": 100,
    "boundary_fraction": 0.8,
    "initial_caps": {"bpr": 500, "lightgcn": 1000},
    "hard_caps": {"bpr": 2000, "lightgcn": 4000},
    "negative_sampler": "uniform",
    "bpr_batch_size": 2048,
    "lightgcn_schedule": "one exact full-batch gradient per epoch",
    "test_used_for_selection": False,
}


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(".tsv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def setting_key(setting: dict) -> tuple:
    return tuple(sorted(setting.items()))


def incumbent_settings(model: str, dataset: str) -> list[dict]:
    if model == "bpr":
        return [
            dict(dim=dim, lr=0.001, reg=0.001, negative="uniform") for dim in (64, 32)
        ]
    lr = 0.03 if dataset.startswith("movielens") else 0.01
    return [
        dict(dim=64, lr=rate, reg=0.0001, negative="uniform", layers=2)
        for rate in (lr, 0.01 if lr == 0.03 else 0.03)
    ]


def search_settings(
    model: str, case: str, dataset: str, trials: int = 40
) -> list[dict]:
    learning_rates = (
        (0.0003, 0.001, 0.003, 0.01) if model == "bpr" else (0.001, 0.003, 0.01, 0.03)
    )
    grid = [
        dict(
            dim=dim,
            lr=lr,
            reg=reg,
            negative="uniform",
            **({"layers": layers} if model == "lightgcn" else {}),
        )
        for dim, lr, reg, layers in itertools.product(
            (32, 64, 128),
            learning_rates,
            (0.00001, 0.0001, 0.001, 0.01),
            (1, 2, 3, 4) if model == "lightgcn" else (None,),
        )
    ]
    if not 2 <= trials <= len(grid):
        raise ValueError("Trial count outside the finite search space")
    selected = incumbent_settings(model, dataset)
    used = {setting_key(setting) for setting in selected}
    remaining = [setting for setting in grid if setting_key(setting) not in used]
    seed = SEARCH_SEED + int(
        hashlib.sha256(f"{case}:{model}".encode()).hexdigest()[:8], 16
    )
    rng = np.random.default_rng(seed)
    selected.extend(
        remaining[int(i)]
        for i in rng.choice(len(remaining), trials - len(selected), replace=False)
    )
    return selected


def source_path(case: str) -> Path:
    return ROOT / "experiments/steering" / CASE_PATHS[case]


def freeze_plan(case: str, model: str, output: Path) -> dict:
    source = source_path(case)
    manifest = json.loads((source / "manifest.json").read_text())
    # Only train and validation contents are accessed before model selection.
    inputs = {
        split: backbone.old.digest(source / f"{split}.tsv")
        for split in ("train", "validation")
    }
    plan = dict(
        case=case,
        model=model,
        dataset=manifest["dataset"],
        split=manifest["split"],
        source=str(source.relative_to(ROOT)),
        inputs=inputs,
        manifest_sha256=backbone.old.digest(source / "manifest.json"),
        implementation_sha256={
            Path(module.__file__).name: backbone.old.digest(Path(module.__file__))
            for module in (sys.modules[__name__], backbone, backbone.old)
        },
        min_epochs=training_floor(case, model),
        policy=POLICY,
        settings=search_settings(model, case, manifest["dataset"]),
    )
    path = output / case / model / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError(f"Frozen search plan or training inputs changed: {path}")
    save_json(path, plan)
    return plan


def training_floor(case: str, model: str) -> int:
    if model == "bpr" and case == "ml1m_temporal":
        return 150
    if model == "bpr" and case in ("ml100k_random", "ml1m_random"):
        return 100
    return 300


def extend_cap(
    cap: int, best_epoch: int, last_epoch: int, hard_cap: int
) -> tuple[int, bool]:
    boundary = last_epoch >= cap and best_epoch >= POLICY["boundary_fraction"] * cap
    return (min(2 * cap, hard_cap) if boundary else cap, boundary)


def fit_attempts(
    case: str,
    model: str,
    setting: dict,
    index: int,
    seed: int,
    group: Path,
    trainer=backbone.train,
) -> dict:
    cap = POLICY["initial_caps"][model]
    hard_cap = POLICY["hard_caps"][model]
    hp = dict(
        setting,
        patience=POLICY["patience_epochs"],
        min_epochs=training_floor(case, model),
    )
    attempts = []
    while True:
        path, value = trainer(
            source_path(case),
            model,
            hp,
            index,
            seed,
            cap,
            output_root=group / "attempts" / f"cap{cap}",
        )
        selection = json.loads((path / "training_selection.json").read_text())
        history = pd.read_csv(path / "training.tsv", sep="\t")
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid binary validation nDCG")
        best_epoch, last_epoch = int(selection["epoch"]), int(history.epoch.iloc[-1])
        next_cap, boundary = extend_cap(cap, best_epoch, last_epoch, hard_cap)
        attempts.append(
            dict(
                cap=cap,
                best_epoch=best_epoch,
                last_epoch=last_epoch,
                validation_ndcg=float(value),
                seconds=selection["seconds"],
                path=str(path),
            )
        )
        if not boundary or next_cap == cap:
            break
        cap = next_cap
    return dict(
        index=index,
        seed=seed,
        **setting,
        validation_ndcg=float(value),
        best_epoch=best_epoch,
        last_epoch=last_epoch,
        max_epochs=cap,
        cap_censored=bool(boundary),
        seconds=sum(a["seconds"] for a in attempts),
        path=str(path),
        attempts=len(attempts),
    )


def shortlist(rows: list[dict], count: int = 3) -> list[int]:
    if len({row["index"] for row in rows}) != len(rows):
        raise ValueError("Duplicate screened configuration")
    return [
        row["index"]
        for row in sorted(
            rows, key=lambda row: (-row["validation_ndcg"], row["index"])
        )[:count]
    ]


def select_finalist(
    rows: list[dict], indices: list[int], seeds=(42, 123, 2026)
) -> tuple[int, list[dict]]:
    summary = []
    for index in indices:
        matched = [row for row in rows if row["index"] == index]
        if len(matched) != len(seeds) or {row["seed"] for row in matched} != set(seeds):
            raise ValueError(
                "Finalist selection requires exactly the prespecified seeds"
            )
        if any(row["cap_censored"] for row in matched):
            raise ValueError("A finalist is still improving at the hard training cap")
        values = np.array([row["validation_ndcg"] for row in matched])
        summary.append(
            dict(
                index=index,
                mean_validation_ndcg=float(values.mean()),
                sd_validation_ndcg=float(values.std(ddof=1)),
                seeds=len(matched),
            )
        )
    winner = min(summary, key=lambda row: (-row["mean_validation_ndcg"], row["index"]))
    return int(winner["index"]), summary


def evaluate_final(plan: dict, rows: list[dict]) -> list[dict]:
    if len(rows) != 5 or {row["seed"] for row in rows} != set(TRAINING_SEEDS):
        raise ValueError(
            "All five final training seeds are required before test access"
        )
    if any(row["cap_censored"] for row in rows):
        raise ValueError("Final baseline has unresolved convergence")
    source = ROOT / plan["source"]
    _, train, seen = backbone.old.load_train(source)
    validation = pd.read_csv(source / "validation.tsv", sep="\t")
    test = pd.read_csv(source / "test.tsv", sep="\t")
    validation_seen = backbone.sparse.csr_matrix(
        (
            np.ones(len(validation), dtype=np.float32),
            (validation.uidx, validation.iidx),
        ),
        shape=seen.shape,
    )
    admissible_mask = (seen + validation_seen).tocsr()
    if np.any(np.asarray(admissible_mask[test.uidx, test.iidx]).ravel() > 0):
        raise ValueError("Test interaction overlaps train or validation")
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel())
    head, tail = backbone.old.original.compute_head_tail(counts, 0.8)
    results = []
    for row in rows:
        state = torch.load(
            Path(row["path"]) / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        with torch.no_grad():
            rankings = backbone.old.ranks(
                state["users"], state["items"], admissible_mask
            )
        if np.any(np.diff(np.sort(rankings.numpy(), axis=1), axis=1) == 0):
            raise ValueError("Duplicate items in baseline recommendations")
        for k in (10, 20):
            context = backbone.old.sparse_eval_context(test, *seen.shape, top_k=k)
            metrics = backbone.old.corrected_metrics_sparse(
                rankings[context["valid"], :k], context, counts, head, tail, *seen.shape
            )
            # Missing group rates are undefined, not a reason to hide a valid run.
            metrics = {
                key: (float(value) if np.isfinite(value) else None)
                for key, value in metrics.items()
            }
            results.append(
                dict(
                    case=plan["case"],
                    dataset=plan["dataset"],
                    split=plan["split"],
                    model=plan["model"],
                    seed=row["seed"],
                    top_k=k,
                    n_users=len(context["valid"]),
                    **metrics,
                    validation_ndcg=row["validation_ndcg"],
                    selected_epoch=row["best_epoch"],
                    checkpoint_sha256=backbone.old.digest(
                        Path(row["path"]) / "checkpoint.pt"
                    ),
                )
            )
    return results


def run_group(case: str, model: str, output: Path, threads: int = 2) -> None:
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    group = output / case / model
    group.mkdir(parents=True, exist_ok=True)
    with (group / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = freeze_plan(case, model, output)
        if (group / "complete.json").exists():
            print("REUSING COMPLETED GROUP", case, model, flush=True)
            return
        start = time.time()
        status = dict(case=case, model=model, pid=os.getpid(), started_at=start)
        try:
            screened = []
            for index, setting in enumerate(plan["settings"]):
                save_json(
                    group / "status.json",
                    dict(
                        status,
                        stage="screening",
                        completed_trials=len(screened),
                        total_trials=len(plan["settings"]),
                        index=index,
                    ),
                )
                screened.append(fit_attempts(case, model, setting, index, 42, group))
                save_rows(group / "screening.tsv", screened)
            if any(row["cap_censored"] for row in screened):
                raise ValueError(
                    "Screening remains censored at the hard training cap; test stays unopened"
                )
            indices = shortlist(screened)
            save_json(
                group / "shortlist.json",
                dict(
                    indices=indices,
                    selection="seed42 validation nDCG@10",
                    test_used=False,
                ),
            )
            finalists = [row for row in screened if row["index"] in indices]
            for index in indices:
                for seed in (123, 2026):
                    save_json(
                        group / "status.json",
                        dict(
                            status,
                            stage="finalists",
                            index=index,
                            seed=seed,
                            completed_trials=40,
                            total_trials=40,
                        ),
                    )
                    finalists.append(
                        fit_attempts(
                            case, model, plan["settings"][index], index, seed, group
                        )
                    )
                    save_rows(group / "finalists.tsv", finalists)
            winner, summary = select_finalist(finalists, indices)
            save_rows(group / "finalist_summary.tsv", summary)
            chosen = dict(
                index=winner,
                hyperparameters=plan["settings"][winner],
                criterion="mean validation binary nDCG@10 on seeds42,123,2026",
                selection_seeds=[42, 123, 2026],
                test_used=False,
            )
            save_json(group / "selection.json", chosen)
            final = [row for row in finalists if row["index"] == winner]
            for seed in (7, 99):
                save_json(
                    group / "status.json",
                    dict(
                        status,
                        stage="final_replicas",
                        index=winner,
                        seed=seed,
                        completed_trials=40,
                        total_trials=40,
                    ),
                )
                final.append(
                    fit_attempts(
                        case, model, plan["settings"][winner], winner, seed, group
                    )
                )
            save_rows(group / "final_training.tsv", final)
            freeze_plan(case, model, output)
            save_json(
                group / "status.json",
                dict(
                    status,
                    stage="test_evaluation",
                    completed_trials=40,
                    total_trials=40,
                ),
            )
            results = evaluate_final(plan, final)
            save_rows(group / "test_baselines.tsv", results)
            test_hash = backbone.old.digest(source_path(case) / "test.tsv")
            save_json(
                group / "complete.json",
                dict(
                    selection=chosen,
                    results=results,
                    test_sha256=test_hash,
                    seconds=time.time() - start,
                    test_used_for_selection=False,
                    all_five_seeds=True,
                    censored_screening_indices=[
                        r["index"] for r in screened if r["cap_censored"]
                    ],
                ),
            )
            save_json(
                group / "status.json",
                dict(status, stage="complete", completed_trials=40, total_trials=40),
            )
        except Exception as error:
            save_json(
                group / "status.json",
                dict(status, stage="failed", error=f"{type(error).__name__}: {error}"),
            )
            raise


def consolidate(output: Path) -> dict:
    results, states = [], []
    for case in CASE_PATHS:
        for model in ("bpr", "lightgcn"):
            group = output / case / model
            if (group / "status.json").exists():
                states.append(json.loads((group / "status.json").read_text()))
            elif (group / "plan.json").exists():
                states.append(
                    dict(
                        case=case,
                        model=model,
                        stage="pending",
                        completed_trials=0,
                        total_trials=40,
                    )
                )
            if (group / "complete.json").exists():
                results.extend(
                    json.loads((group / "complete.json").read_text())["results"]
                )
    save_rows(output / "test_baselines.tsv", results)
    summary = []
    for case, model, k in sorted(
        {(r["case"], r["model"], r["top_k"]) for r in results}
    ):
        rows = [
            r
            for r in results
            if (r["case"], r["model"], r["top_k"]) == (case, model, k)
        ]
        values = np.array([r["nDCG_binary"] for r in rows])
        summary.append(
            dict(
                case=case,
                dataset=rows[0]["dataset"],
                split=rows[0]["split"],
                model=model,
                top_k=k,
                seeds=len(rows),
                mean_nDCG_binary=float(values.mean()),
                sd_nDCG_binary=float(values.std(ddof=1)),
            )
        )
    save_rows(output / "baseline_summary.tsv", summary)
    execution_path = output / "execution_plan.json"
    execution = (
        json.loads(execution_path.read_text()) if execution_path.exists() else {}
    )
    progress = dict(
        updated_at=time.time(),
        orchestrator_pid=execution.get("orchestrator_pid"),
        groups=states,
        total_groups=len(states),
        completed_groups=sum(s["stage"] == "complete" for s in states),
        failed_groups=sum(s["stage"] == "failed" for s in states),
    )
    save_json(output / "progress.json", progress)
    return progress


def orchestrate(
    cases: list[str], models: list[str], output: Path, workers: int, threads: int
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".orchestrator.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for case, model in itertools.product(cases, models):
            freeze_plan(case, model, output)
        jobs = list(itertools.product(cases, models))
        save_json(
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
            ),
        )
        running, failures = [], []
        while jobs or running:
            while jobs and len(running) < workers:
                case, model = jobs.pop(0)
                if (output / case / model / "complete.json").exists():
                    continue
                log = (output / case / model / "worker.log").open("a")
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.training.run_extended_backbone_search",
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
                log.close()
                running.append((case, model, process))
            remaining = []
            for case, model, process in running:
                code = process.poll()
                if code is None:
                    remaining.append((case, model, process))
                elif code:
                    failures.append(dict(case=case, model=model, exit_code=code))
            running = remaining
            consolidate(output)
            if jobs or running:
                time.sleep(10)
        save_json(
            output / "execution_complete.json",
            dict(failures=failures, completed_at=time.time()),
        )
        if failures:
            raise RuntimeError(
                f"{len(failures)} groups failed; inspect progress.json and worker logs"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", nargs="+", choices=tuple(CASE_PATHS), default=list(CASE_PATHS)
    )
    parser.add_argument(
        "--models", nargs="+", choices=("bpr", "lightgcn"), default=["bpr", "lightgcn"]
    )
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--group-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(consolidate(args.output), indent=2))
    elif args.prepare_only:
        for case, model in itertools.product(args.cases, args.models):
            freeze_plan(case, model, args.output)
        print(
            f"Frozen {len(args.cases) * len(args.models)} search plans; no training/test access."
        )
    elif args.group_only:
        if len(args.cases) != 1 or len(args.models) != 1:
            parser.error("--group-only requires exactly one case and model")
        run_group(args.cases[0], args.models[0], args.output, args.threads)
    else:
        orchestrate(args.cases, args.models, args.output, args.workers, args.threads)


if __name__ == "__main__":
    main()
