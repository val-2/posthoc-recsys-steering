#!/usr/bin/env python3
"""Local CPU-only six-method/temperature evaluation at matched training budgets.

Reuse frozen transforms, grids and metrics; never train or select on test. Keep
the valid cap100 BPR comparisons as audited materialized data before cleanup.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.steering import refresh_optimized_report_curves as previous

ROOT, SEEDS = previous.ROOT, previous.SEEDS
old, study, six = previous.old, previous.study, previous.six
variants, temperature, light = previous.variants, previous.temperature, previous.light
read = previous.read
BASELINES = ROOT / "experiments/steering/matched_backbone_search"
OUT = ROOT / "experiments/steering/matched_report_curves"
GROUPS = (*previous.GROUPS, ("ml100k_random", "bpr"))
RETAINED = OUT / "retained_max100"
MODULES = (__file__, *previous.MODULES)


def baseline_root(group):
    return previous.BASELINES if group == "ml100k_random" else BASELINES


def source_for(group, model, seed):
    directory = baseline_root(group) / group / model
    plan, selection, complete = (
        read(directory / name)
        for name in ("plan.json", "selection.json", "complete.json")
    )
    cap = (
        100
        if group == "ml100k_random"
        else 150
        if (group, model) == ("ml1m_temporal", "bpr")
        else 300
    )
    final = pd.read_csv(directory / "final_training.tsv", sep="\t")
    if (
        not complete["all_five_seeds"]
        or selection["test_used"]
        or len(final) != 5
        or set(final.seed) != set(SEEDS)
        or selection["epoch_budget"] != cap
        or not final.max_epochs.eq(cap).all()
        or not final.best_epoch.between(1, cap).all()
    ):
        raise ValueError("Incomplete or mismatched backbone budget")
    if cap != 100 and plan["historical_policy"]["epoch_budget"] != cap:
        raise ValueError("Historical epoch budget differs")
    row = final[final.seed.eq(seed)].iloc[0]
    path = ROOT / "experiments" / row.path.split("/experiments/", 1)[1]
    expected = next(
        r for r in complete["results"] if r["seed"] == seed and r["top_k"] == 10
    )
    if old.digest(path / "checkpoint.pt") != expected["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint hash differs")
    hp = read(path / "hyperparameters.json")
    if hp["max_epochs"] != cap or any(
        hp[k] != v for k, v in selection["hyperparameters"].items()
    ):
        raise ValueError("Checkpoint hyperparameters differ")
    return path, dict(
        group=group,
        model=model,
        seed=seed,
        dataset=plan["dataset"],
        split=plan["split"],
        epoch_budget=cap,
        hyperparameters=selection["hyperparameters"],
    )


def use_frozen_train_partition(case, group):
    metadata = read(OUT / "train_partitions.json")
    partition = metadata["partitions"][group]
    if metadata["test_used"] or partition["train_sha256"] != old.digest(
        case.path / "train.tsv"
    ):
        raise ValueError("Partition is not frozen from the same train")
    head, tail = (
        torch.tensor(partition[key], dtype=torch.long) for key in ("head", "tail")
    )
    order = torch.cat((head, tail))
    if not torch.equal(order.sort().values, torch.arange(len(case.counts))):
        raise ValueError("Invalid head/tail partition")
    counts = case.counts[order]
    threshold = case.counts.sum() * metadata["pop_ratio"]
    if (
        (counts[1:] > counts[:-1]).any()
        or case.counts[head].sum() <= threshold
        or case.counts[head[:-1]].sum() > threshold
    ):
        raise ValueError("Partition violates cumulative popularity rule")
    case.head, case.tail = head, tail


def verify_baseline(frame, group, model, seed):
    reference = pd.read_csv(OUT / "local_baseline_reference.tsv", sep="\t")
    reference = reference[
        reference.group.eq(group) & reference.model.eq(model) & reference.seed.eq(seed)
    ]
    for cutoff in (10, 20):
        before = reference[reference.top_k.eq(cutoff)].iloc[0]
        after = frame[frame.method.eq("baseline") & frame.top_k.eq(cutoff)].iloc[0]
        for metric in old.RELATIVE:
            if not np.isclose(
                before[metric], after[metric], rtol=1e-7, atol=1e-10, equal_nan=True
            ):
                raise ValueError(
                    f"Independent baseline differs: {group}/{model}/{seed}/{cutoff}/{metric}"
                )


def configs(group):
    methods = ("residual",) if group == "ml100k_random" else temperature.METHODS
    result = {"baseline": dict(method="baseline", alpha=0.0)}
    for method, alpha in itertools.product(methods, study.ALPHAS):
        result[f"{method}:{alpha:g}"] = dict(method=method, alpha=alpha)
    return result


def run_one(job):
    torch.set_num_threads(2)
    group, model, seed = job
    path, meta = source_for(*job)
    destination = OUT / "runs" / f"{group}_{model}_s{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    item_grid = group == "ml100k_random" or (
        model == "lightgcn" and meta["split"] == "temporal"
    )
    identity = dict(
        meta=meta,
        source={
            name: old.digest(path / name)
            for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
        },
        code={Path(name).name: old.digest(Path(name)) for name in MODULES},
        train_partitions_sha256=old.digest(OUT / "train_partitions.json"),
        local_baseline_sha256=old.digest(OUT / "local_baseline_reference.tsv"),
        configs=configs(group),
        item_grids=six.GRIDS if item_grid else {},
    )
    identity = json.loads(json.dumps(identity))
    completed = destination / "complete.json"
    if completed.exists():
        audit = read(completed)
        if audit["identity"] != identity or audit["results_sha256"] != old.digest(
            destination / "results.tsv"
        ):
            raise ValueError("Cached curve identity differs")
        return
    started = time.monotonic()
    old.save_json(
        destination / "status.json", dict(stage="context", pid=os.getpid(), meta=meta)
    )
    case = temperature.TemperatureCase(path)
    use_frozen_train_partition(case, group)
    with torch.no_grad():
        # Gate kappa is irrelevant to these methods, but keep its original validation path.
        kappa = case.make_context("validation")
        case.make_context("test", kappa)
        independent = old.ranks(case.users, case.items, case.ctx["seen"]).numpy()
        ranks, moves, times = study.recommend(
            case, identity["configs"], destination, "test"
        )
    previous.check_rankings(case, ranks)
    if not np.array_equal(independent, ranks["baseline"]):
        raise ValueError("Independent baseline top20 ranking differs")
    target = pd.read_csv(path / "test.tsv", sep="\t")
    frame, _ = study.evaluate_rankings(
        case, ranks, target, identity["configs"], moves, times
    )
    verify_baseline(frame, group, model, seed)
    methods = ("residual",) if group == "ml100k_random" else temperature.METHODS
    frame = previous.with_zero_points(frame, methods)
    np.savez_compressed(
        destination / "baseline_recommendations.npz", baseline=independent
    )
    del ranks, moves
    parts = [] if group == "ml100k_random" else [frame.assign(family="temperature")]
    if item_grid:
        with torch.no_grad():
            items = previous.item_curves(case, target, destination)
        verify_baseline(items, group, model, seed)
        residual = frame[frame.method.isin(("baseline", "residual"))]
        parts.append(
            pd.concat(
                [residual, items[~items.method.eq("baseline")]], ignore_index=True
            ).assign(family="six_methods")
        )
    frame = pd.concat(parts, ignore_index=True)
    for key, value in meta.items():
        if key != "hyperparameters":
            frame[key] = value
    frame["epochs"] = meta["epoch_budget"]
    frame["checkpoint_epoch"] = case.state["epoch"]
    frame["ndcg_binary_loss_pct"] = -frame.ndcg_gain_pct
    frame.to_csv(destination / "results.tsv", sep="\t", index=False)
    if any(
        old.digest(path / name) != value for name, value in identity["source"].items()
    ):
        raise ValueError("Backbone inputs mutated")
    old.save_json(
        completed,
        dict(
            identity=identity,
            seconds=time.monotonic() - started,
            results_sha256=old.digest(destination / "results.tsv"),
            execution_environment=dict(
                system=platform.system(),
                machine=platform.machine(),
                torch=torch.__version__,
                device="cpu",
            ),
            baseline_replayed=True,
            no_seen_items=True,
            no_duplicates=True,
            inputs_unchanged=True,
            new_training=False,
            test_used_for_steering_parameter_selection=False,
        ),
    )
    old.save_json(destination / "status.json", dict(stage="complete", meta=meta))
    print(
        "COMPLETE", destination.name, round(time.monotonic() - started, 1), flush=True
    )


def retain_valid_max100():
    if (RETAINED / "materialization.json").exists():
        manifest = read(RETAINED / "materialization.json")
        for name, digest in manifest["files"].items():
            if old.digest(RETAINED / name) != digest:
                raise ValueError("Retained max100 materialization changed")
        return
    from scripts.steering import complete_optimized_six_method_curves as additional

    data, _ = previous.load_bundle()
    extra = pd.read_csv(additional.OUT / "additional_item_results.tsv", sep="\t")
    frames = []
    for group in additional.GROUPS:
        base = data[
            data.group.eq(group)
            & data.model.eq("bpr")
            & data.method.isin(("baseline", "residual"))
        ]
        items = extra[extra.group.eq(group) & ~extra.method.eq("baseline")]
        frames.append(
            pd.concat([base, items], ignore_index=True).assign(family="six_methods")
        )
        for seed in SEEDS:
            name = f"{group}_bpr_s{seed}"
            for origin, label in (
                (previous.OUT, "residual"),
                (additional.OUT, "items"),
            ):
                source = origin / "runs" / name
                check = read(source / "complete.json")
                if check["results_sha256"] != old.digest(source / "results.tsv"):
                    raise ValueError("Unverified retained item/residual results")
                target = RETAINED / "runs" / name
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(
                    source / "complete.json", target / f"{label}_complete.json"
                )
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(RETAINED / "all_results.tsv", sep="\t", index=False)
    for name in (
        "local_baseline_reference.tsv",
        "local_baseline_replay.json",
        "train_partitions.json",
    ):
        shutil.copy2(previous.OUT / name, RETAINED / name)
    files = {
        str(p.relative_to(RETAINED)): old.digest(p)
        for p in RETAINED.rglob("*")
        if p.is_file()
    }
    old.save_json(
        RETAINED / "materialization.json",
        dict(
            files=files,
            groups=list(additional.GROUPS),
            reason="Preserve genuine cap100 BPR six-method pairs before deleting superseded curve bundle",
            source_sha256=old.digest(previous.OUT / "all_results.tsv"),
            new_training=False,
        ),
    )


def load_bundle():
    manifest = read(OUT / "complete.json")
    replay = read(OUT / "local_baseline_replay.json")
    if manifest["runs"] != 50 or replay["checked"] != 50 or manifest["new_training"]:
        raise ValueError("Expected 50 independently replayed local evaluations")
    if replay["reference_sha256"] != old.digest(OUT / "local_baseline_reference.tsv"):
        raise ValueError("Baseline reference changed")
    if manifest["results_sha256"] != old.digest(OUT / "all_results.tsv"):
        raise ValueError("Curve results changed")
    for group, model in GROUPS:
        for seed in SEEDS:
            directory = OUT / "runs" / f"{group}_{model}_s{seed}"
            audit = read(directory / "complete.json")
            if (
                not all(
                    audit[k]
                    for k in (
                        "baseline_replayed",
                        "inputs_unchanged",
                        "no_seen_items",
                        "no_duplicates",
                    )
                )
                or audit["new_training"]
                or audit["test_used_for_steering_parameter_selection"]
                or audit["execution_environment"]["system"] != "Darwin"
                or audit["execution_environment"]["device"] != "cpu"
                or audit["results_sha256"] != old.digest(directory / "results.tsv")
            ):
                raise ValueError("Invalid local curve audit")
            path, meta = source_for(group, model, seed)
            if audit["identity"]["meta"] != meta or any(
                old.digest(path / n) != v
                for n, v in audit["identity"]["source"].items()
            ):
                raise ValueError("Curve inputs changed")
    retain_valid_max100()
    data = pd.concat(
        [
            pd.read_csv(OUT / "all_results.tsv", sep="\t"),
            pd.read_csv(RETAINED / "all_results.tsv", sep="\t"),
        ],
        ignore_index=True,
    )
    if data.duplicated(
        ["group", "model", "seed", "family", "method", "alpha", "top_k"]
    ).any():
        raise ValueError("Duplicate matched curve point")
    return data, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    retain_valid_max100()
    shutil.copy2(
        BASELINES / "local_export/train_partitions.json", OUT / "train_partitions.json"
    )
    from scripts.checks import verify_local_report_baselines as replay

    if not (OUT / "local_baseline_replay.json").exists():
        replay.main(sys.modules[__name__])
    if args.prepare_only:
        return
    jobs = [(g, m, s) for g, m in GROUPS for s in SEEDS]
    old.save_json(
        OUT / "execution_plan.json",
        dict(
            jobs=jobs,
            workers=args.workers,
            threads=2,
            pid=os.getpid(),
            system=platform.system(),
            machine=platform.machine(),
            device="cpu",
            new_training=False,
        ),
    )
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_one, jobs))
    data = pd.concat(
        [
            pd.read_csv(OUT / "runs" / f"{g}_{m}_s{s}" / "results.tsv", sep="\t")
            for g, m, s in jobs
        ],
        ignore_index=True,
    )
    data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
    old.save_json(
        OUT / "complete.json",
        dict(
            runs=50,
            results_sha256=old.digest(OUT / "all_results.tsv"),
            new_training=False,
            completed_at=time.time(),
            device="cpu",
            system=platform.system(),
        ),
    )
    load_bundle()


if __name__ == "__main__":
    main()
