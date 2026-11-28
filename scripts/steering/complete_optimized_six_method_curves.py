#!/usr/bin/env python3
"""Complete only missing six-method BPR sweeps for old/new backbone pairs.

Reuse the audited local evaluator, selected max100 weights and frozen train
partitions. No fitting, test-driven parameter selection or report writes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.steering import refresh_optimized_report_curves as curves

OUT = curves.ROOT / "experiments/steering/optimized_backbone_comparison"
GROUPS = ("ml100k_temporal", "ml1m_temporal", "amazon_temporal")


def run_one(job: tuple[str, int]) -> None:
    torch.set_num_threads(2)
    group, seed = job
    source, meta = curves.source_for(group, "bpr", seed)
    destination = OUT / "runs" / f"{group}_bpr_s{seed}"
    destination.mkdir(parents=True, exist_ok=True)
    identity = dict(
        source={
            name: curves.old.digest(source / name)
            for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
        },
        code={
            Path(name).name: curves.old.digest(Path(name))
            for name in (__file__, *curves.MODULES)
        },
        grids=curves.six.GRIDS,
        local_reference=curves.old.digest(curves.OUT / "local_baseline_reference.tsv"),
        partitions=curves.old.digest(curves.OUT / "train_partitions.json"),
    )
    identity = json.loads(json.dumps(identity))
    completed = destination / "complete.json"
    if completed.exists():
        audit = curves.read(completed)
        if audit["identity"] != identity or audit[
            "results_sha256"
        ] != curves.old.digest(destination / "results.tsv"):
            raise ValueError("Cached item sweeps have changed inputs or computation")
        return
    started = time.monotonic()
    curves.old.save_json(
        destination / "status.json", dict(stage="context", seed=seed, group=group)
    )
    case = curves.study.Case(source)
    curves.use_frozen_train_partition(case, group)
    with torch.no_grad():
        # No gate is evaluated; its scale cannot affect these five item controls.
        case.make_context("test", 1.0)
        target = pd.read_csv(source / "test.tsv", sep="\t")
        extra = curves.item_curves(case, target, destination)
    curves.verify_baseline(extra, group, "bpr", seed)
    for key in ("group", "model", "seed", "dataset", "split"):
        extra[key] = meta[key]
    extra["epochs"], extra["checkpoint_epoch"] = 100, case.state["epoch"]
    extra["ndcg_binary_loss_pct"] = -extra.ndcg_gain_pct
    extra.to_csv(destination / "results.tsv", sep="\t", index=False)
    if any(
        curves.old.digest(source / name) != value
        for name, value in identity["source"].items()
    ):
        raise ValueError("Frozen source changed during evaluation")
    curves.old.save_json(
        completed,
        dict(
            identity=identity,
            seconds=time.monotonic() - started,
            results_sha256=curves.old.digest(destination / "results.tsv"),
            baseline_replayed=True,
            no_seen_items=True,
            no_duplicates=True,
            new_training=False,
            test_used_for_selection=False,
            system=platform.system(),
            device="cpu",
        ),
    )
    print(
        "COMPLETE",
        group,
        seed,
        round(time.monotonic() - started, 1),
        "seconds",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(GROUPS, curves.SEEDS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_one, jobs))
    rows = [
        pd.read_csv(OUT / "runs" / f"{g}_bpr_s{s}" / "results.tsv", sep="\t")
        for g, s in jobs
    ]
    pd.concat(rows, ignore_index=True).to_csv(
        OUT / "additional_item_results.tsv", sep="\t", index=False
    )
    curves.old.save_json(
        OUT / "execution_complete.json",
        dict(
            runs=len(jobs),
            failures=[],
            system=platform.system(),
            device="cpu",
            new_training=False,
        ),
    )


if __name__ == "__main__":
    main()
