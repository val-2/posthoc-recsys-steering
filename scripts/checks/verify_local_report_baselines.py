#!/usr/bin/env python3
"""Freeze independent local baseline metrics before recomputing steering curves.

Reuse the original evaluator and selected weights, with no optimization. Enforce
the original top-10 results and nDCG at both cutoffs; retain every cross-platform
top-20 beyond-accuracy difference explicitly rather than changing HPO artifacts.
"""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.steering import refresh_optimized_report_curves as curves


def main(curves=curves):
    torch.set_num_threads(getattr(curves, "THREADS", 2))
    frames, differences, inputs = [], [], []
    for group, model in curves.GROUPS:
        root = (
            curves.baseline_root(group)
            if hasattr(curves, "baseline_root")
            else curves.BASELINES
        )
        official = pd.read_csv(root / group / model / "test_baselines.tsv", sep="\t")
        for seed in curves.SEEDS:
            path, _ = curves.source_for(group, model, seed)
            _, _, train = curves.old.load_train(path)
            val = pd.read_csv(path / "validation.tsv", sep="\t")
            seen = train + sparse.csr_matrix(
                (np.ones(len(val), dtype=np.float32), (val.uidx, val.iidx)),
                shape=train.shape,
            )
            case = SimpleNamespace(
                path=path,
                shape=train.shape,
                counts=torch.from_numpy(np.asarray(train.sum(0)).ravel()).float(),
            )
            curves.use_frozen_train_partition(case, group)
            state = torch.load(
                path / "checkpoint.pt", map_location="cpu", weights_only=False
            )
            ranks = curves.old.ranks(state["users"], state["items"], seen).numpy()
            zero = {"baseline": np.zeros(len(ranks))}
            frame, _ = curves.study.evaluate_rankings(
                case,
                {"baseline": ranks},
                pd.read_csv(path / "test.tsv", sep="\t"),
                {"baseline": dict(method="baseline", alpha=0.0)},
                zero,
                {"baseline": 0.0},
            )
            for _, row in frame.iterrows():
                previous = official[
                    official.seed.eq(seed) & official.top_k.eq(row.top_k)
                ].iloc[0]
                for metric in curves.old.RELATIVE:
                    if not np.isclose(
                        previous[metric],
                        row[metric],
                        rtol=1e-7,
                        atol=1e-10,
                        equal_nan=True,
                    ):
                        difference = dict(
                            group=group,
                            model=model,
                            seed=seed,
                            top_k=int(row.top_k),
                            metric=metric,
                            original=float(previous[metric]),
                            local=float(row[metric]),
                        )
                        differences.append(difference)
                        if row.top_k == 10 or metric == "nDCG_binary":
                            raise ValueError(
                                f"Required baseline replay failed: {difference}"
                            )
            for key, value in dict(group=group, model=model, seed=seed).items():
                frame[key] = value
            frames.append(frame)
            inputs.append(
                dict(
                    group=group,
                    model=model,
                    seed=seed,
                    hashes={
                        name: curves.old.digest(path / name)
                        for name in (
                            "checkpoint.pt",
                            "train.tsv",
                            "validation.tsv",
                            "test.tsv",
                        )
                    },
                )
            )
            print("LOCAL BASELINE", group, model, seed, flush=True)
    target = curves.OUT / "local_baseline_reference.tsv"
    pd.concat(frames, ignore_index=True).to_csv(target, sep="\t", index=False)
    curves.old.save_json(
        curves.OUT / "local_baseline_replay.json",
        dict(
            checked=len(inputs),
            top10_original_six_metrics_replayed=True,
            both_cutoffs_original_ndcg_replayed=True,
            top20_beyond_accuracy_differences=differences,
            reference_sha256=curves.old.digest(target),
            inputs=inputs,
            new_training=False,
            device="cpu",
            runtime=getattr(curves, "RUNTIME", None),
        ),
    )
    print(
        f"Verified all {len(inputs)} top-10 baselines and nDCG at both cutoffs.",
        flush=True,
    )


if __name__ == "__main__":
    main()
