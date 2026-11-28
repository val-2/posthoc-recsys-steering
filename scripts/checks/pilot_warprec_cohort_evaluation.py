#!/usr/bin/env python3
"""Validate the shared evaluator on frozen cohort rankings, without selection.

This first migration pilot compares WarpRec with the saved absolute metrics,
keeping the Linux popularity partition and both validation-selected alphas.
All outputs go to a separate framework directory; source artifacts are hashed.
"""

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from scripts import script_path
from scripts.common.warprec_evaluation_adapter import (
    METRICS,
    ROOT,
    WarpRecRankingEvaluator,
)

RUN = (
    ROOT
    / "experiments/steering/residual_cohort_objectives/runs/ml100k_temporal_bpr_s42"
)
OUT = ROOT / "experiments/framework/warprec_cohort_pilot/ml100k_temporal_bpr_s42"
PARTITIONS = (
    ROOT / "experiments/steering/grid32_report_curves_linux/train_partitions.json"
)
FINAL = (
    ROOT
    / "experiments/steering/grid32_backbone_search/ml100k_temporal/bpr/final_training.tsv"
)
RTOL, ATOL = 1e-7, 1e-10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    complete = json.loads((RUN / "complete.json").read_text())
    selected = pd.read_csv(FINAL, sep="\t").query("seed == 42").iloc[0]
    source = ROOT / "experiments" / selected.path.split("/experiments/", 1)[1]
    protected = {
        source / name: sha for name, sha in complete["identity"]["source"].items()
    }
    protected.update({RUN / name: sha for name, sha in complete["outputs"].items()})
    for path, expected in protected.items():
        if digest(path) != expected:
            raise RuntimeError(f"Frozen source hash differs: {path}")
    for path in (
        RUN / "complete.json",
        PARTITIONS,
        FINAL,
    ):
        protected[path] = digest(path)
    partition = json.loads(PARTITIONS.read_text())["partitions"]["ml100k_temporal"]
    assert partition["train_sha256"] == digest(source / "train.tsv")
    selection = json.loads((RUN / "selection.json").read_text())
    assert selection["test_used"] is False and complete["selection_frozen_before_test"]
    frames = {
        name: pd.read_csv(source / f"{name}.tsv", sep="\t")
        for name in ("train", "validation", "test")
    }
    profiles = pd.read_csv(RUN / "user_profiles.tsv", sep="\t")
    reference = pd.read_csv(RUN / "group_metrics.tsv", sep="\t")
    OUT.mkdir(parents=True, exist_ok=True)
    tables = []
    adapter = WarpRecRankingEvaluator(
        frames["train"],
        frames["test"],
        validation=frames["validation"],
        cohorts=profiles,
        partition=partition,
        cutoffs=(10,),
    )
    with np.load(RUN / "rankings.npz", allow_pickle=False) as rankings:
        for name in ("baseline", "aplt", "ndcg"):
            result = adapter.evaluate(rankings[name])
            result.insert(0, "configuration", name)
            result.insert(
                1,
                "alpha",
                0.0 if name == "baseline" else selection["policies"][name]["alpha"],
            )
            tables.append(result)
    metrics = pd.concat(tables, ignore_index=True)
    comparisons = []
    for row in reference.to_dict("records"):
        for stage, configuration in (("before", "baseline"), ("after", row["policy"])):
            actual = metrics[
                (metrics.configuration == configuration)
                & (metrics.cohort == row["cohort"])
                & (metrics.top_k == row["top_k"])
            ]
            assert len(actual) == 1
            actual = actual.iloc[0]
            assert actual.n_users == row["n_users"]
            for metric in METRICS:
                expected, found = row[f"{stage}_{metric}"], actual[metric]
                comparisons.append(
                    dict(
                        policy=row["policy"],
                        stage=stage,
                        cohort=row["cohort"],
                        metric=metric,
                        reference=expected,
                        warprec=found,
                        absolute_error=abs(expected - found),
                        passed=bool(
                            np.isclose(
                                found, expected, rtol=RTOL, atol=ATOL, equal_nan=True
                            )
                        ),
                    )
                )
    comparison = pd.DataFrame(comparisons)
    unchanged = all(digest(path) == sha for path, sha in protected.items())
    metrics.to_csv(OUT / "metrics.tsv", sep="\t", index=False)
    comparison.to_csv(OUT / "comparison.tsv", sep="\t", index=False)
    verification = dict(
        passed=bool(comparison.passed.all()) and unchanged,
        runtime=adapter.runtime,
        source=str(source.relative_to(ROOT)),
        run=str(RUN.relative_to(ROOT)),
        alphas={
            name: selection["policies"][name]["alpha"] for name in ("aplt", "ndcg")
        },
        users=adapter.shape[0],
        items=adapter.shape[1],
        configurations=3,
        scopes=4,
        top_k=10,
        exact_imported_ranking=True,
        comparisons=len(comparison),
        distinct_metric_values=len(metrics) * len(METRICS),
        tolerances=dict(rtol=RTOL, atol=ATOL),
        failed_comparisons=int((~comparison.passed).sum()),
        max_absolute_error_by_metric=comparison.groupby("metric")
        .absolute_error.max()
        .to_dict(),
        popularity="Frozen Linux partition; full training population for every cohort",
        new_training=False,
        new_sweep=False,
        new_selection=False,
        sources_unchanged=unchanged,
        protected_sha256={
            str(path.relative_to(ROOT)): sha for path, sha in protected.items()
        },
        implementation_sha256={
            name: digest(script_path(name))
            for name in (
                "warprec_evaluation_adapter.py",
                "pilot_warprec_cohort_evaluation.py",
            )
        },
        output_sha256={
            name: digest(OUT / name) for name in ("metrics.tsv", "comparison.tsv")
        },
    )
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    if not verification["passed"]:
        raise AssertionError(
            f"Pilot failed: {verification['failed_comparisons']} mismatches; sources unchanged={unchanged}"
        )
    print(
        json.dumps(
            {
                key: verification[key]
                for key in (
                    "passed",
                    "comparisons",
                    "distinct_metric_values",
                    "sources_unchanged",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
