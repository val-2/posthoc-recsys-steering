#!/usr/bin/env python3
"""Explain failed ARP replays without changing metrics or their tolerances.

The integer oracle and the two reduction orders are diagnostics only. They
never replace the framework values or promote a failed replay to a pass.
"""

import json
import argparse
from fractions import Fraction

import numpy as np
import pandas as pd
import torch

from scripts.analysis import analyze_residual_cohort_objectives as analysis
from scripts.common.warprec_evaluation_adapter import WarpRecRankingEvaluator
from scripts.checks.verify_warprec_grid32_migration import OUT


def diagnose_curves():
    """Check the same reduction orders at every failed full-grid ARP point."""
    rows = []
    for group, model in analysis.frozen.GROUPS:
        failure = OUT / "six_methods" / f"{group}_{model}_s42.failure.json"
        if not failure.exists():
            continue
        source, _ = analysis.frozen.source_for(group, model, 42)
        train = pd.read_csv(source / "train.tsv", sep="\t")
        target = pd.read_csv(source / "test.tsv", sep="\t")
        valid = np.sort(target.uidx.unique())
        counts = np.bincount(train.iidx)
        with np.load(
            OUT / "rankings_linux" / f"{group}_{model}_s42.npz", allow_pickle=False
        ) as archive:
            for point in json.loads(failure.read_text())["failed_comparisons"]:
                assert point["metric"] == "ARP"
                method = (
                    "profile_euclidean"
                    if point["method"] == "residual"
                    else point["method"]
                )
                key = (
                    "baseline"
                    if point["alpha"] == 0
                    else f"{method}:{point['alpha']:g}"
                )
                pop = counts[archive[key][valid, :10]]
                legacy = float(pop.astype(np.float32).mean())
                current = float(
                    (pop.sum(1).astype(np.float32) / 10).mean(dtype=np.float64)
                )
                assert legacy == point["reference"]
                np.testing.assert_allclose(
                    current, point["warprec"], rtol=1e-12, atol=1e-12
                )
                oracle = float(Fraction(int(pop.sum()), int(pop.size)))
                rows.append(
                    dict(
                        group=group,
                        model=model,
                        **point,
                        exact_integer_oracle=oracle,
                        legacy_global_float32_reproduced=True,
                        framework_userwise_reduction_reproduced=True,
                    )
                )
    pd.DataFrame(rows).to_csv(
        OUT / "curve_arp_reduction_diagnostic.tsv", sep="\t", index=False
    )
    analysis.save_json(
        OUT / "curve_arp_reduction_diagnostic.json",
        dict(
            rows=rows,
            failed_replays_remain_failed=True,
            replay_tolerances_unchanged=True,
        ),
    )
    print("ARP reduction orders verified at", len(rows), "failed full-grid points")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", action="store_true")
    if parser.parse_args().curves:
        diagnose_curves()
        return
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    verification = json.loads((OUT / "cohort_verification.json").read_text())
    rows = []
    for failed in (r for r in verification["rows"] if not r["passed"]):
        run = analysis.OUT / "runs" / failed["run"]
        meta = json.loads((run / "complete.json").read_text())["identity"]["meta"]
        source, _ = analysis.frozen.source_for(
            meta["group"], meta["model"], meta["seed"]
        )
        frames = {
            n: pd.read_csv(source / f"{n}.tsv", sep="\t")
            for n in ("train", "validation", "test")
        }
        partition = analysis.frozen.read(analysis.LEGACY / "train_partitions.json")[
            "partitions"
        ][meta["group"]]
        evaluator = WarpRecRankingEvaluator(
            frames["train"],
            frames["test"],
            validation=frames["validation"],
            partition=partition,
        )
        original = (
            pd.read_csv(run / "group_metrics.tsv", sep="\t")
            .query("cohort == 'all'")
            .set_index("policy")
        )
        valid = np.sort(frames["test"].uidx.unique())
        counts = np.bincount(frames["train"].iidx)
        with np.load(run / "rankings.npz", allow_pickle=False) as archive:
            for configuration in ("baseline", "aplt", "ndcg"):
                rec = archive[configuration][valid, :10]
                pop = counts[rec]
                old = float(
                    original.loc[
                        "aplt" if configuration == "baseline" else configuration,
                        "before_ARP" if configuration == "baseline" else "after_ARP",
                    ]
                )
                legacy = float(pop.astype(np.float32).mean())
                framework = float(
                    evaluator.evaluate(archive[configuration]).iloc[0].ARP
                )
                per_user_reduction = float(
                    (pop.sum(1).astype(np.float32) / 10).mean(dtype=np.float64)
                )
                oracle = float(Fraction(int(pop.sum()), int(pop.size)))
                assert old == legacy
                np.testing.assert_allclose(
                    framework, per_user_reduction, rtol=1e-12, atol=1e-12
                )
                rows.append(
                    dict(
                        run=failed["run"],
                        configuration=configuration,
                        historical_ARP=old,
                        framework_ARP=framework,
                        exact_integer_oracle=oracle,
                        legacy_global_float32_reproduced=True,
                        framework_userwise_reduction_reproduced=True,
                        replay_passed=bool(
                            np.isclose(old, framework, rtol=1e-7, atol=1e-10)
                        ),
                        absolute_difference=abs(old - framework),
                        historical_error_to_oracle=old - oracle,
                        framework_error_to_oracle=framework - oracle,
                    )
                )
    pd.DataFrame(rows).to_csv(
        OUT / "arp_reduction_diagnostic.tsv", sep="\t", index=False
    )
    analysis.save_json(
        OUT / "arp_reduction_diagnostic.json",
        dict(
            cases=len({r["run"] for r in rows}),
            rows=rows,
            replay_tolerances_unchanged=True,
            failed_replays_remain_failed=True,
            metric_formula_changed=False,
            explanation="Historical NumPy float32 mean over all positions vs WarpRec float32 per-user means accumulated in float64",
        ),
    )
    print(
        "ARP reduction orders verified for", len(rows), "saved ranking configurations"
    )


if __name__ == "__main__":
    main()
