#!/usr/bin/env python3
"""Validate the new float64 reference independently of historical reductions.

The oracles below use integer/Fraction counts and math.log2/fsum. They are
verification code only, never the production evaluator or an alpha selector.
Historical comparisons are recorded separately and may remain failed.
"""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.common.warprec_evaluation_adapter import (
    METRICS,
    ROOT,
    WarpRecRankingEvaluator,
)

CONTRACT = ROOT / "config/warprec/evaluation_contract.json"
OUT = ROOT / "experiments/framework/warprec_contract_review/numerical_reference_v1"
CASES = (
    "ml100k_temporal_bpr_s42",
    "ml1m_temporal_lightgcn_s123",
    "ml1m_temporal_lightgcn_s2026",
    "ml1m_temporal_lightgcn_s42",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_metrics(train, target, rankings, partition, k):
    """Independent binary-ranking oracles; no WarpRec or legacy metric calls."""
    counts = np.bincount(train.iidx)
    n_items = len(counts)
    tail = set(partition["tail"])
    head = set(partition["head"])
    discounts = [1 / math.log2(j + 2) for j in range(k)]
    exposure = [0] * n_items
    ndcg, aplt, arp, users = [], [], [], []
    head_gt = tail_gt = head_hits = tail_hits = 0
    for user, frame in target.groupby("uidx", sort=True):
        ground = set(frame.iidx)
        listed = [int(item) for item in rankings[user, :k] if item >= 0]
        ideal = math.fsum(discounts[: min(k, len(ground))])
        score = (
            math.fsum(discounts[j] for j, item in enumerate(listed) if item in ground)
            / ideal
        )
        ndcg.append(score)
        users.append(dict(user_index=int(user), nDCG_binary=score))
        if listed:
            aplt.append(Fraction(sum(item in tail for item in listed), len(listed)))
            arp.append(Fraction(sum(int(counts[item]) for item in listed), len(listed)))
        for item in listed:
            exposure[item] += 1
            if item in ground:
                head_hits += int(item in head)
                tail_hits += int(item in tail)
        head_gt += len(ground & head)
        tail_gt += len(ground & tail)
    total = sum(exposure)
    ordered = sorted(exposure)
    gini = (
        float(
            Fraction(
                sum((2 * (j + 1) - n_items - 1) * n for j, n in enumerate(ordered)),
                (n_items - 1) * total,
            )
        )
        if total and n_items > 1
        else float("nan")
    )
    popreo = float("nan")
    if head_gt and tail_gt:
        h, t = Fraction(head_hits, head_gt), Fraction(tail_hits, tail_gt)
        if h + t:
            # For two groups, population std/mean is |h-t|/(h+t).
            popreo = float(abs(h - t) / (h + t))
    return dict(
        nDCG_binary=math.fsum(ndcg) / len(ndcg),
        APLT=float(sum(aplt, Fraction()) / len(aplt)) if aplt else float("nan"),
        ARP=float(sum(arp, Fraction()) / len(arp)) if arp else float("nan"),
        ItemCoverage=sum(n > 0 for n in exposure),
        Gini=gini,
        PopREO=popreo,
    ), pd.DataFrame(users)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new reference directory")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from scripts.analysis import analyze_residual_cohort_objectives as analysis

    contract = json.loads(CONTRACT.read_text())
    rtol, atol = (contract["conformance_tolerances"][key] for key in ("rtol", "atol"))
    protected = {
        CONTRACT: digest(CONTRACT),
        ROOT / "config/warprec/fork_reference.json": digest(
            ROOT / "config/warprec/fork_reference.json"
        ),
    }
    rows, checks, historical = [], [], []
    user_max_error = 0.0
    for name in CASES:
        run = analysis.OUT / "runs" / name
        audit = json.loads((run / "complete.json").read_text())
        meta = audit["identity"]["meta"]
        source, _ = analysis.frozen.source_for(
            meta["group"], meta["model"], meta["seed"]
        )
        for filename, sha in audit["identity"]["source"].items():
            if digest(source / filename) != sha:
                raise ValueError("Frozen source changed")
            protected[source / filename] = sha
        for filename, sha in audit["outputs"].items():
            if digest(run / filename) != sha:
                raise ValueError("Frozen run changed")
            protected[run / filename] = sha
        partition_path = analysis.LEGACY / "train_partitions.json"
        protected[partition_path] = digest(partition_path)
        partition = json.loads(partition_path.read_text())["partitions"][meta["group"]]
        assert partition["train_sha256"] == protected[source / "train.tsv"]
        frames = {
            n: pd.read_csv(source / f"{n}.tsv", sep="\t")
            for n in ("train", "validation", "test")
        }
        if np.bincount(frames["train"].iidx).max() > 2**24:
            raise ValueError(
                "Train counts need an input-precision audit beyond this profile's verified domain"
            )
        selection = json.loads((run / "selection.json").read_text())
        assert selection["test_used"] is False
        old = (
            pd.read_csv(run / "group_metrics.tsv", sep="\t")
            .query("cohort == 'all'")
            .set_index("policy")
        )
        evaluator = WarpRecRankingEvaluator(
            frames["train"],
            frames["test"],
            validation=frames["validation"],
            partition=partition,
            cutoffs=(10,),
        )
        assert evaluator.runtime["evaluation_profile"] == contract["profile"]
        with np.load(run / "rankings.npz", allow_pickle=False) as saved:
            for label in ("baseline", "aplt", "ndcg"):
                result, users = evaluator.evaluate(saved[label], return_users=True)
                actual = result.iloc[0]
                expected, reference_users = reference_metrics(
                    frames["train"], frames["test"], saved[label], partition, 10
                )
                np.testing.assert_array_equal(
                    users.user_index, reference_users.user_index
                )
                np.testing.assert_allclose(
                    users.nDCG_binary, reference_users.nDCG_binary, rtol=rtol, atol=atol
                )
                user_max_error = max(
                    user_max_error,
                    float(
                        np.max(np.abs(users.nDCG_binary - reference_users.nDCG_binary))
                    ),
                )
                row = dict(
                    run=name,
                    configuration=label,
                    top_k=10,
                    n_users=int(actual.n_users),
                    alpha=0.0
                    if label == "baseline"
                    else selection["policies"][label]["alpha"],
                )
                for metric in METRICS:
                    found, oracle = float(actual[metric]), float(expected[metric])
                    passed = bool(
                        np.isclose(found, oracle, rtol=rtol, atol=atol, equal_nan=True)
                    )
                    checks.append(
                        dict(
                            run=name,
                            configuration=label,
                            metric=metric,
                            framework=found,
                            oracle=oracle,
                            absolute_error=abs(found - oracle),
                            passed=passed,
                        )
                    )
                    row[metric] = found
                    for policy in ("aplt", "ndcg") if label == "baseline" else (label,):
                        reference = float(
                            old.loc[
                                policy,
                                ("before_" if label == "baseline" else "after_")
                                + metric,
                            ]
                        )
                        historical.append(
                            dict(
                                run=name,
                                configuration=label,
                                policy=policy,
                                metric=metric,
                                historical=reference,
                                framework=found,
                                passed=bool(
                                    np.isclose(
                                        found,
                                        reference,
                                        rtol=1e-7,
                                        atol=1e-10,
                                        equal_nan=True,
                                    )
                                ),
                            )
                        )
                rows.append(row)
        print("FLOAT64 ORACLES", name, "verified", flush=True)
    checks = pd.DataFrame(checks)
    if not checks.passed.all():
        raise AssertionError(checks[~checks.passed].to_string(index=False))
    assert all(digest(p) == sha for p, sha in protected.items())
    args.output.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(args.output / "metrics.tsv", sep="\t", index=False)
    checks.to_csv(args.output / "oracle_comparison.tsv", sep="\t", index=False)
    legacy = pd.DataFrame(historical)
    legacy.to_csv(args.output / "historical_comparison.tsv", sep="\t", index=False)
    verification = dict(
        profile=contract["profile"],
        conformance_passed=True,
        runtime=evaluator.runtime,
        cases=list(CASES),
        configurations=len(rows),
        oracle_checks=len(checks),
        rtol=rtol,
        atol=atol,
        max_error_by_metric=checks.groupby("metric").absolute_error.max().to_dict(),
        max_per_user_ndcg_error=user_max_error,
        historical_replay_passed=bool(legacy.passed.all()),
        historical_failed_comparisons=int((~legacy.passed).sum()),
        historical_tolerances=dict(rtol=1e-7, atol=1e-10),
        historical_outputs_replaced=False,
        new_training=False,
        new_scoring=False,
        new_sweep=False,
        new_selection=False,
        source_sha256={str(p.relative_to(ROOT)): sha for p, sha in protected.items()},
        code_sha256={
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(__file__).resolve().parents[1]
                / "common"
                / "warprec_evaluation_adapter.py",
            )
        },
        outputs={p.name: digest(p) for p in args.output.iterdir()},
    )
    (args.output / "verification.json").write_text(
        json.dumps(verification, indent=2) + "\n"
    )
    print(
        "NEW NUMERICAL CONTRACT PASSED; historical comparison remains",
        verification["historical_replay_passed"],
    )


if __name__ == "__main__":
    main()
