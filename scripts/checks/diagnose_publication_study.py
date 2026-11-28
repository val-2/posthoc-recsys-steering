#!/usr/bin/env python3
"""Recompute saved metrics and test profile sparsification / matched motion.

Does not tune on test. Existing files are read-only; diagnostic outputs live
under publication_study/diagnostics. See the protocol for frozen comparisons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.steering import run_publication_study as study
from scripts.steering import run_posthoc_discovery as old

KEEP = (
    "residual",
    "residual_k500",
    "robust",
    "magnitude",
    "margin0",
    "margin05",
    "robust_margin05",
    "rocchio",
    "rocchio_robust",
    "history_pop",
    "fold_hard1",
    "fold_hard_robust",
)


def audit_saved(source, result):
    """Independent six-metric recomputation from fixed lists, no evaluator reuse."""
    manifest = json.loads((source / "manifest.json").read_text())
    nu, ni = manifest["n_users"], manifest["n_items"]
    train = pd.read_csv(source / "train.tsv", sep="\t")
    val = pd.read_csv(source / "validation.tsv", sep="\t")
    test = pd.read_csv(source / "test.tsv", sep="\t")
    for key, frame in [("train", train), ("validation", val), ("test", test)]:
        if old.digest(source / f"{key}.tsv") != manifest["split_sha256"][key]:
            raise ValueError("Split hash changed")
        if frame.duplicated(["uidx", "iidx"]).any():
            raise ValueError("Duplicate interaction")
    pairs = [(x.uidx.to_numpy() * ni + x.iidx.to_numpy()) for x in (train, val, test)]
    if len(np.unique(np.concatenate(pairs))) != sum(map(len, pairs)):
        raise ValueError("Overlapping split")
    counts = np.bincount(train.iidx, minlength=ni)
    # Existing head/tail tie handling is part of the declared metric convention.
    _, tail = old.original.compute_head_tail(torch.from_numpy(counts).float(), 0.8)
    istail = np.zeros(ni, bool)
    istail[tail.numpy()] = True
    targets = {int(u): set(g.iidx.tolist()) for u, g in test.groupby("uidx")}
    valid = np.array(sorted(targets))
    gt_t = sum(sum(istail[i] for i in targets[u]) for u in valid)
    gt_h = sum(map(len, targets.values())) - gt_t
    known = pd.concat([train, val])
    seen = sparse.csr_matrix(
        (np.ones(len(known)), (known.uidx, known.iidx)), shape=(nu, ni)
    )
    metric = pd.read_csv(result / "test_metrics.tsv", sep="\t")
    selected = json.loads((result / "selected.json").read_text())
    if old.digest(source / "checkpoint.pt") != selected["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash")
    if old.digest(result / "validation_metrics.tsv") != selected["validation_sha256"]:
        raise ValueError("Validation hash")
    checks = 0
    maximum = 0.0
    with np.load(result / "test_recommendations.npz", allow_pickle=False) as archive:
        if set(archive.files) != set(selected["configs"]):
            raise ValueError("Selected keys mismatch")
        for key in archive.files:
            allrec = archive[key]
            if allrec.shape != (nu, 20):
                raise ValueError("Rank dimensions")
            if not ((allrec >= 0) & (allrec < ni)).all():
                raise ValueError("Invalid item")
            if (np.diff(np.sort(allrec, axis=1), axis=1) == 0).any():
                raise ValueError("Duplicated recommendation")
            if np.asarray(seen[np.repeat(np.arange(nu), 20), allrec.ravel()]).sum():
                raise ValueError("Known recommendation")
            for k in (10, 20):
                rec = allrec[valid, :k]
                hit = np.array(
                    [[i in targets[u] for i in row] for u, row in zip(valid, rec)]
                )
                discount = 1 / np.log2(np.arange(2, k + 2))
                ideal = np.array(
                    [discount[: min(k, len(targets[u]))].sum() for u in valid]
                )
                exposure = np.bincount(rec.ravel(), minlength=ni)
                rates = np.array(
                    [
                        (hit & ~istail[rec]).sum() / gt_h,
                        (hit & istail[rec]).sum() / gt_t,
                    ]
                )
                values = {
                    "nDCG_binary": float(np.mean((hit @ discount) / ideal)),
                    "APLT": float(istail[rec].mean()),
                    "ItemCoverage": float((exposure > 0).sum()),
                    "ARP": float(counts[rec].astype(np.float32).mean()),
                    "Gini": float(
                        (
                            ni
                            + 1
                            - 2 * np.cumsum(np.sort(exposure)).sum() / exposure.sum()
                        )
                        / (ni - 1)
                    ),
                    "PopREO": float(rates.std() / rates.mean())
                    if rates.mean() > 0
                    else float("nan"),
                }
                row = metric[metric.config.eq(key) & metric.top_k.eq(k)].iloc[0]
                for name, value in values.items():
                    error = abs(value - row[name])
                    maximum = max(maximum, error)
                    if not np.isclose(
                        value, row[name], rtol=1e-10, atol=1e-10, equal_nan=True
                    ):
                        raise ValueError(f"{source.name} {name}: {error}")
                    checks += 1
    return {
        "run": source.name,
        "results": str(result),
        "checks": checks,
        "max_absolute_error": maximum,
        "split_hashes_and_disjointness": True,
        "ranking_masks": True,
        "selected_hashes": True,
    }


def stress(source):
    destination = study.OUT / "diagnostics" / source.name
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "complete.json").exists():
        return
    selection = json.loads(
        (study.OUT / "runs" / source.name / "selected.json").read_text()
    )
    chosen = {
        key: spec
        for key, spec in selection["configs"].items()
        if spec["method"] == "baseline" or spec["method"] in KEEP
    }
    for method in ("robust", "magnitude", "global_gate", "permuted_gate"):
        chosen[f"diagnostic_{method}:.1"] = {"method": method, "alpha": 0.1}
    frames = []
    diagnostics = []
    for fraction in (1.0, 0.5, 0.25):
        case = study.Case(source, fraction=fraction)
        case.make_context("test", selection["kappa"])
        part = destination / str(fraction)
        part.mkdir(exist_ok=True)
        old.save_json(part / "fixed_configs.json", chosen)
        with torch.no_grad():
            recs, moves, times = study.recommend(case, chosen, part, "stress")
        test = pd.read_csv(source / "test.tsv", sep="\t")
        frame, users = study.evaluate_rankings(case, recs, test, chosen, moves, times)
        frame["history_fraction"] = fraction
        frame["run_id"] = source.name
        frames.append(frame)
        average = float(np.mean(moves["diagnostic_robust:.1"]))
        match = float(np.mean(moves["diagnostic_global_gate:.1"]))
        if abs(average - match) > 1e-6:
            raise ValueError("Unequal mean relative movement")
        delta = (
            users["diagnostic_robust:.1"]["ndcg"]
            - users["diagnostic_global_gate:.1"]["ndcg"]
        )
        rng = np.random.default_rng(888)
        boot = []
        for _ in range(20):
            ix = rng.integers(0, len(delta), size=(50, len(delta)))
            boot.extend(delta[ix].mean(1))
        lo, hi = np.quantile(boot, [0.025, 0.975])
        diagnostics.append(
            {
                "history_fraction": fraction,
                "mean_robust_motion_all": average,
                "mean_global_motion_all": match,
                "no_intervention_fraction": float(
                    case.ctx["gate"].eq(0).float().mean()
                ),
                "singleton_fraction": float(case.activity.eq(1).float().mean()),
                "robust_minus_global_ndcg": float(delta.mean()),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "mean_epsilon_over_residual": float(
                    (case.eps / case.ctx["r"].norm(dim=1).clamp_min(1e-10)).mean()
                ),
            }
        )
        frame.to_csv(part / "test_metrics.tsv", sep="\t", index=False)
        np.savez_compressed(part / "test_recommendations.npz", **recs)
        print(
            "STRESS",
            source.name,
            fraction,
            "robust-global",
            float(delta.mean()),
            flush=True,
        )
    pd.concat(frames).to_csv(destination / "stress_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(diagnostics).to_csv(
        destination / "matched_motion.tsv", sep="\t", index=False
    )
    old.save_json(
        destination / "complete.json",
        {"frozen_selection": True, "fractions": [1.0, 0.5, 0.25], "same_mask": True},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    audits = []
    sources = []
    for result in sorted((study.OUT / "runs").iterdir()):
        source = old.OUT / result.name
        if not source.exists() or not (result / "complete.json").exists():
            continue
        sources.append(source)
        audits.append(audit_saved(source, result))
        if (source / "ablation/test_recommendations.npz").exists():
            audits.append(audit_saved(source, source / "ablation"))
        print("AUDITED", source.name, flush=True)
    old.save_json(
        study.OUT / "independent_audit.json",
        {"runs": audits, "metric_checks": sum(x["checks"] for x in audits)},
    )
    if not args.audit_only:
        for source in sources:
            stress(source)


if __name__ == "__main__":
    main()
