#!/usr/bin/env python3
"""Explicit long-tail promotion on the BPR checkpoints.

The objectives come from ``long_tail_steering``. The script first screens them,
then evaluates on test only the points chosen on validation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.steering import run_posthoc_discovery as shared
from scripts.steering.long_tail_steering import ScoreGeometry, boundary_gradient
from scripts.steering.run_covariance_aware_attenuation import (
    configure,
    corrected_metrics_sparse,
    sparse_eval_context,
)

ROOT = shared.ROOT
OUT = ROOT / "experiments/steering/explicit_long_tail"
SOURCE = ROOT / "experiments/steering/posthoc_discovery"
RUNS = tuple(
    f"{dataset}_{split}_split20261006_seed{seed}_paired"
    for dataset, split, seeds in (
        ("movielens_100k", "temporal", (42, 123)),
        ("movielens_1m", "temporal", (42, 123)),
        ("movielens_1m", "random", (42, 123)),
        ("amazon_video_games_2014_5core", "temporal", (42,)),
    )
    for seed in seeds
)
LAMBDAS = (0.0, 0.10, 0.25, 0.50, 1.0)
ALPHAS = (0.0, 0.025, 0.05, 0.10, 0.20, 0.40, 0.80)
METHODS = (
    "cov_log",
    "erase_tail",
    "gap",
    "joint_gap",
    "boundary",
    "joint_boundary",
    "bonus",
)
LABELS = {
    "cov_log": "covariance-aware",
    "erase_tail": "tail-signal erasure",
    "gap": "tail-gap promotion",
    "joint_gap": "covariance-constrained tail gap",
    "boundary": "top-10 margin promotion",
    "joint_boundary": "covariance-constrained top-10",
    "bonus": "covariance + tail bonus",
}
COLORS = dict(
    zip(
        METHODS,
        ("#2563eb", "#64748b", "#d97706", "#0f766e", "#b7791f", "#c2415d", "#7c3aed"),
    )
)
PLOT_METRICS = (
    ("aplt_gain_pct", "APLT gain (%)"),
    ("coverage_gain_pct", "Coverage gain (%)"),
    ("arp_reduction_pct", "ARP reduction (%)"),
    ("gini_reduction_pct", "Gini reduction (%)"),
    ("popreo_reduction_pct", "PopREO reduction (%)"),
)


def configs_grid():
    configs = {"baseline": {"method": "baseline", "lambda": 0.0, "alpha": 0.0}}
    for method in METHODS:
        pairs = (
            ((l, 0.0) for l in LAMBDAS[1:])
            if method in ("cov_log", "erase_tail")
            else (
                ((0.0, a) for a in ALPHAS[1:])
                if method in ("gap", "boundary")
                else ((l, a) for l in LAMBDAS for a in ALPHAS if l or a)
            )
        )
        for lam, alpha in pairs:
            configs[f"{method}:{lam:g}:{alpha:g}"] = {
                "method": method,
                "lambda": lam,
                "alpha": alpha,
            }
    return configs


def select(validation, configs):
    chosen = {"baseline": configs["baseline"]}
    decisions = []
    for method in METHODS:
        rows = validation[validation.top_k.eq(10) & validation.method.eq(method)]
        for rule in ("joint", "tail_budget"):
            eligible = rows[rows.aplt_gain_pct.gt(1e-10)]
            if rule == "joint":
                eligible = eligible[
                    eligible.ndcg_gain_pct.ge(-1e-10)
                    & eligible.coverage_gain_pct.ge(-1e-10)
                ]
                order = [
                    "ndcg_gain_pct",
                    "aplt_gain_pct",
                    "coverage_gain_pct",
                    "alpha",
                    "lambda",
                ]
            else:
                eligible = eligible[eligible.ndcg_gain_pct.ge(-5 - 1e-10)]
                order = [
                    "aplt_gain_pct",
                    "ndcg_gain_pct",
                    "coverage_gain_pct",
                    "alpha",
                    "lambda",
                ]
            key = (
                eligible.sort_values(
                    order, ascending=[False, False, False, True, True]
                ).iloc[0]["config"]
                if len(eligible)
                else "baseline"
            )
            chosen[key] = configs[key]
            decisions.append(
                {
                    "method": method,
                    "rule": rule,
                    "selected": key,
                    "feasible": bool(len(eligible)),
                    "n_feasible": len(eligible),
                }
            )
    return chosen, decisions


def recommend(users, items, seen, geom, tailmask, configs, batch_size=256):
    """Share rank-one score blocks across parameter values; never a full matrix."""
    n, dim = users.shape
    output = {key: np.empty((n, 20), dtype=np.int32) for key in configs}
    diagnostics = {
        key: {
            "mse": 0.0,
            "cov_error": 0.0,
            "gap_change": 0.0,
            "local_direction_zero": 0,
            "local_derivative": 0.0,
        }
        for key in configs
    }
    grouped = {}
    for key, cfg in configs.items():
        grouped.setdefault(cfg["lambda"], []).append((key, cfg))
    z = (geom.x @ geom.w).float()
    zt = (geom.x @ geom.wt).float()
    gap = geom.gap.expand(batch_size, dim)
    all_indices = torch.arange(len(items))
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        p = users[start:end]
        scores = p @ items.T
        shared.mask_scores(scores, seen, start)
        baseline = scores.topk(20).indices
        top200 = scores.topk(min(200, len(items))).values
        temperature = top200.std(1, unbiased=False).clamp_min(0.05)
        headids = baseline[:, :10]
        valid_head = ~tailmask[headids]
        tail_scores = scores[:, tailmask]
        if not torch.isfinite(tail_scores.topk(10).values).all():
            raise ValueError("Fewer than ten unseen tail candidates")
        tailids = all_indices[tailmask][tail_scores.topk(10).indices]
        hq, tq = items[headids], items[tailids]
        scale = geom.score_scale(p)
        for lam, group in grouped.items():
            cov_delta = geom.erase(p, lam)
            cov_scores = (
                scores - lam * ((p.double() @ geom.c) / geom.denom).float()[:, None] * z
            )
            cache = {}
            for key, cfg in group:
                method, alpha = cfg["method"], cfg["alpha"]
                delta = torch.zeros_like(p, dtype=torch.float64)
                local_grad = None
                if method == "baseline":
                    recs = baseline
                elif method == "erase_tail":
                    delta = geom.erase(p, lam, tail_target=True)
                    changed = (
                        scores
                        - lam
                        * ((p.double() @ geom.ct) / geom.tail_denom).float()[:, None]
                        * zt
                    )
                    recs = changed.topk(20).indices
                elif method == "bonus":
                    delta = cov_delta
                    bonus = scale / np.sqrt(
                        geom.tail_fraction * (1 - geom.tail_fraction)
                    )
                    changed = cov_scores + alpha * bonus.float()[:, None] * (
                        tailmask.float() - geom.tail_fraction
                    )
                    recs = changed.topk(20).indices
                else:
                    delta = cov_delta
                    changed = cov_scores
                    if alpha:
                        if method not in cache:
                            if method in ("gap", "joint_gap"):
                                gradient = gap[: len(p)]
                            else:
                                gradient = boundary_gradient(
                                    p.double() + cov_delta,
                                    hq,
                                    tq,
                                    temperature,
                                    valid_head,
                                )
                            step = geom.promotion(
                                p, gradient, 1.0, protected=method.startswith("joint_")
                            )
                            cache[method] = (
                                step,
                                (step.float() @ geom.x.float().T),
                                gradient,
                            )
                        step, score_step, local_grad = cache[method]
                        delta = delta + alpha * step
                        changed = changed + alpha * score_step
                    recs = changed.topk(20).indices
                output[key][start:end] = recs.numpy()
                d = diagnostics[key]
                mse = ((delta @ geom.sigma) * delta).sum(1)
                if method == "bonus":
                    # Include the non-embedding bonus and its covariance cross-term.
                    t = tailmask.double() - geom.tail_fraction
                    correction = (
                        delta @ geom.x.T
                        + alpha * (scale / t.square().mean().sqrt())[:, None] * t
                    )
                    mse = correction.square().mean(1)
                d["mse"] += float(mse.sum())
                d["gap_change"] += float((delta @ geom.gap).sum())
                if method in ("cov_log", "joint_gap", "joint_boundary"):
                    error = delta @ geom.c + lam * (p.double() @ geom.c)
                    d["cov_error"] = max(d["cov_error"], float(error.abs().max()))
                if (
                    method in ("gap", "joint_gap", "boundary", "joint_boundary")
                    and alpha
                ):
                    promotion = delta - cov_delta
                    derivative = (promotion * local_grad).sum(1)
                    if (derivative < -1e-8).any():
                        raise AssertionError(
                            "Promotion has a negative first-order derivative"
                        )
                    d["local_derivative"] += float(derivative.sum())
                    d["local_direction_zero"] += int(
                        (promotion.norm(dim=1) < 1e-10).sum()
                    )
                row_indices = np.repeat(np.arange(len(p))[:, None], 20, axis=1)
                observed = seen[start:end][row_indices.copy(), recs.numpy().copy()]
                observed_count = (
                    observed.count_nonzero()
                    if sparse.issparse(observed)
                    else np.count_nonzero(observed)
                )
                if observed_count:
                    raise AssertionError("Observed item was recommended")
                if (np.diff(np.sort(recs.numpy(), axis=1), axis=1) == 0).any():
                    raise AssertionError("Duplicate recommendation")
        if start % 4096 == 0:
            print(f"  users {end}/{n}", flush=True)
    for value in diagnostics.values():
        for key in ("mse", "gap_change", "local_derivative"):
            value[key] /= n
        if value["cov_error"] > 1e-8:
            raise AssertionError("Preserved covariance identity failed")
    return output, diagnostics


def evaluate(rankings, target, counts, head, tail, shape, configs, diagnostics):
    rows, peruser = [], {}
    for k in (10, 20):
        context = sparse_eval_context(target, *shape, top_k=k)
        valid = context["valid"]
        for key, ranks in rankings.items():
            recs = ranks[valid, :k].astype(np.int64)
            metrics = corrected_metrics_sparse(
                torch.from_numpy(recs), context, counts, head, tail, *shape
            )
            rows.append(
                {
                    "config": key,
                    **configs[key],
                    "top_k": k,
                    "n_users": len(valid),
                    **metrics,
                    **diagnostics[key],
                }
            )
            if k == 10:
                rr = np.broadcast_to(np.arange(len(valid))[:, None], recs.shape)
                hits = context["target"][rr, recs].toarray().reshape(recs.shape) > 0
                peruser[key] = (hits @ context["discounts"]) / context["binary_idcg"]
    result = pd.DataFrame(rows)
    for k in (10, 20):
        mask = result.top_k.eq(k)
        base = result[mask & result.config.eq("baseline")].iloc[0]
        for metric, name in shared.RELATIVE.items():
            sign = -1 if name.endswith("reduction_pct") else 1
            result.loc[mask, name] = (
                sign * 100 * (result.loc[mask, metric] / base[metric] - 1)
                if base[metric]
                else np.nan
            )
        result.loc[mask, "aplt_change_pp"] = 100 * (
            result.loc[mask, "APLT"] - base["APLT"]
        )
    return result, peruser


def run_one(run_id):
    source, out = SOURCE / run_id, OUT / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    before = {
        name: shared.digest(source / name)
        for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    }
    if (out / "complete.json").exists():
        previous = json.loads((out / "complete.json").read_text())
        if previous["source_hashes"] != before:
            raise ValueError("Sources changed since the completed run")
        print("reuse", run_id, flush=True)
        return
    started = time.monotonic()
    manifest, train, seen = shared.load_train(source)
    state = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=False)
    users, items = state["users"].float(), state["items"].float()
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel()).float()
    head, tail = shared.original.compute_head_tail(counts, 0.8)
    tailmask = torch.zeros(len(items), dtype=torch.bool)
    tailmask[tail] = True
    geom = ScoreGeometry(items, counts, tailmask)
    configs = configs_grid()
    shared.save_json(out / "grid.json", configs)
    validation = pd.read_csv(source / "validation.tsv", sep="\t")
    print("validation", run_id, "configs", len(configs), flush=True)
    with torch.no_grad():
        ranks, diag = recommend(users, items, seen, geom, tailmask, configs)
    val, _ = evaluate(ranks, validation, counts, head, tail, seen.shape, configs, diag)
    val.to_csv(out / "validation_metrics.tsv", sep="\t", index=False)
    chosen, decisions = select(val, configs)
    shared.save_json(
        out / "selected.json",
        {
            "configs": chosen,
            "decisions": decisions,
            "validation_sha256": shared.digest(out / "validation_metrics.tsv"),
            "source_hashes": before,
        },
    )
    del ranks
    # No test target is opened until the validation choices have been persisted.
    test = pd.read_csv(source / "test.tsv", sep="\t")
    test_seen = seen + sparse.csr_matrix(
        (
            np.ones(len(validation), dtype=np.float32),
            (validation.uidx, validation.iidx),
        ),
        shape=seen.shape,
    )
    print("test locked", len(chosen), flush=True)
    with torch.no_grad():
        ranks, diag = recommend(users, items, test_seen, geom, tailmask, chosen)
    result, peruser = evaluate(
        ranks, test, counts, head, tail, seen.shape, chosen, diag
    )
    result.to_csv(out / "test_metrics.tsv", sep="\t", index=False)
    np.savez_compressed(out / "test_recommendations.npz", **ranks)
    np.savez_compressed(out / "test_ndcg_per_user.npz", **peruser)
    selected_rows = []
    for d in decisions:
        for k in (10, 20):
            row = (
                result[result.config.eq(d["selected"]) & result.top_k.eq(k)]
                .iloc[0]
                .to_dict()
            )
            row.update(
                d,
                dataset=manifest["dataset"],
                split=manifest["split"],
                seed=manifest["seed"],
                run_id=run_id,
            )
            selected_rows.append(row)
    pd.DataFrame(selected_rows).to_csv(out / "test_selected.tsv", sep="\t", index=False)
    if any(shared.digest(source / name) != value for name, value in before.items()):
        raise AssertionError("Frozen sources were modified")
    shared.save_json(
        out / "complete.json",
        {
            "source_hashes": before,
            "seconds": time.monotonic() - started,
            "geometry_condition": geom.condition,
            "tail_fraction": geom.tail_fraction,
            "n_configs": len(configs),
            "n_test_configs": len(chosen),
            "no_observed_items": True,
            "no_duplicate_items": True,
            "selected_before_test": True,
            "max_covariance_identity_error": max(d["cov_error"] for d in diag.values()),
        },
    )
    print("finished", run_id, round(time.monotonic() - started, 1), flush=True)


def summarize():
    frames, validations = [], []
    for run_id in RUNS:
        path = OUT / "runs" / run_id
        if not (path / "complete.json").exists():
            continue
        manifest = json.loads((SOURCE / run_id / "manifest.json").read_text())
        frames.append(pd.read_csv(path / "test_selected.tsv", sep="\t"))
        selected = json.loads((path / "selected.json").read_text())
        val = pd.read_csv(path / "validation_metrics.tsv", sep="\t")
        for method in METHODS:
            decision = next(
                d
                for d in selected["decisions"]
                if d["method"] == method and d["rule"] == "tail_budget"
            )
            cfg = selected["configs"][decision["selected"]]
            curve = val[val.method.eq(method) & val.top_k.eq(10)].copy()
            if method not in ("cov_log", "erase_tail"):
                curve = curve[curve["lambda"].eq(cfg["lambda"])]
            base = val[val.config.eq("baseline") & val.top_k.eq(10)].copy()
            base["method"] = method
            if method in ("cov_log", "erase_tail") or cfg["lambda"] == 0:
                curve = pd.concat([base, curve])
            curve = curve.drop_duplicates(["lambda", "alpha"])
            curve["parameter"] = (
                curve["lambda"]
                if method in ("cov_log", "erase_tail")
                else curve["alpha"]
            )
            curve["dataset"], curve["split"], curve["seed"] = (
                manifest["dataset"],
                manifest["split"],
                manifest["seed"],
            )
            validations.append(curve)
    if not frames:
        return
    test = pd.concat(frames, ignore_index=True)
    test.to_csv(OUT / "test_selected.tsv", sep="\t", index=False)
    keys = ["dataset", "split", "rule", "method", "top_k"]
    names = list(shared.RELATIVE.values()) + [
        "aplt_change_pp",
        "APLT",
        "nDCG_binary",
        "mse",
    ]
    summary = test.groupby(keys)[names].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(OUT / "summary.tsv", sep="\t", index=False)
    write_readme(test)
    curves = pd.concat(validations, ignore_index=True)
    curves.to_csv(OUT / "validation_plot_points.tsv", sep="\t", index=False)
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    for (dataset, split), rows in curves.groupby(["dataset", "split"]):
        plot_frontier(rows, dataset, split, figures)


def write_readme(test):
    lines = [
        "# Explicit long-tail promotion: results",
        "The protocol and the derivation are in [PROTOCOL.md](PROTOCOL.md). This folder keeps the new study apart from the earlier ones.",
        "## How to read the numbers",
        "Seven corrected, frozen BPR checkpoints, with no training: three MovieLens protocols with seeds 42/123 and Amazon temporal holdout with seed 42. Nominal 80/10/10 split; checkpoints selected on validation within 100 epochs. The means of the two seeds share the split; they are not two independent datasets.",
        "123 validation configurations per checkpoint, 861 in total. The test evaluates only points frozen before the labels were opened: rankings are not interpolated and the maximum is never chosen on test.",
        "All the following percentages are changes relative to the baseline of the same checkpoint/cutoff. A +100% APLT can be a few absolute points when the baseline is low: `aplt_change_pp` and the absolute APLT are in the TSVs.",
        "Joint rule: validation nDCG not lower, APLT higher and coverage not lower. tail_budget rule: maximum APLT with a validation nDCG loss of at most 5%. They answer two different questions and are not comparisons at an identical accuracy cost. The test loss can exceed 5% and is not recalibrated.",
        "The PNG curves are **validation**, not test. For the two-dimensional methods lambda is frozen at the tail_budget choice of each seed and alpha varies; for the two erasure methods lambda varies. A section at positive lambda does not necessarily start from the baseline. The 5% line is a reference, not a matched-budget point. The polylines are not optimized Pareto frontiers.",
        "## Reading the formulations",
        "- `erase_tail`: compressing the gap does not impose positive promotion; on Amazon no point is eligible under the validation budget.",
        "- `gap`: increases exactly the **mean** tail/head advantage over the catalogue; it does not guarantee top-k APLT.",
        "- `joint_gap`: preserves the covariance reduction, with small effects. Even with lambda=0 the promotion is projected so that it does not change the covariance: it differs from the unconstrained gap.",
        "- `boundary` / `joint_boundary`: favour the ten best tail items against the head items of the baseline top-10; in the second the covariance constraint stays exact. The guarantee on the local objective is first-order, not on the true nDCG.",
        "- `bonus`: a simple score-side control. It reaches the highest mean APLT in the four protocols under the tail_budget rule, but does not dominate every metric. It is not the same kind of embedding-only intervention.",
        "For joint_boundary the tail_budget rule chooses lambda=0 on both 1M seeds and on Amazon: it keeps the original covariance level and **does not reduce it**. On 100K it chooses lambda=0.25/0.10, so not every point combines attenuation and promotion.",
        "## Test: tail_budget choices",
    ]
    for (dataset, split), group in test[
        test.top_k.eq(10) & test.rule.eq("tail_budget")
    ].groupby(["dataset", "split"]):
        header = f"{dataset}, {split}-holdout, seed {'/'.join(str(v) for v in sorted(group.seed.unique()))} — Method"
        lines.extend(
            [
                "",
                f"| {header} | nDCG gain (%) | APLT gain (%) | Coverage gain (%) | ARP reduction (%) | Gini reduction (%) | PopREO reduction (%) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for method in METHODS:
            data = group[group.method.eq(method)]
            values = data[list(shared.RELATIVE.values())].mean()
            label = LABELS[method]
            if not data.feasible.any():
                lines.append(
                    f"| {label}: no-op, no eligible validation point | 0 | 0 | 0 | 0 | 0 | 0 |"
                )
            else:
                lines.append(
                    "| "
                    + label
                    + " | "
                    + " | ".join(f"{v:+.2f}" for v in values)
                    + " |"
                )
    lines.extend(
        [
            "",
            "## Accuracy gains and limits",
            "The joint gain case is joint_boundary on MovieLens 100K seed 123: lambda=0.10, alpha=0.05, test nDCG +0.24%, APLT +204.20%, coverage +27.50%, ARP reduction +12.52%, Gini +5.05%, PopREO +21.21%. It is the tail_budget validation choice, not the test maximum. With seed 42 the validation choice lambda=0.25, alpha=0.05 loses 6.89% nDCG, so the gain does not replicate across seeds and is not tested statistically.",
            "The protected gap without attenuation gains +1.74% nDCG on 100K seed 42, but worsens ARP and Gini and yields no eligible joint point with seed 123. The joint choices on 1M/Amazon yield no test gains; no-ops are not counted as successes. No new parameter is chosen from the test to change these outcomes.",
            "On Amazon the promotion persists at top-20: gap APLT +34.60%, joint_boundary +20.44%, bonus +229.24%; the nDCG losses are 1.76%, 1.85% and 4.55% respectively. These are the parameters selected for top-10, not new top-20 budgets.",
            "Roles: joint_boundary is the embedding-based candidate, joint_gap the theoretical control and bonus the required baseline. No method dominates in general, and no nDCG gain is robust across seeds. The projection is mathematically motivated and is a known tool.",
            "## Files and reproduction",
            "`validation_metrics.tsv`, `grid.json`, `selected.json`, `test_metrics.tsv`, `test_selected.tsv`, rankings and per-user nDCG are saved for each run. The checkpoint and split hashes stay unchanged. `summary.tsv` also holds top-20 and standard deviations across training seeds; a single Amazon seed gives no estimate of the variability across seeds.",
            "`uv run python -m scripts.steering.run_explicit_long_tail` runs or reuses the runs. `--skip-compute` only regenerates tables/PNGs. `audit.json` checks the baseline regression, the choices and the sources.",
            "The experiments are adaptive on data already explored. The separate validation avoids selecting points directly on test; it does not establish causality, significance or generality.",
        ]
    )
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


def audit():
    """Independently replay selection/evaluation from saved compact artifacts."""
    checks = []
    for run_id in RUNS:
        out, source = OUT / "runs" / run_id, SOURCE / run_id
        if not (out / "complete.json").exists():
            continue
        complete = json.loads((out / "complete.json").read_text())
        selected = json.loads((out / "selected.json").read_text())
        for name, expected in complete["source_hashes"].items():
            if shared.digest(source / name) != expected:
                raise AssertionError("Frozen source hash mismatch")
        if (
            shared.digest(out / "validation_metrics.tsv")
            != selected["validation_sha256"]
        ):
            raise AssertionError("Validation changed after selection")
        configs = json.loads((out / "grid.json").read_text())
        validation = pd.read_csv(out / "validation_metrics.tsv", sep="\t")
        chosen, decisions = select(validation, configs)
        if chosen != selected["configs"] or decisions != selected["decisions"]:
            raise AssertionError("Validation selection is not reproducible")
        manifest, train, seen = shared.load_train(source)
        val = pd.read_csv(source / "validation.tsv", sep="\t")
        seen += sparse.csr_matrix(
            (np.ones(len(val), dtype=np.float32), (val.uidx, val.iidx)),
            shape=seen.shape,
        )
        counts = torch.bincount(
            torch.from_numpy(train.iidx.to_numpy().copy()), minlength=seen.shape[1]
        ).float()
        head, tail = shared.original.compute_head_tail(counts, 0.8)
        target = pd.read_csv(source / "test.tsv", sep="\t")
        saved = pd.read_csv(out / "test_metrics.tsv", sep="\t")
        previous = pd.read_csv(source / "test_metrics.tsv", sep="\t")
        ranks = np.load(out / "test_recommendations.npz")
        max_error = baseline_error = 0.0
        for key in ranks.files:
            recs = ranks[key]
            rr = np.repeat(np.arange(len(recs))[:, None], 20, axis=1)
            observed = seen[rr.copy(), recs.copy()]
            n_seen = (
                observed.count_nonzero()
                if sparse.issparse(observed)
                else np.count_nonzero(observed)
            )
            if n_seen or (np.diff(np.sort(recs, axis=1), axis=1) == 0).any():
                raise AssertionError("Invalid saved recommendations")
            for k in (10, 20):
                context = sparse_eval_context(target, *seen.shape, top_k=k)
                metrics = corrected_metrics_sparse(
                    torch.from_numpy(recs[context["valid"], :k].astype(np.int64)),
                    context,
                    counts,
                    head,
                    tail,
                    *seen.shape,
                )
                row = saved[saved.config.eq(key) & saved.top_k.eq(k)].iloc[0]
                max_error = max(
                    max_error, max(abs(row[m] - value) for m, value in metrics.items())
                )
                if key == "baseline":
                    old = previous[
                        previous.method.eq("baseline") & previous.top_k.eq(k)
                    ].iloc[0]
                    baseline_error = max(
                        baseline_error,
                        max(abs(old[m] - metrics[m]) for m in shared.RELATIVE),
                    )
        if max_error > 1e-10 or baseline_error > 1e-10:
            raise AssertionError("Evaluation or historical paired baseline changed")
        checks.append(
            {
                "run_id": run_id,
                "evaluation_error": max_error,
                "paired_baseline_error": baseline_error,
                "sources_unchanged": True,
                "selection_reproduced": True,
                "validation_covariance_error": float(validation.cov_error.max()),
                "n_test_configs": len(ranks.files),
            }
        )
    shared.save_json(
        OUT / "audit.json",
        {
            "runs": checks,
            "n_complete": len(checks),
            "protocol_sha256": shared.digest(OUT / "PROTOCOL.md"),
            "math_sha256": shared.digest(
                ROOT / "scripts/steering/long_tail_steering.py"
            ),
            "runner_sha256": shared.digest(Path(__file__)),
        },
    )


def plot_frontier(rows, dataset, split, figures):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.7))
    for ax, (metric, label) in zip(axes.flat, PLOT_METRICS):
        for method in METHODS:
            data = (
                rows[rows.method.eq(method)]
                .groupby("parameter")[["ndcg_gain_pct", metric]]
                .mean()
                .reset_index()
                .sort_values("parameter")
            )
            ax.plot(
                -data.ndcg_gain_pct,
                data[metric],
                color=COLORS[method],
                linewidth=2.0,
                marker="o",
                markersize=3,
                label=LABELS[method],
            )
        configure(ax)
        ax.axvline(5, color="#dc2626", linestyle=":", linewidth=1.2)
        ax.set_title(label, fontsize=12)
        ax.set_xlabel("Validation binary nDCG@10 loss (%)")
        ax.set_xlim(-3, 16)
        visible = rows[(-rows.ndcg_gain_pct).between(-3, 16)][metric].dropna()
        if len(visible):
            lo, hi = min(0.0, visible.min()), max(0.0, visible.max())
            pad = max(0.15, (hi - lo) * 0.06)
            ax.set_ylim(lo - pad, hi + pad)
    axes.flat[-1].set_visible(False)
    title = (
        "Amazon Video Games 2014 5-core"
        if dataset.startswith("amazon")
        else dataset.replace("movielens_", "MovieLens ")
        .replace("100k", "100K")
        .replace("1m", "1M")
    )
    fig.suptitle(
        f"{title} - explicit long-tail promotion",
        y=0.99,
        fontsize=20,
        fontweight="bold",
    )
    seeds = rows.seed.nunique()
    label = (
        "single training seed" if seeds == 1 else f"mean over {seeds} training seeds"
    )
    fig.text(
        0.5,
        0.943,
        f"{split}-holdout 80/10/10 nominal; validation curves; {label}",
        ha="center",
        color="#64748b",
        fontsize=11,
    )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.912),
        ncol=4,
        frameon=False,
        fontsize=9.3,
    )
    fig.subplots_adjust(
        top=0.77, bottom=0.08, left=0.055, right=0.99, hspace=0.34, wspace=0.20
    )
    fig.savefig(figures / f"{dataset}_{split}_validation_tradeoffs.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=RUNS, action="append")
    parser.add_argument("--skip-compute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not args.skip_compute:
        for run_id in args.run or RUNS:
            run_one(run_id)
    summarize()
    audit()


if __name__ == "__main__":
    main()
