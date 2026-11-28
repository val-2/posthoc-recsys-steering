#!/usr/bin/env python3
"""Add the existing personalized head-tail direction to paired binary curves.

This is item steering, eta=1, min-max candidate weights, tail-only and
norm-preserving. It is not the user-side history-candidate residual.
Reuse the original direction builder on small dense mask batches so Amazon
does not require a full dense observed mask. See the dedicated README.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.plots import plot_posthoc_six_methods as six
from scripts.steering import run_personalized_direction_steering as personal

discovery = six.discovery
covariance = six.covariance
OUT = discovery.OUT / "seven_method_tradeoffs"
METHOD = "personalized_head_tail"
METHODS = (*six.METHODS, METHOD)
ALPHAS = six.ADDITIVE  # Same item-side additive grid, fixed before evaluation.
SETTINGS = {
    "method": METHOD,
    "eta": 1.0,
    "candidate_k": 200,
    "min_aspect_items": 5,
    "alpha_grid": list(ALPHAS),
    "version": 1,
}
six.LABELS[METHOD] = "personalized head-tail (eta=1)"
six.COLORS[METHOD] = "#ea580c"


def personalized_scores(users, items, baseline, directions, tail, alpha):
    """Exact analytic scores of q'=||q|| normalize(q+alpha*v), tail only.

    Matches the established personalized_norm_preserving_topk scorer,
    preserving its numerical denominator convention.
    """
    if alpha == 0:
        return baseline
    q = items[tail]
    norm = q.norm(dim=1).clamp_min(personal.EPS)
    numerator = users @ q.T + alpha * (users * directions).sum(1, keepdim=True)
    denominator = (
        (norm.square()[None] + 2 * alpha * (directions @ q.T) + alpha**2)
        .clamp_min(personal.EPS)
        .sqrt()
    )
    scores = baseline.clone()
    scores[:, tail] = norm[None] * numerator / denominator
    return scores


def run_one(directory):
    destination = OUT / "runs" / directory.name
    destination.mkdir(parents=True, exist_ok=True)
    sources = {
        name: discovery.digest(directory / name)
        for name in (
            "checkpoint.pt",
            "train.tsv",
            "validation.tsv",
            "test.tsv",
            "selected.json",
        )
    }
    result_path = destination / "results.tsv"
    if result_path.exists():
        check = json.loads((destination / "checks.json").read_text())
        if check["source_sha256"] != sources or check["settings"] != SETTINGS:
            raise ValueError("Saved seventh-method results have different inputs")
        return pd.read_csv(result_path, sep="\t")
    selection = json.loads((directory / "selected.json").read_text())
    if selection["checkpoint_sha256"] != sources["checkpoint.pt"]:
        raise ValueError("Checkpoint differs from validation selection")
    manifest, _, seen = discovery.load_train(directory)
    state = torch.load(
        directory / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    users, items = state["users"].float(), state["items"].float()
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel())
    head, tail = discovery.original.compute_head_tail(counts, 0.8)
    axis = six.popularity_axis(items, head, tail)
    validation = pd.read_csv(directory / "validation.tsv", sep="\t")
    test = pd.read_csv(directory / "test.tsv", sep="\t")
    seen = seen + sparse.csr_matrix(
        (
            np.ones(len(validation), dtype=np.float32),
            (validation.uidx, validation.iidx),
        ),
        shape=seen.shape,
    )
    context = covariance.sparse_eval_context(test, *seen.shape, top_k=10)
    if np.asarray(seen[test.uidx.to_numpy(), test.iidx.to_numpy()]).sum() != 0:
        raise ValueError("Target overlaps observed mask")
    pieces = {alpha: [] for alpha in ALPHAS}
    diagnostics = []
    with torch.no_grad():
        for start in range(0, len(users), 128):
            u = users[start : start + 128]
            mask = torch.from_numpy(seen[start : start + len(u)].toarray() > 0)
            baseline = (u @ items.T).masked_fill(mask, -torch.inf)
            directions, diagnostic = personal.candidate_local_directions(
                u, items, mask, head, tail, axis, 200, 5, 128
            )
            diagnostic["user_index"] += start
            diagnostics.append(diagnostic)
            for alpha in ALPHAS:
                scores = personalized_scores(
                    u, items, baseline, directions, tail, alpha
                )
                scores = scores.masked_fill(mask, -torch.inf)
                top = scores.topk(20)
                if not torch.isfinite(top.values).all():
                    raise ValueError("Incomplete finite ranking")
                pieces[alpha].append(top.indices[:, :10])
            if start % 4096 == 0:
                print(
                    directory.name,
                    min(start + 128, len(users)),
                    "/",
                    len(users),
                    flush=True,
                )
    base_recs = torch.cat(pieces[0.0])
    base_metrics = covariance.corrected_metrics_sparse(
        base_recs[context["valid"]], context, counts, head, tail, *seen.shape
    )
    old = pd.read_csv(six.OUT / "runs" / directory.name / "results.tsv", sep="\t")
    old_base = old[old.alpha.eq(0)].iloc[0]
    for key, value in base_metrics.items():
        if not np.isclose(value, old_base[key], atol=1e-10, rtol=1e-7):
            raise ValueError(f"Baseline differs from six-method comparison: {key}")
    rows = []
    for alpha in ALPHAS:
        recs = torch.cat(pieces[alpha])
        if recs.sort(1).values.diff(dim=1).eq(0).any():
            raise ValueError("Duplicate recommendation")
        if np.asarray(
            seen[np.repeat(np.arange(len(users)), 10), recs.numpy().ravel()]
        ).sum():
            raise ValueError("Observed item recommended")
        metrics = covariance.corrected_metrics_sparse(
            recs[context["valid"]], context, counts, head, tail, *seen.shape
        )
        row = {
            "run_id": directory.name,
            "dataset": manifest["dataset"],
            "split": manifest["split"],
            "seed": manifest["seed"],
            "epochs": manifest["epochs"],
            "checkpoint_epoch": state["epoch"],
            "method": METHOD,
            "alpha": alpha,
            "eta": 1.0,
            "top_k": 10,
            **metrics,
        }
        for key, relative in discovery.RELATIVE.items():
            sign = -1 if relative.endswith("reduction_pct") else 1
            row[relative] = (
                sign * 100 * (metrics[key] / base_metrics[key] - 1)
                if base_metrics[key]
                else np.nan
            )
        row["ndcg_loss_pct"] = 100 * (1 - metrics["nDCG"] / base_metrics["nDCG"])
        row["ndcg_binary_loss_pct"] = -row["ndcg_gain_pct"]
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(result_path, sep="\t", index=False)
    diagnostic = pd.concat(diagnostics, ignore_index=True)
    diagnostic.to_csv(destination / "direction_diagnostics.tsv", sep="\t", index=False)
    eligible = diagnostic.eligible_local_direction.to_numpy()
    eligible_valid = eligible[context["valid"]]
    discovery.save_json(
        destination / "checks.json",
        {
            "settings": SETTINGS,
            "source_sha256": sources,
            "baseline_matches_six_methods": True,
            "no_duplicates": True,
            "no_seen_items": True,
            "eligible_users": int(eligible.sum()),
            "total_users": len(eligible),
            "eligible_evaluated_users": int(eligible_valid.sum()),
            "evaluated_users": len(eligible_valid),
            "fallback_ratio_evaluated": float(1 - eligible_valid.mean()),
            "test_descriptive": True,
            "sources_unchanged": all(
                discovery.digest(directory / name) == digest
                for name, digest in sources.items()
            ),
        },
    )
    print(
        "completed",
        directory.name,
        "fallback",
        round(1 - eligible_valid.mean(), 4),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-compute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(six.OUT / "all_results.tsv", sep="\t")
    additions = []
    for run_id in sorted(base.run_id.unique()):
        directory = discovery.OUT / run_id
        if args.skip_compute:
            additions.append(
                pd.read_csv(OUT / "runs" / run_id / "results.tsv", sep="\t")
            )
        else:
            additions.append(run_one(directory))
    extra = pd.concat(additions, ignore_index=True)
    extra.to_csv(OUT / "personalized_results.tsv", sep="\t", index=False)
    all_data = pd.concat([base, extra], ignore_index=True)
    all_data.to_csv(OUT / "all_results.tsv", sep="\t", index=False, na_rep="NA")
    for dataset, split, epochs in (
        all_data[["dataset", "split", "epochs"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ):
        print(
            six.plot_group(
                all_data, dataset, split, epochs, METHODS, OUT, "seven_methods"
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
