#!/usr/bin/env python3
"""Audit the surprising ML100K BPR temperature curves without training or report edits.

Compare validation/test on the five frozen seeds, independently verify binary
nDCG, and inspect candidate concentration, geometry and the sampled BPR loss.
The previously viewed test remains exploratory; see the output README.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.plots import plot_publication_temperature_tradeoffs as temp
from scripts.training.train_publication_backbones import negative_samples

OUT = temp.OUT / "mechanism_100k"
DIAGNOSTIC_ALPHAS = (0.4, 0.8)


def independent_ndcg(rankings, target, k=10):
    """Use sets and explicit discounts, not the shared sparse metric evaluator."""
    discounts = 1 / np.log2(np.arange(2, k + 2))
    result = []
    for uid, group in target.groupby("uidx", sort=True):
        relevant = set(group.iidx)
        hits = np.array([item in relevant for item in rankings[int(uid), :k]])
        result.append(
            float(hits @ discounts / discounts[: min(k, len(relevant))].sum())
        )
    return np.array(result)


def sampled_training_loss(case, users, negative):
    """One frozen uniform negative per train pair; interaction-weighted objective."""
    u = users[torch.from_numpy(case.train.uidx.to_numpy(copy=True))]
    positive = case.items[torch.from_numpy(case.train.iidx.to_numpy(copy=True))]
    n = case.items[torch.from_numpy(negative)]
    ranking = F.softplus((u * (n - positive)).sum(1)).mean()
    regularization = (
        0.5
        * case.manifest["reg_weight"]
        * (u.square().sum(1) + positive.square().sum(1) + n.square().sum(1)).mean()
    )
    return float(ranking), float(ranking + regularization)


def geometry(case, phase, target):
    ids = case.ctx["top"][:, :200]
    scores = (case.users[:, None] * case.items[ids]).sum(2)
    relevance = np.zeros(ids.shape, dtype=bool)
    for uid, group in target.groupby("uidx", sort=True):
        relevance[int(uid)] = np.isin(ids[int(uid)].numpy(), group.iidx)
    relevance = torch.from_numpy(relevance)
    rows = []
    for method, multiplier in temp.TEMPERATURES.items():
        weights = (
            torch.full_like(scores, 1 / 200)
            if multiplier is None
            else (scores / (case.ctx["temperature"][:, None] * multiplier)).softmax(1)
        )
        mean = (weights[:, :, None] * case.items[ids]).sum(1)
        residual = case.profile - mean
        actual_mean = case.ctx["means"][
            "default" if method == "residual" else method[9:]
        ]
        # Elementwise dot products and BLAS reductions differ slightly in float32.
        if not torch.allclose(mean, actual_mean, rtol=1e-5, atol=2e-6):
            raise ValueError(
                "Independent candidate mean does not reproduce implementation"
            )
        original = case.ctx["r"]
        values = {
            "effective_candidates": 1 / weights.square().sum(1),
            "top1_weight": weights[:, 0],
            "top10_weight": weights[:, :10].sum(1),
            "weight_on_heldout_relevant_candidates": (weights * relevance).sum(1),
            "cosine_residual_user": F.cosine_similarity(residual, case.users),
            "cosine_residual_history": F.cosine_similarity(residual, case.profile),
            "cosine_residual_original": F.cosine_similarity(residual, original),
            "residual_to_history_norm": residual.norm(dim=1) / case.profile.norm(dim=1),
        }
        rows.append(
            {
                "phase": phase,
                "method": method,
                "candidate_mean_max_abs_error": float((mean - actual_mean).abs().max()),
                **{name: float(value.mean()) for name, value in values.items()},
            }
        )
    return rows


def run_one(source):
    out = OUT / source.name
    out.mkdir(parents=True, exist_ok=True)
    case = temp.TemperatureCase(source)
    files = ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    hashes = {name: temp.old.digest(source / name) for name in files}
    pairs = {}
    for phase in ("train", "validation", "test"):
        frame = pd.read_csv(source / f"{phase}.tsv", sep="\t")
        pairs[phase] = set(zip(frame.uidx, frame.iidx))
        if len(pairs[phase]) != len(frame):
            raise ValueError("Duplicate user-item interaction")
    if any(
        pairs[a] & pairs[b]
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
    ):
        raise ValueError("User-item interactions overlap across splits")
    saved = pd.read_csv(temp.OUT / "runs" / source.name / "results.tsv", sep="\t")
    configs = temp.curve_configs()
    for method in ("history", "negative_only"):
        for alpha in DIAGNOSTIC_ALPHAS:
            configs[f"{method}:{alpha:g}"] = {"method": method, "alpha": alpha}
    negative = negative_samples(
        np.random.default_rng(8128), case.train.uidx.to_numpy(), case.seen_train
    )
    base_rank_loss, base_loss = sampled_training_loss(case, case.users, negative)
    metrics, geometries, losses, decompositions, shifts = [], [], [], [], []
    maximum_error = 0.0
    for phase in ("validation", "test"):
        target = pd.read_csv(source / f"{phase}.tsv", sep="\t")
        case.make_context(phase)
        geometries.extend(geometry(case, phase, target))
        with torch.no_grad():
            ranks, moves, times = temp.study.recommend(case, configs, out, phase)
        df, _ = temp.study.evaluate_rankings(case, ranks, target, configs, moves, times)
        df["phase"] = phase
        metrics.append(df)
        base_user = independent_ndcg(ranks["baseline"], target)
        if not np.isclose(
            base_user.mean(),
            df[df.config.eq("baseline") & df.top_k.eq(10)].nDCG_binary.iloc[0],
        ):
            raise ValueError("Independent baseline nDCG differs")
        for key, spec in configs.items():
            for k in (10, 20):
                actual = float(independent_ndcg(ranks[key], target, k).mean())
                recorded = float(
                    df[df.config.eq(key) & df.top_k.eq(k)].nDCG_binary.iloc[0]
                )
                maximum_error = max(maximum_error, abs(actual - recorded))
                if abs(actual - recorded) > 1e-12:
                    raise ValueError("Independent nDCG differs from shared evaluation")
            if spec["alpha"] not in DIAGNOSTIC_ALPHAS:
                continue
            values = independent_ndcg(ranks[key], target)
            delta = values - base_user
            discounts = 1 / np.log2(np.arange(2, 12))
            replacement, position = [], []
            for uid, group in target.groupby("uidx", sort=True):
                relevant = set(group.iidx)
                before = {
                    item: discounts[pos]
                    for pos, item in enumerate(ranks["baseline"][uid, :10])
                    if item in relevant
                }
                after = {
                    item: discounts[pos]
                    for pos, item in enumerate(ranks[key][uid, :10])
                    if item in relevant
                }
                idcg = discounts[: min(10, len(relevant))].sum()
                replacement.append(
                    (
                        sum(after[i] for i in after.keys() - before.keys())
                        - sum(before[i] for i in before.keys() - after.keys())
                    )
                    / idcg
                )
                position.append(
                    sum(after[i] - before[i] for i in before.keys() & after.keys())
                    / idcg
                )
            if not np.allclose(delta, np.array(replacement) + position, atol=1e-12):
                raise ValueError("nDCG decomposition does not sum to the gain")
            decompositions.append(
                {
                    "phase": phase,
                    "method": spec["method"],
                    "alpha": spec["alpha"],
                    "replacement_gain_pct": 100
                    * np.mean(replacement)
                    / base_user.mean(),
                    "position_gain_pct": 100 * np.mean(position) / base_user.mean(),
                    "helped_users": int((delta > 1e-12).sum()),
                    "hurt_users": int((delta < -1e-12).sum()),
                }
            )
            if phase == "test":
                d, _ = case.correction(spec, 0, len(case.users))
                ranking_loss, loss = sampled_training_loss(
                    case, case.users + d, negative
                )
                losses.append(
                    {
                        "method": spec["method"],
                        "alpha": spec["alpha"],
                        "sampled_ranking_loss": ranking_loss,
                        "sampled_total_loss": loss,
                        "ranking_loss_change_pct": 100
                        * (ranking_loss / base_rank_loss - 1),
                        "total_loss_change_pct": 100 * (loss / base_loss - 1),
                    }
                )
        if phase == "test":
            keys = ["config", "top_k"]
            new = df[df.method.isin(["baseline", *temp.METHODS])].sort_values(keys)
            previous = saved.sort_values(keys)
            if (
                not new[keys]
                .reset_index(drop=True)
                .equals(previous[keys].reset_index(drop=True))
            ):
                raise ValueError("Cached grid differs")
            for column in ["nDCG_binary", *temp.old.RELATIVE.values()]:
                if not np.allclose(
                    new[column], previous[column], atol=1e-10, rtol=1e-7
                ):
                    raise ValueError(f"Cached test metric differs: {column}")
        shifts.append(
            {
                "phase": phase,
                "targets": len(target),
                "mean_target_logpop": float(
                    case.counts[target.iidx.to_numpy()].log().mean()
                ),
                "tail_fraction": float(np.isin(target.iidx, case.tail.numpy()).mean()),
            }
        )
    selection_configs = {
        key: spec
        for key, spec in configs.items()
        if spec["method"] in ("baseline", *temp.METHODS)
    }
    selection, _ = temp.study.select(
        metrics[0][metrics[0].method.isin(["baseline", *temp.METHODS])],
        selection_configs,
    )
    chosen = []
    for key, spec in selection.items():
        rowkey = "baseline" if spec.get("noop") else key
        row = metrics[1][metrics[1].config.eq(rowkey) & metrics[1].top_k.eq(10)].iloc[0]
        chosen.append(
            {
                "method": spec["method"],
                "alpha": spec["alpha"],
                "noop": spec.get("noop", False),
                **{name: row[name] for name in temp.old.RELATIVE.values()},
            }
        )
    data = pd.concat(metrics, ignore_index=True)
    data["seed"] = case.manifest["seed"]
    for name, frame in [
        ("metrics", data),
        ("geometry", pd.DataFrame(geometries)),
        ("training_loss", pd.DataFrame(losses)),
        ("contributions", pd.DataFrame(decompositions)),
        ("target_shift", pd.DataFrame(shifts)),
        ("validation_selected", pd.DataFrame(chosen)),
    ]:
        frame["seed"] = case.manifest["seed"]
        frame.to_csv(out / f"{name}.tsv", sep="\t", index=False)
    if {name: temp.old.digest(source / name) for name in files} != hashes:
        raise ValueError("Frozen sources changed")
    temp.old.save_json(
        out / "checks.json",
        {
            "sources": hashes,
            "independent_ndcg_max_error": maximum_error,
            "test_curves_reproduced": True,
            "candidate_means_reproduced": True,
            "sources_unchanged": True,
            "disjoint_user_item_pairs": True,
            "training_negative_seed": 8128,
            "no_training": True,
            "test_already_explored": True,
        },
    )
    print("AUDITED", source.name, flush=True)


def summarize():
    for name in (
        "metrics",
        "geometry",
        "training_loss",
        "contributions",
        "target_shift",
        "validation_selected",
    ):
        paths = sorted(OUT.glob(f"*/{name}.tsv"))
        if len(paths) != 5:
            raise ValueError("Expected five training seeds")
        data = pd.concat([pd.read_csv(p, sep="\t") for p in paths], ignore_index=True)
        data.to_csv(OUT / f"{name}.tsv", sep="\t", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = pd.read_csv(OUT / "metrics.tsv", sep="\t")
    fixed = metrics[metrics.alpha.isin(DIAGNOSTIC_ALPHAS)]
    fixed.groupby(["phase", "method", "alpha", "top_k"])[
        ["nDCG_binary", *temp.old.RELATIVE.values()]
    ].agg(["mean", "std"]).to_csv(OUT / "fixed_alpha_summary.tsv", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True)
    for ax, alpha in zip(axes, DIAGNOSTIC_ALPHAS):
        for phase, color in [("validation", "#2678b2"), ("test", "#a3262a")]:
            values = metrics[
                metrics.alpha.eq(alpha) & metrics.top_k.eq(10) & metrics.phase.eq(phase)
            ]
            grouped = (
                values.groupby("method")
                .ndcg_gain_pct.agg(["mean", "std"])
                .reindex(temp.METHODS)
            )
            x = np.arange(len(temp.METHODS))
            ax.plot(x, grouped["mean"], "-o", color=color, label=phase)
            ax.fill_between(
                x,
                grouped["mean"] - grouped["std"],
                grouped["mean"] + grouped["std"],
                color=color,
                alpha=0.13,
            )
        ax.axhline(0, color="#333333", lw=1)
        ax.set_xticks(x, ["0.5", "1", "1.5", "2", "2.5", "3", "4", "uniform"])
        ax.set_xlabel("Temperature multiplier")
        ax.set_title(f"Fixed alpha = {alpha:g}")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Binary nDCG@10 gain (%)")
    axes[0].legend()
    fig.suptitle(
        "MovieLens 100K BPR: validation and test react differently\nFive training seeds; shading = one standard deviation across seeds"
    )
    fig.tight_layout()
    fig.savefig(OUT / "validation_test.png", dpi=170)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for path in temp.curves.replicas():
        meta = json.loads((path / "manifest.json").read_text())
        if (meta["dataset"], meta["split"], meta["model"]) == (
            "movielens_100k",
            "temporal",
            "bpr",
        ):
            paths.append(path)
    if len(paths) != 5:
        raise ValueError("Expected the five ML100K per-user temporal BPR checkpoints")
    with torch.no_grad():
        for path in paths:
            run_one(path)
    summarize()


if __name__ == "__main__":
    main()
