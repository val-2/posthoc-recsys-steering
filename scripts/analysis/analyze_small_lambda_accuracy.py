#!/usr/bin/env python3
"""Explain small-lambda accuracy changes on frozen checkpoints, without training.

Reuse production transforms, ranking and sparse evaluation. Test all historical
norm-preserving strengths (not just the observed winner); exact attenuation is a
fixed-parameter mechanism control. Output per-user decompositions, paired tests,
pointwise bootstrap intervals and PNG diagnostics, separate from old results.
The --ranking-mechanism mode instead describes seed-123 and temporal top-10
changes at fixed lambda without statistical inference or retraining.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from scripts.steering import run_covariance_aware_attenuation as experiment
from scripts.common.thesis_recsys_common import cleanup_static_figures

OUT_DIR = experiment.ROOT / "experiments/steering/small_lambda_accuracy"
NP_METHOD = "axis_attenuation_norm_preserve"
STRENGTHS = tuple(round(i * 0.05, 2) for i in range(21))
CONTROL_STRENGTHS = (0.0, 0.05, 0.10, 0.15, 0.20)
METRICS = ("binary", "graded")
COMPONENTS = (
    "Relevant items entering",
    "Relevant items leaving",
    "Retained items moving",
)


def holm_adjust(pvalues):
    """Holm's step-down family-wise correction, including non-winning points."""
    values = np.asarray(pvalues, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(values)
    result = np.empty_like(values)
    result[order] = np.minimum(
        1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    )
    return result


def paired_bootstrap(delta, reference_mean, resamples, seed):
    """Exact empirical mean bootstrap via multiplicities of equal differences.

    Multinomial counts are equivalent to resampling user differences with
    replacement, including unchanged users. Percentage intervals scale the
    absolute mean difference by the FIXED observed baseline, not a random ratio.
    """
    delta = np.asarray(delta, dtype=float)
    values, counts = np.unique(delta, return_counts=True)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, resamples, 128):
        sampled = rng.multinomial(
            len(delta), counts / len(delta), size=min(128, resamples - start)
        )
        means.append(sampled @ values / len(delta))
    low, high = np.quantile(np.concatenate(means), [0.025, 0.975])
    return (
        float(low),
        float(high),
        float(low / reference_mean * 100),
        float(high / reference_mean * 100),
    )


def ranking_contributions(recs, context):
    rows = np.broadcast_to(np.arange(len(recs))[:, None], recs.shape).copy()
    ratings = context["target"][rows, recs.copy()].toarray().reshape(recs.shape)
    hits = ratings > 0
    gains = np.stack((hits.astype(float), np.where(hits, np.exp2(ratings + 1) - 1, 0)))
    ideal = np.stack((context["binary_idcg"], context["graded_idcg"]))
    contributions = gains * context["discounts"][None, None, :] / ideal[:, :, None]
    return contributions, hits


def decompose_rankings(before, after, context):
    """An exact additive DCG/IDCG decomposition; not a causal attribution."""
    old, old_hits = ranking_contributions(before, context)
    new, new_hits = ranking_contributions(after, context)
    shared_old = (before[:, :, None] == after[:, None, :]).any(2)
    shared_new = (after[:, :, None] == before[:, None, :]).any(2)
    entering = (new * ~shared_new[None]).sum(2)
    leaving = -(old * ~shared_old[None]).sum(2)
    retained = (new * shared_new[None]).sum(2) - (old * shared_old[None]).sum(2)
    parts = np.stack((entering, leaving, retained), axis=-1)
    delta = new.sum(2) - old.sum(2)
    np.testing.assert_allclose(parts.sum(-1), delta, atol=1e-14, rtol=1e-12)
    return {
        "baseline": old.sum(2),
        "after": new.sum(2),
        "delta": delta,
        "components": parts,
        "relevant_entering": (new_hits & ~shared_new).sum(1),
        "relevant_leaving": (old_hits & ~shared_old).sum(1),
        "shared_items": shared_old.sum(1),
    }


def summarize(delta, baseline, bootstrap_resamples, seed):
    n = len(delta)
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(n))
    if se == 0:
        p = 1.0 if mean == 0 else 0.0
    else:
        p = float(stats.ttest_1samp(delta, 0, alternative="two-sided").pvalue)
    reference = float(baseline.mean())
    radius = float(stats.t.ppf(0.975, n - 1) * se)
    row = {
        "n_users": n,
        "baseline_ndcg": reference,
        "after_ndcg": reference + mean,
        "delta_ndcg": mean,
        "gain_pct": mean / reference * 100,
        "ci95_low_pct": (mean - radius) / reference * 100,
        "ci95_high_pct": (mean + radius) / reference * 100,
        "p_raw": p,
        "improved_users": int((delta > 1e-12).sum()),
        "worse_users": int((delta < -1e-12).sum()),
        "unchanged_users": int((np.abs(delta) <= 1e-12).sum()),
        "bootstrap_low_pct": np.nan,
        "bootstrap_high_pct": np.nan,
    }
    if bootstrap_resamples:
        low, high, low_pct, high_pct = paired_bootstrap(
            delta, reference, bootstrap_resamples, seed
        )
        row.update(
            bootstrap_low=low,
            bootstrap_high=high,
            bootstrap_low_pct=low_pct,
            bootstrap_high_pct=high_pct,
        )
    return row


def assert_valid_rankings(recs, seen):
    if (
        recs.ndim != 2
        or recs.shape[1] not in (10, 20)
        or np.any(np.diff(np.sort(recs, axis=1), axis=1) == 0)
    ):
        raise AssertionError("Incomplete or duplicated rankings")
    rows = np.broadcast_to(np.arange(len(recs))[:, None], recs.shape).copy()
    if seen[rows, recs.copy()].sum() != 0:
        raise AssertionError("Train items in rankings")


def run_one(run, out_dir, resamples):
    source = (
        experiment.ROOT / "experiments/steering/topk_sensitivity/runs" / run["run_id"]
    )
    metadata = json.loads((source / "metadata.json").read_text())
    historical = pd.read_csv(source / "results.tsv", sep="\t")
    train, test, raw_users, raw_items = experiment.steering.load_split(
        Path(metadata["train_split"]), Path(metadata["test_split"])
    )
    state = torch.load(metadata["checkpoint"], map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    users, items = (
        state["user_embedding.weight"].float(),
        state["item_embedding.weight"][:-1].float(),
    )
    if len(users) != len(raw_users) or len(items) != len(raw_items):
        raise ValueError("Checkpoint/split mismatch")
    counts = torch.bincount(
        torch.as_tensor(train.iidx.to_numpy().copy()), minlength=len(items)
    ).float()
    head, tail = experiment.steering.compute_head_tail(
        counts, experiment.steering.POP_RATIO
    )
    axis = experiment.popularity_axis(items, head, tail)
    contexts = {
        k: experiment.sparse_eval_context(test, len(users), len(items), top_k=k)
        for k in (10, 20)
    }
    valid = contexts[20]["valid"]
    transforms = {
        (NP_METHOD, strength): experiment.attenuate_axis(items, axis, strength, True)
        for strength in STRENGTHS
    }
    batch = len(users) if run["split"] == "random_holdout" else 256
    ranked = experiment.batched_transformed_topk(
        users, items, train, valid, transforms, top_k=20, batch_size=batch
    )
    centered = (items.double() - items.double().mean(0)) @ axis.double()
    specs = {"axis_original": (users.double() @ axis.double(), centered, axis.double())}
    ranked.update(
        experiment.batched_topk(
            users,
            items,
            train,
            valid,
            specs,
            top_k=20,
            batch_size=256 if run["run_id"] == experiment.AMAZON_RUN_ID else len(users),
            strengths=CONTROL_STRENGTHS,
        )
    )
    baseline = ranked[(NP_METHOD, 0.0)].numpy()
    np.testing.assert_array_equal(baseline, ranked[("axis_original", 0.0)].numpy())
    seen = experiment.sparse.csr_matrix(
        (np.ones(len(train)), (train.uidx, train.iidx)), shape=(len(users), len(items))
    )[valid]
    rows, caches, checks = [], [], []
    keys = sorted(ranked)
    for config_index, (method, strength) in enumerate(keys):
        recs = ranked[(method, strength)].numpy()
        assert_valid_rankings(recs, seen)
        cache_parts, cache_delta = [], []
        for k in (10, 20):
            diagnostics = decompose_rankings(baseline[:, :k], recs[:, :k], contexts[k])
            cache_parts.append(diagnostics["components"])
            cache_delta.append(diagnostics["delta"])
            for metric_index, metric in enumerate(METRICS):
                observed = float(diagnostics["after"][metric_index].mean())
                previous = historical[
                    (historical.method == method)
                    & (historical.top_k == k)
                    & (historical.parameter_value == strength)
                ]
                column = "nDCG_binary" if metric == "binary" else "nDCG"
                if len(previous) != 1:
                    raise ValueError("Missing or duplicated historical configuration")
                error = abs(observed - float(previous.iloc[0][column]))
                if error > 1e-12:
                    raise AssertionError(
                        f"Historical nDCG mismatch: {run['run_id']} {method} {strength}: {error}"
                    )
                checks.append(
                    {
                        "run_id": run["run_id"],
                        "method": method,
                        "lambda": strength,
                        "top_k": k,
                        "metric": metric,
                        "historical_abs_error": error,
                    }
                )
                info = summarize(
                    diagnostics["delta"][metric_index],
                    diagnostics["baseline"][metric_index],
                    resamples if 0 < strength <= 0.15 else 0,
                    seed=42000 + config_index * 4 + k + metric_index,
                )
                parts = diagnostics["components"][metric_index].mean(0)
                rows.append(
                    {
                        **run,
                        "method": method,
                        "lambda": strength,
                        "top_k": k,
                        "metric": metric,
                        **info,
                        **{
                            f"component_{name}_pct": value / info["baseline_ndcg"] * 100
                            for name, value in zip(
                                ("entering", "leaving", "retained"), parts
                            )
                        },
                        "relevant_entering_total": int(
                            diagnostics["relevant_entering"].sum()
                        ),
                        "relevant_leaving_total": int(
                            diagnostics["relevant_leaving"].sum()
                        ),
                        "shared_items_pct": float(
                            diagnostics["shared_items"].mean() / k * 100
                        ),
                    }
                )
        caches.append((cache_delta, cache_parts))
    run_dir = out_dir / "runs" / run["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        run_dir / "per_user.npz",
        user_indices=valid,
        methods=np.array([key[0] for key in keys]),
        strengths=np.array([key[1] for key in keys]),
        delta=np.array([cache[0] for cache in caches]),
        components=np.array([cache[1] for cache in caches]),
    )
    pd.DataFrame(rows).to_csv(run_dir / "results.tsv", sep="\t", index=False)
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "run": run,
                "source": str(source),
                "checkpoint": metadata["checkpoint"],
                "checkpoint_sha256": hashlib.sha256(
                    Path(metadata["checkpoint"]).read_bytes()
                ).hexdigest(),
                "train_split": metadata["train_split"],
                "test_split": metadata["test_split"],
                "norm_preserving_grid": STRENGTHS,
                "exact_control_grid": CONTROL_STRENGTHS,
                "valid_users": len(valid),
                "primary_metric": "binary_nDCG",
                "secondary_metric": "historical_graded_nDCG",
                "bootstrap_resamples": resamples,
                "bootstrap": "paired user differences; percentile pointwise CI",
                "array_layout": "config, cutoff [10,20], metric [binary,graded], user, optional component [entering,leaving,retained]",
                "scope": "exploratory retrospective diagnosis, not parameter selection or an independent final evaluation",
            },
            indent=2,
        )
        + "\n"
    )
    precision_rows = []
    if run["run_id"] == "movielens_1m_seed_42":
        q64, p64, b64 = items.double(), users.double(), axis.double()
        double_transforms = {
            (NP_METHOD, lam): experiment.attenuate_axis(q64, b64, lam, True)
            for lam in (0.0, 0.05, 0.1, 0.15)
        }
        double_ranked = experiment.batched_transformed_topk(
            p64, q64, train, valid, double_transforms, top_k=20, batch_size=256
        )
        double_baseline = double_ranked[(NP_METHOD, 0.0)].numpy()
        for lam in (0.0, 0.05, 0.1, 0.15):
            for k in (10, 20):
                diagnostics = decompose_rankings(
                    double_baseline[:, :k],
                    double_ranked[(NP_METHOD, lam)].numpy()[:, :k],
                    contexts[k],
                )
                single = ranked[(NP_METHOD, lam)].numpy()[:, :k]
                double = double_ranked[(NP_METHOD, lam)].numpy()[:, :k]
                overlap = (single[:, :, None] == double[:, None, :]).any(2).mean() * 100
                for j, metric in enumerate(METRICS):
                    precision_rows.append(
                        {
                            "run_id": run["run_id"],
                            "lambda": lam,
                            "top_k": k,
                            "metric": metric,
                            "gain_float64_pct": float(
                                diagnostics["delta"][j].mean()
                                / diagnostics["baseline"][j].mean()
                                * 100
                            ),
                            "shared_items_float32_float64_pct": float(overlap),
                        }
                    )
    return rows, checks, precision_rows


def plot_run(frame, figures):
    """Reuse the thesis Matplotlib style; two nonduplicated diagnostic figures."""
    run_id = frame.run_id.iloc[0]
    label = run_id.replace("movielens_1m", "MovieLens 1M").replace(
        "movielens_100k", "MovieLens 100K"
    )
    label = label.replace(
        "amazon_video_games_2014_5core", "Amazon Video Games 5-core"
    ).replace("_", " ")
    colors = {
        NP_METHOD: experiment.NORMALIZED_OVERLAY_COLORS[NP_METHOD],
        "axis_original": experiment.COLORS["axis_original"],
    }
    labels = {
        NP_METHOD: "attenuation on b (norm-preserving)",
        "axis_original": "attenuation on b",
    }
    zoom = frame[frame["lambda"].between(0, 0.15)]
    fig, axes = experiment.plt.subplots(
        2, 2, figsize=(13, 8), sharex=True, sharey="row"
    )
    for row, metric in enumerate(METRICS):
        for col, k in enumerate((20, 10)):
            ax = axes[row, col]
            experiment.configure(ax)
            # The linear control has much larger losses and would hide the tiny
            # NP effects. Keep it in the inference tables, not on the zoom scale.
            for method in (NP_METHOD,):
                data = zoom[
                    (zoom.metric == metric)
                    & (zoom.top_k == k)
                    & (zoom.method == method)
                ].sort_values("lambda")
                low = data.bootstrap_low_pct.fillna(0).to_numpy()
                high = data.bootstrap_high_pct.fillna(0).to_numpy()
                ax.plot(
                    data["lambda"],
                    data.gain_pct,
                    "o-",
                    color=colors[method],
                    label=labels[method],
                )
                ax.fill_between(
                    data["lambda"], low, high, color=colors[method], alpha=0.13
                )
            ax.set_title(f"Top-{k} - {metric} nDCG")
            ax.set_ylabel("nDCG change vs baseline (%)")
            ax.set_xticks([0, 0.05, 0.1, 0.15])
            if row == 1:
                ax.set_xlabel("Attenuation strength lambda")
    fig.suptitle(f"{label} - small-lambda accuracy", fontsize=17, weight="bold", y=0.99)
    fig.text(
        0.5,
        0.94,
        "Pointwise 95% paired-bootstrap intervals; positive = accuracy gain.",
        ha="center",
        color="#64748b",
    )
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(figures / f"{run_id}_accuracy_zoom.png", dpi=160)
    experiment.plt.close(fig)
    fig, axes = experiment.plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, k in zip(axes, (20, 10)):
        data = zoom[
            (zoom.method == NP_METHOD)
            & (zoom.metric == "binary")
            & (zoom.top_k == k)
            & (zoom["lambda"] > 0)
        ].sort_values("lambda")
        positions = np.arange(len(data))
        for j, (name, color) in enumerate(
            zip(("entering", "leaving", "retained"), ("#0f766e", "#c2415d", "#2563eb"))
        ):
            ax.bar(
                positions + (j - 1) * 0.23,
                data[f"component_{name}_pct"],
                width=0.23,
                label=COMPONENTS[j],
                color=color,
            )
        ax.scatter(
            positions,
            data.gain_pct,
            color="#111827",
            marker="D",
            label="Net nDCG change",
            zorder=5,
        )
        experiment.configure(ax)
        ax.set_xticks(positions, [f"{value:.2f}" for value in data["lambda"]])
        ax.set_xlabel("Attenuation strength lambda")
        ax.set_title(f"Top-{k}")
        ax.set_ylabel("Contribution to nDCG change (%)")
    fig.suptitle(
        f"{label} - where the norm-preserving change comes from",
        fontsize=16,
        weight="bold",
        y=0.99,
    )
    handles, names = axes[0].get_legend_handles_labels()
    order = [names.index(name) for name in (*COMPONENTS, "Net nDCG change")]
    handles, names = [handles[i] for i in order], [names[i] for i in order]
    fig.legend(
        handles,
        names,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.savefig(figures / f"{run_id}_ranking_contributions.png", dpi=160)
    experiment.plt.close(fig)


def describe_transition(before, after, context, reference):
    """Describe ranking changes, with a fixed BPR denominator and no inference."""
    diagnostics = decompose_rankings(before, after, context)
    _, old_hits = ranking_contributions(before, context)
    _, new_hits = ranking_contributions(after, context)
    shared = before[:, :, None] == after[:, None, :]
    entries = int((~shared.any(1)).sum())
    exits = int((~shared.any(2)).sum())
    old_position = np.arange(before.shape[1])[None, :, None]
    new_position = np.arange(after.shape[1])[None, None, :]
    retained_relevant = shared & old_hits[:, :, None]
    common = {
        "n_users": len(before),
        "entering_total": entries,
        "leaving_total": exits,
        "relevant_entering_total": int(diagnostics["relevant_entering"].sum()),
        "relevant_leaving_total": int(diagnostics["relevant_leaving"].sum()),
        "nonrelevant_entering_total": entries
        - int(diagnostics["relevant_entering"].sum()),
        "nonrelevant_leaving_total": exits - int(diagnostics["relevant_leaving"].sum()),
        "before_hits": int(old_hits.sum()),
        "after_hits": int(new_hits.sum()),
        "retained_relevant_up": int(
            (retained_relevant & (old_position > new_position)).sum()
        ),
        "retained_relevant_down": int(
            (retained_relevant & (old_position < new_position)).sum()
        ),
        "shared_items_pct": float(
            diagnostics["shared_items"].mean() / before.shape[1] * 100
        ),
    }
    rows = []
    for j, metric in enumerate(METRICS):
        denominator = float(reference[j])
        delta = diagnostics["delta"][j]
        parts = diagnostics["components"][j].mean(0) / denominator * 100
        net = float(delta.mean() / denominator * 100)
        np.testing.assert_allclose(parts.sum(), net, atol=1e-10)
        rows.append(
            {
                **common,
                "metric": metric,
                "baseline_ndcg": denominator,
                "before_ndcg": float(diagnostics["baseline"][j].mean()),
                "after_ndcg": float(diagnostics["after"][j].mean()),
                "gain_pct": net,
                "improved_users": int((delta > 1e-12).sum()),
                "worse_users": int((delta < -1e-12).sum()),
                "unchanged_users": int((np.abs(delta) <= 1e-12).sum()),
                **{
                    f"component_{name}_pct": float(value)
                    for name, value in zip(("entering", "leaving", "retained"), parts)
                },
            }
        )
    return rows, diagnostics


def run_ranking_mechanism(out_dir, skip_compute):
    """A small descriptive ablation: only normalization changes within each run."""
    strengths = (0.0, 0.05, 0.10, 0.15)
    sources = (
        (
            "movielens_1m_seed_123",
            "random_holdout",
            123,
            experiment.ROOT / "experiments/steering/norm_preserving_second_seed",
        ),
        (
            "movielens_1m_temporal_seed_42",
            "temporal_holdout",
            42,
            experiment.ROOT
            / "experiments/steering/topk_sensitivity/runs/movielens_1m_temporal_seed_42",
        ),
    )
    if not skip_compute:
        rows, metric_rows, checks, examples, provenance = [], [], [], [], []
        for run_id, split, seed, source in sources:
            print(f"Describing {run_id}", flush=True)
            metadata = json.loads((source / "metadata.json").read_text())
            train, test, raw_users, raw_items = experiment.steering.load_split(
                Path(metadata["train_split"]), Path(metadata["test_split"])
            )
            state = torch.load(
                metadata["checkpoint"], map_location="cpu", weights_only=False
            )["state_dict"]
            users, items = (
                state["user_embedding.weight"].float(),
                state["item_embedding.weight"][:-1].float(),
            )
            if len(users) != len(raw_users) or len(items) != len(raw_items):
                raise ValueError("Checkpoint/split mismatch")
            counts = torch.bincount(
                torch.as_tensor(train.iidx.to_numpy().copy()), minlength=len(items)
            ).float()
            head, tail = experiment.steering.compute_head_tail(
                counts, experiment.steering.POP_RATIO
            )
            axis = experiment.popularity_axis(items, head, tail)
            context = experiment.sparse_eval_context(
                test, len(users), len(items), top_k=10
            )
            transforms = {
                (method, strength): experiment.attenuate_axis(
                    items, axis, strength, method == NP_METHOD
                )
                for method in (NP_METHOD, "axis_original")
                for strength in strengths
            }
            for strength in strengths:
                exact = transforms[("axis_original", strength)]
                expected = experiment.steering.normalize_rows(exact) * items.norm(
                    dim=1, keepdim=True
                )
                if strength > 0:
                    torch.testing.assert_close(
                        transforms[(NP_METHOD, strength)], expected, rtol=0, atol=0
                    )
                torch.testing.assert_close(
                    transforms[(NP_METHOD, strength)].norm(dim=1),
                    items.norm(dim=1),
                    rtol=1e-5,
                    atol=1e-6,
                )
            ranked = experiment.batched_transformed_topk(
                users,
                items,
                train,
                context["valid"],
                transforms,
                top_k=10,
                batch_size=len(users) if split == "random_holdout" else 256,
            )
            baseline = ranked[(NP_METHOD, 0.0)].numpy()
            np.testing.assert_array_equal(
                baseline, ranked[("axis_original", 0.0)].numpy()
            )
            base_contributions, _ = ranking_contributions(baseline, context)
            reference = base_contributions.sum(2).mean(1)
            baseline_metrics = experiment.corrected_metrics_sparse(
                torch.from_numpy(baseline),
                context,
                counts,
                head,
                tail,
                len(users),
                len(items),
            )
            seen = experiment.sparse.csr_matrix(
                (np.ones(len(train)), (train.uidx, train.iidx)),
                shape=(len(users), len(items)),
            )[context["valid"]]
            historical = pd.read_csv(source / "results.tsv", sep="\t")
            info = {
                "run_id": run_id,
                "dataset": "movielens_1m",
                "split": split,
                "seed": seed,
                "top_k": 10,
            }
            for (method, strength), tensor in ranked.items():
                recs = tensor.numpy()
                assert_valid_rankings(recs, seen)
                metrics = experiment.corrected_metrics_sparse(
                    tensor, context, counts, head, tail, len(users), len(items)
                )
                metric_row = {**info, "method": method, "lambda": strength, **metrics}
                experiment.ablation.add_relative_metrics(metric_row, baseline_metrics)
                metric_row["ndcg_binary_loss_pct"] = experiment.ablation.safe_relative(
                    metrics["nDCG_binary"], baseline_metrics["nDCG_binary"], False
                )
                metric_rows.append(metric_row)
                if method == NP_METHOD:
                    cached = historical[
                        historical.method.eq(method) & historical["lambda"].eq(strength)
                    ]
                    if "top_k" in cached:
                        cached = cached[cached.top_k.eq(10)]
                    if "seed" in cached:
                        cached = cached[cached.seed.eq(seed)]
                    if len(cached) != 1:
                        raise ValueError(
                            "Missing or duplicated historical configuration"
                        )
                    for column in ("nDCG_binary", "nDCG"):
                        error = abs(metrics[column] - float(cached.iloc[0][column]))
                        if error > 1e-12:
                            raise AssertionError(
                                f"Historical mismatch: {run_id} {column}: {error}"
                            )
                        checks.append(
                            {
                                **info,
                                "lambda": strength,
                                "metric": column,
                                "historical_abs_error": error,
                            }
                        )
                values, _ = describe_transition(baseline, recs, context, reference)
                rows.extend(
                    {**info, "lambda": strength, "comparison": method, **value}
                    for value in values
                )
            for strength in strengths[1:]:
                exact = ranked[("axis_original", strength)].numpy()
                normalized = ranked[(NP_METHOD, strength)].numpy()
                values, _ = describe_transition(exact, normalized, context, reference)
                rows.extend(
                    {
                        **info,
                        "lambda": strength,
                        "comparison": "norm_restore_effect",
                        **value,
                    }
                    for value in values
                )
            # Select illustrative users by component, not a representative sample.
            _, diagnostics = describe_transition(
                baseline, ranked[(NP_METHOD, 0.05)].numpy(), context, reference
            )
            after = ranked[(NP_METHOD, 0.05)].numpy()
            for kind, component in (
                ("largest_retained_gain", 2),
                ("largest_entry_gain", 0),
                ("largest_exit_loss", 1),
            ):
                values = diagnostics["components"][0, :, component]
                index = int(np.argmin(values) if component == 1 else np.argmax(values))
                old = baseline[index].tolist()
                new = after[index].tolist()
                ids = sorted(set(old + new))
                ratings = context["target"][index, ids].toarray().ravel()
                for item, rating in zip(ids, ratings):
                    examples.append(
                        {
                            **info,
                            "lambda": 0.05,
                            "example": kind,
                            "user_id": raw_users[int(context["valid"][index])],
                            "item_id": raw_items[item],
                            "before_rank": old.index(item) + 1 if item in old else None,
                            "after_rank": new.index(item) + 1 if item in new else None,
                            "relevant_in_test": bool(rating > 0),
                            "rating": float(rating),
                            "train_interactions": int(counts[item]),
                            "user_ndcg_before": float(
                                diagnostics["baseline"][0, index]
                            ),
                            "user_ndcg_after": float(diagnostics["after"][0, index]),
                        }
                    )
            provenance.append(
                {
                    **info,
                    "checkpoint": metadata["checkpoint"],
                    "checkpoint_sha256": hashlib.sha256(
                        Path(metadata["checkpoint"]).read_bytes()
                    ).hexdigest(),
                    "train_split": metadata["train_split"],
                    "test_split": metadata["test_split"],
                    "source": str(source),
                    "n_users": len(context["valid"]),
                }
            )
        pd.DataFrame(rows).to_csv(out_dir / "transitions.tsv", sep="\t", index=False)
        pd.DataFrame(metric_rows).to_csv(out_dir / "metrics.tsv", sep="\t", index=False)
        pd.DataFrame(checks).to_csv(
            out_dir / "historical_checks.tsv", sep="\t", index=False
        )
        pd.DataFrame(examples).to_csv(
            out_dir / "illustrative_users.tsv", sep="\t", index=False
        )
        (out_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "purpose": "Describe small-lambda gains and isolate the norm-restoration step; no statistical inference.",
                    "sources": provenance,
                    "lambdas": strengths,
                    "methods": [NP_METHOD, "axis_original"],
                    "normalization_control": "Both methods use explicit item transforms with the same axis/strength/float32 inputs.",
                    "component_units": "Percent of the original BPR mean nDCG, including the direct exact-to-NP comparison.",
                    "relevance": "Observed test interaction, gain 1 in primary binary nDCG; unobserved is not a proven dislike.",
                    "limitations": [
                        "Descriptive, not a causal explanation of random versus temporal splitting",
                        "Random seed 123 and temporal seed 42 differ in split and trained model",
                        "Not a comparison at matched nDCG budget",
                        "No new bootstrap or significance tests",
                        "Illustrative users are selected extreme examples, not representative averages",
                    ],
                },
                indent=2,
            )
            + "\n"
        )
    frame = pd.read_csv(out_dir / "transitions.tsv", sep="\t")
    figures = cleanup_static_figures(out_dir)
    titles = {
        NP_METHOD: "With norm restore vs baseline",
        "axis_original": "Without norm restore vs baseline",
    }
    for run_id, group in frame[
        frame.metric.eq("binary") & frame["lambda"].gt(0)
    ].groupby("run_id", sort=False):
        fig, axes = experiment.plt.subplots(1, 2, figsize=(13, 5))
        for ax, comparison in zip(axes, titles):
            selected = group[group.comparison.eq(comparison)].sort_values("lambda")
            positions = np.arange(len(selected))
            for j, (name, color) in enumerate(
                zip(
                    ("entering", "leaving", "retained"),
                    ("#0f766e", "#c2415d", "#2563eb"),
                )
            ):
                ax.bar(
                    positions + (j - 1) * 0.23,
                    selected[f"component_{name}_pct"],
                    width=0.23,
                    color=color,
                    label=COMPONENTS[j],
                )
            ax.scatter(
                positions,
                selected.gain_pct,
                marker="D",
                color="#111827",
                label="Net change",
                zorder=5,
            )
            for position, value in zip(positions, selected.gain_pct):
                ax.annotate(
                    f"{value:+.3f}%",
                    (position, value),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color="#111827",
                )
            experiment.configure(ax)
            ax.set(
                title=titles[comparison],
                xlabel="Attenuation strength λ",
                ylabel="nDCG contribution (% of BPR baseline)",
                xticks=positions,
                xticklabels=[f"{value:.2f}" for value in selected["lambda"]],
            )
        split = group.split.iloc[0]
        fig.suptitle(
            "MovieLens 1M - where the nDCG change comes from",
            y=1.02,
            fontsize=17,
            weight="bold",
        )
        fig.text(
            0.5,
            0.93,
            f"{split}, seed {group.seed.iloc[0]}; top-10, binary nDCG; panel scales differ.",
            ha="center",
            color="#64748b",
            fontsize=11,
        )
        handles, labels = axes[0].get_legend_handles_labels()
        order = [labels.index(name) for name in (*COMPONENTS, "Net change")]
        fig.legend(
            [handles[i] for i in order],
            [labels[i] for i in order],
            ncol=4,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.89),
            frameon=False,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.79])
        fig.savefig(
            figures / f"{run_id}_ranking_mechanism.png", dpi=170, bbox_inches="tight"
        )
        experiment.plt.close(fig)
    (out_dir / "README.md").write_text(
        "# Small-lambda ranking mechanism\n"
        "Descriptive comparison of MovieLens 1M random seed 123 and temporal seed 42, without training or statistical tests.\n"
        "Reuse production item transforms, ranking and evaluation, and the existing exact DCG decomposition. "
        "At the same lambda (0, 0.05, 0.10, 0.15), only the norm-restoration step changes within a checkpoint. "
        "Full-catalog top-10 excludes train items. Binary nDCG primary; graded recorded as a control.\n"
        "Contributions from relevant entries, exits and retained-item reordering sum to the measured delta. "
        "All percentages, including the direct without-to-with normalization comparison, use the original BPR mean. "
        "Entries/exits count user-item recommendation positions, not distinct catalog items. "
        "Missing from test is not proof of dislike. The cross-split comparison is descriptive, not causal.\n"
        "PNG panels compare each method to baseline, with different scales to keep small gains visible. "
        "The direct normalization effect stays in transitions.tsv to avoid a redundant panel. "
        "No fixed accuracy budget or interpolation is used.\n"
        "Outputs: metrics.tsv, transitions.tsv, historical_checks.tsv, illustrative_users.tsv, metadata.json, two PNGs. "
        "Illustrative users are extreme examples selected by component; aggregate tables are the main evidence.\n"
        "Run: `uv run python -m scripts.analysis.analyze_small_lambda_accuracy --ranking-mechanism`; replot with `--skip-compute`.\n"
    )
    print(
        frame[frame.metric.eq("binary") & frame["lambda"].gt(0)][
            [
                "run_id",
                "lambda",
                "comparison",
                "gain_pct",
                "component_entering_pct",
                "component_leaving_pct",
                "component_retained_pct",
                "relevant_entering_total",
                "relevant_leaving_total",
            ]
        ].to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--skip-compute", action="store_true")
    parser.add_argument(
        "--ranking-mechanism",
        action="store_true",
        help="Describe seed-123 and temporal ranking changes without inference.",
    )
    args = parser.parse_args()
    if args.ranking_mechanism:
        destination = (
            experiment.ROOT / "experiments/steering/small_lambda_ranking_mechanism"
            if args.out_dir == OUT_DIR
            else args.out_dir
        )
        destination.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(4)
        run_ranking_mechanism(destination, args.skip_compute)
        return
    if args.bootstrap_resamples < 100:
        parser.error("At least 100 bootstrap resamples required")
    torch.set_num_threads(4)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_compute:
        rows, checks, precision = [], [], []
        for run in [
            *experiment.RANDOM_HOLDOUT_RUNS,
            experiment.TEMPORAL_RUN,
            experiment.AMAZON_RUN,
        ]:
            print(f"Analyzing {run['run_id']}", flush=True)
            values, sanity, double = run_one(
                run, args.out_dir, args.bootstrap_resamples
            )
            rows.extend(values)
            checks.extend(sanity)
            precision.extend(double)
        frame = pd.DataFrame(rows)
        nonzero = frame["lambda"] > 0
        frame["p_holm"] = 1.0
        frame.loc[nonzero, "p_holm"] = holm_adjust(frame.loc[nonzero, "p_raw"])
        frame["significant_gain_holm"] = (frame.p_holm < 0.05) & (frame.delta_ndcg > 0)
        frame.to_csv(args.out_dir / "results.tsv", sep="\t", index=False)
        pd.DataFrame(checks).to_csv(
            args.out_dir / "historical_checks.tsv", sep="\t", index=False
        )
        pd.DataFrame(precision).to_csv(
            args.out_dir / "precision_checks.tsv", sep="\t", index=False
        )
        (args.out_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "holm_family_size": int(nonzero.sum()),
                    "family": "all runs, nonzero grid points, both methods/cutoffs/gain definitions",
                    "paired_test": "two-sided one-sample t-test on per-user before/after differences",
                    "bootstrap_resamples": args.bootstrap_resamples,
                    "confidence_level": 0.95,
                    "limitations": [
                        "pointwise CI, not simultaneous bands",
                        "user uncertainty conditional on fixed checkpoint",
                        "retrospective test-set exploration, not independent parameter validation",
                        "no joint significance claim for global beyond-accuracy metrics",
                    ],
                },
                indent=2,
            )
            + "\n"
        )
    else:
        frame = pd.read_csv(args.out_dir / "results.tsv", sep="\t")
    figures = cleanup_static_figures(args.out_dir)
    for _, group in frame.groupby("run_id", sort=False):
        plot_run(group, figures)
    best = frame[(frame.method == NP_METHOD) & (frame["lambda"] > 0)]
    best = best.loc[best.groupby(["run_id", "top_k", "metric"]).gain_pct.idxmax()]
    best.to_csv(args.out_dir / "observed_maxima.tsv", sep="\t", index=False)
    metadata = json.loads((args.out_dir / "metadata.json").read_text())
    (args.out_dir / "README.md").write_text(
        "# Small-lambda accuracy audit\n"
        "Question: are the norm-preserving accuracy gains credible, and which ranking changes explain them?\n"
        "Run: `uv run python -m scripts.analysis.analyze_small_lambda_accuracy`; replot with `--skip-compute`.\n"
        "Five frozen checkpoints, all evaluation users, full catalog minus train items; no training.\n"
        "All 20 nonzero historical norm-preserving strengths, plus exact attenuation at 0.05/0.10/0.15/0.20.\n"
        "Binary nDCG primary; historical graded gain 2^(rating+1)-1 secondary; cutoffs 10/20.\n"
        f"Paired two-sided t-tests; Holm across all {metadata['holm_family_size']} nonzero method/run/cutoff/metric comparisons.\n"
        f"Zoom intervals: {metadata['bootstrap_resamples']} percentile bootstrap resamples of user differences; same user before/after.\n"
        "Zoom shows norm-preserving only; the linear control stays in results.tsv because its large losses hide the NP effects on a shared scale.\n"
        "Intervals are pointwise, scaled by the fixed observed baseline mean, not simultaneous confidence bands.\n"
        "The exact entering/leaving/retained decomposition adds up to the measured nDCG difference; it is not causal.\n"
        "Historical scores/metrics remain untouched. Float64 checks the ML1M random small-lambda results with its own baseline.\n"
        "Observed maxima are descriptive test-set winners, not recommended independently validated parameters.\n"
        "No inference across training seeds/domains, no statistical joint-improvement claim for coverage/Gini/PopREO.\n"
        "Sources: [SciPy paired tests](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html), "
        "[bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html), "
        "[Urbano et al., SIGIR 2019](https://arxiv.org/abs/1905.11096).\n"
        "Outputs: results.tsv, observed_maxima.tsv, historical_checks.tsv, precision_checks.tsv, metadata.json; "
        "runs/*/per_user.npz (decomposition arrays, no full score matrix); figures/*.png.\n"
    )
    print(
        best[
            ["run_id", "top_k", "metric", "lambda", "gain_pct", "p_raw", "p_holm"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
