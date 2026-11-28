#!/usr/bin/env python3
"""Compare six steering methods on the paired discovery checkpoints.

Descriptive test curves, separate from validation-selected evidence.
Reuse thesis transforms, covariance geometry, sparse metrics and plotting style.
No training, parameter selection or writes into WarpRec are performed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.common import report_paths
from scripts.steering import run_posthoc_discovery as discovery
from scripts.steering import run_covariance_aware_attenuation as covariance
from scripts.steering.run_popularity_axis_attenuation import (
    attenuate_axis,
    popularity_axis,
)

OUT = discovery.OUT / "six_method_tradeoffs"
METHODS = (
    "axis_original",
    "axis_attenuation_norm_preserve",
    "axis_matched",
    "covariance_aware",
    "additive_normalized",
    "profile_euclidean",
)
LABELS = {
    **covariance.LABELS,
    **covariance.NORMALIZED_OVERLAY_LABELS,
    "profile_euclidean": "personal history-candidate residual",
}
COLORS = {
    **covariance.COLORS,
    **covariance.NORMALIZED_OVERLAY_COLORS,
    "profile_euclidean": "#7c3aed",
}
LAMBDAS = tuple(round(i * 0.05, 2) for i in range(21))
ADDITIVE = tuple(
    sorted(set((0.0, *discovery.ALPHAS, *[i * 0.25 for i in range(1, 13)])))
)
PROFILE = (0.0, *discovery.ALPHAS)
GRIDS = {
    method: PROFILE
    if method == "profile_euclidean"
    else ADDITIVE
    if method == "additive_normalized"
    else LAMBDAS
    for method in METHODS
}


def run_curve(
    directory: Path,
    output_dir: Path = OUT,
    selection_dir: Path | None = None,
    ranking_batch_size: int = 128,
) -> pd.DataFrame:
    selection_dir = directory if selection_dir is None else selection_dir
    destination = output_dir / "runs" / directory.name
    destination.mkdir(parents=True, exist_ok=True)
    result_path = destination / "results.tsv"
    manifest, train, seen = discovery.load_train(directory)
    checkpoint = directory / "checkpoint.pt"
    selection = json.loads((selection_dir / "selected.json").read_text())
    if selection["checkpoint_sha256"] != discovery.digest(checkpoint):
        raise ValueError("Checkpoint differs from frozen validation selection")
    source_hashes = {
        name: discovery.digest(directory / name)
        for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    }
    source_hashes["selected.json"] = discovery.digest(selection_dir / "selected.json")
    if selection_dir != directory:
        for name in ("test_metrics.tsv", "test_recommendations.npz"):
            source_hashes[name] = discovery.digest(selection_dir / name)
        source_hashes["evaluation_code"] = discovery.digest(Path(__file__))
    if result_path.exists():
        metadata = json.loads((destination / "checks.json").read_text())
        if metadata["source_sha256"] != source_hashes or metadata["grids"] != {
            key: list(value) for key, value in GRIDS.items()
        }:
            raise ValueError("Cached results have different inputs or grids")
        if (
            metadata.get("ranking_version") == 2
            and metadata.get("ranking_batch_size") == ranking_batch_size
        ):
            return pd.read_csv(result_path, sep="\t")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    users, items = state["users"].float(), state["items"].float()
    if users.shape[0] != seen.shape[0] or items.shape[0] != seen.shape[1]:
        raise ValueError("Checkpoint dimensions do not match train")
    history_size = (
        np.diff(seen.indptr)
        if selection_dir != directory
        else np.asarray(seen.sum(1)).ravel()
    )
    profile = torch.from_numpy(
        np.asarray(seen @ items.numpy()) / history_size[:, None]
    ).float()
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel())
    head, tail = discovery.original.compute_head_tail(counts, 0.8)
    validation = pd.read_csv(directory / "validation.tsv", sep="\t")
    test = pd.read_csv(directory / "test.tsv", sep="\t")
    seen = seen + sparse.csr_matrix(
        (
            np.ones(len(validation), dtype=np.float32),
            (validation.uidx, validation.iidx),
        ),
        shape=seen.shape,
    )
    if np.asarray(seen[test.uidx.to_numpy(), test.iidx.to_numpy()]).sum() != 0:
        raise ValueError("Held-out targets intersect observed mask")
    context = covariance.sparse_eval_context(test, *seen.shape, top_k=10)
    axis = popularity_axis(items, head, tail)
    geom = covariance.geometry(items, counts, axis.double())
    x, c, w, d, bc = (geom[key] for key in ("x", "c", "w", "d", "bc"))
    centered_axis = (x @ axis.double()).float()
    centered_decoder = (x @ w).float()
    # Independent item-transform check of the three rank-one score updates.
    sample = users[:128].double()
    original_scores = sample @ items.double().T
    identity_errors = {}
    for method, coordinate, direction in (
        ("axis_original", x @ axis.double(), axis.double()),
        ("axis_matched", x @ axis.double(), c / bc),
        ("covariance_aware", x @ w, c / d),
    ):
        transformed_q = items.double() - 0.35 * coordinate[:, None] * direction
        direct = sample @ transformed_q.T
        rank_one = original_scores - 0.35 * (sample @ direction)[:, None] * coordinate
        error = float((direct - rank_one).abs().max())
        if error > 1e-10:
            raise ValueError(f"Rank-one score identity failed: {method}")
        identity_errors[method] = error
    # Norm-preserving/additive transforms are reused exactly from the thesis.
    transformed = {}
    for alpha in LAMBDAS[1:]:
        transformed[("axis_attenuation_norm_preserve", alpha)] = attenuate_axis(
            items, axis, alpha, True
        )
    for alpha in ADDITIVE[1:]:
        q = items.clone()
        q[tail] = torch.nn.functional.normalize(
            items[tail] + alpha * axis, dim=1
        ) * items[tail].norm(dim=1, keepdim=True)
        transformed[("additive_normalized", alpha)] = q
    configs = [
        (method, alpha) for method in METHODS for alpha in GRIDS[method] if alpha != 0
    ]
    pieces = {config: [] for config in configs}
    base_pieces = []
    with torch.no_grad():
        for start in range(0, len(users), ranking_batch_size):
            u = users[start : start + ranking_batch_size]
            base = u @ items.T
            discovery.mask_scores(base, seen, start)
            base_pieces.append(base.topk(20).indices[:, :10])
            # Match the publication run's arithmetic and top-k call exactly:
            # near ties can otherwise change lists despite equivalent formulas.
            top = base.topk(500 if selection_dir != directory else 200)
            values, indices = top.values[:, :200], top.indices[:, :200]
            tau = values.std(1, unbiased=False).clamp_min(0.05)
            pi = (values / tau[:, None]).softmax(1)
            mean = (pi[:, :, None] * items[indices]).sum(1)
            residual_step = discovery.unit_step(
                profile[start : start + len(u)] - mean, u
            )
            residual_delta = residual_step @ items.T
            pc = u.double() @ c
            factors = {
                "axis_original": (u.double() @ axis.double()).float(),
                "axis_matched": (pc / bc).float(),
                "covariance_aware": (pc / d).float(),
            }
            for method, alpha in configs:
                if method in factors:
                    item_factor = (
                        centered_decoder
                        if method == "covariance_aware"
                        else centered_axis
                    )
                    scores = (
                        base - alpha * factors[method][:, None] * item_factor[None, :]
                    )
                elif method == "profile_euclidean":
                    scores = base + (
                        (alpha * residual_step) @ items.T
                        if selection_dir != directory
                        else alpha * residual_delta
                    )
                else:
                    scores = u @ transformed[(method, alpha)].T
                    discovery.mask_scores(scores, seen, start)
                topk = scores.topk(20)
                if not torch.isfinite(topk.values).all():
                    raise ValueError("Non-finite recommendation")
                pieces[(method, alpha)].append(topk.indices[:, :10])
            if start % 4096 == 0:
                print(
                    directory.name,
                    f"users {min(start + ranking_batch_size, len(users))}/{len(users)}",
                    flush=True,
                )
    baseline = torch.cat(base_pieces)
    baseline_metrics = covariance.corrected_metrics_sparse(
        baseline[context["valid"]], context, counts, head, tail, *seen.shape
    )
    selected_metrics = pd.read_csv(selection_dir / "test_metrics.tsv", sep="\t")
    original_base = selected_metrics[
        (selected_metrics.config == "baseline") & (selected_metrics.top_k == 10)
    ].iloc[0]
    for metric in baseline_metrics:
        if not np.isclose(
            baseline_metrics[metric], original_base[metric], atol=1e-10, rtol=1e-7
        ):
            raise ValueError(f"Baseline regression: {metric}")
    replayed_residual = 0
    if selection_dir != directory:
        with np.load(
            selection_dir / "test_recommendations.npz", allow_pickle=False
        ) as saved:
            if not np.array_equal(baseline.numpy(), saved["baseline"][:, :10]):
                raise ValueError(
                    "Baseline lists differ from the frozen publication run"
                )
            for key, spec in selection["configs"].items():
                if spec["method"] != "residual":
                    continue
                ranking = (
                    baseline
                    if spec.get("noop", False)
                    else torch.cat(pieces[("profile_euclidean", float(spec["alpha"]))])
                )
                if not np.array_equal(ranking.numpy(), saved[key][:, :10]):
                    raise ValueError(
                        "Selected residual lists differ from the frozen publication run"
                    )
                replayed_residual += 1
        if replayed_residual != 1:
            raise ValueError("Expected one validation-selected residual")
    rows = []
    maximum_selected_error = 0.0
    for method in METHODS:
        for alpha in GRIDS[method]:
            recs = baseline if alpha == 0 else torch.cat(pieces[(method, alpha)])
            if recs.sort(1).values.diff(dim=1).eq(0).any():
                raise ValueError("Duplicate recommendations")
            if (
                np.asarray(
                    seen[np.repeat(np.arange(len(users)), 10), recs.numpy().ravel()]
                ).sum()
                != 0
            ):
                raise ValueError("Observed item recommended")
            metrics = (
                baseline_metrics
                if alpha == 0
                else covariance.corrected_metrics_sparse(
                    recs[context["valid"]], context, counts, head, tail, *seen.shape
                )
            )
            if method in (
                "profile_euclidean",
                "additive_normalized",
                "axis_attenuation_norm_preserve",
            ):
                original_method = (
                    "norm_preserving"
                    if method == "axis_attenuation_norm_preserve"
                    else method
                )
                if method == "profile_euclidean" and selection_dir != directory:
                    original_method = "residual"
                old = selected_metrics[
                    (selected_metrics.method == original_method)
                    & np.isclose(selected_metrics.alpha, alpha)
                    & (selected_metrics.top_k == 10)
                ]
                if not old.empty:
                    for metric in baseline_metrics:
                        error = abs(metrics[metric] - float(old.iloc[0][metric]))
                        maximum_selected_error = max(maximum_selected_error, error)
                        if not np.isclose(
                            metrics[metric], old.iloc[0][metric], atol=1e-10, rtol=1e-7
                        ):
                            raise ValueError(
                                f"Selected configuration regression: {method}, {metric}: {metrics[metric]} vs {old.iloc[0][metric]}"
                            )
            row = {
                "run_id": directory.name,
                "dataset": manifest["dataset"],
                "split": manifest["split"],
                "seed": manifest["seed"],
                "epochs": manifest["epochs"],
                "checkpoint_epoch": state["epoch"],
                "method": method,
                "alpha": alpha,
                "top_k": 10,
                **metrics,
            }
            if "model" in manifest:
                row["model"] = manifest["model"]
            for metric, relative in discovery.RELATIVE.items():
                sign = -1 if relative.endswith("reduction_pct") else 1
                row[relative] = (
                    sign * 100 * (metrics[metric] / baseline_metrics[metric] - 1)
                    if baseline_metrics[metric]
                    else np.nan
                )
            row["ndcg_loss_pct"] = 100 * (
                1 - metrics["nDCG"] / baseline_metrics["nDCG"]
            )
            row["ndcg_binary_loss_pct"] = -row["ndcg_gain_pct"]
            rows.append(row)
    result = pd.DataFrame(rows)
    for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv"):
        if source_hashes[name] != discovery.digest(directory / name):
            raise ValueError("Frozen model or split changed during evaluation")
    for name in ("selected.json", "test_metrics.tsv", "test_recommendations.npz"):
        if name in source_hashes and source_hashes[name] != discovery.digest(
            selection_dir / name
        ):
            raise ValueError("Frozen selection or results changed during evaluation")
    result.to_csv(result_path, sep="\t", index=False)
    discovery.save_json(
        destination / "checks.json",
        {
            "source_sha256": source_hashes,
            "grids": GRIDS,
            "no_seen_items": True,
            "no_duplicates": True,
            "baseline_matches_saved": True,
            "selected_configuration_max_abs_error": maximum_selected_error,
            "checkpoint_unchanged": source_hashes["checkpoint.pt"]
            == discovery.digest(checkpoint),
            "test_curves_are_descriptive": True,
            "selection_files_unchanged": True,
            "ranking_version": 2,
            "ranking_batch_size": ranking_batch_size,
            "ranking_top_k": 20,
            "selected_residual_lists_replayed": replayed_residual,
            "rank_one_score_identity_errors": identity_errors,
        },
    )
    print("completed", directory.name, len(result), "metric rows", flush=True)
    return result


def plot_group(
    data: pd.DataFrame,
    dataset: str,
    split: str,
    epochs: int,
    methods: tuple = METHODS,
    output_dir: Path = OUT,
    suffix: str = "six_methods",
    show_notes: bool = True,
    copy_to_report: bool = True,
    title: str | None = None,
    subtitle: str | None = None,
    labels: dict | None = None,
    colors: dict | None = None,
    legend_columns: int = 3,
    legend_order: tuple | None = None,
) -> Path:
    labels = LABELS if labels is None else labels
    colors = COLORS if colors is None else colors
    group = data[
        (data.dataset == dataset) & (data.split == split) & (data.epochs == epochs)
    ]
    summary = group.groupby(["method", "alpha"], as_index=False)[
        ["ndcg_binary_loss_pct", *[metric for metric, _ in covariance.METRICS]]
    ].mean()
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.7))
    left = min(-1.2, float(summary.ndcg_binary_loss_pct.min()) - 0.5)
    for ax, (metric, metric_title) in zip(axes.flat, covariance.METRICS):
        for method in methods:
            curve = summary[summary.method == method].sort_values("alpha")
            ax.plot(
                curve.ndcg_binary_loss_pct,
                curve[metric],
                color=colors[method],
                linestyle="--"
                if method in ("axis_original", "residual_uniform")
                else "-."
                if method == "axis_attenuation_norm_preserve"
                else "-",
                marker="o"
                if method == "profile_euclidean"
                else "s"
                if method == "personalized_head_tail"
                else None,
                markersize=3.5,
                linewidth=2.5 if method == "profile_euclidean" else 2.1,
                label=labels[method],
            )
        ax.axvline(5, color="#dc2626", linestyle=":", linewidth=1.2)
        ax.axvline(0, color="#cbd5e1", linewidth=0.8)
        ax.scatter([0], [0], color="#111827", s=25, zorder=5)
        ax.set(title=metric_title, xlabel="Binary nDCG@10 loss (%)", xlim=(left, 16))
        visible = (
            summary[summary.ndcg_binary_loss_pct.between(left, 16)][metric]
            .dropna()
            .tolist()
        )
        # Include line/window intersections in axis limits, so curves are not
        # clipped vertically just because their next measured point is offscreen.
        for method in methods:
            curve = summary[summary.method == method].sort_values("alpha")
            points = curve[["ndcg_binary_loss_pct", metric]].to_numpy()
            for (x0, y0), (x1, y1) in zip(points, points[1:]):
                if (x0 < 16 < x1) or (x1 < 16 < x0):
                    visible.append(y0 + (y1 - y0) * (16 - x0) / (x1 - x0))
        low, high = min(0.0, min(visible)), max(0.0, max(visible))
        padding = max((high - low) * 0.1, 0.1)
        ax.set_ylim(low - padding, high + padding)
        covariance.configure(ax)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0.03,
        0.93,
        "Same paired BPR checkpoint and test mask for all methods.\n"
        "Negative x: accuracy gain. Higher y: larger improvement.\n"
        "Lines connect measured controls in parameter order.\n"
        "Dotted line: 5% reference, not a calibrated comparison.\n"
        "Test curves are descriptive; no new parameter selection.\n"
        "Window shows losses up to 16%; full values are in TSV.\n"
        "Primary validation-selected evidence uses binary nDCG.",
        transform=axes.flat[-1].transAxes,
        va="top",
        fontsize=10,
        linespacing=1.6,
        visible=show_notes,
    )
    display = {
        "movielens_100k": "MovieLens 100K",
        "movielens_1m": "MovieLens 1M",
        "amazon_video_games_2014_5core": "Amazon Video Games 2014 5-core",
        "lastfm": "LastFM",
    }[dataset]
    seeds = sorted(group.seed.unique())
    count = {5: "five", 6: "six", 7: "seven"}.get(len(methods), str(len(methods)))
    fig.suptitle(
        title or f"{display} - {count} post-hoc steering methods",
        fontsize=20,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.945,
        subtitle
        or f"{split} per-user 80/10/10 nominal; seeds {','.join(map(str, seeds))}; "
        f"checkpoints selected within {epochs} epochs; binary nDCG",
        ha="center",
        color="#64748b",
        fontsize=11,
    )
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    if legend_order is not None:
        if len(legend_order) != len(methods) or set(legend_order) != set(methods):
            raise ValueError("Legend order must contain each plotted method once")
        order = [methods.index(method) for method in legend_order]
        handles = [handles[index] for index in order]
        legend_labels = [legend_labels[index] for index in order]
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.923),
        ncol=legend_columns,
        frameon=False,
        fontsize=10.5,
    )
    fig.tight_layout(
        rect=(0, 0, 1, 0.84 if len(methods) in (7, 8) else 0.88), h_pad=2.0, w_pad=1.6
    )
    path = output_dir / "figures" / f"{dataset}_{split}_max{epochs}_{suffix}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    if copy_to_report:
        report_paths.copy_to_report(path, f"report-{path.name}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-compute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    directories = sorted(
        p.parent
        for p in discovery.OUT.glob("*/manifest.json")
        if json.loads(p.read_text())["objective"] == "paired"
    )
    if args.skip_compute:
        data = pd.concat(
            [
                pd.read_csv(OUT / "runs" / d.name / "results.tsv", sep="\t")
                for d in directories
            ]
        )
    else:
        data = pd.concat([run_curve(d) for d in directories], ignore_index=True)
    data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
    for dataset, split, epochs in (
        data[["dataset", "split", "epochs"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    ):
        print(plot_group(data, dataset, split, epochs), flush=True)


if __name__ == "__main__":
    main()
