#!/usr/bin/env python3
"""Visualize additive/angular item steering in a shared 2D PCA space.

Why this script exists:
- additive and angular steering truly modify item embeddings at inference time;
- a PCA view helps explain the geometry of q_i -> q_i' without adding another
  metric or touching the external WarpRec checkout;
- re-ranking baselines such as MMR/xQuAD are intentionally excluded because they
  do not change embeddings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import seaborn as sns
import torch

ROOT = Path(__file__).resolve().parents[2]
from scripts.steering import item_steering_mvp as steering  # noqa: E402
from scripts.plots import plot_steering_comparison as base_plots  # noqa: E402
from scripts.common.thesis_recsys_common import (  # noqa: E402
    MOVIELENS_1M_SEED_42,
    cleanup_static_figures,
    fit_pca_2d,
    run_paths,
    transform_pca_2d,
)

OUT_DIR = ROOT / "experiments/steering/embedding_pca_visualization"
ADD_ALPHA = 0.40
ANGULAR_DEGREE = 30.0
MAX_ARROW_ITEMS = 300
RANDOM_SEED = 42
MIN_INTERACTION_THRESHOLDS = (0, 5, 10, 20)
COLORS = {
    "short_head": "#334155",
    "long_tail": "#14b8a6",
    "additive": "#0f766e",
    "angular": "#2563eb",
    "centroid_before": "#111827",
    "centroid_after": "#dc2626",
}
GROUP_STRATEGY_COLORS = {
    "cumulative_80": "#334155",
    "extreme_10": "#c2415d",
}
THRESHOLD_COLORS = {
    0: "#334155",
    5: "#0f766e",
    10: "#d97706",
    20: "#c2415d",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot PCA before/after additive and angular item steering."
    )
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--alpha", type=float, default=ADD_ALPHA)
    parser.add_argument("--degree", type=float, default=ANGULAR_DEGREE)
    parser.add_argument("--max-arrow-items", type=int, default=MAX_ARROW_ITEMS)
    return parser.parse_args()


def load_movielens_1m_seed_42() -> dict[str, object]:
    checkpoint_path, train_path, test_path = run_paths(MOVIELENS_1M_SEED_42)
    for path in [checkpoint_path, train_path, test_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    train, test, raw_users, raw_items = steering.load_split(train_path, test_path)
    _, _, item_counts = steering.build_eval_tensors(
        train, test, len(raw_users), len(raw_items)
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    item_embeddings = state_dict["item_embedding.weight"][:-1].float()
    short_head, long_tail = steering.compute_head_tail(item_counts, steering.POP_RATIO)
    return {
        "checkpoint_path": checkpoint_path,
        "train_path": train_path,
        "test_path": test_path,
        "n_users": len(raw_users),
        "n_items": len(raw_items),
        "item_embeddings": item_embeddings,
        "item_counts": item_counts,
        "short_head": short_head,
        "long_tail": long_tail,
    }


def build_steered_embeddings(
    item_embeddings: torch.Tensor,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
    alpha: float,
    degree: float,
) -> dict[str, torch.Tensor]:
    item_weights = torch.zeros(
        (item_embeddings.shape[0], 1), dtype=item_embeddings.dtype
    )
    item_weights[long_tail] = 1.0

    additive_norm_vector = steering.compute_additive_steering_vector(
        item_embeddings=item_embeddings,
        short_head=short_head,
        long_tail=long_tail,
        normalize_items=True,
    )
    additive_norm = steering.apply_additive_transform(
        item_embeddings=item_embeddings,
        alpha=alpha,
        item_weights=item_weights,
        steering_vector=additive_norm_vector,
        transform_name="tail_only_additive_norm_preserve",
    )
    additive_raw_vector = steering.compute_additive_steering_vector(
        item_embeddings=item_embeddings,
        short_head=short_head,
        long_tail=long_tail,
        normalize_items=False,
    )
    additive_raw = steering.apply_additive_transform(
        item_embeddings=item_embeddings,
        alpha=alpha,
        item_weights=item_weights,
        steering_vector=additive_raw_vector,
        transform_name="tail_only_additive",
    )

    angular_norm_plane = steering.compute_angular_plane(
        item_embeddings=item_embeddings,
        short_head=short_head,
        long_tail=long_tail,
        strategy="item_pca_residual",
        normalize_items=True,
    )
    angular_norm, angular_norm_stats = steering.apply_angular_transform(
        item_embeddings=item_embeddings,
        degree=degree,
        b1=angular_norm_plane["b1"],
        b2=angular_norm_plane["b2"],
        transform_name="tail_only_angular_relative",
        long_tail=long_tail,
    )
    angular_raw_plane = steering.compute_angular_plane(
        item_embeddings=item_embeddings,
        short_head=short_head,
        long_tail=long_tail,
        strategy="item_pca_residual",
        normalize_items=False,
    )
    angular_raw, angular_raw_stats = steering.apply_angular_transform(
        item_embeddings=item_embeddings,
        degree=degree,
        b1=angular_raw_plane["b1"],
        b2=angular_raw_plane["b2"],
        transform_name="tail_only_angular_relative_raw",
        long_tail=long_tail,
    )

    additive_zero = steering.apply_additive_transform(
        item_embeddings=item_embeddings,
        alpha=0.0,
        item_weights=item_weights,
        steering_vector=additive_norm_vector,
        transform_name="tail_only_additive_norm_preserve",
    )
    angular_zero, _ = steering.apply_angular_transform(
        item_embeddings=item_embeddings,
        degree=0.0,
        b1=angular_norm_plane["b1"],
        b2=angular_norm_plane["b2"],
        transform_name="tail_only_angular_relative",
        long_tail=long_tail,
    )

    return {
        "additive_norm": additive_norm,
        "additive_raw": additive_raw,
        "angular_norm": angular_norm,
        "angular_raw": angular_raw,
        "additive_norm_vector": additive_norm_vector,
        "additive_raw_vector": additive_raw_vector,
        "angular_norm_b1": angular_norm_plane["b1"],
        "angular_norm_b2": angular_norm_plane["b2"],
        "angular_raw_b1": angular_raw_plane["b1"],
        "angular_raw_b2": angular_raw_plane["b2"],
        "additive_zero_max_abs_diff": torch.max(
            torch.abs(additive_zero - item_embeddings)
        ),
        "angular_zero_max_abs_diff": torch.max(
            torch.abs(angular_zero - item_embeddings)
        ),
        "angular_norm_n_rotated": angular_norm_stats["n_effectively_rotated"],
        "angular_raw_n_rotated": angular_raw_stats["n_effectively_rotated"],
    }


def membership_frame(
    coords: torch.Tensor,
    item_counts: torch.Tensor,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
) -> pd.DataFrame:
    category = ["middle"] * coords.shape[0]
    for idx in short_head.tolist():
        category[idx] = "short-head"
    for idx in long_tail.tolist():
        category[idx] = "long-tail"
    return pd.DataFrame(
        {
            "item_idx": range(coords.shape[0]),
            "pc1": coords[:, 0].numpy(),
            "pc2": coords[:, 1].numpy(),
            "category": category,
            "popularity": item_counts.numpy(),
        }
    )


def sample_long_tail(long_tail: torch.Tensor, max_items: int) -> torch.Tensor:
    if long_tail.numel() <= max_items:
        return long_tail
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    order = torch.randperm(long_tail.numel(), generator=generator)[:max_items]
    return long_tail[order]


def set_equal_limits(ax: plt.Axes, *coords: torch.Tensor) -> None:
    stacked = torch.cat(coords, dim=0)
    x_min, x_max = float(stacked[:, 0].min()), float(stacked[:, 0].max())
    y_min, y_max = float(stacked[:, 1].min()), float(stacked[:, 1].max())
    x_pad = max(0.1, (x_max - x_min) * 0.08)
    y_pad = max(0.1, (y_max - y_min) * 0.08)
    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)


def plot_background(ax: plt.Axes, frame: pd.DataFrame, title: str) -> None:
    palette = {
        "short-head": COLORS["short_head"],
        "long-tail": COLORS["long_tail"],
        "middle": "#cbd5e1",
    }
    for category in ["middle", "short-head", "long-tail"]:
        data = frame[frame["category"].eq(category)]
        if data.empty:
            continue
        alpha = 0.18 if category == "middle" else 0.38
        size = 5 if category == "middle" else 8
        label = category if category != "middle" else "other items"
        ax.scatter(
            data["pc1"],
            data["pc2"],
            s=size,
            alpha=alpha,
            color=palette[category],
            label=label,
            linewidths=0,
        )
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def add_centroids(
    ax: plt.Axes,
    before: torch.Tensor,
    after: torch.Tensor,
    indices: torch.Tensor,
    label_prefix: str,
) -> None:
    before_centroid = before[indices].mean(dim=0)
    after_centroid = after[indices].mean(dim=0)
    ax.scatter(
        [before_centroid[0]],
        [before_centroid[1]],
        marker="X",
        s=110,
        color=COLORS["centroid_before"],
        label=f"{label_prefix} centroid before",
        zorder=5,
    )
    ax.scatter(
        [after_centroid[0]],
        [after_centroid[1]],
        marker="X",
        s=110,
        color=COLORS["centroid_after"],
        label=f"{label_prefix} centroid after",
        zorder=5,
    )
    ax.annotate(
        "",
        xy=(float(after_centroid[0]), float(after_centroid[1])),
        xytext=(float(before_centroid[0]), float(before_centroid[1])),
        arrowprops={"arrowstyle": "->", "color": COLORS["centroid_after"], "lw": 2.0},
    )


def plot_baseline(frame: pd.DataFrame, coords: torch.Tensor, figures_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.2, 7.0))
    plot_background(ax, frame, "")
    fig.suptitle(
        "movielens_1m - BPR item embedding PCA", fontsize=16, fontweight="bold", y=0.985
    )
    fig.text(
        0.5,
        0.94,
        "random_holdout, ratio=0.1; single seed.",
        ha="center",
        color="#64748b",
        fontsize=10.5,
    )
    set_equal_limits(ax, coords)
    ax.legend(loc="best", fontsize=9, frameon=True)
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.90])
    path = figures_dir / "movielens_1m_seed_42_baseline_pca.png"
    fig.savefig(path, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_comparison(
    frame: pd.DataFrame,
    before: torch.Tensor,
    additive: torch.Tensor,
    angular: torch.Tensor,
    long_tail: torch.Tensor,
    sample: torch.Tensor,
    alpha: float,
    degree: float,
    label: str,
    filename: str,
    figures_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8), sharex=True, sharey=True)
    configs = [
        (axes[0], additive, COLORS["additive"], f"Additive {label}, alpha={alpha:.2f}"),
        (axes[1], angular, COLORS["angular"], f"Angular {label}, degree={degree:.0f}"),
    ]
    for ax, after, color, title in configs:
        plot_background(ax, frame, title)
        deltas = after[sample] - before[sample]
        ax.quiver(
            before[sample, 0],
            before[sample, 1],
            deltas[:, 0],
            deltas[:, 1],
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.0023,
            color=color,
            alpha=0.52,
            label="sampled long-tail movement",
        )
        add_centroids(ax, before, after, long_tail, "long-tail")
        ax.legend(loc="best", fontsize=8, frameon=True)
    set_equal_limits(axes[0], before, additive, angular)
    fig.suptitle(
        f"movielens_1m - PCA movement ({label})", fontsize=18, fontweight="bold", y=0.98
    )
    fig.text(
        0.5,
        0.925,
        "random_holdout, ratio=0.1; single seed.",
        ha="center",
        color="#64748b",
        fontsize=10.5,
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.90])
    path = figures_dir / filename
    fig.savefig(path, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def project_centroid(
    values: torch.Tensor,
    indices: torch.Tensor,
    pca: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Project a high-dimensional group centroid into an existing PCA basis."""
    centroid = values[indices].mean(dim=0, keepdim=True)
    return transform_pca_2d(centroid, pca)[0]


def draw_direction(
    ax: plt.Axes,
    tail: torch.Tensor,
    head: torch.Tensor,
    color: str,
) -> None:
    ax.annotate(
        "",
        xy=(float(head[0]), float(head[1])),
        xytext=(float(tail[0]), float(tail[1])),
        arrowprops={"arrowstyle": "->", "color": color, "lw": 2.0, "alpha": 0.86},
        zorder=6,
    )


def plot_group_strategy_centroids(
    ax: plt.Axes,
    values: torch.Tensor,
    pca: dict[str, torch.Tensor],
    frame: pd.DataFrame,
    item_counts: torch.Tensor,
    title: str,
) -> None:
    plot_background(ax, frame, title)
    groups = {
        strategy: steering.compute_direction_estimation_groups(
            item_counts,
            strategy,
            pop_ratio=steering.POP_RATIO,
            extreme_fraction=0.10,
        )
        for strategy in ("cumulative_80", "extreme_10")
    }
    offsets = {
        ("cumulative_80", "head"): (7, 7),
        ("cumulative_80", "tail"): (7, -13),
        ("extreme_10", "head"): (-48, 7),
        ("extreme_10", "tail"): (-46, -13),
    }
    for strategy, (head_indices, tail_indices) in groups.items():
        color = GROUP_STRATEGY_COLORS[strategy]
        head = project_centroid(values, head_indices, pca)
        tail = project_centroid(values, tail_indices, pca)
        ax.scatter(
            head[0],
            head[1],
            marker="^",
            s=105,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=7,
        )
        ax.scatter(
            tail[0],
            tail[1],
            marker="X",
            s=105,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=7,
        )
        for kind, point in (("head", head), ("tail", tail)):
            ax.annotate(
                f"{strategy.replace('_', ' ')} {kind}",
                (float(point[0]), float(point[1])),
                xytext=offsets[(strategy, kind)],
                textcoords="offset points",
                fontsize=7.5,
                color=color,
                fontweight="bold",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.72,
                    "pad": 1,
                },
            )
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            label=strategy.replace("_", " "),
            markersize=7,
        )
        for strategy, color in GROUP_STRATEGY_COLORS.items()
    ]
    handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="^",
                color="none",
                markerfacecolor="#64748b",
                label="head centroid",
                markersize=8,
            ),
            Line2D(
                [0],
                [0],
                marker="X",
                color="none",
                markerfacecolor="#64748b",
                label="tail centroid",
                markersize=8,
            ),
        ]
    )
    ax.legend(handles=handles, loc="upper right", fontsize=7.5, frameon=True)


def plot_threshold_centroids(
    ax: plt.Axes,
    values: torch.Tensor,
    pca: dict[str, torch.Tensor],
    frame: pd.DataFrame,
    item_counts: torch.Tensor,
    canonical_head: torch.Tensor,
    canonical_tail: torch.Tensor,
    title: str,
) -> None:
    plot_background(ax, frame, title)
    groups = {
        threshold: steering.filter_direction_estimation_groups(
            canonical_head,
            canonical_tail,
            item_counts,
            threshold,
        )
        for threshold in MIN_INTERACTION_THRESHOLDS
    }
    head = project_centroid(values, groups[0][0], pca)
    ax.scatter(
        head[0],
        head[1],
        marker="^",
        s=120,
        color="#111827",
        edgecolor="white",
        linewidth=0.8,
        zorder=8,
    )
    ax.annotate(
        "head centroid\n(unchanged)",
        (float(head[0]), float(head[1])),
        xytext=(7, 7),
        textcoords="offset points",
        fontsize=7.5,
        color="#111827",
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 1},
    )
    tail_points: list[torch.Tensor] = []
    for threshold in MIN_INTERACTION_THRESHOLDS:
        tail = project_centroid(values, groups[threshold][1], pca)
        tail_points.append(tail)
        color = THRESHOLD_COLORS[threshold]
        ax.scatter(
            tail[0],
            tail[1],
            marker="X",
            s=105,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=8,
        )
    path = torch.stack(tail_points)
    ax.plot(
        path[:, 0],
        path[:, 1],
        color="#64748b",
        linestyle=":",
        linewidth=1.2,
        alpha=0.75,
        zorder=5,
    )
    handles = [
        Line2D(
            [0],
            [0],
            color="none",
            marker="X",
            markerfacecolor=THRESHOLD_COLORS[t],
            label=f"min interactions = {t}",
            markersize=7,
        )
        for t in MIN_INTERACTION_THRESHOLDS
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor="#111827",
            label="head centroid",
            markersize=8,
        )
    )
    ax.legend(handles=handles, loc="upper right", fontsize=7.3, frameon=True)


def plot_centroid_ablation_pca(
    item_embeddings: torch.Tensor,
    item_counts: torch.Tensor,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
    figures_dir: Path,
) -> Path:
    """Show how group definitions and interaction filters move centroids in PCA."""
    raw_values = item_embeddings.float()
    normalized_values = steering.normalize_rows(item_embeddings.float())
    raw_pca = fit_pca_2d(raw_values)
    normalized_pca = fit_pca_2d(normalized_values)
    raw_coords = raw_pca["projected"]
    normalized_coords = normalized_pca["projected"]
    raw_frame = membership_frame(raw_coords, item_counts, short_head, long_tail)
    normalized_frame = membership_frame(
        normalized_coords, item_counts, short_head, long_tail
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 12.4))
    plot_group_strategy_centroids(
        axes[0, 0],
        raw_values,
        raw_pca,
        raw_frame,
        item_counts,
        "Group strategies - raw embeddings",
    )
    plot_group_strategy_centroids(
        axes[0, 1],
        normalized_values,
        normalized_pca,
        normalized_frame,
        item_counts,
        "Group strategies - normalized embeddings",
    )
    plot_threshold_centroids(
        axes[1, 0],
        raw_values,
        raw_pca,
        raw_frame,
        item_counts,
        short_head,
        long_tail,
        "Minimum interactions - raw embeddings",
    )
    plot_threshold_centroids(
        axes[1, 1],
        normalized_values,
        normalized_pca,
        normalized_frame,
        item_counts,
        short_head,
        long_tail,
        "Minimum interactions - normalized embeddings",
    )
    set_equal_limits(axes[0, 0], raw_coords)
    set_equal_limits(axes[1, 0], raw_coords)
    set_equal_limits(axes[0, 1], normalized_coords)
    set_equal_limits(axes[1, 1], normalized_coords)
    fig.suptitle(
        "movielens_1m - PCA of steering-estimation centroids",
        fontsize=20,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.955,
        "Markers show projected centroids; dotted lines trace how the tail centroid changes with the interaction threshold.",
        ha="center",
        color="#64748b",
        fontsize=10.5,
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.93])
    path = figures_dir / "movielens_1m_seed_42_centroid_ablation_pca.png"
    fig.savefig(path, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_readme(
    out_dir: Path, generated: list[Path], metadata: dict[str, object]
) -> None:
    (out_dir / "README.md").write_text(
        "# Embedding PCA steering visualization\n\n"
        "This folder visualizes only additive and angular item steering, because these methods actually transform item embeddings. MMR and xQuAD are excluded because they re-rank items without changing the embedding geometry.\n\n"
        "For movement figures, PCA is fitted once on baseline BPR item embeddings `q_i`; transformed embeddings `q_i'` are projected into the same PCA space. The centroid-ablation figure uses separate PCA bases fitted on raw and row-normalized baseline embeddings. Centroids are computed in the full embedding space and then projected into 2D.\n\n"
        "Configuration:\n\n"
        f"- dataset: `{metadata['dataset']}`\n"
        f"- seed: `{metadata['seed']}`\n"
        f"- normalized additive: `tail_only_additive_norm_preserve`, `alpha={metadata['alpha']}`\n"
        f"- normalized angular: `tail_only_angular_relative`, `degree={metadata['degree']}`\n"
        f"- raw additive: `tail_only_additive`, `alpha={metadata['alpha']}`\n"
        f"- raw angular: `tail_only_angular_relative_raw`, `degree={metadata['degree']}`\n"
        f"- sampled arrows: `{metadata['n_arrow_items']}` long-tail items\n\n"
        "Generated PNG files:\n\n"
        + "\n".join(f"- `{path.name}`" for path in generated)
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    base_plots.configure_matplotlib()
    sns.set_theme(style="whitegrid")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = cleanup_static_figures(args.out_dir)

    data = load_movielens_1m_seed_42()
    item_embeddings = data["item_embeddings"]
    short_head = data["short_head"]
    long_tail = data["long_tail"]
    item_counts = data["item_counts"]

    steered = build_steered_embeddings(
        item_embeddings, short_head, long_tail, args.alpha, args.degree
    )
    pca = fit_pca_2d(item_embeddings)
    baseline_coords = pca["projected"]
    additive_norm_coords = transform_pca_2d(steered["additive_norm"], pca)
    angular_norm_coords = transform_pca_2d(steered["angular_norm"], pca)
    additive_raw_coords = transform_pca_2d(steered["additive_raw"], pca)
    angular_raw_coords = transform_pca_2d(steered["angular_raw"], pca)
    frame = membership_frame(baseline_coords, item_counts, short_head, long_tail)
    arrow_sample = sample_long_tail(long_tail, args.max_arrow_items)

    generated = [
        plot_baseline(frame, baseline_coords, figures_dir),
        plot_centroid_ablation_pca(
            item_embeddings,
            item_counts,
            short_head,
            long_tail,
            figures_dir,
        ),
        plot_comparison(
            frame,
            baseline_coords,
            additive_norm_coords,
            angular_norm_coords,
            long_tail,
            arrow_sample,
            args.alpha,
            args.degree,
            "normalized",
            "movielens_1m_seed_42_additive_vs_angular_norm_pca.png",
            figures_dir,
        ),
        plot_comparison(
            frame,
            baseline_coords,
            additive_raw_coords,
            angular_raw_coords,
            long_tail,
            arrow_sample,
            args.alpha,
            args.degree,
            "raw",
            "movielens_1m_seed_42_additive_vs_angular_raw_pca.png",
            figures_dir,
        ),
    ]

    metadata = {
        "purpose": "2D PCA visualization of item steering and direction-estimation centroid ablations.",
        "dataset": MOVIELENS_1M_SEED_42["dataset"],
        "seed": MOVIELENS_1M_SEED_42["seed"],
        "run_id": MOVIELENS_1M_SEED_42["run_id"],
        "checkpoint_path": str(data["checkpoint_path"]),
        "train_path": str(data["train_path"]),
        "test_path": str(data["test_path"]),
        "alpha": args.alpha,
        "degree": args.degree,
        "pca_fit": "baseline_item_embeddings_only; separate raw/normalized bases for centroid ablation",
        "centroid_group_strategies": ["cumulative_80", "extreme_10"],
        "centroid_min_interactions": list(MIN_INTERACTION_THRESHOLDS),
        "n_items": int(data["n_items"]),
        "n_short_head": int(short_head.numel()),
        "n_long_tail": int(long_tail.numel()),
        "n_arrow_items": int(arrow_sample.numel()),
        "additive_zero_max_abs_diff": float(steered["additive_zero_max_abs_diff"]),
        "angular_zero_max_abs_diff": float(steered["angular_zero_max_abs_diff"]),
        "angular_norm_n_effectively_rotated": int(steered["angular_norm_n_rotated"]),
        "angular_raw_n_effectively_rotated": int(steered["angular_raw_n_rotated"]),
        "generated_figures": [str(path) for path in generated],
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    write_readme(args.out_dir, generated, metadata)
    print(f"Wrote embedding PCA visualization to {args.out_dir}")


if __name__ == "__main__":
    main()
