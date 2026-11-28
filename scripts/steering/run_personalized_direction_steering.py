#!/usr/bin/env python3
"""Evaluate user-conditioned item steering on MovieLens 1M.

The experiment adapts the idea of a user-specific contrastive steering vector
to recommendation. For each user, BPR's top unseen candidates are split into
short-head and long-tail groups. Their relevance-weighted centroids define a
local direction, which is blended with the established global direction.

Only the direction changes per user. The checkpoint, split, canonical
long-tail application mask, full-catalog evaluator, and norm-preserving
additive transform remain fixed, so the experiment isolates personalization.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

ROOT = Path(__file__).resolve().parents[2]

from scripts.steering.item_steering_mvp import (  # noqa: E402
    EPS,
    K,
    POP_RATIO,
    add_relative_summary,
    build_eval_tensors,
    compute_additive_steering_vector,
    compute_angular_plane,
    compute_head_tail,
    evaluate_topk,
    load_split,
    normalize_rows,
    normalize_vector,
)
from scripts.common.thesis_recsys_common import (  # noqa: E402
    MOVIELENS_1M_SEED_42,
    X_AXIS_TICKS,
    X_AXIS_VIEW,
    cleanup_static_figures,
    normalize_relevance,
    run_paths,
)

OUT_DIR = ROOT / "experiments/steering/personalized_direction_steering"
ALPHAS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 1.00]
DEGREES = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0, 180.0]
ETAS = [0.0, 0.25, 0.50, 0.75, 1.00]
CANDIDATE_K = 200
MIN_ASPECT_ITEMS = 5
BATCH_SIZE = 256
NDCG_LOSS_LIMIT = 5.0

PLOT_METRICS = [
    ("aplt_gain_pct", "APLT gain (%)", "aplt_gain_pct"),
    ("coverage_gain_pct", "Coverage gain (%)", "coverage_gain_pct"),
    ("arp_reduction_pct", "ARP reduction (%)", "arp_reduction_pct"),
    ("gini_reduction_pct", "Gini reduction (%)", "gini_reduction_pct"),
    ("popreo_reduction_pct", "PopREO reduction (%)", "popreo_reduction_pct"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--candidate-k", type=int, default=CANDIDATE_K)
    parser.add_argument("--min-aspect-items", type=int, default=MIN_ASPECT_ITEMS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    parser.add_argument("--degrees", nargs="+", type=float, default=DEGREES)
    parser.add_argument("--etas", nargs="+", type=float, default=ETAS)
    return parser.parse_args()


def candidate_local_directions(
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    train_mask: torch.Tensor,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
    global_direction: torch.Tensor,
    candidate_k: int,
    min_aspect_items: int,
    batch_size: int,
) -> tuple[torch.Tensor, pd.DataFrame]:
    """Estimate one head-minus-tail direction from each user's BPR candidates."""
    n_users, n_items = train_mask.shape
    if candidate_k <= 0 or candidate_k > n_items:
        raise ValueError(f"candidate_k must be in [1, {n_items}]")
    if min_aspect_items <= 0:
        raise ValueError("min_aspect_items must be positive")

    normalized_items = normalize_rows(item_embeddings)
    is_head = torch.zeros(n_items, dtype=torch.bool)
    is_tail = torch.zeros(n_items, dtype=torch.bool)
    is_head[short_head] = True
    is_tail[long_tail] = True

    local_directions = global_direction.repeat(n_users, 1)
    diagnostics: list[dict[str, float | int | bool]] = []

    for start in range(0, n_users, batch_size):
        stop = min(start + batch_size, n_users)
        scores = user_embeddings[start:stop] @ item_embeddings.T
        scores = scores.masked_fill(train_mask[start:stop], float("-inf"))
        candidate_scores, candidate_indices = torch.topk(scores, candidate_k, dim=1)

        for offset in range(stop - start):
            user_idx = start + offset
            indices = candidate_indices[offset]
            scores_u = candidate_scores[offset]
            head_mask = is_head[indices]
            tail_mask = is_tail[indices]
            n_head = int(head_mask.sum().item())
            n_tail = int(tail_mask.sum().item())
            eligible = n_head >= min_aspect_items and n_tail >= min_aspect_items

            local_norm = float("nan")
            cosine_global = 1.0
            angle_global = 0.0
            if eligible:
                relevance = normalize_relevance(scores_u)
                head_weights = relevance[head_mask] + EPS
                tail_weights = relevance[tail_mask] + EPS
                head_centroid = (
                    normalized_items[indices[head_mask]] * head_weights.unsqueeze(1)
                ).sum(dim=0) / head_weights.sum()
                tail_centroid = (
                    normalized_items[indices[tail_mask]] * tail_weights.unsqueeze(1)
                ).sum(dim=0) / tail_weights.sum()
                local_raw = head_centroid - tail_centroid
                local_norm = float(local_raw.norm().item())
                if local_norm > EPS:
                    local = normalize_vector(local_raw)
                    local_directions[user_idx] = local
                    cosine_global = float(
                        torch.dot(local, global_direction).clamp(-1, 1).item()
                    )
                    angle_global = math.degrees(math.acos(cosine_global))
                else:
                    eligible = False

            diagnostics.append(
                {
                    "user_index": user_idx,
                    "n_head_candidates": n_head,
                    "n_tail_candidates": n_tail,
                    "tail_candidate_ratio": n_tail / candidate_k,
                    "eligible_local_direction": eligible,
                    "local_direction_raw_norm": local_norm,
                    "local_global_cosine": cosine_global,
                    "local_global_angle_deg": angle_global,
                }
            )

    return local_directions, pd.DataFrame(diagnostics)


def blend_directions(
    global_direction: torch.Tensor,
    local_directions: torch.Tensor,
    eta: float,
) -> torch.Tensor:
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    blended = (1.0 - eta) * global_direction.unsqueeze(0) + eta * local_directions
    norms = blended.norm(dim=1, keepdim=True)
    near_zero = norms.squeeze(1) <= EPS
    blended = blended / norms.clamp(min=EPS)
    blended[near_zero] = global_direction
    return blended


def personalized_norm_preserving_topk(
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    train_mask: torch.Tensor,
    long_tail: torch.Tensor,
    directions: torch.Tensor,
    alpha: float | torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score a user-specific norm-preserving additive transform analytically."""
    baseline_scores = user_embeddings @ item_embeddings.T
    baseline_scores = baseline_scores.masked_fill(train_mask, float("-inf"))
    alpha_by_user = torch.as_tensor(alpha, dtype=item_embeddings.dtype)
    if alpha_by_user.ndim == 0:
        alpha_by_user = alpha_by_user.repeat(user_embeddings.shape[0])
    if alpha_by_user.shape != (user_embeddings.shape[0],):
        raise ValueError("alpha must be scalar or contain one value per user")
    if torch.all(alpha_by_user.abs() <= EPS):
        return torch.topk(baseline_scores, K, dim=1)

    tail_items = item_embeddings[long_tail]
    tail_norm = tail_items.norm(dim=1).clamp(min=EPS)
    tail_norm_sq = tail_norm.square()
    all_topk_scores: list[torch.Tensor] = []
    all_topk_indices: list[torch.Tensor] = []

    for start in range(0, user_embeddings.shape[0], batch_size):
        stop = min(start + batch_size, user_embeddings.shape[0])
        users = user_embeddings[start:stop]
        user_directions = directions[start:stop]
        alpha_batch = alpha_by_user[start:stop].unsqueeze(1)
        scores = baseline_scores[start:stop].clone()

        base_tail_scores = users @ tail_items.T
        user_direction_score = (users * user_directions).sum(dim=1, keepdim=True)
        item_direction_cosine_term = user_directions @ tail_items.T
        denominator = torch.sqrt(
            (
                tail_norm_sq.unsqueeze(0)
                + 2.0 * alpha_batch * item_direction_cosine_term
                + alpha_batch.square()
            ).clamp(min=EPS)
        )
        steered_tail_scores = (
            tail_norm.unsqueeze(0)
            * (base_tail_scores + alpha_batch * user_direction_score)
            / denominator
        )
        scores[:, long_tail] = steered_tail_scores
        scores = scores.masked_fill(train_mask[start:stop], float("-inf"))
        topk_scores, topk_indices = torch.topk(scores, K, dim=1)
        all_topk_scores.append(topk_scores)
        all_topk_indices.append(topk_indices)

    return torch.cat(all_topk_scores), torch.cat(all_topk_indices)


def personalized_angular_bases(
    personalized_b1: torch.Tensor,
    global_b2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the global secondary axis while making it orthogonal to each b1."""
    b2 = (
        global_b2.unsqueeze(0)
        - (personalized_b1 @ global_b2).unsqueeze(1) * personalized_b1
    )
    b2_norm = b2.norm(dim=1, keepdim=True)
    near_zero = b2_norm.squeeze(1) <= EPS
    b2 = b2 / b2_norm.clamp(min=EPS)
    if near_zero.any():
        raise ValueError("Personalized b1 is collinear with the global angular b2")
    return personalized_b1, b2


def personalized_angular_topk(
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    train_mask: torch.Tensor,
    long_tail: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    degree: float | torch.Tensor,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score per-user rotations analytically without materializing item tensors."""
    baseline_scores = user_embeddings @ item_embeddings.T
    baseline_scores = baseline_scores.masked_fill(train_mask, float("-inf"))
    degree_by_user = torch.as_tensor(degree, dtype=item_embeddings.dtype)
    if degree_by_user.ndim == 0:
        degree_by_user = degree_by_user.repeat(user_embeddings.shape[0])
    if degree_by_user.shape != (user_embeddings.shape[0],):
        raise ValueError("degree must be scalar or contain one value per user")
    if torch.all(degree_by_user.abs() <= EPS):
        return torch.topk(baseline_scores, K, dim=1)

    tail_items = item_embeddings[long_tail]
    all_topk_scores: list[torch.Tensor] = []
    all_topk_indices: list[torch.Tensor] = []

    for start in range(0, user_embeddings.shape[0], batch_size):
        stop = min(start + batch_size, user_embeddings.shape[0])
        users = user_embeddings[start:stop]
        b1_batch = b1[start:stop]
        b2_batch = b2[start:stop]
        theta = torch.deg2rad(degree_by_user[start:stop]).unsqueeze(1)
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)
        scores = baseline_scores[start:stop].clone()
        base_tail_scores = users @ tail_items.T

        c1 = b1_batch @ tail_items.T
        c2 = b2_batch @ tail_items.T
        delta_c1 = (cos_theta - 1.0) * c1 - sin_theta * c2
        delta_c2 = sin_theta * c1 + (cos_theta - 1.0) * c2
        user_b1 = (users * b1_batch).sum(dim=1, keepdim=True)
        user_b2 = (users * b2_batch).sum(dim=1, keepdim=True)
        scores[:, long_tail] = (
            base_tail_scores + delta_c1 * user_b1 + delta_c2 * user_b2
        )
        scores = scores.masked_fill(train_mask[start:stop], float("-inf"))
        topk_scores, topk_indices = torch.topk(scores, K, dim=1)
        all_topk_scores.append(topk_scores)
        all_topk_indices.append(topk_indices)

    return torch.cat(all_topk_scores), torch.cat(all_topk_indices)


def ranking_overlap(reference: torch.Tensor, current: torch.Tensor) -> dict[str, float]:
    intersections = (
        (reference.unsqueeze(2) == current.unsqueeze(1)).any(dim=2).sum(dim=1).float()
    )
    intersection_at_10 = intersections / K
    unions = 2 * K - intersections
    return {
        "intersection_at_10": float(intersection_at_10.mean().item()),
        "jaccard_at_10": float((intersections / unions).mean().item()),
        "users_with_changed_set_pct": float(
            (intersections < K).float().mean().item() * 100
        ),
        "mean_items_replaced": float((K - intersections).mean().item()),
    }


def eta_label(eta: float) -> str:
    return "global direction" if abs(eta) <= EPS else f"personalized eta={eta:g}"


def plot_tradeoff(
    summary: pd.DataFrame,
    y_column: str,
    y_label: str,
    suffix: str,
    figures_dir: Path,
) -> Path:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.0), sharey=True)
    palette = sns.color_palette("viridis", n_colors=len(ETAS))
    color_by_eta = {
        eta: palette[idx] for idx, eta in enumerate(sorted(summary["eta"].unique()))
    }

    for ax, family, panel_title in zip(
        axes,
        ["additive_normalized", "angular_normalized"],
        ["Additive normalized", "Angular normalized"],
        strict=True,
    ):
        family_data = summary[summary["family"].eq(family)]
        for eta, data in family_data.groupby("eta", sort=True):
            data = data.sort_values("control_value")
            is_global = abs(float(eta)) <= EPS
            ax.plot(
                data["ndcg_loss_pct"],
                data[y_column],
                marker="o",
                markersize=5.0,
                linewidth=2.5 if is_global else 2.0,
                linestyle="--" if is_global else "-",
                color=color_by_eta[eta],
                label=eta_label(float(eta)),
            )
        ax.axvline(
            NDCG_LOSS_LIMIT,
            color="#dc2626",
            linestyle="--",
            linewidth=1.5,
            label="5% nDCG loss target",
        )
        ax.axhline(0, color="#94a3b8", linewidth=1.0)
        ax.scatter([0], [0], color="#334155", s=70, zorder=8, label="BPR baseline")
        ax.set_title(panel_title, fontsize=14, fontweight="bold")
        ax.set_xlabel("nDCG@10 loss (%)")
        ax.set_xlim(*X_AXIS_VIEW)
        ax.set_xticks(X_AXIS_TICKS)
        ax.spines[["top", "right"]].set_visible(False)

        ax.legend(fontsize=8.0, ncol=2, loc="upper left")

    visible = summary[summary["ndcg_loss_pct"].between(X_AXIS_VIEW[0], X_AXIS_VIEW[1])][
        y_column
    ].dropna()
    if not visible.empty:
        y_min = min(0.0, float(visible.min()))
        y_max = max(0.0, float(visible.max()))
        padding = max(1.0, (y_max - y_min) * 0.10)
        axes[0].set_ylim(y_min - padding, y_max + padding)

    fig.suptitle(f"movielens_1m - {y_label}", fontsize=18, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.93,
        "Personalized direction; random_holdout, ratio=0.1; seed=42.",
        ha="center",
        color="#64748b",
    )
    axes[0].set_ylabel(y_label)
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.89])
    path = figures_dir / f"movielens_1m_personalized_direction_{suffix}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_direction_diagnostics(
    diagnostics: pd.DataFrame,
    figures_dir: Path,
    candidate_k: int,
    min_aspect_items: int,
) -> Path:
    sns.set_theme(style="whitegrid")
    eligible = diagnostics[diagnostics["eligible_local_direction"]]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    sns.histplot(
        eligible["local_global_cosine"], bins=35, ax=axes[0, 0], color="#0f766e"
    )
    axes[0, 0].set_title("Local vs global direction", fontweight="bold")
    axes[0, 0].set_xlabel("Cosine similarity")

    sns.histplot(
        eligible["local_global_angle_deg"], bins=35, ax=axes[0, 1], color="#2563eb"
    )
    axes[0, 1].set_title("Angular difference", fontweight="bold")
    axes[0, 1].set_xlabel("Angle (degrees)")

    sample = diagnostics.sample(min(1800, len(diagnostics)), random_state=42)
    sns.scatterplot(
        data=sample,
        x="n_head_candidates",
        y="n_tail_candidates",
        hue="eligible_local_direction",
        palette={True: "#0f766e", False: "#dc2626"},
        alpha=0.55,
        s=20,
        ax=axes[1, 0],
    )
    axes[1, 0].axhline(min_aspect_items, color="#64748b", linestyle="--")
    axes[1, 0].set_title(
        f"Composition of BPR top-{candidate_k} candidates", fontweight="bold"
    )
    axes[1, 0].set_xlabel("Short-head candidates")
    axes[1, 0].set_ylabel("Long-tail candidates")

    status = (
        diagnostics["eligible_local_direction"]
        .value_counts()
        .reindex([True, False], fill_value=0)
    )
    axes[1, 1].bar(
        ["Local direction", "Global fallback"],
        status.values,
        color=["#0f766e", "#dc2626"],
    )
    axes[1, 1].set_title("Users covered by personalization", fontweight="bold", pad=12)
    axes[1, 1].set_ylabel("Users")
    axes[1, 1].margins(y=0.16)
    for idx, value in enumerate(status.values):
        axes[1, 1].annotate(
            f"{value:,}\n({value / len(diagnostics) * 100:.1f}%)",
            (idx, value),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "movielens_1m - personalized direction diagnostics",
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.94,
        "Directions use unseen BPR candidates only; no test labels are used.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.91])
    path = figures_dir / "movielens_1m_personalized_direction_diagnostics.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def write_readme(
    out_dir: Path,
    diagnostics: pd.DataFrame,
    figures: list[Path],
    candidate_k: int,
    min_aspect_items: int,
) -> None:
    eligible = diagnostics["eligible_local_direction"]
    lines = [
        "# Personalized direction steering",
        "This experiment evaluates a training-free, user-conditioned item-steering direction on MovieLens 1M seed 42.",
        "## Fixed protocol",
        "- BPR checkpoint and random-holdout split are reused without retraining.",
        f"- Candidate set: top {candidate_k} unseen BPR items per user.",
        f"- A local direction requires at least {min_aspect_items} short-head and {min_aspect_items} long-tail candidates.",
        "- Ineligible users fall back to the global normalized direction.",
        "- The canonical cumulative-80 long-tail remains the only application mask.",
        "- Compared transforms: normalized additive with item-norm preservation and normalized angular steering.",
        "- Personalized angular b2 is the global normalized b2 orthogonalized against each personalized b1.",
        "## Coverage and geometry",
        f"- Eligible users: {int(eligible.sum())}/{len(diagnostics)} ({eligible.mean() * 100:.2f}%).",
        f"- Median local/global cosine among eligible users: {diagnostics.loc[eligible, 'local_global_cosine'].median():.4f}.",
        f"- Median local/global angle among eligible users: {diagnostics.loc[eligible, 'local_global_angle_deg'].median():.2f} degrees.",
        "## Figures",
        *[f"- `{path.relative_to(out_dir)}`" for path in figures],
        "## Methodological note",
        "The construction is inspired by contrastive personalized steering, but it is a RecSys adaptation rather than a reproduction of StyleVector. No test interaction is used to estimate user directions.",
        "Reference: https://aclanthology.org/2025.acl-long.353/",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if sorted(args.etas) != args.etas or 0.0 not in args.etas:
        raise ValueError(
            "etas must be sorted and include 0.0 so global references are available"
        )
    if 0.0 not in args.alphas:
        raise ValueError("alphas must include 0.0 for the baseline sanity check")
    if 0.0 not in args.degrees:
        raise ValueError("degrees must include 0.0 for the baseline sanity check")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = cleanup_static_figures(out_dir)
    checkpoint_path, train_path, test_path = run_paths(MOVIELENS_1M_SEED_42)
    for path in (checkpoint_path, train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(path)

    train, test, raw_users, raw_items = load_split(train_path, test_path)
    n_users = len(raw_users)
    n_items = len(raw_items)
    train_mask, target, item_counts = build_eval_tensors(train, test, n_users, n_items)
    valid_users = torch.where((target > 0).any(dim=1))[0]

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    user_embeddings = state_dict["user_embedding.weight"].float()
    item_embeddings = state_dict["item_embedding.weight"][:-1].float()
    if user_embeddings.shape != (n_users, item_embeddings.shape[1]):
        raise ValueError("Checkpoint user embeddings do not match the split")
    if item_embeddings.shape[0] != n_items:
        raise ValueError("Checkpoint item embeddings do not match the split")

    short_head, long_tail = compute_head_tail(item_counts, POP_RATIO)
    global_direction = compute_additive_steering_vector(
        item_embeddings, short_head, long_tail, normalize_items=True
    )
    global_angular_plane = compute_angular_plane(
        item_embeddings,
        short_head,
        long_tail,
        strategy="item_pca_residual",
        normalize_items=True,
    )
    global_b1 = global_angular_plane["b1"]
    global_b2 = global_angular_plane["b2"]
    if not torch.allclose(global_direction, global_b1, atol=1e-7, rtol=1e-7):
        raise AssertionError(
            "Additive normalized direction and angular normalized b1 differ"
        )
    local_directions, diagnostics = candidate_local_directions(
        user_embeddings=user_embeddings,
        item_embeddings=item_embeddings,
        train_mask=train_mask,
        short_head=short_head,
        long_tail=long_tail,
        global_direction=global_direction,
        candidate_k=args.candidate_k,
        min_aspect_items=args.min_aspect_items,
        batch_size=args.batch_size,
    )
    diagnostics["user_id"] = [raw_users[idx] for idx in diagnostics["user_index"]]
    diagnostics.to_csv(
        out_dir / "user_direction_diagnostics.tsv", sep="\t", index=False
    )

    baseline_scores, baseline_topk_all = personalized_norm_preserving_topk(
        user_embeddings,
        item_embeddings,
        train_mask,
        long_tail,
        global_direction.repeat(n_users, 1),
        alpha=0.0,
        batch_size=args.batch_size,
    )
    baseline_topk = baseline_topk_all[valid_users]
    baseline_metrics = evaluate_topk(
        baseline_topk, target, item_counts, short_head, long_tail, n_users, n_items
    )

    rows: list[dict[str, float | int | str]] = []
    overlaps: list[dict[str, float | int | str]] = []
    global_topk_by_control: dict[tuple[str, float], torch.Tensor] = {}

    for eta in args.etas:
        directions = blend_directions(global_direction, local_directions, eta)
        direction_global_cosine = directions @ global_direction
        personalized_b1, personalized_b2 = personalized_angular_bases(
            directions, global_b2
        )
        for alpha in args.alphas:
            _, topk_indices_all = personalized_norm_preserving_topk(
                user_embeddings,
                item_embeddings,
                train_mask,
                long_tail,
                directions,
                alpha,
                args.batch_size,
            )
            topk_indices = topk_indices_all[valid_users]
            metrics = evaluate_topk(
                topk_indices,
                target,
                item_counts,
                short_head,
                long_tail,
                n_users,
                n_items,
            )
            method = "global_direction" if abs(eta) <= EPS else "personalized_direction"
            row: dict[str, float | int | str] = {
                "dataset": "movielens_1m",
                "run_id": "movielens_1m_seed_42",
                "family": "additive_normalized",
                "method": method,
                "alpha": alpha,
                "degree": float("nan"),
                "control_type": "alpha",
                "control_value": alpha,
                "eta": eta,
                "candidate_k": args.candidate_k,
                "min_aspect_items": args.min_aspect_items,
                "n_users": n_users,
                "n_valid_users": int(valid_users.numel()),
                "n_items": n_items,
                "n_short_head": int(short_head.numel()),
                "n_long_tail": int(long_tail.numel()),
                "n_local_direction_users": int(
                    diagnostics["eligible_local_direction"].sum()
                ),
                "local_direction_user_ratio": float(
                    diagnostics["eligible_local_direction"].mean()
                ),
                "mean_blended_global_cosine": float(
                    direction_global_cosine.mean().item()
                ),
                "median_blended_global_cosine": float(
                    direction_global_cosine.median().item()
                ),
                "formula": "||q_i|| * normalize(q_i + alpha * v_u_eta) for canonical long-tail items",
            }
            row.update(metrics)
            rows.append(row)
            if abs(eta) <= EPS:
                global_topk_by_control[("additive_normalized", alpha)] = (
                    topk_indices.clone()
                )
            overlap = ranking_overlap(
                global_topk_by_control[("additive_normalized", alpha)], topk_indices
            )
            overlaps.append(
                {
                    "family": "additive_normalized",
                    "eta": eta,
                    "control_type": "alpha",
                    "control_value": alpha,
                    **overlap,
                }
            )

        for degree in args.degrees:
            _, topk_indices_all = personalized_angular_topk(
                user_embeddings,
                item_embeddings,
                train_mask,
                long_tail,
                personalized_b1,
                personalized_b2,
                degree,
                args.batch_size,
            )
            topk_indices = topk_indices_all[valid_users]
            metrics = evaluate_topk(
                topk_indices,
                target,
                item_counts,
                short_head,
                long_tail,
                n_users,
                n_items,
            )
            method = "global_direction" if abs(eta) <= EPS else "personalized_direction"
            row = {
                "dataset": "movielens_1m",
                "run_id": "movielens_1m_seed_42",
                "family": "angular_normalized",
                "method": method,
                "alpha": float("nan"),
                "degree": degree,
                "control_type": "degree",
                "control_value": degree,
                "eta": eta,
                "candidate_k": args.candidate_k,
                "min_aspect_items": args.min_aspect_items,
                "n_users": n_users,
                "n_valid_users": int(valid_users.numel()),
                "n_items": n_items,
                "n_short_head": int(short_head.numel()),
                "n_long_tail": int(long_tail.numel()),
                "n_local_direction_users": int(
                    diagnostics["eligible_local_direction"].sum()
                ),
                "local_direction_user_ratio": float(
                    diagnostics["eligible_local_direction"].mean()
                ),
                "mean_blended_global_cosine": float(
                    direction_global_cosine.mean().item()
                ),
                "median_blended_global_cosine": float(
                    direction_global_cosine.median().item()
                ),
                "formula": "rotate q_i on user-conditioned normalized plane (b1_u_eta, orthogonalized global b2)",
            }
            row.update(metrics)
            rows.append(row)
            if abs(eta) <= EPS:
                global_topk_by_control[("angular_normalized", degree)] = (
                    topk_indices.clone()
                )
            overlap = ranking_overlap(
                global_topk_by_control[("angular_normalized", degree)], topk_indices
            )
            overlaps.append(
                {
                    "family": "angular_normalized",
                    "eta": eta,
                    "control_type": "degree",
                    "control_value": degree,
                    **overlap,
                }
            )

    results = pd.DataFrame(rows)
    baseline = pd.Series(baseline_metrics)
    summary = add_relative_summary(results, baseline)
    results.to_csv(out_dir / "results.tsv", sep="\t", index=False)
    summary.to_csv(out_dir / "summary.tsv", sep="\t", index=False)
    pd.DataFrame(overlaps).to_csv(
        out_dir / "ranking_overlap_vs_global.tsv", sep="\t", index=False
    )

    null_rows = summary[summary["control_value"].eq(0.0)]
    metric_columns = list(baseline_metrics)
    if not np.allclose(
        null_rows[metric_columns].to_numpy(float),
        np.tile(baseline[metric_columns].to_numpy(float), (len(null_rows), 1)),
        atol=0,
        rtol=0,
    ):
        raise AssertionError("Null controls do not reproduce the BPR baseline exactly")

    figures = [
        plot_tradeoff(summary, column, label, suffix, figures_dir)
        for column, label, suffix in PLOT_METRICS
    ]
    figures.append(
        plot_direction_diagnostics(
            diagnostics,
            figures_dir,
            candidate_k=args.candidate_k,
            min_aspect_items=args.min_aspect_items,
        )
    )
    metadata = {
        "purpose": "Evaluate a StyleVector-inspired user-specific steering direction without retraining BPR.",
        "dataset": "movielens_1m",
        "seed": 42,
        "split": "random_holdout",
        "split_ratio": 0.1,
        "checkpoint": str(checkpoint_path),
        "train_split": str(train_path),
        "test_split": str(test_path),
        "candidate_k": args.candidate_k,
        "min_aspect_items": args.min_aspect_items,
        "alphas": args.alphas,
        "degrees": args.degrees,
        "etas": args.etas,
        "n_local_direction_users": int(diagnostics["eligible_local_direction"].sum()),
        "local_direction_user_ratio": float(
            diagnostics["eligible_local_direction"].mean()
        ),
        "sanity_check": "Every alpha=0 and degree=0 row exactly reproduces the BPR baseline metrics.",
        "angular_personalization": "b1 is the personalized direction; global normalized b2 is orthogonalized against each b1.",
        "test_labels_used_for_direction": False,
        "outputs": {
            "results": str(out_dir / "results.tsv"),
            "summary": str(out_dir / "summary.tsv"),
            "diagnostics": str(out_dir / "user_direction_diagnostics.tsv"),
            "overlap": str(out_dir / "ranking_overlap_vs_global.tsv"),
            "figures": [str(path) for path in figures],
        },
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_readme(
        out_dir,
        diagnostics,
        figures,
        candidate_k=args.candidate_k,
        min_aspect_items=args.min_aspect_items,
    )

    print(f"Wrote {len(summary)} configurations to {out_dir / 'summary.tsv'}")
    print(
        f"Personalized directions available for {metadata['n_local_direction_users']}/{n_users} users"
    )
    print(f"Generated {len(figures)} PNG figures in {figures_dir}")


if __name__ == "__main__":
    main()
