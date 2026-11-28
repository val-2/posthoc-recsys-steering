#!/usr/bin/env python3
"""Additive and angular item steering on a WarpRec BPR checkpoint.

The direction is the difference between the short-head and long-tail centroids
of the item embeddings:

    v = mean(short-head item embeddings) - mean(long-tail item embeddings)

Adding the same alpha * v to every item leaves each user's ranking unchanged,
because it shifts all the scores of user u by alpha * p_u^T v. That transform
is kept as a sanity check. The other transforms apply the direction only to
some items or rotate the items in a plane that contains it. At alpha = 0 every
transform reproduces the BPR baseline.

``compute_head_tail`` defines the short-head/long-tail split that all the later
scripts use.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = (
    ROOT
    / "experiments/warprec/thesis_mvp_artifacts/ThesisMVP/serialized/BPR_HandsomeMaskedAntelope.pth"
)
TRAIN_PATH = ROOT / "experiments/warprec/thesis_mvp_artifacts/ThesisMVP/split/train.tsv"
TEST_PATH = ROOT / "experiments/warprec/thesis_mvp_artifacts/ThesisMVP/split/test.tsv"
OUT_DIR = ROOT / "experiments/steering/item_steering_mvp"

K = 10
POP_RATIO = 0.8
ALPHAS = [-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0]
DEGREES = [-45, -30, -20, -15, -10, -5, 0, 5, 10, 15, 20, 30, 45]
TRANSFORMS = [
    "global_additive",
    "tail_only_additive",
    "tail_only_additive_norm_preserve",
    "head_tail_contrastive",
]
ANGULAR_TRANSFORMS = [
    "tail_only_angular_relative",
    "tail_only_angular_relative_raw",
]
PLANE_STRATEGIES = [
    "item_pca_residual",
]
EPS = 1e-8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run post-hoc item steering on the thesis BPR checkpoint."
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=ALPHAS,
        help="Alpha values to evaluate.",
    )
    parser.add_argument(
        "--transforms",
        nargs="*",
        choices=TRANSFORMS,
        default=TRANSFORMS,
        help="Item-steering transforms to evaluate.",
    )
    parser.add_argument(
        "--degrees",
        nargs="+",
        type=float,
        default=DEGREES,
        help="Rotation degrees to evaluate for angular steering.",
    )
    parser.add_argument(
        "--angular-transforms",
        nargs="*",
        choices=ANGULAR_TRANSFORMS,
        default=[],
        help="Angular item-steering transforms to evaluate.",
    )
    parser.add_argument(
        "--plane-strategy",
        choices=PLANE_STRATEGIES,
        default="item_pca_residual",
        help="Strategy used to construct the angular steering plane.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Directory where results, recommendations and metadata are written.",
    )
    parser.add_argument(
        "--purpose",
        default="First post-hoc item-steering MVP for the thesis.",
        help="Short description stored in metadata.json.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=CHECKPOINT_PATH,
        help="BPR checkpoint to evaluate.",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=TRAIN_PATH,
        help="Train split used to rebuild raw/internal id maps and mask seen items.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=TEST_PATH,
        help="Test split used for full-catalog evaluation.",
    )
    parser.add_argument(
        "--dataset-name",
        default="movielens_100k",
        help="Dataset label stored in outputs.",
    )
    parser.add_argument(
        "--run-id",
        default="default",
        help="Run identifier stored in outputs.",
    )
    return parser.parse_args()


def load_split(
    train_path: Path, test_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, list[int], list[int]]:
    """Load WarpRec split and rebuild its sorted raw-id to internal-id maps."""
    train = pd.read_csv(train_path, sep="\t")
    test = pd.read_csv(test_path, sep="\t")

    raw_users = sorted(train["user_id"].unique().tolist())
    raw_items = sorted(train["item_id"].unique().tolist())
    user_map = {raw_id: idx for idx, raw_id in enumerate(raw_users)}
    item_map = {raw_id: idx for idx, raw_id in enumerate(raw_items)}

    train = train.copy()
    train["uidx"] = train["user_id"].map(user_map)
    train["iidx"] = train["item_id"].map(item_map)

    test = test[test["user_id"].isin(user_map) & test["item_id"].isin(item_map)].copy()
    test["uidx"] = test["user_id"].map(user_map)
    test["iidx"] = test["item_id"].map(item_map)

    return train, test, raw_users, raw_items


def build_eval_tensors(
    train: pd.DataFrame, test: pd.DataFrame, n_users: int, n_items: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create train mask, explicit target ratings and item popularity counts."""
    train_mask = torch.zeros((n_users, n_items), dtype=torch.bool)
    train_mask[
        train["uidx"].to_numpy(copy=True),
        train["iidx"].to_numpy(copy=True),
    ] = True

    target = torch.zeros((n_users, n_items), dtype=torch.float32)
    target[
        torch.as_tensor(test["uidx"].to_numpy(copy=True), dtype=torch.long),
        torch.as_tensor(test["iidx"].to_numpy(copy=True), dtype=torch.long),
    ] = torch.as_tensor(test["rating"].to_numpy(copy=True), dtype=torch.float32)

    item_counts = torch.bincount(
        torch.as_tensor(train["iidx"].to_numpy(copy=True), dtype=torch.long),
        minlength=n_items,
    ).float()

    return train_mask, target, item_counts


def compute_head_tail(
    item_counts: torch.Tensor, pop_ratio: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror WarpRec's popularity split for short-head and long-tail items."""
    sorted_interactions, sorted_indices = torch.sort(item_counts, descending=True)
    cumulative_pop = torch.cumsum(sorted_interactions, dim=0)
    cutoff_index = torch.where(cumulative_pop > item_counts.sum() * pop_ratio)[0][0]
    return sorted_indices[: cutoff_index + 1], sorted_indices[cutoff_index + 1 :]


def compute_direction_estimation_groups(
    item_counts: torch.Tensor,
    strategy: str,
    pop_ratio: float = POP_RATIO,
    extreme_fraction: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select groups used only to estimate the popularity direction.

    Steering application and metric evaluation keep using the canonical
    cumulative split. Separating these roles lets direction ablations change
    one experimental factor at a time.
    """
    if strategy == "cumulative_80":
        return compute_head_tail(item_counts, pop_ratio)
    if strategy != "extreme_10":
        raise ValueError(f"Unknown direction estimation strategy: {strategy}")
    if not 0.0 < extreme_fraction <= 0.5:
        raise ValueError("extreme_fraction must be in (0, 0.5].")

    n_items = int(item_counts.numel())
    group_size = max(1, math.ceil(n_items * extreme_fraction))
    # Stable sorting makes item index the deterministic tie-break for equal counts.
    popularity_order = torch.argsort(item_counts, descending=True, stable=True)
    return popularity_order[:group_size], popularity_order[-group_size:]


def filter_direction_estimation_groups(
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
    item_counts: torch.Tensor,
    min_interactions: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter centroid groups without changing the steering application mask.

    Counts come from the training split. Items below the threshold remain in the
    catalog and may still be steered or recommended; they are excluded only from
    the head/tail centroids used to estimate the popularity direction.
    """
    if min_interactions < 0:
        raise ValueError("min_interactions must be non-negative")

    eligible = item_counts >= min_interactions
    filtered_head = short_head[eligible[short_head]]
    filtered_tail = long_tail[eligible[long_tail]]
    if filtered_head.numel() == 0 or filtered_tail.numel() == 0:
        raise ValueError(
            "Minimum-interaction filter produced an empty estimation group: "
            f"min_interactions={min_interactions}, head={filtered_head.numel()}, "
            f"tail={filtered_tail.numel()}"
        )
    return filtered_head, filtered_tail


def dcg(relevance: torch.Tensor) -> torch.Tensor:
    discounts = 1.0 / torch.log2(
        torch.arange(2, relevance.size(1) + 2, dtype=torch.float32)
    )
    return (relevance * discounts).sum(dim=1)


def discounted_sum(k: int) -> torch.Tensor:
    ranks = torch.arange(k, dtype=torch.float32)
    return torch.sum(1.0 / torch.log2(ranks + 2))


def evaluate_topk(
    topk_indices: torch.Tensor,
    target: torch.Tensor,
    item_counts: torch.Tensor,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
    n_users: int,
    n_items: int,
) -> dict[str, float]:
    """Compute the same top-k metrics used in the full WarpRec baseline."""
    valid_users_mask = (target > 0).any(dim=1)
    target_valid = target[valid_users_mask]
    binary_target = (target_valid > 0).float()
    discounted_target = torch.where(
        target_valid > 0, 2 ** (target_valid + 1) - 1, target_valid
    )

    topk_binary = torch.gather(binary_target, dim=1, index=topk_indices)
    topk_discounted = torch.gather(discounted_target, dim=1, index=topk_indices)

    ideal_discounted = torch.topk(discounted_target, K, dim=1).values
    ndcg = (dcg(topk_discounted) / dcg(ideal_discounted).clamp(min=1e-10)).nan_to_num(0)

    relevant = binary_target.sum(dim=1).float()
    recall = torch.where(
        relevant > 0,
        topk_binary.sum(dim=1).float() / relevant,
        torch.tensor(0.0),
    )
    hit_rate = (topk_binary.sum(dim=1) > 0).float()

    is_long_tail = torch.isin(topk_indices, long_tail)
    aplt = is_long_tail.sum(dim=1).float() / K

    popularity = torch.clamp(item_counts, min=1)
    arp = popularity[topk_indices].mean(dim=1).float()

    flattened = topk_indices.flatten().long()
    rec_counts = torch.bincount(flattened, minlength=n_items).float()
    coverage = (rec_counts > 0).sum().item()

    probs = rec_counts / flattened.numel()
    nonzero_probs = probs[probs > 0]
    shannon_entropy = -torch.sum(nonzero_probs * torch.log(nonzero_probs)).item()

    recommended_counts = rec_counts[rec_counts > 0]
    if recommended_counts.numel() == 0:
        gini = 0.0
    else:
        sorted_counts, _ = torch.sort(recommended_counts)
        offset = n_items - recommended_counts.numel()
        j = torch.arange(recommended_counts.numel(), dtype=sorted_counts.dtype)
        contributions = (2 * (j + offset + 1) - n_items - 1) * (
            sorted_counts / flattened.numel()
        )
        gini = (torch.sum(contributions) / (n_items - 1)).item()

    novelty = (1 - (torch.clamp(item_counts, min=1) / n_users)).float()
    epc = (dcg(topk_binary * novelty[topk_indices]) / discounted_sum(K)).float()

    short_recs = torch.isin(topk_indices, short_head).sum().float()
    long_recs = torch.isin(topk_indices, long_tail).sum().float()
    pr_rsp = torch.stack([short_recs / len(short_head), long_recs / len(long_tail)])
    pop_rsp = (
        torch.std(pr_rsp, unbiased=False) / torch.mean(pr_rsp)
        if torch.mean(pr_rsp) > 0
        else torch.tensor(0.0)
    )

    positive_items = binary_target.nonzero(as_tuple=True)[1]
    short_gt = torch.isin(positive_items, short_head).sum().float()
    long_gt = torch.isin(positive_items, long_tail).sum().float()
    if short_gt == 0 or long_gt == 0:
        pop_reo = torch.tensor(0.0)
    else:
        pr_reo = torch.stack([short_recs / short_gt, long_recs / long_gt])
        pop_reo = torch.std(pr_reo, unbiased=False) / torch.mean(pr_reo)

    return {
        "nDCG": ndcg.mean().item(),
        "Recall": recall.mean().item(),
        "HitRate": hit_rate.mean().item(),
        "APLT": aplt.mean().item(),
        "ARP": arp.mean().item(),
        "ItemCoverage": coverage,
        "ShannonEntropy": shannon_entropy,
        "Gini": gini,
        "EPC": epc.mean().item(),
        "PopRSP": pop_rsp.item(),
        "PopREO": pop_reo.item(),
    }


def build_item_weights(
    transform_name: str,
    n_items: int,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
) -> torch.Tensor:
    """Return per-item steering weights for each MVP transform."""
    weights = torch.zeros((n_items, 1), dtype=torch.float32)

    if transform_name == "global_additive":
        weights[:] = 1.0
    elif transform_name in {"tail_only_additive", "tail_only_additive_norm_preserve"}:
        weights[long_tail] = 1.0
    elif transform_name == "head_tail_contrastive":
        weights[long_tail] = 1.0
        weights[short_head] = -1.0
    else:
        raise ValueError(f"Unknown transform: {transform_name}")

    return weights


def normalize_rows(values: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Normalize rows while avoiding division by zero."""
    return values / values.norm(dim=1, keepdim=True).clamp(min=eps)


def normalize_vector(value: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Normalize a vector while avoiding division by zero."""
    return value / value.norm().clamp(min=eps)


def compute_angular_plane(
    item_embeddings: torch.Tensor,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
    strategy: str,
    normalize_items: bool = True,
) -> dict[str, torch.Tensor | float | str]:
    """Build the 2D angular steering plane from item embeddings."""
    if strategy != "item_pca_residual":
        raise ValueError(f"Unknown plane strategy: {strategy}")

    plane_items = (
        normalize_rows(item_embeddings.float())
        if normalize_items
        else item_embeddings.float()
    )
    mu_head = plane_items[short_head].mean(dim=0)
    mu_tail = plane_items[long_tail].mean(dim=0)

    # b1 points from long-tail toward short-head popularity. Rotating only tail
    # items around this axis lets degree control exposure without retraining BPR.
    b1 = normalize_vector(mu_head - mu_tail)

    residuals = plane_items - (plane_items @ b1).unsqueeze(1) * b1
    centered_residuals = residuals - residuals.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(centered_residuals, full_matrices=False)
    b2 = vh[0]
    b2 = b2 - (b2 @ b1) * b1
    b2 = normalize_vector(b2)

    # Fix the arbitrary SVD sign so repeated runs are easier to compare.
    if b2.sum() < 0:
        b2 = -b2

    source = "normalized" if normalize_items else "raw"
    return {
        "b1": b1,
        "b2": b2,
        "b1_definition": f"normalize(mean({source}_head_items) - mean({source}_tail_items))",
        "b2_definition": f"first principal component of {source} item embeddings residualized against b1",
        "b1_b2_cosine": torch.dot(b1, b2).item(),
        "embedding_normalization": "plane_normalized"
        if normalize_items
        else "plane_raw",
    }


def compute_additive_steering_vector(
    item_embeddings: torch.Tensor,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
    normalize_items: bool,
) -> torch.Tensor:
    """Compute the additive head-tail direction.

    Raw additive uses raw centroids. The normalized additive control estimates
    the direction from row-normalized item embeddings and then uses a unit
    direction, making it more comparable to the angular normalized-plane setup.
    """
    direction_items = (
        normalize_rows(item_embeddings.float())
        if normalize_items
        else item_embeddings.float()
    )
    direction = direction_items[short_head].mean(dim=0) - direction_items[
        long_tail
    ].mean(dim=0)
    return normalize_vector(direction) if normalize_items else direction


def apply_additive_transform(
    item_embeddings: torch.Tensor,
    alpha: float,
    item_weights: torch.Tensor,
    steering_vector: torch.Tensor,
    transform_name: str,
) -> torch.Tensor:
    """Apply additive steering, optionally preserving original item norms."""
    if abs(alpha) <= EPS:
        return item_embeddings.clone()

    steered_items = item_embeddings + alpha * item_weights * steering_vector
    if transform_name != "tail_only_additive_norm_preserve":
        return steered_items

    selected = item_weights.squeeze(1) != 0
    if not selected.any():
        return steered_items

    original_norm = item_embeddings[selected].norm(dim=1, keepdim=True)
    steered_norm = steered_items[selected].norm(dim=1, keepdim=True).clamp(min=EPS)
    steered_items[selected] = steered_items[selected] / steered_norm * original_norm
    return steered_items


def apply_angular_transform(
    item_embeddings: torch.Tensor,
    degree: float,
    b1: torch.Tensor,
    b2: torch.Tensor,
    transform_name: str,
    long_tail: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float | int | str]]:
    """Rotate selected item projections inside the angular steering plane."""
    if transform_name not in ANGULAR_TRANSFORMS:
        raise ValueError(f"Unknown angular transform: {transform_name}")

    theta = torch.tensor(degree * torch.pi / 180.0, dtype=item_embeddings.dtype)
    cos_theta = torch.cos(theta)
    sin_theta = torch.sin(theta)

    steered_items = item_embeddings.clone()
    selected = long_tail
    selected_items = item_embeddings[selected]

    c1 = selected_items @ b1
    c2 = selected_items @ b2
    projection_norm = torch.sqrt(c1.square() + c2.square())
    valid_projection = projection_norm > EPS

    rotated_c1 = cos_theta * c1 - sin_theta * c2
    rotated_c2 = sin_theta * c1 + cos_theta * c2

    original_parallel = c1.unsqueeze(1) * b1 + c2.unsqueeze(1) * b2
    rotated_parallel = rotated_c1.unsqueeze(1) * b1 + rotated_c2.unsqueeze(1) * b2
    candidate_items = selected_items - original_parallel + rotated_parallel

    steered_items[selected[valid_projection]] = candidate_items[valid_projection]
    n_rotated = int(valid_projection.sum().item())
    n_effectively_rotated = 0 if abs(degree) <= EPS else n_rotated
    n_long_tail = int(long_tail.numel())
    stats = {
        "n_effectively_rotated": n_effectively_rotated,
        "n_long_tail_items": n_long_tail,
        "long_tail_selected_ratio": n_rotated / n_long_tail if n_long_tail else 0.0,
    }
    return steered_items, stats


def add_relative_summary(results_df: pd.DataFrame, baseline: pd.Series) -> pd.DataFrame:
    """Add relative trade-off columns used across steering reports."""
    summary_df = results_df.copy()
    summary_df["ndcg_loss_pct"] = (
        (baseline["nDCG"] - summary_df["nDCG"]) / baseline["nDCG"] * 100
    )
    summary_df["recall_loss_pct"] = (
        (baseline["Recall"] - summary_df["Recall"]) / baseline["Recall"] * 100
    )
    summary_df["aplt_gain_x"] = summary_df["APLT"] / baseline["APLT"]
    summary_df["aplt_gain_pct"] = (
        (summary_df["APLT"] - baseline["APLT"]) / baseline["APLT"] * 100
    )
    summary_df["arp_reduction_pct"] = (
        (baseline["ARP"] - summary_df["ARP"]) / baseline["ARP"] * 100
    )
    summary_df["coverage_gain_pct"] = (
        (summary_df["ItemCoverage"] - baseline["ItemCoverage"])
        / baseline["ItemCoverage"]
        * 100
    )
    summary_df["entropy_gain_pct"] = (
        (summary_df["ShannonEntropy"] - baseline["ShannonEntropy"])
        / baseline["ShannonEntropy"]
        * 100
    )
    summary_df["gini_reduction_pct"] = (
        (baseline["Gini"] - summary_df["Gini"]) / baseline["Gini"] * 100
    )
    summary_df["popreo_reduction_pct"] = (
        (baseline["PopREO"] - summary_df["PopREO"]) / baseline["PopREO"] * 100
    )
    return summary_df


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    alphas = args.alphas
    transforms = args.transforms
    degrees = args.degrees
    angular_transforms = args.angular_transforms

    out_dir.mkdir(parents=True, exist_ok=True)

    train, test, raw_users, raw_items = load_split(args.train_path, args.test_path)
    n_users = len(raw_users)
    n_items = len(raw_items)

    train_mask, target, item_counts = build_eval_tensors(train, test, n_users, n_items)
    valid_user_indices = torch.where((target > 0).any(dim=1))[0]

    checkpoint = torch.load(
        args.checkpoint_path, map_location="cpu", weights_only=False
    )
    state_dict = checkpoint["state_dict"]
    user_embeddings = state_dict["user_embedding.weight"].float()
    item_embeddings = state_dict["item_embedding.weight"][:-1].float()

    if user_embeddings.shape[0] != n_users:
        raise ValueError(
            f"Expected {n_users} user embeddings, found {user_embeddings.shape[0]}"
        )
    if item_embeddings.shape[0] != n_items:
        raise ValueError(
            f"Expected {n_items} item embeddings, found {item_embeddings.shape[0]}"
        )

    short_head, long_tail = compute_head_tail(item_counts, POP_RATIO)
    raw_steering_vector = compute_additive_steering_vector(
        item_embeddings=item_embeddings,
        short_head=short_head,
        long_tail=long_tail,
        normalize_items=False,
    )
    normalized_steering_vector = compute_additive_steering_vector(
        item_embeddings=item_embeddings,
        short_head=short_head,
        long_tail=long_tail,
        normalize_items=True,
    )
    steering_vector_cosine = torch.dot(
        normalize_vector(raw_steering_vector),
        normalized_steering_vector,
    ).item()

    results: list[dict[str, float | int | str]] = []
    recommendations: list[dict[str, float | int]] = []
    angular_plane = None
    angular_planes: dict[str, dict[str, torch.Tensor | float | str]] = {}

    for transform_name in transforms:
        item_weights = build_item_weights(
            transform_name=transform_name,
            n_items=n_items,
            short_head=short_head,
            long_tail=long_tail,
        )

        for alpha in alphas:
            steering_vector = (
                normalized_steering_vector
                if transform_name == "tail_only_additive_norm_preserve"
                else raw_steering_vector
            )
            additive_vector_definition = (
                "normalize(mean(normalized_short_head) - mean(normalized_long_tail))"
                if transform_name == "tail_only_additive_norm_preserve"
                else "mean(short_head) - mean(long_tail)"
            )
            steered_items = apply_additive_transform(
                item_embeddings=item_embeddings,
                alpha=alpha,
                item_weights=item_weights,
                steering_vector=steering_vector,
                transform_name=transform_name,
            )
            scores = user_embeddings @ steered_items.T
            scores = scores.masked_fill(train_mask, float("-inf"))

            topk_scores, topk_indices_all = torch.topk(scores, K, dim=1)
            topk_indices = topk_indices_all[valid_user_indices]
            topk_scores = topk_scores[valid_user_indices]

            metrics = evaluate_topk(
                topk_indices=topk_indices,
                target=target,
                item_counts=item_counts,
                short_head=short_head,
                long_tail=long_tail,
                n_users=n_users,
                n_items=n_items,
            )

            row: dict[str, float | int | str] = {
                "dataset": args.dataset_name,
                "run_id": args.run_id,
                "transform": transform_name,
                "angular_transform": "",
                "alpha": alpha,
                "degree": "",
                "formula": "||q_i|| * normalize(q_i + alpha * w_i * v_norm)"
                if transform_name == "tail_only_additive_norm_preserve"
                else "q_i + alpha * w_i * v",
                "vector": additive_vector_definition,
                "embedding_normalization": "normalized_direction_norm_preserve"
                if transform_name == "tail_only_additive_norm_preserve"
                else "none",
                "plane_strategy": "",
                "b1_definition": "",
                "b2_definition": "",
                "b1_b2_cosine": "",
                "n_effectively_rotated": "",
                "n_long_tail_items": int(long_tail.numel()),
                "long_tail_selected_ratio": "",
                "pop_ratio": POP_RATIO,
                "top_k": K,
                "n_users": n_users,
                "n_items": n_items,
                "n_valid_users": int(valid_user_indices.numel()),
                "n_short_head": int(short_head.numel()),
                "n_long_tail": int(long_tail.numel()),
                "steering_vector_norm": steering_vector.norm().item(),
                "raw_normalized_steering_vector_cosine": steering_vector_cosine,
            }
            row.update(metrics)
            results.append(row)

            for row_idx, user_idx in enumerate(valid_user_indices.tolist()):
                raw_user_id = raw_users[user_idx]
                for rank in range(K):
                    item_idx = int(topk_indices[row_idx, rank].item())
                    recommendations.append(
                        {
                            "transform": transform_name,
                            "angular_transform": "",
                            "alpha": alpha,
                            "degree": "",
                            "embedding_normalization": "normalized_direction_norm_preserve"
                            if transform_name == "tail_only_additive_norm_preserve"
                            else "none",
                            "user_id": int(raw_user_id),
                            "rank": rank + 1,
                            "item_id": int(raw_items[item_idx]),
                            "score": float(topk_scores[row_idx, rank].item()),
                        }
                    )

    if angular_transforms:
        if any(
            transform != "tail_only_angular_relative_raw"
            for transform in angular_transforms
        ):
            angular_planes["plane_normalized"] = compute_angular_plane(
                item_embeddings=item_embeddings,
                short_head=short_head,
                long_tail=long_tail,
                strategy=args.plane_strategy,
                normalize_items=True,
            )
        if "tail_only_angular_relative_raw" in angular_transforms:
            angular_planes["plane_raw"] = compute_angular_plane(
                item_embeddings=item_embeddings,
                short_head=short_head,
                long_tail=long_tail,
                strategy=args.plane_strategy,
                normalize_items=False,
            )
        angular_plane = next(iter(angular_planes.values()))

        for angular_transform in angular_transforms:
            plane_key = (
                "plane_raw"
                if angular_transform == "tail_only_angular_relative_raw"
                else "plane_normalized"
            )
            current_plane = angular_planes[plane_key]
            b1 = current_plane["b1"]
            b2 = current_plane["b2"]
            for degree in degrees:
                steered_items, angular_stats = apply_angular_transform(
                    item_embeddings=item_embeddings,
                    degree=degree,
                    b1=b1,
                    b2=b2,
                    transform_name=angular_transform,
                    long_tail=long_tail,
                )
                scores = user_embeddings @ steered_items.T
                scores = scores.masked_fill(train_mask, float("-inf"))

                topk_scores, topk_indices_all = torch.topk(scores, K, dim=1)
                topk_indices = topk_indices_all[valid_user_indices]
                topk_scores = topk_scores[valid_user_indices]

                metrics = evaluate_topk(
                    topk_indices=topk_indices,
                    target=target,
                    item_counts=item_counts,
                    short_head=short_head,
                    long_tail=long_tail,
                    n_users=n_users,
                    n_items=n_items,
                )

                row = {
                    "dataset": args.dataset_name,
                    "run_id": args.run_id,
                    "transform": "angular",
                    "angular_transform": angular_transform,
                    "alpha": "",
                    "degree": degree,
                    "formula": "q_i - proj_plane(q_i) + rotate(proj_plane(q_i), degree)",
                    "vector": "angular plane from popularity direction and residual item PCA",
                    "embedding_normalization": current_plane["embedding_normalization"],
                    "plane_strategy": args.plane_strategy,
                    "b1_definition": current_plane["b1_definition"],
                    "b2_definition": current_plane["b2_definition"],
                    "b1_b2_cosine": current_plane["b1_b2_cosine"],
                    "n_effectively_rotated": angular_stats["n_effectively_rotated"],
                    "n_long_tail_items": angular_stats["n_long_tail_items"],
                    "long_tail_selected_ratio": angular_stats[
                        "long_tail_selected_ratio"
                    ],
                    "pop_ratio": POP_RATIO,
                    "top_k": K,
                    "n_users": n_users,
                    "n_items": n_items,
                    "n_valid_users": int(valid_user_indices.numel()),
                    "n_short_head": int(short_head.numel()),
                    "n_long_tail": int(long_tail.numel()),
                    "steering_vector_norm": raw_steering_vector.norm().item(),
                    "raw_normalized_steering_vector_cosine": steering_vector_cosine,
                }
                row.update(metrics)
                results.append(row)

                for row_idx, user_idx in enumerate(valid_user_indices.tolist()):
                    raw_user_id = raw_users[user_idx]
                    for rank in range(K):
                        item_idx = int(topk_indices[row_idx, rank].item())
                        recommendations.append(
                            {
                                "transform": "angular",
                                "angular_transform": angular_transform,
                                "alpha": "",
                                "degree": degree,
                                "embedding_normalization": current_plane[
                                    "embedding_normalization"
                                ],
                                "user_id": int(raw_user_id),
                                "rank": rank + 1,
                                "item_id": int(raw_items[item_idx]),
                                "score": float(topk_scores[row_idx, rank].item()),
                            }
                        )

    results_df = pd.DataFrame(results)
    global_baseline = results_df.loc[
        (results_df["transform"] == "global_additive") & (results_df["alpha"] == 0.0)
    ]
    alpha_zero_baseline = results_df.loc[results_df["alpha"] == 0.0]
    degree_zero_baseline = results_df.loc[results_df["degree"] == 0.0]
    if not global_baseline.empty:
        baseline = global_baseline.iloc[0]
    elif not alpha_zero_baseline.empty:
        baseline = alpha_zero_baseline.iloc[0]
    elif not degree_zero_baseline.empty:
        baseline = degree_zero_baseline.iloc[0]
    else:
        raise ValueError(
            "At least one alpha=0 or degree=0 row is required to compute deltas."
        )
    for metric in [
        "nDCG",
        "Recall",
        "HitRate",
        "APLT",
        "ARP",
        "ItemCoverage",
        "ShannonEntropy",
        "Gini",
        "EPC",
        "PopRSP",
        "PopREO",
    ]:
        results_df[f"delta_{metric}"] = results_df[metric] - baseline[metric]

    results_path = out_dir / "results.tsv"
    summary_path = out_dir / "summary.tsv"
    recs_path = out_dir / "recommendations.tsv"
    metadata_path = out_dir / "metadata.json"

    results_df.to_csv(results_path, sep="\t", index=False)
    summary_df = add_relative_summary(results_df, baseline)
    summary_df.to_csv(summary_path, sep="\t", index=False)
    pd.DataFrame(recommendations).to_csv(recs_path, sep="\t", index=False)

    metadata = {
        "purpose": args.purpose,
        "dataset_name": args.dataset_name,
        "run_id": args.run_id,
        "checkpoint": str(args.checkpoint_path),
        "train_split": str(args.train_path),
        "test_split": str(args.test_path),
        "results": str(results_path),
        "summary": str(summary_path),
        "recommendations": str(recs_path),
        "k": K,
        "alphas": alphas,
        "degrees": degrees,
        "transforms": transforms,
        "angular_transforms": angular_transforms,
        "transform_definitions": {
            "global_additive": "w_i=1 for every item; rank-invariant control for dot-product scoring.",
            "tail_only_additive": "w_i=1 for long-tail items and 0 otherwise.",
            "tail_only_additive_norm_preserve": "w_i=1 for long-tail items; v is estimated from row-normalized item embeddings, then modified item embeddings are rescaled to their original norms.",
            "head_tail_contrastive": "w_i=1 for long-tail items and -1 for short-head items.",
            "tail_only_angular_relative": "rotate only long-tail item projections on the popularity/PCA plane.",
            "tail_only_angular_relative_raw": "rotate only long-tail item projections on a popularity/PCA plane built from raw item embeddings.",
        },
        "plane_strategy": args.plane_strategy if angular_transforms else None,
        "angular_plane": {
            key: {
                "b1_definition": plane["b1_definition"],
                "b2_definition": plane["b2_definition"],
                "b1_b2_cosine": plane["b1_b2_cosine"],
                "embedding_normalization": plane["embedding_normalization"],
            }
            for key, plane in angular_planes.items()
        }
        if angular_transforms
        else None,
        "pop_ratio": POP_RATIO,
        "train_rows": int(len(train)),
        "test_rows_after_filter": int(len(test)),
        "n_short_head": int(short_head.numel()),
        "n_long_tail": int(long_tail.numel()),
        "raw_steering_vector_norm": raw_steering_vector.norm().item(),
        "normalized_steering_vector_norm": normalized_steering_vector.norm().item(),
        "raw_normalized_steering_vector_cosine": steering_vector_cosine,
        "note": "alpha=0 and degree=0 are unmodified BPR full-evaluation sanity checks.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Wrote results to {results_path}")
    print(f"Wrote summary to {summary_path}")
    print(f"Wrote recommendations to {recs_path}")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
