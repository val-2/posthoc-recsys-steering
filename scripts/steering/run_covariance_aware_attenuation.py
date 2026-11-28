#!/usr/bin/env python3
"""Compare empirical-axis and covariance-aware popularity attenuation.

The calibrated-axis and covariance-aware methods reduce each user's linear
score-popularity covariance by the same fraction. This isolates the direction
used to change scores. The earlier axis attenuation is retained as a reference.
All statistics are estimated from training interactions only.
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
import torch
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]

from scripts.steering import item_steering_mvp as steering  # noqa: E402
from scripts.steering import run_direction_group_ablation as ablation  # noqa: E402
from scripts.steering.run_popularity_axis_attenuation import (
    attenuate_axis,
    popularity_axis,
)  # noqa: E402
from scripts.common.thesis_recsys_common import RANDOM_HOLDOUT_RUNS, run_paths  # noqa: E402

OUT_DIR = ROOT / "experiments/steering/covariance_aware_attenuation"
TEMPORAL_OUT_DIR = (
    ROOT / "experiments/steering/covariance_aware_attenuation_temporal_1m"
)
TEMPORAL_RUN_ID = "movielens_1m_temporal_seed_42"
TEMPORAL_RUN = {
    "dataset": "movielens_1m",
    "seed": 42,
    "run_id": TEMPORAL_RUN_ID,
    "split": "temporal_holdout",
    "ratio": 0.1,
}
AMAZON_RUN_ID = "amazon_video_games_2014_5core_temporal_seed_42"
AMAZON_RUN = {
    "dataset": "amazon_video_games_2014_5core",
    "seed": 42,
    "run_id": AMAZON_RUN_ID,
    "split": "temporal_holdout",
    "ratio": 0.1,
}
AMAZON_OUT_DIR = (
    ROOT / "experiments/steering/covariance_aware_attenuation_amazon_video_games"
)
METHODS = ("axis_original", "axis_matched", "covariance_aware")
LAMBDAS = tuple(
    [round(i * 0.01, 2) for i in range(26)] + [0.30, 0.35, 0.40, 0.50, 0.75, 1.00]
)
ADDITIVE_ALPHAS = tuple(round(i * 0.05, 2) for i in range(61))
METRICS = (
    ("aplt_gain_pct", "APLT gain (%)"),
    ("coverage_gain_pct", "Coverage gain (%)"),
    ("arp_reduction_pct", "ARP reduction (%)"),
    ("gini_reduction_pct", "Gini reduction (%)"),
    ("popreo_reduction_pct", "PopREO reduction (%) - corrected"),
)
COLORS = {
    "axis_original": "#64748b",
    "axis_matched": "#0f766e",
    "covariance_aware": "#2563eb",
    "additive_raw": "#d97706",
}
NORMALIZED_OVERLAY_COLORS = {
    "additive_normalized": "#c2415d",
    "axis_attenuation_norm_preserve": "#b7791f",
}
NORMALIZED_OVERLAY_LABELS = {
    "additive_normalized": "additive normalized",
    "axis_attenuation_norm_preserve": "attenuation on b (norm-preserving)",
}
LABELS = {
    "axis_original": "attenuation on b",
    "axis_matched": "covariance-aware on b",
    "covariance_aware": "covariance-aware on w",
    "additive_raw": "additive raw",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--skip-compute", action="store_true")
    parser.add_argument(
        "--binary-plots",
        action="store_true",
        help="Plot binary nDCG from saved results without replacing graded figures",
    )
    parser.add_argument(
        "--temporal-ml1m",
        action="store_true",
        help="Use the separately trained MovieLens 1M temporal-holdout checkpoint",
    )
    parser.add_argument(
        "--amazon-video-games",
        action="store_true",
        help="Use Amazon Video Games 2014 5-core temporal holdout",
    )
    parser.add_argument(
        "--amazon-additive-raw",
        action="store_true",
        help="Evaluate tail-only additive raw on Amazon and include it in the trade-off plot",
    )
    parser.add_argument(
        "--normalized-baseline-overlay",
        action="store_true",
        help="Re-evaluate additive normalized and norm-preserving attenuation on the selected frozen runs and replace their trade-off PNGs",
    )
    parser.add_argument(
        "--compare-top-k",
        action="store_true",
        help="Evaluate nested top-10/top-20 lists on all five frozen runs, in a separate output directory",
    )
    return parser.parse_args()


def sparse_eval_context(
    test: pd.DataFrame, n_users: int, n_items: int, top_k: int = steering.K
) -> dict[str, object]:
    """Keep Amazon targets sparse; a dense user-item matrix would waste ~1 GiB."""
    target = sparse.csr_matrix(
        (
            test.rating.to_numpy(dtype=np.float32),
            (test.uidx.to_numpy(), test.iidx.to_numpy()),
        ),
        shape=(n_users, n_items),
    )
    valid = np.flatnonzero(np.diff(target.indptr) > 0)
    target = target[valid]
    discounts = 1 / np.log2(np.arange(2, top_k + 2))
    binary_idcg = np.empty(len(valid), dtype=np.float64)
    graded_idcg = np.empty(len(valid), dtype=np.float64)
    for row in range(len(valid)):
        ratings = target.data[target.indptr[row] : target.indptr[row + 1]]
        binary_idcg[row] = discounts[: min(len(ratings), top_k)].sum()
        gains = np.sort(np.exp2(ratings + 1) - 1)[::-1][:top_k]
        graded_idcg[row] = np.dot(gains, discounts[: len(gains)])
    return {
        "target": target,
        "valid": valid,
        "binary_idcg": binary_idcg,
        "graded_idcg": graded_idcg,
        "discounts": discounts,
    }


def corrected_metrics_sparse(
    topk: torch.Tensor,
    context: dict[str, object],
    counts: torch.Tensor,
    head: torch.Tensor,
    tail: torch.Tensor,
    n_users: int,
    n_items: int,
) -> dict[str, float]:
    """Match corrected_metrics without materializing a dense test matrix."""
    target = context["target"]
    assert isinstance(target, sparse.csr_matrix)
    recs = topk.numpy().copy()
    rows = np.repeat(np.arange(len(recs))[:, None], recs.shape[1], axis=1)
    ratings = target[rows, recs].toarray().reshape(recs.shape)
    hits = ratings > 0
    discounts = context["discounts"]
    assert isinstance(discounts, np.ndarray)
    if recs.shape != (target.shape[0], len(discounts)):
        raise ValueError(
            "Recommendation dimensions do not match evaluation users/cutoff"
        )
    graded = np.where(hits, np.exp2(ratings + 1) - 1, 0)
    ndcg = np.mean((graded @ discounts) / context["graded_idcg"])
    ndcg_binary = np.mean((hits @ discounts) / context["binary_idcg"])
    n_relevant = np.diff(target.indptr)
    item_counts = counts.numpy()
    in_tail = np.zeros(n_items, dtype=bool)
    in_tail[tail.numpy()] = True
    in_head = ~in_tail
    rec_counts = np.bincount(recs.ravel(), minlength=n_items).astype(np.float64)
    probability = rec_counts[rec_counts > 0] / recs.size
    sorted_counts = np.sort(rec_counts[rec_counts > 0])
    offset = n_items - len(sorted_counts)
    j = np.arange(len(sorted_counts)) + offset + 1
    gini = np.sum((2 * j - n_items - 1) * sorted_counts / recs.size) / (n_items - 1)
    relevant_item_ids = target.indices
    gt_head = np.count_nonzero(in_head[relevant_item_ids])
    gt_tail = np.count_nonzero(in_tail[relevant_item_ids])
    hit_head = np.count_nonzero(hits & in_head[recs])
    hit_tail = np.count_nonzero(hits & in_tail[recs])
    rates = (
        np.array([hit_head / gt_head, hit_tail / gt_tail])
        if gt_head and gt_tail
        else np.array([np.nan, np.nan])
    )
    popreo = float(rates.std() / rates.mean()) if rates.mean() > 0 else float("nan")
    exposure_rates = np.array(
        [
            np.count_nonzero(in_head[recs]) / len(head),
            np.count_nonzero(in_tail[recs]) / len(tail),
        ]
    )
    pop_rsp = (
        float(exposure_rates.std() / exposure_rates.mean())
        if exposure_rates.mean() > 0
        else 0.0
    )
    novelty = 1 - np.maximum(item_counts, 1) / n_users
    return {
        "nDCG": float(ndcg),
        "nDCG_binary": float(ndcg_binary),
        "Recall": float(np.mean(hits.sum(axis=1) / n_relevant)),
        "HitRate": float(np.mean(hits.any(axis=1))),
        "APLT": float(np.mean(in_tail[recs])),
        "ARP": float(np.mean(np.maximum(item_counts[recs], 1))),
        "ItemCoverage": float(np.count_nonzero(rec_counts)),
        "ShannonEntropy": float(-np.sum(probability * np.log(probability))),
        "Gini": float(gini),
        "EPC": float(np.mean((hits * novelty[recs]) @ discounts / discounts.sum())),
        "PopRSP": pop_rsp,
        "PopREO": popreo,
    }


def nested_topk(
    scores: torch.Tensor,
    top_k: int,
    reference_k: int = steering.K,
    prefix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Preserve the historical top-10 tie ordering when extending the same list."""
    indices = torch.topk(scores, top_k, dim=1).indices
    if top_k <= reference_k:
        return indices
    if prefix is None:
        prefix = torch.topk(scores, reference_k, dim=1).indices
    in_prefix = (indices[:, :, None] == prefix[:, None, :]).any(dim=2)
    positions = torch.arange(top_k).expand_as(indices).masked_fill(in_prefix, top_k)
    suffix_positions = positions.topk(
        top_k - reference_k, largest=False, sorted=True
    ).indices
    return torch.cat((prefix, indices.gather(1, suffix_positions)), dim=1)


def batched_topk(
    users: torch.Tensor,
    items: torch.Tensor,
    train: pd.DataFrame,
    valid: np.ndarray,
    specs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    batch_size: int = 256,
    top_k: int = steering.K,
    strengths: tuple[float, ...] = LAMBDAS,
) -> dict[tuple[str, float], torch.Tensor]:
    """Compute all controls from each score block, never storing the full matrix."""
    seen = train.sort_values("uidx")
    train_users = seen.uidx.to_numpy()
    train_items = seen.iidx.to_numpy()
    boundaries = np.searchsorted(train_users, np.arange(len(users) + 1))
    pieces: dict[tuple[str, float], list[torch.Tensor]] = {
        (method, lam): [] for method in specs for lam in strengths
    }
    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        scores = users[start:end] @ items.T
        lo, hi = boundaries[start], boundaries[end]
        scores[
            torch.as_tensor((train_users[lo:hi] - start).copy()),
            torch.as_tensor(train_items[lo:hi].copy()),
        ] = float("-inf")
        base_topk = nested_topk(scores, top_k)
        for method, (user_factor, item_factor, _) in specs.items():
            user_chunk = user_factor[start:end].float()
            item_values = item_factor.float()
            delta = torch.outer(user_chunk, item_values)
            for lam in strengths:
                indices = (
                    base_topk if lam == 0 else nested_topk(scores - lam * delta, top_k)
                )
                pieces[(method, lam)].append(indices)
        if start % (batch_size * 8) == 0:
            print(f"  scored users {end}/{len(users)}", flush=True)
    valid_tensor = torch.as_tensor(valid)
    return {
        key: torch.cat(chunks, dim=0)[valid_tensor] for key, chunks in pieces.items()
    }


def batched_additive_topk(
    users: torch.Tensor,
    items: torch.Tensor,
    train: pd.DataFrame,
    valid: np.ndarray,
    head: torch.Tensor,
    tail: torch.Tensor,
    direction: torch.Tensor,
    alphas: tuple[float, ...],
    batch_size: int = 256,
    top_k: int = steering.K,
) -> dict[float, torch.Tensor]:
    """Exact top-k: additive raw preserves the ranking within each popularity group."""
    seen = train.sort_values("uidx")
    train_users = seen.uidx.to_numpy()
    train_items = seen.iidx.to_numpy()
    boundaries = np.searchsorted(train_users, np.arange(len(users) + 1))
    pieces: dict[float, list[torch.Tensor]] = {alpha: [] for alpha in alphas}
    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        scores = users[start:end] @ items.T
        lo, hi = boundaries[start], boundaries[end]
        scores[
            torch.as_tensor((train_users[lo:hi] - start).copy()),
            torch.as_tensor(train_items[lo:hi].copy()),
        ] = float("-inf")
        head_local = nested_topk(scores[:, head], top_k)
        tail_local = nested_topk(scores[:, tail], top_k)
        head_scores = scores[:, head].gather(1, head_local)
        tail_scores = scores[:, tail].gather(1, tail_local)
        candidate_items = torch.cat((head[head_local], tail[tail_local]), dim=1)
        user_shift = users[start:end] @ direction
        for alpha in alphas:
            if alpha == 0 and top_k > steering.K:
                pieces[alpha].append(nested_topk(scores, top_k))
                continue
            candidate_scores = torch.cat(
                (head_scores, tail_scores + alpha * user_shift[:, None]), dim=1
            )
            prefix = None
            if top_k > steering.K:
                # The legacy raw control merged ten head and ten tail candidates.
                legacy_scores = torch.cat(
                    (
                        head_scores[:, : steering.K],
                        tail_scores[:, : steering.K] + alpha * user_shift[:, None],
                    ),
                    dim=1,
                )
                local = legacy_scores.topk(steering.K, dim=1).indices
                prefix = torch.where(
                    local < steering.K, local, local - steering.K + top_k
                )
            selection = nested_topk(candidate_scores, top_k, prefix=prefix)
            pieces[alpha].append(candidate_items.gather(1, selection))
    valid_tensor = torch.as_tensor(valid)
    return {
        alpha: torch.cat(chunks, dim=0)[valid_tensor]
        for alpha, chunks in pieces.items()
    }


def corrected_metrics(
    topk: torch.Tensor,
    target: torch.Tensor,
    counts: torch.Tensor,
    head: torch.Tensor,
    tail: torch.Tensor,
    n_users: int,
    n_items: int,
) -> dict[str, float]:
    """Reuse thesis metrics, replacing the incorrect PopREO and adding binary nDCG."""
    result = steering.evaluate_topk(topk, target, counts, head, tail, n_users, n_items)
    positive = (target[target.gt(0).any(dim=1)] > 0).float()
    hits = torch.gather(positive, 1, topk)
    head_mask = torch.isin(topk, head)
    tail_mask = torch.isin(topk, tail)
    head_total = torch.isin(positive.nonzero(as_tuple=True)[1], head).sum().item()
    tail_total = torch.isin(positive.nonzero(as_tuple=True)[1], tail).sum().item()
    if head_total and tail_total:
        rates = torch.tensor(
            [
                (hits * head_mask).sum().item() / head_total,
                (hits * tail_mask).sum().item() / tail_total,
            ]
        )
        result["PopREO"] = (
            float(rates.std(unbiased=False) / rates.mean()) if rates.mean() > 0 else 0.0
        )
    else:
        result["PopREO"] = float("nan")
    binary_ideal = torch.topk(positive, steering.K, dim=1).values
    binary_dcg = steering.dcg(hits)
    binary_idcg = steering.dcg(binary_ideal).clamp(min=1e-10)
    result["nDCG_binary"] = float((binary_dcg / binary_idcg).mean())
    return result


def geometry(
    items: torch.Tensor, counts: torch.Tensor, b: torch.Tensor
) -> dict[str, torch.Tensor | float]:
    """Estimate the quantities of the covariance-aware attenuation.

    ``x`` holds the centered items, ``sigma`` = Cov(q, q), ``c`` = Cov(q, y)
    with y the centered log train popularity, ``w`` = sigma^-1 c is the
    regression decoder, ``d`` = c^T w and ``bc`` = b^T c. The other entries are
    diagnostics.
    """
    q = items.double()
    x = q - q.mean(dim=0)
    y = counts.double().log()
    y = y - y.mean()
    sigma = x.T @ x / len(q)
    c = x.T @ y / len(q)
    w = torch.linalg.solve(sigma, c)
    d = torch.dot(c, w)
    bc = torch.dot(b, c)
    eigen = torch.linalg.eigvalsh(sigma)
    if eigen.min() <= 0 or d <= 0 or bc.abs() < 1e-10:
        raise ValueError("Degenerate covariance or popularity axis")
    cosine = torch.dot(b, w) / (b.norm() * w.norm())
    item_corr = torch.corrcoef(torch.stack([x @ b, x @ w]))[0, 1]
    return {
        "x": x,
        "c": c,
        "w": w,
        "sigma": sigma,
        "d": d,
        "bc": bc,
        "axis_decoder_cosine": float(cosine),
        "axis_decoder_angle_deg": math.degrees(math.acos(float(cosine.clamp(-1, 1)))),
        "item_coordinate_pearson": float(item_corr),
        "sigma_condition": float(eigen.max() / eigen.min()),
        "axis_popularity_pearson": float(torch.corrcoef(torch.stack([x @ b, y]))[0, 1]),
        "decoder_popularity_pearson": float(
            torch.corrcoef(torch.stack([x @ w, y]))[0, 1]
        ),
    }


def run_one(run: dict[str, object], out_dir: Path) -> None:
    run_id = str(run["run_id"])
    is_amazon = run_id == AMAZON_RUN_ID
    if run_id in (TEMPORAL_RUN_ID, AMAZON_RUN_ID):
        base = ROOT / "experiments/warprec/temporal_validation" / run_id
        checkpoint = base / "serialized/BPR_HandsomeMaskedAntelope.pth"
        train_path, test_path = base / "split/train.tsv", base / "split/test.tsv"
    else:
        checkpoint, train_path, test_path = run_paths(run)
    train, test, _, _ = steering.load_split(train_path, test_path)
    n_users = int(train.uidx.max()) + 1
    n_items = int(train.iidx.max()) + 1
    if is_amazon:
        context = sparse_eval_context(test, n_users, n_items)
        counts = torch.bincount(
            torch.as_tensor(train.iidx.to_numpy()), minlength=n_items
        ).float()
    else:
        train_mask, target, counts = steering.build_eval_tensors(
            train, test, n_users, n_items
        )
        valid = torch.where(target.gt(0).any(dim=1))[0]
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    users = state["user_embedding.weight"].float()
    items = state["item_embedding.weight"][:-1].float()
    if users.shape[0] != n_users or items.shape[0] != n_items:
        raise ValueError(f"Checkpoint/split mismatch: {run_id}")
    head, tail = steering.compute_head_tail(counts, steering.POP_RATIO)
    b = popularity_axis(items, head, tail).double()
    geom = geometry(items, counts, b)
    x = geom["x"]
    c = geom["c"]
    w = geom["w"]
    sigma = geom["sigma"]
    d = geom["d"]
    bc = geom["bc"]
    assert isinstance(x, torch.Tensor) and isinstance(c, torch.Tensor)
    assert isinstance(w, torch.Tensor) and isinstance(sigma, torch.Tensor)
    assert isinstance(d, torch.Tensor) and isinstance(bc, torch.Tensor)

    # Scores are updated by a rank-one term, avoiding a new matrix product per lambda.
    u = users.double()
    pc = u @ c
    baseline_cov_energy = pc.square().mean()
    if baseline_cov_energy <= 0:
        raise ValueError("No score-popularity covariance to attenuate")

    specs = {
        "axis_original": (u @ b, x @ b, b),
        "axis_matched": (pc / bc, x @ b, b),
        "covariance_aware": (pc / d, x @ w, w),
    }
    if is_amazon:
        all_topk = batched_topk(users, items, train, context["valid"], specs)
        baseline_topk = all_topk[("axis_original", 0.0)]
        baseline = corrected_metrics_sparse(
            baseline_topk, context, counts, head, tail, n_users, n_items
        )
    else:
        baseline_scores = users @ items.T
        baseline_scores.masked_fill_(train_mask, float("-inf"))
        baseline_topk = torch.topk(baseline_scores, steering.K, dim=1).indices[valid]
        baseline = corrected_metrics(
            baseline_topk, target, counts, head, tail, n_users, n_items
        )
    results: list[dict[str, float | int | str]] = []
    overlaps: list[dict[str, float | int | str]] = []
    for method, (user_factor, item_factor, direction) in specs.items():
        score_delta = (
            None if is_amazon else torch.outer(user_factor.float(), item_factor.float())
        )
        cov_shift = torch.dot(direction, c) * user_factor
        for strength in LAMBDAS:
            if strength == 0:
                topk = baseline_topk
                metrics = baseline.copy()
            elif is_amazon:
                topk = all_topk[(method, strength)]
                metrics = corrected_metrics_sparse(
                    topk, context, counts, head, tail, n_users, n_items
                )
            else:
                assert score_delta is not None
                scores = baseline_scores - strength * score_delta
                topk = torch.topk(scores, steering.K, dim=1).indices[valid]
                metrics = corrected_metrics(
                    topk, target, counts, head, tail, n_users, n_items
                )
            remaining = pc - strength * cov_shift
            covariance_ratio = float(
                torch.sqrt(remaining.square().mean() / baseline_cov_energy)
            )
            score_mse = float(
                strength**2
                * user_factor.square().mean()
                * (direction @ sigma @ direction)
            )
            row: dict[str, float | int | str] = {
                "dataset": str(run["dataset"]),
                "seed": int(run["seed"]),
                "run_id": run_id,
                "test_splitting_strategy": str(run["split"]),
                "test_splitting_ratio": float(run["ratio"]),
                "method": method,
                "lambda": strength,
                "score_popularity_covariance_remaining_ratio": covariance_ratio,
                "mean_centered_score_mse": score_mse,
                **metrics,
            }
            ablation.add_relative_metrics(row, baseline)
            row["ndcg_binary_loss_pct"] = ablation.safe_relative(
                float(metrics["nDCG_binary"]), baseline["nDCG_binary"], False
            )
            results.append(row)
            overlaps.append(
                {
                    "dataset": str(run["dataset"]),
                    "seed": int(run["seed"]),
                    "run_id": run_id,
                    "method": method,
                    "lambda": strength,
                    **ablation.ranking_overlap(baseline_topk, topk),
                }
            )

    data = pd.DataFrame(results)
    zero = data[data["lambda"].eq(0)]
    for metric, value in baseline.items():
        if not np.allclose(zero[metric], value, rtol=0, atol=1e-10):
            raise AssertionError(f"lambda=0 changed baseline {metric}")
    matched = data[data["method"].isin(("axis_matched", "covariance_aware"))]
    if not np.allclose(
        matched["score_popularity_covariance_remaining_ratio"],
        1 - matched["lambda"],
        atol=1e-12,
    ):
        raise AssertionError("Matched covariance attenuation identity failed")
    distortion = matched.pivot(
        index="lambda", columns="method", values="mean_centered_score_mse"
    )
    if (distortion["covariance_aware"] > distortion["axis_matched"] + 1e-10).any():
        raise AssertionError("Minimum-score-distortion property failed")
    run_dir = out_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(run_dir / "results.tsv", sep="\t", index=False)
    pd.DataFrame(overlaps).to_csv(
        run_dir / "ranking_overlap.tsv", sep="\t", index=False
    )
    metadata = {
        "purpose": "Compare score-popularity attenuation directions at a common target.",
        "checkpoint": str(checkpoint),
        "train_split": str(train_path),
        "test_split": str(test_path),
        "axis_decoder_cosine": geom["axis_decoder_cosine"],
        "axis_decoder_angle_deg": geom["axis_decoder_angle_deg"],
        "item_coordinate_pearson": geom["item_coordinate_pearson"],
        "sigma_condition": geom["sigma_condition"],
        "axis_popularity_pearson": geom["axis_popularity_pearson"],
        "decoder_popularity_pearson": geom["decoder_popularity_pearson"],
        "lambdas": list(LAMBDAS),
        "evaluation_mode": "batched_full_catalog_sparse_targets"
        if is_amazon
        else "dense_full_catalog",
        "metric_notes": [
            "nDCG uses the existing WarpRec graded gain 2^(rating+1)-1.",
            "nDCG_binary uses all held-out observed interactions as gain 1.",
            "PopREO in this experiment counts relevant recommendations in each group's numerator; older thesis and WarpRec outputs use a different numerator and are not directly comparable.",
        ],
    }
    if is_amazon:
        metadata["dataset_preprocessing"] = json.loads(
            (ROOT / "datasets/amazon_video_games_2014_5core.json").read_text(
                encoding="utf-8"
            )
        )
        metadata["n_train_interactions"] = len(train)
        metadata["n_test_interactions_evaluated"] = len(test)
        metadata["n_valid_test_users"] = len(context["valid"])
        metadata["n_train_items"] = n_items
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[{run_id}] {len(data)} configurations; angle={geom['axis_decoder_angle_deg']:.2f} deg",
        flush=True,
    )


def run_additive_amazon(out_dir: Path) -> pd.DataFrame:
    """Control the Amazon long-tail directly, reusing its frozen BPR and split."""
    base = ROOT / "experiments/warprec/temporal_validation" / AMAZON_RUN_ID
    train_path, test_path = base / "split/train.tsv", base / "split/test.tsv"
    checkpoint = base / "serialized/BPR_HandsomeMaskedAntelope.pth"
    train, test, _, _ = steering.load_split(train_path, test_path)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    users = state["user_embedding.weight"].float()
    items = state["item_embedding.weight"][:-1].float()
    n_users, n_items = len(users), len(items)
    context = sparse_eval_context(test, n_users, n_items)
    counts = torch.bincount(
        torch.as_tensor(train.iidx.to_numpy().copy()), minlength=n_items
    ).float()
    head, tail = steering.compute_head_tail(counts, steering.POP_RATIO)
    direction = steering.compute_additive_steering_vector(
        items, head, tail, normalize_items=False
    )
    topk_by_alpha = batched_additive_topk(
        users, items, train, context["valid"], head, tail, direction, ADDITIVE_ALPHAS
    )
    baseline_topk = topk_by_alpha[0.0]
    baseline = corrected_metrics_sparse(
        baseline_topk, context, counts, head, tail, n_users, n_items
    )
    rows = []
    for alpha, topk in topk_by_alpha.items():
        metrics = corrected_metrics_sparse(
            topk, context, counts, head, tail, n_users, n_items
        )
        row = {
            "dataset": AMAZON_RUN["dataset"],
            "seed": AMAZON_RUN["seed"],
            "run_id": AMAZON_RUN_ID,
            "test_splitting_strategy": AMAZON_RUN["split"],
            "test_splitting_ratio": AMAZON_RUN["ratio"],
            "method": "additive_raw",
            "alpha": alpha,
            **metrics,
        }
        ablation.add_relative_metrics(row, baseline)
        row["ndcg_binary_loss_pct"] = ablation.safe_relative(
            metrics["nDCG_binary"], baseline["nDCG_binary"], False
        )
        rows.append(row)
    data = pd.DataFrame(rows)
    original = pd.read_csv(out_dir / "runs" / AMAZON_RUN_ID / "results.tsv", sep="\t")
    zero = original[
        (original.method == "axis_original") & original["lambda"].eq(0)
    ].iloc[0]
    for metric in baseline:
        if not np.isclose(baseline[metric], zero[metric], rtol=0, atol=1e-7):
            raise AssertionError(
                f"Additive alpha=0 differs from saved Amazon baseline: {metric}"
            )
    run_dir = out_dir / "runs" / AMAZON_RUN_ID
    data.to_csv(run_dir / "additive_raw_results.tsv", sep="\t", index=False)
    (run_dir / "additive_raw_metadata.json").write_text(
        json.dumps(
            {
                "purpose": "Test whether directly promoting long-tail items avoids the Amazon attenuation failure.",
                "checkpoint": str(checkpoint),
                "train_split": str(train_path),
                "test_split": str(test_path),
                "formula": "q_i' = q_i + alpha * (mean(head) - mean(tail)) for tail items only",
                "alphas": ADDITIVE_ALPHAS,
                "direction_norm": float(direction.norm()),
                "positive_user_score_shift_pct": float(
                    (users @ direction > 0).float().mean() * 100
                ),
                "evaluation_mode": "batched_full_catalog_sparse_targets",
                "metric_note": "PopREO uses only test-relevant recommendations in the group numerator.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return data


def aggregate(
    out_dir: Path, run_specs: list[dict[str, object]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = [out_dir / "runs" / str(run["run_id"]) for run in run_specs]
    results = pd.concat(
        [pd.read_csv(path / "results.tsv", sep="\t") for path in runs],
        ignore_index=True,
    )
    overlaps = pd.concat(
        [pd.read_csv(path / "ranking_overlap.tsv", sep="\t") for path in runs],
        ignore_index=True,
    )
    results.to_csv(out_dir / "aggregate_results.tsv", sep="\t", index=False)
    overlaps.to_csv(out_dir / "aggregate_ranking_overlap.tsv", sep="\t", index=False)
    keys = [
        "dataset",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "method",
        "lambda",
    ]
    values = [
        "nDCG",
        "nDCG_binary",
        "Recall",
        "APLT",
        "ARP",
        "ItemCoverage",
        "Gini",
        "PopREO",
        "ndcg_loss_pct",
        "ndcg_binary_loss_pct",
        "aplt_gain_pct",
        "coverage_gain_pct",
        "arp_reduction_pct",
        "gini_reduction_pct",
        "popreo_reduction_pct",
        "score_popularity_covariance_remaining_ratio",
        "mean_centered_score_mse",
    ]
    summary = ablation.aggregate_seed_statistics(results, keys, values)
    overlap_summary = ablation.aggregate_seed_statistics(
        overlaps,
        ["dataset", "method", "lambda"],
        ["intersection_at_10", "mean_items_replaced"],
    )
    summary.to_csv(out_dir / "aggregate_summary.tsv", sep="\t", index=False)
    overlap_summary.to_csv(
        out_dir / "aggregate_ranking_overlap_summary.tsv", sep="\t", index=False
    )
    return summary, overlap_summary


def first_crossing(
    data: pd.DataFrame, target_loss: float = 5.0, loss_col: str = "ndcg_loss_pct_mean"
) -> dict[str, float] | None:
    """Interpolate only across adjacent observed lambdas at the first crossing."""
    ordered = data.sort_values("lambda")
    rows = list(ordered.to_dict("records"))
    for left, right in zip(rows, rows[1:]):
        a, z = float(left[loss_col]), float(right[loss_col])
        if (a <= target_loss <= z or z <= target_loss <= a) and a != z:
            weight = (target_loss - a) / (z - a)
            return {
                key: float(left[key]) + weight * (float(right[key]) - float(left[key]))
                for key in (
                    "lambda",
                    "aplt_gain_pct_mean",
                    "coverage_gain_pct_mean",
                    "arp_reduction_pct_mean",
                    "gini_reduction_pct_mean",
                    "popreo_reduction_pct_mean",
                    "ndcg_binary_loss_pct_mean",
                )
            }
    return None


def write_comparison(
    summary: pd.DataFrame, out_dir: Path, binary: bool = False
) -> pd.DataFrame:
    rows = []
    loss_col = "ndcg_binary_loss_pct_mean" if binary else "ndcg_loss_pct_mean"
    for (dataset, method), group in summary.groupby(["dataset", "method"]):
        crossing = first_crossing(group, loss_col=loss_col)
        if crossing is not None:
            if binary:
                crossing.pop(loss_col)
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    loss_col.removesuffix("_mean"): 5.0,
                    **crossing,
                }
            )
    result = pd.DataFrame(rows)
    name = "comparison_at_5pct_binary.tsv" if binary else "comparison_at_5pct.tsv"
    result.to_csv(out_dir / name, sep="\t", index=False)
    return result


def configure(ax: plt.Axes) -> None:
    ax.axhline(0, color="#cbd5e1", linewidth=1)
    ax.grid(True, color="#e2e8f0", alpha=0.85)
    ax.spines[["top", "right"]].set_visible(False)


def limit_visible_y(
    ax: plt.Axes, series: list[pd.DataFrame], x_col: str, y_col: str, x_max: float
) -> None:
    visible = pd.concat(series, ignore_index=True)
    visible = visible[visible[x_col].between(0, x_max)]
    low = min(0.0, float(visible[y_col].min()))
    high = max(0.0, float(visible[y_col].max()))
    pad = max((high - low) * 0.10, 0.02)
    ax.set_ylim(low - pad, high + pad)


def additive_plot_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Give the single Amazon run the same plotting columns as seed summaries."""
    columns = ["ndcg_loss_pct", "ndcg_binary_loss_pct"] + [name for name, _ in METRICS]
    return data.rename(
        columns={"alpha": "lambda", **{name: f"{name}_mean" for name in columns}}
    )


def plot_tradeoff(
    summary: pd.DataFrame,
    dataset: str,
    figures: Path,
    binary: bool = False,
    additive: pd.DataFrame | None = None,
    normalized_overlays: pd.DataFrame | None = None,
    top_k: int = steering.K,
) -> Path:
    group = summary[summary["dataset"].eq(dataset)]
    if group["test_splitting_strategy"].nunique() != 1:
        raise ValueError("Do not mix splitting strategies in one plot")
    loss_col = "ndcg_binary_loss_pct_mean" if binary else "ndcg_loss_pct_mean"
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.7))
    annotate_parameters = dataset == AMAZON_RUN["dataset"]
    label_targets = {
        "axis_original": (1.00,),
        "axis_matched": (0.75,),
        "covariance_aware": (0.50, 0.75),
    }
    for ax, (metric, title) in zip(axes.flat, METRICS):
        visible_series = []
        for method in METHODS:
            data = group[group["method"].eq(method)].sort_values("lambda")
            visible_series.append(data)
            ax.plot(
                data[loss_col],
                data[f"{metric}_mean"],
                color=COLORS[method],
                linewidth=2.3 if method != "axis_original" else 1.8,
                linestyle="--" if method == "axis_original" else "-",
                label=LABELS[method],
            )
            if annotate_parameters:
                for lam in label_targets[method]:
                    point = data[np.isclose(data["lambda"], lam)]
                    if point.empty:
                        continue
                    px = float(point[loss_col].iloc[0])
                    py = float(point[f"{metric}_mean"].iloc[0])
                    if not -2.0 < px < 17.0 or not np.isfinite(py):
                        continue
                    ax.scatter([px], [py], s=20, color=COLORS[method], zorder=6)
                    offset = {
                        "axis_original": (-27, 13),
                        "axis_matched": (9, 12),
                        "covariance_aware": (6, -16),
                    }[method]
                    ax.annotate(
                        f"λ={lam:.2f}",
                        (px, py),
                        xytext=offset,
                        textcoords="offset points",
                        color=COLORS[method],
                        fontsize=7.5,
                        fontweight="bold",
                        bbox={
                            "facecolor": "white",
                            "alpha": 0.7,
                            "edgecolor": "none",
                            "pad": 0.4,
                        },
                    )
        if normalized_overlays is not None:
            for method in NORMALIZED_OVERLAY_LABELS:
                data = normalized_overlays[
                    normalized_overlays["method"].eq(method)
                ].sort_values("lambda")
                visible_series.append(data)
                ax.plot(
                    data[loss_col],
                    data[f"{metric}_mean"],
                    color=NORMALIZED_OVERLAY_COLORS[method],
                    linewidth=2.3,
                    linestyle="-."
                    if method == "axis_attenuation_norm_preserve"
                    else "-",
                    label=NORMALIZED_OVERLAY_LABELS[method],
                )
        if additive is not None:
            data = additive_plot_frame(additive).sort_values("lambda")
            visible_series.append(data)
            ax.plot(
                data[loss_col],
                data[f"{metric}_mean"],
                color=COLORS["additive_raw"],
                linewidth=2.5,
                label=LABELS["additive_raw"],
            )
            for alpha in (0.5, 1.0, 1.5, 2.0):
                point = data[np.isclose(data["lambda"], alpha)]
                if point.empty:
                    continue
                px, py = (
                    float(point[loss_col].iloc[0]),
                    float(point[f"{metric}_mean"].iloc[0]),
                )
                if 0.5 < px < 17.0 and np.isfinite(py):
                    ax.scatter([px], [py], s=22, color=COLORS["additive_raw"], zorder=6)
                    ax.annotate(
                        f"α={alpha:.2f}",
                        (px, py),
                        xytext=(5, 9),
                        textcoords="offset points",
                        color=COLORS["additive_raw"],
                        fontsize=7.5,
                        fontweight="bold",
                        bbox={
                            "facecolor": "white",
                            "alpha": 0.75,
                            "edgecolor": "none",
                            "pad": 0.4,
                        },
                    )
        ax.axvline(5, color="#dc2626", linewidth=1.2, linestyle=":")
        ax.scatter([0], [0], color="#111827", s=25, zorder=5)
        left_limit = -2.5 if annotate_parameters else -1.2
        right_limit = 18.5 if annotate_parameters else 16
        ax.set(
            title=title,
            xlabel=f"{'Binary' if binary else 'Graded'} nDCG@{top_k} loss (%)",
            xlim=(left_limit, right_limit),
        )
        ax.set_xticks([-2, 0, 5, 10, 15] if annotate_parameters else [0, 5, 10, 15])
        limit_visible_y(ax, visible_series, loss_col, f"{metric}_mean", right_limit)
        configure(ax)
        if additive is not None and metric == "aplt_gain_pct":
            zoom = ax.inset_axes([0.06, 0.53, 0.46, 0.42])
            for method in METHODS:
                data = group[group["method"].eq(method)].sort_values("lambda")
                zoom.plot(
                    data[loss_col],
                    data[f"{metric}_mean"],
                    color=COLORS[method],
                    linewidth=1.6,
                    linestyle="--" if method == "axis_original" else "-",
                )
            if normalized_overlays is not None:
                for method in NORMALIZED_OVERLAY_LABELS:
                    data = normalized_overlays[
                        normalized_overlays["method"].eq(method)
                    ].sort_values("lambda")
                    zoom.plot(
                        data[loss_col],
                        data[f"{metric}_mean"],
                        color=NORMALIZED_OVERLAY_COLORS[method],
                        linewidth=1.8,
                        linestyle="-."
                        if method == "axis_attenuation_norm_preserve"
                        else "-",
                    )
            data = additive_plot_frame(additive).sort_values("lambda")
            zoom.plot(
                data[loss_col],
                data[f"{metric}_mean"],
                color=COLORS["additive_raw"],
                linewidth=1.8,
            )
            zoom.axvline(5, color="#dc2626", linewidth=0.9, linestyle=":")
            zoom.set(xlim=(-1.5, 6), ylim=(-85, 130), title="Near baseline")
            zoom.tick_params(labelsize=7)
            zoom.grid(True, color="#e2e8f0", alpha=0.8)
            zoom.set_facecolor("white")
    axes.flat[-1].axis("off")
    if normalized_overlays is None:
        axes.flat[-1].text(
            0.02,
            0.85,
            "Reading the curves",
            fontsize=14,
            fontweight="bold",
            transform=axes.flat[-1].transAxes,
        )
    if annotate_parameters:
        control_lines = []
        for method in METHODS:
            crossing = first_crossing(
                group[group["method"].eq(method)], loss_col=loss_col
            )
            control_lines.append(
                f"{LABELS[method]}: λ≈{crossing['lambda']:.3f}"
                if crossing
                else f"{LABELS[method]}: no crossing"
            )
        if additive is not None:
            crossing = first_crossing(additive_plot_frame(additive), loss_col=loss_col)
            control_lines.append(
                f"{LABELS['additive_raw']}: α≈{crossing['lambda']:.3f}"
                if crossing
                else f"{LABELS['additive_raw']}: no crossing"
            )
        explanation = (
            "At 5% nDCG loss (interpolated):\n"
            + "\n".join(control_lines)
            + "\n\nCurve labels are tested controls.\n"
            "5% controls interpolate adjacent points."
        )
    elif normalized_overlays is None:
        explanation = (
            "Same x: same accuracy cost.\nHigher y: larger beyond-accuracy improvement.\n"
            "Dotted vertical line: 5% loss budget.\nCurves use measured configurations only."
        )
    if normalized_overlays is None:
        axes.flat[-1].text(
            0.02,
            0.72,
            explanation,
            fontsize=10.5,
            va="top",
            linespacing=1.5,
            transform=axes.flat[-1].transAxes,
        )
    n_seeds = int(group["n_seeds"].max())
    split = str(group["test_splitting_strategy"].iloc[0])
    subtitle = f"{split}, ratio=0.1; {'mean over 2 seeds' if n_seeds == 2 else 'single seed'}; {'binary' if binary else 'graded'} nDCG"
    display_dataset = (
        "Amazon Video Games 2014 5-core" if annotate_parameters else dataset
    )
    title = (
        "attenuation vs additive controls"
        if normalized_overlays is not None and additive is not None
        else "attenuation vs normalized baselines"
        if normalized_overlays is not None
        else "attenuation vs additive raw"
        if additive is not None
        else "popularity attenuation direction comparison"
    )
    fig.suptitle(
        f"{display_dataset} - {title}"
        + (f" - top-{top_k}" if top_k != steering.K else ""),
        fontsize=20,
        fontweight="bold",
        y=0.99,
    )
    fig.text(0.5, 0.945, subtitle, ha="center", color="#64748b", fontsize=12)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if normalized_overlays is not None:
        handles_by_label = dict(zip(labels, handles))
        # Matplotlib fills legend columns top-to-bottom: keep related methods paired.
        labels = [
            LABELS["axis_original"],
            NORMALIZED_OVERLAY_LABELS["axis_attenuation_norm_preserve"],
            LABELS["axis_matched"],
            LABELS["covariance_aware"],
            NORMALIZED_OVERLAY_LABELS["additive_normalized"],
        ]
        if additive is not None:
            labels.append(LABELS["additive_raw"])
        handles = [handles_by_label[label] for label in labels]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.923),
        ncol=3
        if normalized_overlays is not None
        else (4 if additive is not None else 3),
        frameon=False,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88), h_pad=2.0, w_pad=1.6)
    path = figures / f"{dataset}_tradeoffs{'_binary' if binary else ''}.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_mechanism(
    summary: pd.DataFrame,
    overlaps: pd.DataFrame,
    dataset: str,
    figures: Path,
    binary: bool = False,
) -> Path:
    group = summary[summary["dataset"].eq(dataset)]
    if group["test_splitting_strategy"].nunique() != 1:
        raise ValueError("Do not mix splitting strategies in one plot")
    overlap = overlaps[overlaps["dataset"].eq(dataset)]
    x_max = 1.0 if dataset == AMAZON_RUN["dataset"] else 0.35
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9))
    fields = (
        (
            "score_popularity_covariance_remaining_ratio_mean",
            "Score-popularity association remaining",
            "ratio",
        ),
        ("mean_centered_score_mse_mean", "Mean squared score change", "score MSE"),
        (
            "ndcg_binary_loss_pct_mean" if binary else "ndcg_loss_pct_mean",
            "Binary nDCG@10 loss" if binary else "Graded nDCG@10 loss",
            "loss (%)",
        ),
        (
            "mean_items_replaced_mean" if binary else "ndcg_binary_loss_pct_mean",
            "Top-10 items replaced" if binary else "Binary nDCG@10 loss",
            "items per user" if binary else "loss (%)",
        ),
    )
    for idx, (ax, (field, title, ylabel)) in enumerate(zip(axes.flat, fields)):
        visible_series = []
        for method in METHODS:
            source = overlap if binary and idx == 3 else group
            data = source[source["method"].eq(method)].sort_values("lambda")
            visible_series.append(data)
            ax.plot(
                data["lambda"],
                data[field],
                color=COLORS[method],
                linewidth=2.3,
                linestyle="--" if method == "axis_original" else "-",
                label=LABELS[method],
            )
        ax.set(
            title=title, xlabel="Attenuation strength λ", ylabel=ylabel, xlim=(0, x_max)
        )
        ax.set_xticks(
            np.linspace(0, 1.0, 6)
            if x_max == 1.0
            else [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
        )
        limit_visible_y(ax, visible_series, "lambda", field, x_max)
        if binary and idx == 2:
            ax.axhline(5, color="#dc2626", linestyle=":", linewidth=1.2)
        configure(ax)
    display_dataset = (
        "Amazon Video Games 2014 5-core"
        if dataset == AMAZON_RUN["dataset"]
        else dataset
    )
    fig.suptitle(
        f"{display_dataset} - what changes as attenuation increases",
        fontsize=19,
        fontweight="bold",
        y=0.99,
    )
    split = str(group["test_splitting_strategy"].iloc[0])
    n_seeds = int(group["n_seeds"].max())
    fig.text(
        0.5,
        0.952,
        f"{split}, ratio=0.1; {'mean over 2 seeds' if n_seeds == 2 else 'single seed'}",
        ha="center",
        color="#64748b",
        fontsize=11,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.83), h_pad=2.2)
    path = figures / f"{dataset}_mechanism{'_binary' if binary else ''}.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def normalized_baseline_overlays(out_dir: Path, run_id: str) -> pd.DataFrame:
    """Re-evaluate saved random-split controls with the corrected PopREO."""
    dataset = run_id.rsplit("_seed_", 1)[0]
    seed = int(run_id.rsplit("_seed_", 1)[1])
    covariance_run = out_dir / "runs" / run_id
    axis_run = ROOT / "experiments/steering/popularity_axis_attenuation/runs" / run_id
    additive_run = ROOT / "experiments/steering/normalization_controls/runs" / run_id
    metadata = [
        json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        for path in (covariance_run, axis_run, additive_run)
    ]
    for key in ("checkpoint", "train_split", "test_split"):
        if len({str(entry[key]) for entry in metadata}) != 1:
            raise ValueError(f"Overlay sources use different {key} values")

    train, test, raw_users, raw_items = steering.load_split(
        Path(metadata[0]["train_split"]), Path(metadata[0]["test_split"])
    )
    n_users, n_items = len(raw_users), len(raw_items)
    train_mask, target, counts = steering.build_eval_tensors(
        train, test, n_users, n_items
    )
    valid_users = torch.where(target.gt(0).any(dim=1))[0]
    state = torch.load(
        metadata[0]["checkpoint"], map_location="cpu", weights_only=False
    )["state_dict"]
    users = state["user_embedding.weight"].float()
    items = state["item_embedding.weight"][:-1].float()
    if users.shape[0] != n_users or items.shape[0] != n_items:
        raise ValueError("Checkpoint and split disagree on user/item counts")
    head, tail = steering.compute_head_tail(counts, steering.POP_RATIO)
    baseline_topk, _ = ablation.topk_and_metrics(
        users, items, train_mask, valid_users, target, counts, head, tail
    )
    baseline = corrected_metrics(
        baseline_topk, target, counts, head, tail, n_users, n_items
    )

    def add_row(
        method: str,
        parameter_name: str,
        parameter: float,
        topk: torch.Tensor,
        cached: pd.Series,
    ) -> dict[str, float | str]:
        metrics = corrected_metrics(topk, target, counts, head, tail, n_users, n_items)
        for metric in ("nDCG", "APLT", "ARP", "ItemCoverage", "Gini"):
            if not np.isclose(
                metrics[metric], float(cached[metric]), rtol=1e-5, atol=1e-4
            ):
                raise AssertionError(
                    f"Cached {method} {parameter_name}={parameter} disagrees on {metric}"
                )
        row: dict[str, float | str] = {
            "dataset": dataset,
            "seed": seed,
            "run_id": run_id,
            "test_splitting_strategy": "random_holdout",
            "test_splitting_ratio": 0.1,
            "method": method,
            "parameter_name": parameter_name,
            "parameter_value": parameter,
            "lambda": parameter,
            **metrics,
        }
        ablation.add_relative_metrics(row, baseline)
        row["ndcg_binary_loss_pct"] = ablation.safe_relative(
            float(metrics["nDCG_binary"]), baseline["nDCG_binary"], False
        )
        for metric, _ in METRICS:
            row[f"{metric}_mean"] = float(row[metric])
        row["ndcg_loss_pct_mean"] = float(row["ndcg_loss_pct"])
        row["ndcg_binary_loss_pct_mean"] = float(row["ndcg_binary_loss_pct"])
        return row

    rows: list[dict[str, float | str]] = []
    axis_results = pd.read_csv(axis_run / "results.tsv", sep="\t")
    axis_results = axis_results[
        axis_results["method"].eq("axis_attenuation_norm_preserve")
    ]
    axis = popularity_axis(items, head, tail)
    for _, cached in axis_results.iterrows():
        strength = float(cached["attenuation_strength"])
        transformed = attenuate_axis(items, axis, strength, preserve_norm=True)
        topk, _ = ablation.topk_and_metrics(
            users, transformed, train_mask, valid_users, target, counts, head, tail
        )
        rows.append(
            add_row("axis_attenuation_norm_preserve", "lambda", strength, topk, cached)
        )

    additive_results = pd.read_csv(additive_run / "results.tsv", sep="\t")
    additive_results = additive_results[
        additive_results["transform"].eq("tail_only_additive_norm_preserve")
        & additive_results["alpha"].ge(0)
    ]
    selected_chunks = []
    for chunk in pd.read_csv(
        additive_run / "recommendations.tsv",
        sep="\t",
        chunksize=250_000,
        usecols=["transform", "alpha", "user_id", "rank", "item_id"],
    ):
        selected = chunk[
            chunk["transform"].eq("tail_only_additive_norm_preserve")
            & chunk["alpha"].ge(0)
        ]
        if not selected.empty:
            selected_chunks.append(selected)
    recommendations = pd.concat(selected_chunks, ignore_index=True)
    user_ids = np.asarray(raw_users)
    item_ids = np.asarray(raw_items)
    expected_users = np.repeat(valid_users.numpy(), steering.K)
    expected_ranks = np.tile(np.arange(1, steering.K + 1), len(valid_users))
    for _, cached in additive_results.iterrows():
        alpha = float(cached["alpha"])
        selected = recommendations[
            np.isclose(recommendations["alpha"], alpha)
        ].sort_values(["user_id", "rank"])
        if len(selected) != len(expected_users):
            raise AssertionError(
                f"Incomplete additive recommendations for alpha={alpha}"
            )
        selected_users = selected["user_id"].to_numpy()
        selected_items = selected["item_id"].to_numpy()
        user_indices = np.searchsorted(user_ids, selected_users)
        item_indices = np.searchsorted(item_ids, selected_items)
        if not (
            np.array_equal(user_indices, expected_users)
            and np.array_equal(selected["rank"].to_numpy(), expected_ranks)
            and np.array_equal(item_ids[item_indices], selected_items)
        ):
            raise AssertionError(
                f"Additive recommendation IDs/ranks disagree for alpha={alpha}"
            )
        topk = torch.as_tensor(
            item_indices.reshape(-1, steering.K).copy(), dtype=torch.long
        )
        rows.append(add_row("additive_normalized", "alpha", alpha, topk, cached))

    overlays = pd.DataFrame(rows)
    zero = overlays[np.isclose(overlays["parameter_value"], 0)]
    for metric in ("ndcg_loss_pct_mean", *[f"{name}_mean" for name, _ in METRICS]):
        if not np.allclose(zero[metric], 0, rtol=0, atol=1e-7):
            raise AssertionError(f"Overlay zero-control failed for {metric}")
    overlays.to_csv(
        covariance_run / "normalized_baseline_overlays.tsv", sep="\t", index=False
    )
    return overlays


def batched_transformed_topk(
    users: torch.Tensor,
    items: torch.Tensor,
    train: pd.DataFrame,
    valid: np.ndarray,
    transforms: dict[tuple[str, float], torch.Tensor],
    top_k: int = steering.K,
    batch_size: int = 256,
) -> dict[tuple[str, float], torch.Tensor]:
    """Score existing embedding transforms once, keeping only ranked lists."""
    seen = train.sort_values("uidx")
    train_users, train_items = seen.uidx.to_numpy(), seen.iidx.to_numpy()
    boundaries = np.searchsorted(train_users, np.arange(len(users) + 1))
    pieces: dict[tuple[str, float], list[torch.Tensor]] = {
        key: [] for key in transforms
    }
    for start in range(0, len(users), batch_size):
        end = min(start + batch_size, len(users))
        lo, hi = boundaries[start], boundaries[end]
        row_ids = torch.as_tensor((train_users[lo:hi] - start).copy())
        column_ids = torch.as_tensor(train_items[lo:hi].copy())
        base_scores = users[start:end] @ items.T
        base_scores[row_ids, column_ids] = float("-inf")
        baseline_topk = nested_topk(base_scores, top_k)
        for key, transformed in transforms.items():
            if key[1] == 0:
                indices = baseline_topk
            else:
                scores = users[start:end] @ transformed.T
                scores[row_ids, column_ids] = float("-inf")
                indices = nested_topk(scores, top_k)
            pieces[key].append(indices)
        if start % (batch_size * 8) == 0:
            print(f"  transformed scores: users {end}/{len(users)}", flush=True)
    return {
        key: torch.cat(chunks)[torch.as_tensor(valid)] for key, chunks in pieces.items()
    }


def compute_normalized_overlays(out_dir: Path, run: dict[str, object]) -> pd.DataFrame:
    """Evaluate the two norm-preserving controls on a frozen temporal checkpoint."""
    run_id = str(run["run_id"])
    run_dir = out_dir / "runs" / run_id
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    train, test, raw_users, raw_items = steering.load_split(
        Path(metadata["train_split"]), Path(metadata["test_split"])
    )
    n_users, n_items = len(raw_users), len(raw_items)
    state = torch.load(metadata["checkpoint"], map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    users = state["user_embedding.weight"].float()
    items = state["item_embedding.weight"][:-1].float()
    if users.shape[0] != n_users or items.shape[0] != n_items:
        raise ValueError(f"Checkpoint and split disagree for {run_id}")
    counts = torch.bincount(
        torch.as_tensor(train.iidx.to_numpy().copy()), minlength=n_items
    ).float()
    head, tail = steering.compute_head_tail(counts, steering.POP_RATIO)
    is_amazon = run_id == AMAZON_RUN_ID
    if is_amazon:
        context = sparse_eval_context(test, n_users, n_items)
        valid = np.asarray(context["valid"])
    else:
        _, target, _ = steering.build_eval_tensors(train, test, n_users, n_items)
        valid = torch.where(target.gt(0).any(dim=1))[0].numpy()

    additive_grid = (
        tuple(round(i * 0.5, 2) for i in range(25))
        if is_amazon
        else (
            0.0,
            0.05,
            0.10,
            0.15,
            0.20,
            0.25,
            0.30,
            0.35,
            0.40,
            0.50,
            0.60,
            0.80,
            1.00,
        )
    )
    attenuation_grid = tuple(round(i * 0.05, 2) for i in range(21))
    direction = steering.compute_additive_steering_vector(
        items, head, tail, normalize_items=True
    )
    weights = torch.zeros((n_items, 1), dtype=items.dtype)
    weights[tail] = 1
    axis = popularity_axis(items, head, tail)
    transforms = {
        ("additive_normalized", alpha): steering.apply_additive_transform(
            items, alpha, weights, direction, "tail_only_additive_norm_preserve"
        )
        for alpha in additive_grid
    }
    transforms.update(
        {
            ("axis_attenuation_norm_preserve", strength): attenuate_axis(
                items, axis, strength, preserve_norm=True
            )
            for strength in attenuation_grid
        }
    )
    original_norms = items.norm(dim=1)
    for key, transformed in transforms.items():
        if not torch.allclose(
            transformed.norm(dim=1), original_norms, rtol=1e-5, atol=1e-6
        ):
            raise AssertionError(f"{run_id}: {key} changed item norms")
    if not torch.equal(
        transforms[("additive_normalized", additive_grid[-1])][head], items[head]
    ):
        raise AssertionError(f"{run_id}: additive normalized changed short-head items")

    selected = batched_transformed_topk(users, items, train, valid, transforms)
    metric_fn = (
        (
            lambda recs: corrected_metrics_sparse(
                recs, context, counts, head, tail, n_users, n_items
            )
        )
        if is_amazon
        else (
            lambda recs: corrected_metrics(
                recs, target, counts, head, tail, n_users, n_items
            )
        )
    )
    baseline = metric_fn(selected[("additive_normalized", 0.0)])
    original = pd.read_csv(run_dir / "results.tsv", sep="\t")
    cached = original[
        original["method"].eq("axis_original") & original["lambda"].eq(0)
    ].iloc[0]
    for metric, value in baseline.items():
        if not np.isclose(value, float(cached[metric]), rtol=1e-5, atol=1e-4):
            raise AssertionError(
                f"{run_id}: normalized zero control differs on {metric}"
            )
    rows = []
    for (method, parameter), topk in selected.items():
        metrics = metric_fn(topk)
        row = {
            "dataset": str(run["dataset"]),
            "seed": int(run["seed"]),
            "run_id": run_id,
            "test_splitting_strategy": str(run["split"]),
            "test_splitting_ratio": float(run["ratio"]),
            "method": method,
            "parameter_name": "alpha" if method == "additive_normalized" else "lambda",
            "parameter_value": parameter,
            "lambda": parameter,
            **metrics,
        }
        ablation.add_relative_metrics(row, baseline)
        row["ndcg_binary_loss_pct"] = ablation.safe_relative(
            metrics["nDCG_binary"], baseline["nDCG_binary"], False
        )
        for metric, _ in METRICS:
            row[f"{metric}_mean"] = row[metric]
        row["ndcg_loss_pct_mean"] = row["ndcg_loss_pct"]
        row["ndcg_binary_loss_pct_mean"] = row["ndcg_binary_loss_pct"]
        rows.append(row)
    overlays = pd.DataFrame(rows)
    zero = overlays[overlays["parameter_value"].eq(0)]
    for metric in (
        "ndcg_loss_pct",
        "ndcg_binary_loss_pct",
        *[name for name, _ in METRICS],
    ):
        if not np.allclose(zero[metric], 0, rtol=0, atol=1e-7):
            raise AssertionError(
                f"{run_id}: normalized zero control failed for {metric}"
            )
    overlays.to_csv(run_dir / "normalized_baseline_overlays.tsv", sep="\t", index=False)
    return overlays


def aggregate_normalized_overlays(
    overlays: pd.DataFrame, out_dir: Path
) -> pd.DataFrame:
    keys = [
        "dataset",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "method",
        "lambda",
    ]
    values = ["ndcg_loss_pct", "ndcg_binary_loss_pct", *[name for name, _ in METRICS]]
    summary = ablation.aggregate_seed_statistics(overlays, keys, values)
    summary.to_csv(
        out_dir / "normalized_baseline_overlay_summary.tsv", sep="\t", index=False
    )
    return summary


def write_readme(
    out_dir: Path,
    figures: list[Path],
    comparison: pd.DataFrame,
    run_specs: list[dict[str, object]],
) -> None:
    run_labels = ", ".join(
        "{} ({}, ratio={})".format(run["run_id"], run["split"], run["ratio"])
        for run in run_specs
    )
    lines = [
        "# Covariance-aware attenuation comparison",
        "",
        "Purpose: determine whether choosing the correction by minimum mean squared score change improves the ranking trade-off over the empirical head-tail axis.",
        "",
        "All methods use frozen BPR, train-only popularity and full-catalog top-10.",
        f"Runs: {run_labels}.",
        "`axis_original`: p' = p - lambda (p dot b)b.",
        "`axis_matched`: p' = p - lambda (p dot c)/(b dot c)b; same fractional score-popularity covariance reduction as the new method.",
        "`covariance_aware`: p' = p - lambda (p dot c)/(c dot Sigma^-1 c) Sigma^-1 c.",
        "Here b is the existing normalized-centroid head-minus-tail axis, c is raw item-embedding/log-popularity covariance, and Sigma is raw item-embedding covariance.",
        "",
        "PopREO is corrected in these outputs: group numerator counts only recommended items relevant in test. Earlier thesis/WarpRec PopREO outputs are not comparable until recalculated.",
        "Graded nDCG uses WarpRec's 2^(rating+1)-1 gain; binary nDCG uses all observed test interactions as gain 1.",
        "A 5% comparison linearly interpolates only the first crossing between adjacent observed lambda or alpha values; no synthetic ranking is evaluated.",
        "Binary-control plots use binary nDCG loss on the x-axis; the binary mechanism plot replaces the graded nDCG panel with mean top-10 items replaced.",
    ]
    if any(run["run_id"] == AMAZON_RUN_ID for run in run_specs):
        lines.extend(
            [
                "",
                "Amazon uses the published 2014 Video Games 5-core reconstructed from the ratings-only file.",
                "The 5-core selection sees the complete historical interactions, then WarpRec splits each user's last 10% for test.",
                "This standard filtering choice can introduce selection bias; popularity axes and model training use only the resulting train split.",
                "Full-catalog ranking is computed in user batches, with sparse test targets; no candidate sampling is used in the steering evaluation.",
                "Curve labels show evaluated lambda values; the listed lambda at 5% is linearly interpolated, not a separately scored ranking.",
            ]
        )
        if (out_dir / "runs" / AMAZON_RUN_ID / "additive_raw_results.tsv").exists():
            lines.extend(
                [
                    "",
                    "The Amazon trade-off plot also includes tail-only additive raw as a separate control, not as an attenuation direction.",
                    "Its alpha values are independently swept; alpha=0 must reproduce the saved BPR baseline.",
                    "Since the additive raw score shift is constant within the tail for each user, exact top-k is obtained by merging the head and tail top-k lists per user.",
                    "Only the trade-off plot includes additive controls; the attenuation mechanism plot retains its original three comparable directions.",
                    "Additive results and metadata are in runs/*/additive_raw_results.tsv and runs/*/additive_raw_metadata.json.",
                    "The additive 5% estimate is in additive_raw_comparison_at_5pct_binary.tsv when plotting binary nDCG.",
                ]
            )
    if (out_dir / "normalized_baseline_overlay_summary.tsv").exists():
        lines.extend(
            [
                "",
                "The trade-off plots also compare tail-only additive normalized and norm-preserving attenuation on b.",
                "Both controls use the same frozen checkpoint and split as the three covariance methods in each panel.",
                "MovieLens random rankings are reused and checked against their saved metrics; temporal and Amazon rankings are recomputed full-catalog without retraining.",
                "PopREO for both added controls is recalculated using relevant recovered recommendations only.",
                "MovieLens 100K means combine only its two random-holdout seeds; temporal and Amazon each have one seed.",
                "Additive normalized uses the existing nonnegative alpha grid on MovieLens; Amazon extends alpha to 12 in steps of 0.5 because alpha=1 barely changes its ranking.",
                "Norm-preserving attenuation uses lambda from 0 to 1 in steps of 0.05; a method that never reaches 5% nDCG loss has no 5% interpolation.",
                "The new results are in runs/*/normalized_baseline_overlays.tsv and normalized_baseline_overlay_summary.tsv.",
            ]
        )
    lines.extend(
        [
            "",
            f"Rows interpolated at 5%: {len(comparison)}.",
            "",
            "## Outputs",
            "",
            "- `runs/*/results.tsv`, `runs/*/ranking_overlap.tsv`, `runs/*/metadata.json`",
            "- `aggregate_results.tsv`, `aggregate_summary.tsv`",
            *(
                [
                    "- `runs/*/normalized_baseline_overlays.tsv`, `normalized_baseline_overlay_summary.tsv`"
                ]
                if (out_dir / "normalized_baseline_overlay_summary.tsv").exists()
                else []
            ),
            *[
                f"- `{path.name}`"
                for path in sorted(out_dir.glob("comparison_at_5pct*.tsv"))
            ],
            "- PNG plots:",
        ]
    )
    lines.extend(f"  - `{path.relative_to(out_dir)}`" for path in figures)
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


TOPK_OUT_DIR = ROOT / "experiments/steering/topk_sensitivity"
TOPK_METHOD_ORDER = (
    "axis_original",
    "axis_attenuation_norm_preserve",
    "axis_matched",
    "covariance_aware",
    "additive_normalized",
    "additive_raw",
)


def topk_source(run: dict[str, object]) -> Path:
    directory = (
        AMAZON_OUT_DIR
        if run["run_id"] == AMAZON_RUN_ID
        else TEMPORAL_OUT_DIR
        if run["run_id"] == TEMPORAL_RUN_ID
        else OUT_DIR
    )
    return directory / "runs" / str(run["run_id"])


def run_topk_one(run: dict[str, object], out_dir: Path) -> None:
    """Only the cutoff changes: recover all grids and inputs from prior artifacts."""
    source = topk_source(run)
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    old = pd.read_csv(source / "results.tsv", sep="\t")
    old["parameter_value"], old["parameter_name"] = old["lambda"], "lambda"
    overlays = pd.read_csv(source / "normalized_baseline_overlays.tsv", sep="\t")
    old = pd.concat([old, overlays], ignore_index=True)
    if run["run_id"] == AMAZON_RUN_ID:
        raw = pd.read_csv(source / "additive_raw_results.tsv", sep="\t")
        raw["method"], raw["parameter_name"], raw["parameter_value"] = (
            "additive_raw",
            "alpha",
            raw["alpha"],
        )
        old = pd.concat([old, raw], ignore_index=True)
    if old.duplicated(["method", "parameter_value"]).any():
        raise ValueError("Duplicate source configurations")
    train, test, raw_users, raw_items = steering.load_split(
        Path(metadata["train_split"]), Path(metadata["test_split"])
    )
    n_users, n_items = len(raw_users), len(raw_items)
    state = torch.load(metadata["checkpoint"], map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    users, items = (
        state["user_embedding.weight"].float(),
        state["item_embedding.weight"][:-1].float(),
    )
    if users.shape[0] != n_users or items.shape[0] != n_items:
        raise ValueError("Checkpoint and split mismatch")
    counts = torch.bincount(
        torch.as_tensor(train.iidx.to_numpy().copy()), minlength=n_items
    ).float()
    head, tail = steering.compute_head_tail(counts, steering.POP_RATIO)
    contexts = {
        k: sparse_eval_context(test, n_users, n_items, top_k=k) for k in (10, 20)
    }
    valid = np.asarray(contexts[20]["valid"])
    axis = popularity_axis(items, head, tail)
    geom = geometry(items, counts, axis.double())
    u, b, x, c, w = users.double(), axis.double(), geom["x"], geom["c"], geom["w"]
    pc = u @ c
    specs = {
        "axis_original": (u @ b, x @ b, b),
        "axis_matched": (pc / geom["bc"], x @ b, b),
        "covariance_aware": (pc / geom["d"], x @ w, w),
    }
    for method in METHODS:
        grid = (
            old.loc[old.method.eq(method), "parameter_value"].sort_values().to_numpy()
        )
        if not np.array_equal(grid, np.array(LAMBDAS)):
            raise ValueError(
                f"Historical {method} grid changed: explicit migration needed"
            )
    print(
        f"[{run['run_id']}] {len(old)} configurations, top-20 then top-10 prefix",
        flush=True,
    )
    # Match the historical GEMM block sizes: different blocks can round almost
    # tied scores differently and replace an item at the top-k boundary.
    rank_batch_size = 256 if run["run_id"] == AMAZON_RUN_ID else n_users
    selected = batched_topk(
        users, items, train, valid, specs, top_k=20, batch_size=rank_batch_size
    )
    weights = torch.zeros((n_items, 1), dtype=items.dtype)
    weights[tail] = 1
    transforms = {}
    for cached in overlays.itertuples():
        parameter = float(cached.parameter_value)
        transforms[(cached.method, parameter)] = (
            attenuate_axis(items, axis, parameter, preserve_norm=True)
            if cached.method == "axis_attenuation_norm_preserve"
            else steering.apply_additive_transform(
                items, parameter, weights, axis, "tail_only_additive_norm_preserve"
            )
        )
    for key, transformed in transforms.items():
        if not torch.allclose(
            transformed.norm(dim=1), items.norm(dim=1), rtol=1e-5, atol=1e-6
        ):
            raise AssertionError(f"Norm preservation failed: {key}")
        if key[0] == "additive_normalized" and not torch.equal(
            transformed[head], items[head]
        ):
            raise AssertionError("Additive changed short-head items")
    transform_batch_size = n_users if run["split"] == "random_holdout" else 256
    selected.update(
        batched_transformed_topk(
            users,
            items,
            train,
            valid,
            transforms,
            top_k=20,
            batch_size=transform_batch_size,
        )
    )
    if run["run_id"] == AMAZON_RUN_ID:
        alphas = tuple(
            old.loc[old.method.eq("additive_raw"), "parameter_value"].sort_values()
        )
        direction = steering.compute_additive_steering_vector(
            items, head, tail, normalize_items=False
        )
        selected.update(
            {
                ("additive_raw", alpha): recs
                for alpha, recs in batched_additive_topk(
                    users, items, train, valid, head, tail, direction, alphas, top_k=20
                ).items()
            }
        )
    if len(selected) != len(old):
        raise AssertionError("Missing configurations")
    baseline_top20 = selected[("axis_original", 0.0)]
    metric_fn = lambda recs, k: corrected_metrics_sparse(
        recs, contexts[k], counts, head, tail, n_users, n_items
    )
    baselines = {k: metric_fn(baseline_top20[:, :k], k) for k in (10, 20)}
    train_csr = sparse.csr_matrix(
        (np.ones(len(train)), (train.uidx, train.iidx)), shape=(n_users, n_items)
    )[valid]
    rows, checks = [], []
    for cached in old.itertuples():
        method, parameter = cached.method, float(cached.parameter_value)
        recs = selected[(method, parameter)]
        sorted_recs = recs.sort(dim=1).values
        if (
            recs.shape != (len(valid), 20)
            or (sorted_recs[:, 1:] == sorted_recs[:, :-1]).any()
        ):
            raise AssertionError("Incomplete or duplicate recommendation lists")
        if (
            train_csr[np.arange(len(valid))[:, None].copy(), recs.numpy().copy()].sum()
            != 0
        ):
            raise AssertionError("Train items leaked into recommendations")
        if parameter == 0 and not torch.equal(recs, baseline_top20):
            raise AssertionError("Null control changed baseline rankings")
        for k in (10, 20):
            metrics = metric_fn(recs[:, :k], k)
            row = {
                "dataset": run["dataset"],
                "seed": run["seed"],
                "run_id": run["run_id"],
                "test_splitting_strategy": run["split"],
                "test_splitting_ratio": run["ratio"],
                "top_k": k,
                "method": method,
                "parameter_name": cached.parameter_name,
                "parameter_value": parameter,
                "lambda": parameter,
                **metrics,
                "aplt_positions_11_20": float(
                    torch.isin(recs[:, 10:], tail).float().mean()
                ),
            }
            ablation.add_relative_metrics(row, baselines[k])
            row["ndcg_binary_loss_pct"] = ablation.safe_relative(
                metrics["nDCG_binary"], baselines[k]["nDCG_binary"], False
            )
            rows.append(row)
            if k == 10:
                for metric in (
                    "nDCG",
                    "nDCG_binary",
                    "APLT",
                    "ARP",
                    "ItemCoverage",
                    "Gini",
                    "PopREO",
                ):
                    previous = float(getattr(cached, metric))
                    agrees = bool(
                        np.isclose(metrics[metric], previous, rtol=1e-5, atol=1e-4)
                    )
                    checks.append(
                        {
                            "method": method,
                            "parameter_value": parameter,
                            "metric": metric,
                            "historical": previous,
                            "recomputed": metrics[metric],
                            "absolute_difference": abs(metrics[metric] - previous),
                            "passed": agrees,
                        }
                    )
                    if not agrees:
                        raise AssertionError(
                            f"Historical top-10 mismatch: {method}={parameter}, {metric}: {metrics[metric]} vs {previous}"
                        )
    result = pd.DataFrame(rows)
    zero = result[result.parameter_value.eq(0)]
    if not np.allclose(
        zero[["ndcg_binary_loss_pct", *[key for key, _ in METRICS]]], 0, atol=1e-10
    ):
        raise AssertionError("Null relative metrics are not zero")
    run_dir = out_dir / "runs" / str(run["run_id"])
    run_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(run_dir / "results.tsv", sep="\t", index=False)
    pd.DataFrame(checks).to_csv(
        run_dir / "historical_top10_checks.tsv", sep="\t", index=False
    )
    pd.DataFrame([{"top_k": k, **metrics} for k, metrics in baselines.items()]).to_csv(
        run_dir / "baseline.tsv", sep="\t", index=False
    )
    metadata.update(
        {
            "purpose": "Cutoff sensitivity with nested top-10/top-20 rankings; no retraining.",
            "source_run": str(source),
            "top_k": [10, 20],
            "n_valid_users": len(valid),
            "n_configurations_per_cutoff": len(old),
            "n_items": n_items,
            "evaluation": "full_catalog_sparse_targets",
            "primary_accuracy": "binary_nDCG",
            "tie_policy": "Preserve legacy torch.topk(10) prefix; fill remaining ranks in descending score order.",
            "sanity_checks": [
                "null ranking equality",
                "no train items",
                "20 distinct items per user",
                "historical top-10 metrics reproduced within floating-point tolerance",
                "norm preservation",
            ],
            "grids": {
                method: sorted(group.parameter_value.unique().tolist())
                for method, group in old.groupby("method")
            },
        }
    )
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[{run['run_id']}] saved {len(result)} evaluations; all historical checks passed",
        flush=True,
    )


def draw_cutoff_pair(
    group: pd.DataFrame,
    metric: str,
    title: str,
    axes: np.ndarray,
    cutoffs: tuple[int, int] = (10, 20),
) -> None:
    """Draw a metric pair with identical limits, reused by both figure layouts."""
    dataset, split = group.dataset.iloc[0], group.test_splitting_strategy.iloc[0]
    colors, labels = (
        COLORS | NORMALIZED_OVERLAY_COLORS,
        LABELS | NORMALIZED_OVERLAY_LABELS,
    )
    loss = "ndcg_binary_loss_pct_mean"
    x_min, x_max = (-2.5, 18.5) if dataset == AMAZON_RUN["dataset"] else (-1.2, 16)
    for ax, k in zip(axes, cutoffs):
        subset = group[group.top_k.eq(k)]
        for method in TOPK_METHOD_ORDER:
            data = subset[subset.method.eq(method)].sort_values("lambda")
            if data.empty:
                continue
            style = (
                "--"
                if method == "axis_original"
                else "-."
                if method == "axis_attenuation_norm_preserve"
                else "-"
            )
            ax.plot(
                data[loss],
                data[f"{metric}_mean"],
                color=colors[method],
                label=labels[method],
                linestyle=style,
                linewidth=2,
            )
            if int(data.n_seeds.max()) > 1:
                ax.fill_between(
                    data[loss],
                    data[f"{metric}_mean"] - data[f"{metric}_std"],
                    data[f"{metric}_mean"] + data[f"{metric}_std"],
                    color=colors[method],
                    alpha=0.10,
                )
            targets = {
                "axis_original": (1.00,),
                "axis_matched": (),
                "covariance_aware": (0.20, 0.50),
                "axis_attenuation_norm_preserve": (0.50,),
                "additive_normalized": (0.40, 0.80),
                "additive_raw": (1.50, 2.00),
            }[method]
            for parameter in targets:
                point = data[np.isclose(data["lambda"], parameter)]
                if point.empty:
                    continue
                px, py = point[loss].iloc[0], point[f"{metric}_mean"].iloc[0]
                if 1.0 < px < x_max - 0.5:
                    symbol = "α" if method.startswith("additive") else "λ"
                    offset = (4, -13) if method == "covariance_aware" else (-20, 8)
                    ax.annotate(
                        f"{symbol}={parameter:.2f}",
                        (px, py),
                        xytext=offset,
                        textcoords="offset points",
                        color=colors[method],
                        fontsize=7,
                        bbox={
                            "facecolor": "white",
                            "alpha": 0.7,
                            "edgecolor": "none",
                            "pad": 0.4,
                        },
                    )
        ax.scatter([0], [0], color="#111827", s=25, zorder=5)
        ax.axvline(5, color="#dc2626", linewidth=1.2, linestyle=":")
        ax.set(
            title=f"Top-{k}", xlabel=f"Binary nDCG@{k} loss (%)", xlim=(x_min, x_max)
        )
        ax.set_xticks([0, 5, 10, 15])
        configure(ax)
        if dataset == AMAZON_RUN["dataset"] and metric == "aplt_gain_pct":
            zoom = ax.inset_axes([0.04, 0.56, 0.44, 0.36])
            for method in TOPK_METHOD_ORDER:
                data = subset[subset.method.eq(method)].sort_values("lambda")
                if data.empty:
                    continue
                style = (
                    "--"
                    if method == "axis_original"
                    else "-."
                    if method == "axis_attenuation_norm_preserve"
                    else "-"
                )
                zoom.plot(
                    data[loss],
                    data[f"{metric}_mean"],
                    color=colors[method],
                    linestyle=style,
                    linewidth=1.5,
                )
            zoom.axvline(5, color="#dc2626", linestyle=":", linewidth=0.9)
            zoom.set(xlim=(-1.5, 6), ylim=(-85, 130), title="Near baseline")
            zoom.tick_params(labelsize=7)
            zoom.grid(True, color="#e2e8f0", alpha=0.8)
            zoom.set_facecolor("white")
    field = f"{metric}_mean"
    visible = group[group[loss].between(x_min, x_max)]
    error = visible[f"{metric}_std"].fillna(0)
    low, high = (
        min(0, (visible[field] - error).min()),
        max(0, (visible[field] + error).max()),
    )
    pad = max((high - low) * 0.10, 0.02)
    for ax in axes:
        ax.set_ylim(low - pad, high + pad)
    axes[0].set_ylabel(title)


def plot_cutoff_metric(
    group: pd.DataFrame, metric: str, title: str, figures: Path
) -> Path:
    """Paired cutoffs with the existing method styles and shared viewing windows."""
    dataset, split = group.dataset.iloc[0], group.test_splitting_strategy.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    draw_cutoff_pair(group, metric, title, axes)
    display = (
        "Amazon Video Games 2014 5-core"
        if dataset == AMAZON_RUN["dataset"]
        else dataset
    )
    fig.suptitle(f"{display} - {title}", fontsize=18, fontweight="bold", y=0.99)
    seeds = "mean/std over 2 seeds" if group.n_seeds.max() == 2 else "single seed"
    fig.text(0.5, 0.933, f"{split}, ratio=0.1; {seeds}", ha="center", color="#64748b")
    handles, legends = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legends,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    path = figures / f"{dataset}_{split}_{metric}_top10_vs_top20.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_cutoff_overview(group: pd.DataFrame, figures: Path) -> Path:
    """Five metric rows: top-20 left, top-10 right, common scales in each row."""
    for column in ("dataset", "test_splitting_strategy", "test_splitting_ratio"):
        if group[column].nunique() != 1:
            raise ValueError(f"Do not mix {column} in one cutoff comparison")
    if set(group.top_k.unique()) != {10, 20}:
        raise ValueError("The overview requires both top-10 and top-20")
    dataset, split = group.dataset.iloc[0], group.test_splitting_strategy.iloc[0]
    fig, axes = plt.subplots(
        len(METRICS), 2, figsize=(14, 23), sharex=True, sharey="row"
    )
    for pair, (metric, title) in zip(axes, METRICS):
        draw_cutoff_pair(group, metric, title, pair, cutoffs=(20, 10))
        for ax in pair:
            ax.tick_params(axis="x", labelbottom=True)
    display = (
        "Amazon Video Games 2014 5-core"
        if dataset == AMAZON_RUN["dataset"]
        else dataset
    )
    fig.suptitle(
        f"{display} - top-20 vs top-10", fontsize=20, fontweight="bold", y=0.99
    )
    seeds = "mean/std over 2 seeds" if group.n_seeds.max() == 2 else "single seed"
    ratio = group.test_splitting_ratio.iloc[0]
    fig.text(
        0.5,
        0.973,
        f"{split}, ratio={ratio:g}; {seeds}",
        ha="center",
        color="#64748b",
        fontsize=12,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.960),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.subplots_adjust(
        left=0.10, right=0.985, top=0.925, bottom=0.035, hspace=0.40, wspace=0.08
    )
    path = figures / f"{dataset}_{split}_top20_vs_top10_all_metrics.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def run_topk_suite(out_dir: Path, skip_compute: bool) -> None:
    runs = [*RANDOM_HOLDOUT_RUNS, TEMPORAL_RUN, AMAZON_RUN]
    out_dir.mkdir(parents=True, exist_ok=True)
    if not skip_compute:
        with torch.inference_mode():
            for run in runs:
                run_topk_one(run, out_dir)
    results = pd.concat(
        [
            pd.read_csv(out_dir / "runs" / str(run["run_id"]) / "results.tsv", sep="\t")
            for run in runs
        ],
        ignore_index=True,
    )
    keys = [
        "dataset",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "top_k",
        "method",
        "parameter_name",
        "lambda",
    ]
    values = [
        "nDCG",
        "nDCG_binary",
        "Recall",
        "APLT",
        "ARP",
        "ItemCoverage",
        "Gini",
        "PopREO",
        "ndcg_loss_pct",
        "ndcg_binary_loss_pct",
        "aplt_positions_11_20",
        *[key for key, _ in METRICS],
    ]
    summary = ablation.aggregate_seed_statistics(results, keys, values)
    results.to_csv(out_dir / "aggregate_results.tsv", sep="\t", index=False)
    summary.to_csv(out_dir / "aggregate_summary.tsv", sep="\t", index=False)
    comparisons, figures = [], out_dir / "figures"
    figures.mkdir(exist_ok=True)
    for (dataset, split), group in summary.groupby(
        ["dataset", "test_splitting_strategy"]
    ):
        for k, cutoff in group.groupby("top_k"):
            overview_dir = figures / f"{dataset}_{split}_top{k}"
            overview_dir.mkdir(exist_ok=True)
            raw = results[
                results.dataset.eq(dataset)
                & results.test_splitting_strategy.eq(split)
                & results.top_k.eq(k)
                & results.method.eq("additive_raw")
            ]
            plot_tradeoff(
                cutoff[cutoff.method.isin(METHODS)],
                dataset,
                overview_dir,
                binary=True,
                additive=raw.drop(columns="lambda").rename(
                    columns={"parameter_value": "alpha"}
                )
                if not raw.empty
                else None,
                normalized_overlays=cutoff[
                    cutoff.method.isin(NORMALIZED_OVERLAY_LABELS)
                ],
                top_k=int(k),
            )
            for method, data in cutoff.groupby("method"):
                crossing = first_crossing(data, loss_col="ndcg_binary_loss_pct_mean")
                comparisons.append(
                    {
                        "dataset": dataset,
                        "test_splitting_strategy": split,
                        "top_k": k,
                        "method": method,
                        "parameter_name": data.parameter_name.iloc[0],
                        "crosses_5pct": crossing is not None,
                        **(crossing or {}),
                    }
                )
        for metric, title in METRICS:
            plot_cutoff_metric(group, metric, title, figures)
        plot_cutoff_overview(group, figures)
    pd.DataFrame(comparisons).to_csv(
        out_dir / "comparison_at_5pct_binary.tsv", sep="\t", index=False
    )
    lines = [
        "# Top-10 vs top-20",
        "",
        "Sensitivity to list length on frozen BPR checkpoints, not a new steering method.",
        "",
        "Run: `uv run python -m scripts.steering.run_covariance_aware_attenuation --compare-top-k`.",
        "Replot: append `--skip-compute`. No training or writes inside WarpRec.",
        "",
        "Both cutoffs use the same ranking (top-10 is the prefix of top-20).",
        "Percentages use the BPR baseline at the matching cutoff; X is binary nDCG loss.",
        "Grids are recovered from the existing runs. Historical outputs are not overwritten.",
        "Mean/std is computed only for compatible dataset/split/ratio configurations (ML100K seeds 42/123).",
        "Other groups have one seed; no uncertainty estimate is claimed.",
        "PopREO counts relevant recommendations. Coverage is the count of distinct exposed items.",
        "5% comparisons interpolate adjacent measured configurations at the FIRST crossing in parameter order;",
        "no extrapolation, no invented rankings. `crosses_5pct=False` means no such comparison is possible.",
        "Shaded regions in paired plots show seed standard deviations of percentage metrics, not confidence intervals.",
        "",
        "## Outputs",
        "- `runs/*/results.tsv`, `baseline.tsv`, `metadata.json`, `historical_top10_checks.tsv`",
        "- `aggregate_results.tsv`, `aggregate_summary.tsv`, `comparison_at_5pct_binary.tsv`",
        "- PNG-only figures: five paired metrics per dataset/split, plus five-panel overviews per cutoff.",
        "- Long overview: five metric rows, top-20 left and top-10 right; shared X and paired Y limits.",
        "",
    ]
    lines.extend(
        f"- [{path.relative_to(out_dir)}]({path.relative_to(out_dir)})"
        for path in sorted(figures.rglob("*.png"))
    )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote top-k comparison to {out_dir}", flush=True)


def main() -> None:
    args = parse_args()
    if args.compare_top_k:
        if (
            args.temporal_ml1m
            or args.amazon_video_games
            or args.amazon_additive_raw
            or args.normalized_baseline_overlay
        ):
            raise ValueError(
                "--compare-top-k runs the full separate suite; do not combine dataset/overlay flags"
            )
        run_topk_suite(args.out_dir or TOPK_OUT_DIR, args.skip_compute)
        return
    if args.temporal_ml1m and args.amazon_video_games:
        raise ValueError("Choose only one temporal dataset per invocation")
    if args.amazon_additive_raw and not args.amazon_video_games:
        raise ValueError("--amazon-additive-raw requires --amazon-video-games")
    run_specs = (
        [AMAZON_RUN]
        if args.amazon_video_games
        else ([TEMPORAL_RUN] if args.temporal_ml1m else RANDOM_HOLDOUT_RUNS)
    )
    default_dir = (
        AMAZON_OUT_DIR
        if args.amazon_video_games
        else (TEMPORAL_OUT_DIR if args.temporal_ml1m else OUT_DIR)
    )
    args.out_dir = args.out_dir or default_dir
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.normalized_baseline_overlay:
        if not args.skip_compute:
            raise ValueError(
                "Use --skip-compute to preserve the existing experimental results"
            )
        summary = pd.read_csv(args.out_dir / "aggregate_summary.tsv", sep="\t")
        if args.amazon_video_games or args.temporal_ml1m:
            overlays = compute_normalized_overlays(args.out_dir, run_specs[0])
        else:
            overlays = pd.concat(
                [
                    normalized_baseline_overlays(args.out_dir, str(run["run_id"]))
                    for run in run_specs
                ],
                ignore_index=True,
            )
        overlay_summary = aggregate_normalized_overlays(overlays, args.out_dir)
        figures = args.out_dir / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        additive_path = (
            args.out_dir / "runs" / AMAZON_RUN_ID / "additive_raw_results.tsv"
        )
        additive = (
            pd.read_csv(additive_path, sep="\t")
            if args.amazon_video_games and additive_path.exists()
            else None
        )
        for dataset in sorted(summary["dataset"].unique()):
            plot_binaries = (
                (True,)
                if args.amazon_video_games or args.temporal_ml1m
                else (False, True)
            )
            for binary in plot_binaries:
                figure = plot_tradeoff(
                    summary,
                    dataset,
                    figures,
                    binary=binary,
                    additive=additive,
                    normalized_overlays=overlay_summary[
                        overlay_summary["dataset"].eq(dataset)
                    ],
                )
                print(f"Wrote {figure}", flush=True)
        comparison_name = (
            "comparison_at_5pct_binary.tsv"
            if args.amazon_video_games or args.temporal_ml1m
            else "comparison_at_5pct.tsv"
        )
        comparison = pd.read_csv(args.out_dir / comparison_name, sep="\t")
        write_readme(args.out_dir, sorted(figures.glob("*.png")), comparison, run_specs)
        return
    if not args.skip_compute:
        for run in run_specs:
            run_one(run, args.out_dir)
    additive_path = args.out_dir / "runs" / AMAZON_RUN_ID / "additive_raw_results.tsv"
    if args.amazon_additive_raw:
        run_additive_amazon(args.out_dir)
    additive = (
        pd.read_csv(additive_path, sep="\t")
        if args.amazon_video_games and additive_path.exists()
        else None
    )
    summary, overlaps = aggregate(args.out_dir, run_specs)
    comparison = write_comparison(summary, args.out_dir, binary=args.binary_plots)
    if additive is not None:
        crossing = first_crossing(
            additive_plot_frame(additive),
            loss_col="ndcg_binary_loss_pct_mean"
            if args.binary_plots
            else "ndcg_loss_pct_mean",
        )
        pd.DataFrame(
            [
                {
                    "method": "additive_raw",
                    "target_ndcg_loss_pct": 5.0,
                    "alpha": crossing.pop("lambda"),
                    **crossing,
                }
            ]
            if crossing
            else []
        ).to_csv(
            args.out_dir
            / f"additive_raw_comparison_at_5pct{'_binary' if args.binary_plots else ''}.tsv",
            sep="\t",
            index=False,
        )
    figures = args.out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    produced = []
    for dataset in sorted(summary["dataset"].unique()):
        produced.append(
            plot_tradeoff(
                summary, dataset, figures, binary=args.binary_plots, additive=additive
            )
        )
        produced.append(
            plot_mechanism(
                summary, overlaps, dataset, figures, binary=args.binary_plots
            )
        )
    write_readme(args.out_dir, sorted(figures.glob("*.png")), comparison, run_specs)
    print(f"Wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
