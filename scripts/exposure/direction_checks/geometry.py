"""Post-hoc geometry of the popularity direction on the 60 final checkpoints.

The preliminary studies behind Chapter 3 (popularity direction, item norms,
raw versus normalized steering, centroid groups, minimum interactions, PCA and
covariance-aware attenuation) were run on older BPR checkpoints with a random
holdout. None of them needs training or held-out interactions, so this script
repeats them on the final MF/LightGCN x BPR/softmax checkpoints of the harness,
calling the original analysis functions wherever their inputs allow it:

1. ``direction_popularity``: the unit direction b between the normalized
   short-head and long-tail centroids is fitted on 80% of the items of each
   group and correlated with log train popularity on the other 20% (30
   stratified splits, as in ``analyze_popularity_direction_validation``). The
   share of users with p_u^T v > 0 (popular items score higher on average) and
   the standardized gap of the item coordinates along b are added.
2. ``norm_popularity``: ridge regressions of log popularity on the raw item
   vector, the unit vector, the norm and a polynomial of the log norm, with the
   repeated item splits of ``analyze_item_embedding_popularity``, and the
   correlations between norm and popularity.
3. ``raw_normalized``: cosine between the raw and normalized additive
   directions, angle between the raw and normalized angular planes and norms of
   the two centroid contrasts (``analyze_normalization_similarity``).
4. ``group_definition``: cumulative 80% partition versus the 10% most and least
   popular items (``run_direction_group_ablation.compute_geometry``).
5. ``min_interactions``: centroids restricted to items with at least 5, 10 or
   20 train interactions (``run_min_interaction_ablation.geometry_rows``).
6. ``pca``: association of the first principal component with popularity.
7. ``covariance``: conditions of the covariance-aware attenuation and the angle
   between w and b (``run_covariance_aware_attenuation.geometry``), plus a
   numerical check of the (1 - lambda) covariance identity.

Only the train interactions, the frozen partition and the final embeddings are
read. Outputs are TSV files under ``experiments/.../direction_checks``.
"""

from __future__ import annotations

import argparse

from scripts.exposure.direction_checks import common  # noqa: I001 (sets threads)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

from scripts.analysis import analyze_item_embedding_popularity as norm_study
from scripts.analysis import analyze_popularity_direction_validation as direction_study
from scripts.common.thesis_recsys_common import fit_pca_2d
from scripts.steering import item_steering_mvp as steering
from scripts.steering import run_covariance_aware_attenuation as covariance
from scripts.steering import run_direction_group_ablation as group_ablation
from scripts.steering import run_min_interaction_ablation as threshold_ablation
from scripts.steering.run_popularity_axis_attenuation import popularity_axis

THRESHOLDS = threshold_ablation.MIN_INTERACTIONS
PCA_SEED = 42


def legacy_run(job: dict) -> dict:
    """Run descriptor in the format expected by the original helpers."""
    return {"dataset": job["group"], "seed": int(job["seed"]), "run_id": common.run_id(job)}


def tag(job: dict, rows: list[dict]) -> list[dict]:
    return [{"group": job["group"], "model": job["model"], "seed": job["seed"], **row} for row in rows]


# --------------------------------------------------------------------------
# 1. Direction and popularity


def direction_popularity(job, context):
    items = context.items.double().numpy()
    unit = direction_study.normalize_rows(items)
    target = np.log(context.counts.numpy())
    head, tail = context.head.numpy(), context.tail.numpy()
    groups = np.empty(len(items), dtype=object)
    groups[head], groups[tail] = "short_head", "long_tail"
    groups = groups.astype(str)
    full = direction_study.fit_direction(unit, np.arange(len(items)), groups)
    repeats, stability = [], []
    for repeat in range(direction_study.N_REPEATS):
        split_seed = int(job["seed"]) * 100_000 + 10_000 + repeat
        fit, held = direction_study.stratified_item_split(head, tail, split_seed)
        if np.intersect1d(fit, held).size or len(fit) + len(held) != len(items):
            raise AssertionError("Invalid item split")
        direction = direction_study.fit_direction(unit, fit, groups)
        coordinates = {"raw": items[held] @ direction, "angular": unit[held] @ direction}
        permuted = direction_study.permute_within_groups(
            target[held], groups[held], seed=split_seed + 50_000_000
        )
        for kind, values in (("observed", target[held]), ("permuted_within_group", permuted)):
            for row in direction_study.correlation_rows(coordinates, values, groups[held], kind):
                repeats.append({"repeat": repeat, **row})
        stability.append(float(direction @ full))
    repeats = pd.DataFrame(repeats)
    summary = (
        repeats.groupby(["coordinate", "scope", "target_kind"], sort=False)[["pearson", "spearman"]]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    summary = summary.reset_index()
    summary["direction_cosine_to_full_mean"] = float(np.mean(stability))
    summary["direction_cosine_to_full_min"] = float(np.min(stability))
    # Claims of Section 3.2: sign of p_u^T v and position of the groups along b.
    raw = context.items.double()
    v = raw[context.head].mean(0) - raw[context.tail].mean(0)
    users = context.users.double()
    projection = users @ v
    cosine = projection / (users.norm(dim=1) * v.norm()).clamp_min(1e-12)
    claims = {"users_positive_share": float((projection > 0).double().mean()),
              "users_cosine_mean": float(cosine.mean())}
    for name, coordinate in (("raw", items @ full), ("angular", unit @ full)):
        gap = coordinate[head].mean() - coordinate[tail].mean()
        claims[f"{name}_group_gap_sd"] = float(gap / coordinate.std())
        claims[f"{name}_full_pearson"] = float(np.corrcoef(coordinate, target)[0, 1])
        claims[f"{name}_full_spearman"] = float(stats.spearmanr(coordinate, target).statistic)
    return tag(job, summary.to_dict("records")), tag(job, [claims])


# --------------------------------------------------------------------------
# 2. Popularity in the angular and radial channels


def fast_choose_alpha(x, y, seed):
    """``norm_study.choose_alpha`` with one eigendecomposition per fold.

    The ridge solution pinv(G + a I) S^T y is evaluated for all penalties from
    the eigenvectors of G, with the same pseudo-inverse cutoff as NumPy, so the
    selected penalty is the one of the original grid search.
    """
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y)), norm_study.INNER_FOLDS)
    indices = np.arange(len(y))
    scores = np.zeros((len(norm_study.RIDGE_ALPHAS), len(folds)))
    for column, validation in enumerate(folds):
        training = np.setdiff1d(indices, validation, assume_unique=True)
        for row, model in enumerate(fit_many(x[training], y[training])):
            predicted = model.predict(x[validation])
            scores[row, column] = norm_study.regression_metrics(y[validation], predicted)["r2"]
    means = scores.mean(1)
    return max(zip(means, norm_study.RIDGE_ALPHAS), key=lambda pair: (pair[0], -pair[1]))[1]


def fit_many(x, y, alphas=norm_study.RIDGE_ALPHAS):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < norm_study.EPS] = 1.0
    standardized = (x - mean) / scale
    y_mean = float(y.mean())
    eigenvalues, vectors = np.linalg.eigh(standardized.T @ standardized)
    projected = vectors.T @ (standardized.T @ (y - y_mean))
    models = []
    for alpha in alphas:
        shifted = eigenvalues + alpha
        cutoff = 1e-15 * np.abs(shifted).max()
        inverse = np.where(np.abs(shifted) > cutoff, 1.0 / shifted, 0.0)
        models.append(norm_study.RidgeModel(mean, scale, y_mean, vectors @ (inverse * projected)))
    return models


def fast_evaluate_channel(x, y, run_seed, channel, shuffled_target=False):
    """``norm_study.evaluate_channel`` with the fast penalty search."""
    rows = []
    for repeat in range(norm_study.N_REPEATS):
        split_seed = 10_000 + repeat
        indices = np.random.default_rng(split_seed).permutation(len(y))
        n_test = max(1, int(round(norm_study.TEST_RATIO * len(indices))))
        test, train = indices[:n_test], indices[n_test:]
        train_y = y[train].copy()
        if shuffled_target:
            train_y = np.random.default_rng(run_seed * 1000 + repeat).permutation(train_y)
        alpha = fast_choose_alpha(x[train], train_y, run_seed * 1000 + repeat)
        (model,) = fit_many(x[train], train_y, (alpha,))
        metrics = norm_study.regression_metrics(y[test], model.predict(x[test]))
        metrics["adjusted_r2"] = norm_study.adjusted_r2(metrics["r2"], len(test), x.shape[1])
        rows.append({"channel": channel, "repeat": repeat, "ridge_alpha": alpha, **metrics})
    return rows


def channel_features(context):
    embeddings = context.items.double().numpy()
    counts = context.counts.numpy()
    if (counts <= 0).any():
        raise ValueError("Every catalog item must have train interactions")
    norms = np.linalg.norm(embeddings, axis=1)
    unit = embeddings / np.maximum(norms[:, None], norm_study.EPS)
    log_norm = np.log(np.maximum(norms, norm_study.EPS))[:, None]
    features = {
        "raw_embedding": embeddings,
        "angular_unit_embedding": unit,
        "radial_log_norm": log_norm,
        "radial_norm": norms[:, None],
    }
    return features, np.log(counts), norms


def norm_popularity(job, context):
    features, target, norms = channel_features(context)
    seed = int(job["seed"])
    rows = []
    for channel, values in features.items():
        if values.shape[1] == 1:
            channel_rows, _ = norm_study.evaluate_channel(values, target, seed, channel)
        else:
            channel_rows = fast_evaluate_channel(values, target, seed, channel)
        rows.extend(channel_rows)
    polynomial, _ = norm_study.evaluate_radial_polynomial(features["radial_log_norm"], target, seed)
    rows.extend(polynomial)
    rows.extend(
        fast_evaluate_channel(
            features["angular_unit_embedding"], target, seed, "shuffled_angular_control", True
        )
    )
    repeats = pd.DataFrame(rows)
    summary = repeats.groupby("channel", sort=False)[["r2", "prediction_pearson"]].agg(["mean", "std"])
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    counts = np.exp(target)
    correlations = {
        "pearson_norm_log_popularity": float(np.corrcoef(norms, target)[0, 1]),
        "pearson_log_norm_log_popularity": float(np.corrcoef(np.log(norms), target)[0, 1]),
        "spearman_norm_popularity": float(stats.spearmanr(norms, counts).statistic),
        "head_over_tail_mean_norm": float(
            norms[context.head.numpy()].mean() / norms[context.tail.numpy()].mean()
        ),
    }
    return tag(job, summary.reset_index().to_dict("records")), tag(job, [correlations])


def check_fast_ridge(job, context) -> float:
    """Largest R2 gap between the fast and the original angular regression."""
    features, target, _ = channel_features(context)
    seed = int(job["seed"])
    fast = fast_evaluate_channel(features["angular_unit_embedding"], target, seed, "angular")
    slow, _ = norm_study.evaluate_channel(
        features["angular_unit_embedding"], target, seed, "angular"
    )
    if [row["ridge_alpha"] for row in fast] != [row["ridge_alpha"] for row in slow]:
        raise AssertionError("The fast search selects different penalties")
    return max(abs(a["r2"] - b["r2"]) for a, b in zip(fast, slow, strict=True))


# --------------------------------------------------------------------------
# 3-5. Raw versus normalized, centroid groups and minimum interactions


def raw_normalized(job, context):
    items = context.items.float()
    head, tail = context.head, context.tail
    normalized = steering.normalize_rows(items)
    raw_contrast = items[head].mean(0) - items[tail].mean(0)
    normalized_contrast = normalized[head].mean(0) - normalized[tail].mean(0)
    planes = {
        flag: steering.compute_angular_plane(items, head, tail, "item_pca_residual", flag)
        for flag in (True, False)
    }
    comparison = group_ablation.principal_plane_comparison(planes[True], planes[False])
    row = {
        "raw_centroid_contrast_norm": float(raw_contrast.norm()),
        "raw_contrast_over_mean_item_norm": float(raw_contrast.norm() / items.norm(dim=1).mean()),
        "normalized_centroid_contrast_norm": float(normalized_contrast.norm()),
        "additive_direction_cosine": float(
            steering.normalize_vector(raw_contrast) @ steering.normalize_vector(normalized_contrast)
        ),
        "angular_b2_abs_cosine": comparison["b2_abs_cosine"],
        "plane_principal_angle_max_deg": comparison["principal_angle_max_deg"],
    }
    return tag(job, [row])


def group_definition(job, context):
    items, counts = context.items.float(), context.counts.float()
    extreme = steering.compute_direction_estimation_groups(counts, "extreme_10")
    groups = {"cumulative_80": (context.head, context.tail), "extreme_10": extreme}
    run = legacy_run(job)
    row, _ = group_ablation.compute_geometry(run, items, groups)
    statistics = group_ablation.group_statistics(
        run, "extreme_10", counts, *extreme, context.head, context.tail
    )
    row["extreme_head_interaction_share_pct"] = statistics["estimation_head_interaction_share_pct"]
    row["extreme_tail_interaction_share_pct"] = statistics["estimation_tail_interaction_share_pct"]
    row["n_cumulative_head"] = len(context.head)
    row["n_cumulative_tail"] = len(context.tail)
    row["n_extreme"] = len(extreme[0])
    for key in ("dataset", "seed", "run_id"):
        row.pop(key)
    return tag(job, [row])


def available_thresholds(context) -> list[int]:
    counts = context.counts
    return [t for t in THRESHOLDS if (counts[context.tail] >= t).any()]


def min_interactions(job, context):
    items, counts = context.items.float(), context.counts.float()
    # A threshold above every long-tail count leaves no item for the tail
    # centroid (LastFM tail counts stop at 5, Amazon at 10): it is skipped.
    groups = {
        threshold: steering.filter_direction_estimation_groups(
            context.head, context.tail, counts, threshold
        )
        for threshold in available_thresholds(context)
    }
    prepared = threshold_ablation.prepare_geometry(items, groups)
    rows = threshold_ablation.geometry_rows(legacy_run(job), prepared)
    total = float(counts.sum())
    for row, (threshold, (head, tail)) in zip(rows, groups.items(), strict=True):
        row["n_head_used"] = len(head)
        row["n_tail_used"] = len(tail)
        row["tail_kept_pct"] = 100 * len(tail) / len(context.tail)
        row["tail_interactions_pct"] = 100 * float(counts[tail].sum()) / total
        for key in ("dataset", "seed", "run_id"):
            row.pop(key)
    return tag(job, rows)


# --------------------------------------------------------------------------
# 6. PCA and 7. covariance-aware conditions


def pca(job, context):
    items = context.items.float()
    fitted = fit_pca_2d(items)
    centered = items - fitted["mean"]
    singular = torch.linalg.svdvals(centered.double())
    explained = (singular.square() / singular.square().sum()).numpy()
    target = np.log(context.counts.numpy())
    first = fitted["projected"][:, 0].double().numpy()
    sign = 1.0 if np.corrcoef(first, target)[0, 1] >= 0 else -1.0
    oriented = sign * first
    head_mask = np.zeros(len(items), dtype=bool)
    head_mask[context.head.numpy()] = True
    auc = stats.mannwhitneyu(oriented[head_mask], oriented[~head_mask]).statistic / (
        head_mask.sum() * (~head_mask).sum()
    )
    row = {
        "pc1_explained": float(explained[0]),
        "pc2_explained": float(explained[1]),
        "pc1_abs_pearson_log_popularity": float(abs(np.corrcoef(first, target)[0, 1])),
        "pc1_abs_spearman_log_popularity": float(abs(stats.spearmanr(first, target).statistic)),
        "pc2_abs_spearman_log_popularity": float(
            abs(stats.spearmanr(fitted["projected"][:, 1].numpy(), target).statistic)
        ),
        "pc1_head_tail_auc": float(auc),
    }
    points = None
    if int(job["seed"]) == PCA_SEED:
        points = (sign * fitted["projected"][:, 0].numpy(), fitted["projected"][:, 1].numpy(), head_mask)
    return tag(job, [row]), points


def covariance_conditions(job, context, lam: float = 0.5):
    axis = popularity_axis(context.items, context.head, context.tail)
    try:
        geom = covariance.geometry(context.items, context.counts, axis.double())
    except ValueError as error:
        return tag(job, [{"valid": False, "error": str(error)}])
    c, w, x, b = geom["c"], geom["w"], geom["x"], axis.double()
    y = context.counts.double().log()
    y = y - y.mean()
    users = context.users.double()
    sample = users[torch.randperm(len(users), generator=torch.Generator().manual_seed(0))[:512]]
    base = sample @ x.T
    ratios = {}
    for name, read in (("w", x @ w / geom["d"]), ("b", x @ b / geom["bc"])):
        shifted = x - lam * read[:, None] * c
        before = (base - base.mean(1, keepdim=True)) @ y / len(y)
        scores = sample @ shifted.T
        after = (scores - scores.mean(1, keepdim=True)) @ y / len(y)
        valid = before.abs() > 1e-12 * before.abs().max()
        ratios[name] = float(((after[valid] / before[valid]) - (1 - lam)).abs().max())
    row = {
        "valid": True,
        "sigma_condition": geom["sigma_condition"],
        "c_dot_w": float(geom["d"]),
        "b_dot_c": float(geom["bc"]),
        "cosine_b_c": float(geom["bc"] / c.norm()),
        "axis_decoder_angle_deg": geom["axis_decoder_angle_deg"],
        "item_coordinate_pearson": geom["item_coordinate_pearson"],
        "axis_popularity_pearson": geom["axis_popularity_pearson"],
        "decoder_popularity_pearson": geom["decoder_popularity_pearson"],
        "identity_error_w": ratios["w"],
        "identity_error_b": ratios["b"],
    }
    return tag(job, [row])


# --------------------------------------------------------------------------


def plot_pca(points: dict) -> None:
    figure, axes = plt.subplots(
        len(common.GROUPS), len(common.MODELS), figsize=(16, 11), constrained_layout=True
    )
    for row, group in enumerate(common.GROUPS):
        for column, model in enumerate(common.MODELS):
            axis = axes[row, column]
            first, second, head = points[(group, model)]
            axis.scatter(first[~head], second[~head], s=3, alpha=0.35, color="#2563eb", label="long-tail", rasterized=True)
            axis.scatter(first[head], second[head], s=3, alpha=0.35, color="#dc2626", label="short-head", rasterized=True)
            axis.set_title(f"{common.GROUP_LABELS[group]} · {common.MODEL_LABELS[model]}")
            axis.grid(alpha=0.3)
            if row == len(common.GROUPS) - 1:
                axis.set_xlabel("PC1 (oriented toward popular items)")
            if column == 0:
                axis.set_ylabel("PC2")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, markerscale=4)
    figure.suptitle("PCA of the final item embeddings, seed 42")
    common.FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(common.FIGURES / "pca_items_seed42.png", dpi=130)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--check-ridge", action="store_true")
    args = parser.parse_args()
    common.initialize()
    if args.check_ridge:
        job, context = next(common.contexts(["ml100k_temporal"]))
        print(f"fast ridge max |R2 gap| on {common.run_id(job)}: {check_fast_ridge(job, context):.3e}")
        return
    tables = {name: [] for name in (
        "1_direction_popularity", "1_claims", "2_norm_regression", "2_norm_correlations",
        "3_raw_normalized", "4_group_definition", "5_min_interactions", "6_pca", "7_covariance",
    )}
    points = {}
    for index, (job, context) in enumerate(common.contexts(args.groups, args.limit), 1):
        summary, claims = direction_popularity(job, context)
        tables["1_direction_popularity"] += summary
        tables["1_claims"] += claims
        regression, correlations = norm_popularity(job, context)
        tables["2_norm_regression"] += regression
        tables["2_norm_correlations"] += correlations
        tables["3_raw_normalized"] += raw_normalized(job, context)
        tables["4_group_definition"] += group_definition(job, context)
        tables["5_min_interactions"] += min_interactions(job, context)
        rows, seed_points = pca(job, context)
        tables["6_pca"] += rows
        if seed_points is not None:
            points[(job["group"], job["model"])] = seed_points
        tables["7_covariance"] += covariance_conditions(job, context)
        print(f"[{index}] {common.run_id(job)}", flush=True)
    for name, rows in tables.items():
        common.write_tsv(pd.DataFrame(rows), f"{name}_per_checkpoint.tsv")
    if len(points) == len(common.GROUPS) * len(common.MODELS):
        plot_pca(points)


if __name__ == "__main__":
    main()
