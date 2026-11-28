"""Old versus new values of the preliminary direction studies.

Reads the per-checkpoint outputs of ``geometry.py``, ``direction_controls.py``
and ``centroid_variants.py``, averages them over the five seeds of each
dataset/model case and puts them next to the values of the original studies,
read from their saved outputs under ``experiments/`` (random-holdout MF-BPR
checkpoints of MovieLens 100K and 1M, and the temporal MovieLens 1M and Amazon
checkpoints of the old direction controls). The same-parameter comparison of
raw and normalized steering reads the validation curves that the harness saved
for its reference methods. Writes ``comparison_tables.md``, one TSV per
comparison and the PNG figures.
"""

from __future__ import annotations

import json

from scripts.exposure.direction_checks import common  # noqa: I001 (sets threads)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.exposure import harness

# Outputs of the earlier direction studies, under experiments/ of the original repository.
OLD = harness.ROOT / "experiments"
OLD_DATASETS = {"movielens_100k": "ML100K", "movielens_1m": "ML1M"}
OLD_ROWS = {
    "movielens_100k": "old: ML100K MF-BPR random (seeds 42 and 123)",
    "movielens_1m": "old: ML1M MF-BPR random (seed 42)",
}
CONTROL_NAMES = {
    "profile_euclidean": "residual",
    "profile_centroid": "history",
    "negative_only": "negative_candidates",
    "profile_catalog_residual": "history_minus_catalog",
    "profile_shuffled": "shuffled_history",
    "profile_global_history": "mean_history",
    "candidate_minus_global_history": "mean_history_inverted",
}
CONTROL_LABELS = {
    "residual": "h_u - m_u",
    "history": "h_u",
    "negative_candidates": "-m_u",
    "history_minus_catalog": "h_u - q̄",
    "shuffled_history": "h_π(u) - m_u",
    "mean_history": "h̄ - m_u",
    "mean_history_inverted": "m_u - h̄",
}
SHORT = {"ml100k_temporal": "ML100K", "lastfm_provided": "LastFM", "amazon_temporal": "Amazon VG"}
TABLES: list[str] = []


def tick_names(frame: pd.DataFrame) -> list[str]:
    old = [f"{OLD_DATASETS[d]}\nold MF-BPR" for d in OLD_ROWS]
    return old + [f"{SHORT[r.group]}\n{common.MODEL_LABELS[r.model]}" for r in frame.itertuples()]


def label(group: str, model: str) -> str:
    return f"{common.GROUP_LABELS[group]} · {common.MODEL_LABELS[model]}"


def case_mean(frame: pd.DataFrame, values: list[str], extra=()) -> pd.DataFrame:
    keys = [*common.CASE, *extra]
    mean = frame.groupby(keys, sort=False)[values].mean().reset_index()
    return common.case_order(mean)


def fmt(value, digits=3, signed=False) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "–"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def markdown(title: str, header: list[str], rows: list[list[str]]) -> None:
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |")
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    TABLES.append("\n".join(lines) + "\n")


def new_rows(frame: pd.DataFrame, columns: list[str], digits=3, signed=False):
    return [
        [label(row.group, row.model), *[fmt(getattr(row, c), digits, signed) for c in columns]]
        for row in frame.itertuples()
    ]


# --------------------------------------------------------------------------
# 1. Direction and popularity


def direction_popularity() -> None:
    new = common.read_tsv("1_direction_popularity_per_checkpoint.tsv")
    old = pd.read_csv(
        OLD / "analysis/popularity_direction_validation/correlation_summary.tsv", sep="\t"
    )
    scopes = ("global", "short_head", "long_tail", "within_group")
    columns = [f"{c}_{s}" for c in ("raw", "angular") for s in scopes] + ["null_within"]

    def wide(frame, keys):
        observed = frame[frame["target_kind"] == "observed"].copy()
        observed["column"] = observed["coordinate"] + "_" + observed["scope"]
        table = observed.pivot_table(index=keys, columns="column", values="pearson_mean")
        null = frame[
            (frame["target_kind"] == "permuted_within_group")
            & (frame["scope"] == "within_group")
            & (frame["coordinate"] == "raw")
        ].set_index(keys)["pearson_mean"]
        table["null_within"] = null
        return table.reset_index()

    new_wide = case_mean(wide(new, common.KEY), columns)
    old_wide = wide(old, ["dataset", "seed"]).groupby("dataset")[columns].mean()
    common.write_tsv(new_wide, "1_direction_popularity_summary.tsv")
    rows = [[OLD_ROWS[d], *[fmt(old_wide.loc[d, c]) for c in columns]] for d in OLD_ROWS]
    markdown(
        "1. Pearson between the coordinate along b and log popularity on the items left out of the centroids",
        ["Checkpoint", "raw all", "raw SH", "raw LT", "raw within", "norm. all",
         "norm. SH", "norm. LT", "norm. within", "null within"],
        rows + new_rows(new_wide, columns),
    )
    claims = common.read_tsv("1_claims_per_checkpoint.tsv")
    values = ["users_positive_share", "users_cosine_mean", "raw_group_gap_sd",
              "angular_group_gap_sd", "raw_full_spearman"]
    claims = case_mean(claims, values)
    common.write_tsv(claims, "1_claims_summary.tsv")
    markdown(
        "1b. Sign of p_u^T v and position of the groups along b (whole catalog)",
        ["Checkpoint", "users with p_u^T v > 0", "mean cosine p_u, v",
         "SH-LT gap on q_i^T b (SD)", "SH-LT gap on q̂_i^T b (SD)", "Spearman q_i^T b"],
        new_rows(claims, values),
    )
    plot_direction(new_wide, old_wide)


def plot_direction(new_wide, old_wide) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, constrained_layout=True)
    names = tick_names(new_wide)
    scopes = (("global", "all items"), ("short_head", "short-head"), ("long_tail", "long-tail"),
              ("within_group", "within groups"))
    x = np.arange(len(names))
    for axis, coordinate, title in zip(axes, ("raw", "angular"), ("$q_i^\\top b$", "$\\hat q_i^\\top b$")):
        for index, (scope, name) in enumerate(scopes):
            column = f"{coordinate}_{scope}"
            values = [old_wide.loc[d, column] for d in OLD_ROWS] + list(new_wide[column])
            axis.bar(x + (index - 1.5) * 0.2, values, 0.2, color=common.PALETTE[index], label=name)
        axis.axvline(1.5, color="#6b7280", linewidth=1, linestyle=":")
        axis.set_ylim(0, 1.02)
        axis.set_ylabel("Pearson on held-out items")
        axis.set_title(f"Coordinate {title} and log train popularity")
        axis.grid(axis="y", alpha=0.3)
    axes[1].set_xticks(x, names, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=4)
    figure.savefig(common.FIGURES / "1_direction_popularity.png", dpi=130)
    plt.close(figure)


# --------------------------------------------------------------------------
# 2. Norm and popularity


def norm_popularity() -> None:
    regression = common.read_tsv("2_norm_regression_per_checkpoint.tsv")
    correlations = common.read_tsv("2_norm_correlations_per_checkpoint.tsv")
    channels = ["raw_embedding", "angular_unit_embedding", "radial_log_norm",
                "radial_log_norm_polynomial", "shuffled_angular_control"]
    wide = regression.pivot_table(index=common.KEY, columns="channel", values="r2_mean").reset_index()
    wide = wide.merge(correlations, on=common.KEY)
    corr_columns = ["pearson_log_norm_log_popularity", "spearman_norm_popularity",
                    "head_over_tail_mean_norm"]
    new = case_mean(wide, channels + corr_columns)
    common.write_tsv(new, "2_norm_popularity_summary.tsv")
    old_reg = pd.read_csv(OLD / "analysis/item_embedding_popularity/regression_summary.tsv", sep="\t")
    old_corr = pd.read_csv(OLD / "analysis/item_embedding_popularity/norm_correlations.tsv", sep="\t")
    old = old_reg.pivot_table(index=["dataset", "seed"], columns="channel", values="r2_mean")
    old = old.join(old_corr.set_index(["dataset", "seed"])).groupby("dataset").mean(numeric_only=True)
    old["head_over_tail_mean_norm"] = np.nan
    columns = channels + corr_columns
    rows = [[OLD_ROWS[d], *[fmt(old.loc[d, c]) for c in columns]] for d in OLD_ROWS]
    markdown(
        "2. Popularity in the direction and in the norm of the items: R² on held-out items and correlations",
        ["Checkpoint", "R² vector", "R² direction", "R² log norm", "R² log-norm polynomial",
         "R² shuffled control", "Pearson log norm", "Spearman norm", "norm SH / LT"],
        rows + new_rows(new, columns),
    )
    figure, axis = plt.subplots(figsize=(15, 5), constrained_layout=True)
    names = tick_names(new)
    x = np.arange(len(names))
    shown = (("angular_unit_embedding", "direction (unit vector)"),
             ("radial_log_norm", "log norm"), ("radial_log_norm_polynomial", "log-norm polynomial"))
    for index, (channel, name) in enumerate(shown):
        values = [old.loc[d, channel] for d in OLD_ROWS] + list(new[channel])
        axis.bar(x + (index - 1) * 0.27, values, 0.27, color=common.PALETTE[index], label=name)
    axis.axvline(1.5, color="#6b7280", linewidth=1, linestyle=":")
    axis.set_xticks(x, names, fontsize=8)
    axis.set_ylabel("held-out R² of log train popularity")
    axis.set_ylim(top=1.02)
    axis.grid(axis="y", alpha=0.3)
    figure.legend(*axis.get_legend_handles_labels(), loc="outside upper center", ncols=3)
    figure.savefig(common.FIGURES / "2_norm_popularity.png", dpi=130)
    plt.close(figure)


# --------------------------------------------------------------------------
# 3. Raw versus normalized


def same_parameter_new() -> pd.DataFrame:
    """Normalized minus raw nDCG loss at equal strength, both losses in [0, 5]%."""
    rows = []
    for family, (raw, normalized) in {
        "additive": ("ref_item_additive_raw", "ref_item_additive_normalized"),
        "angular": ("ref_item_angular_raw", "ref_item_angular_normalized"),
    }.items():
        for job in harness.jobs():
            frames = []
            for name in (raw, normalized):
                frame = pd.read_csv(harness.output_path(name, "validation", job), sep="\t")
                base = frame.loc[frame["alpha"] == 0].iloc[0]
                frame["loss"] = 100 * (1 - frame["nDCG_binary"] / base["nDCG_binary"])
                frame["gain"] = 100 * (frame["APLT"] / base["APLT"] - 1)
                frames.append(frame.set_index("alpha")[["loss", "gain"]])
            pair = frames[1].join(frames[0], lsuffix="_normalized", rsuffix="_raw", how="inner")
            pair = pair[(pair.index != 0)
                        & pair["loss_normalized"].between(0, 5)
                        & pair["loss_raw"].between(0, 5)]
            for sign in ((1,) if family == "additive" else (-1, 1)):
                part = pair[np.sign(pair.index) == sign]
                rows.append({
                    **{k: job[k] for k in common.KEY},
                    "family": family,
                    "sign": sign,
                    "pairs": len(part),
                    "loss_gap_pp": (part["loss_normalized"] - part["loss_raw"]).mean(),
                    "gain_gap_pp": (part["gain_normalized"] - part["gain_raw"]).mean(),
                })
    return pd.DataFrame(rows)


def raw_normalized() -> None:
    geometry = common.read_tsv("3_raw_normalized_per_checkpoint.tsv")
    values = ["additive_direction_cosine", "angular_b2_abs_cosine", "plane_principal_angle_max_deg",
              "raw_centroid_contrast_norm", "raw_contrast_over_mean_item_norm",
              "normalized_centroid_contrast_norm"]
    same = same_parameter_new()
    common.write_tsv(same, "3_same_parameter_per_checkpoint.tsv")
    same_wide = same.pivot_table(
        index=common.KEY, columns=["family", "sign"], values="loss_gap_pp"
    )
    same_wide.columns = [f"gap_{f}_{'pos' if s > 0 else 'neg'}" for f, s in same_wide.columns]
    gap_columns = list(same_wide.columns)
    merged = geometry.merge(same_wide.reset_index(), on=common.KEY)
    new = case_mean(merged, values + gap_columns)
    common.write_tsv(new, "3_raw_normalized_summary.tsv")
    old_geo = pd.read_csv(OLD / "steering/normalization_similarity/geometry_per_run.tsv", sep="\t")
    old_geo["raw_contrast_over_mean_item_norm"] = np.nan
    old = old_geo.groupby("dataset")[values].mean()
    old_same = pd.read_csv(OLD / "steering/normalization_similarity/same_parameter_summary.tsv", sep="\t")
    for row in old_same.itertuples():
        column = f"gap_{row.family}_{'pos' if row.control_sign > 0 else 'neg'}"
        old.loc[row.dataset, column] = row.loss_gap_pp_mean
    columns = values + gap_columns
    rows = [[OLD_ROWS[d], *[fmt(old.loc[d, c], 3) for c in columns]] for d in OLD_ROWS]
    markdown(
        "3. Raw and normalized variants: geometry and nDCG loss difference at equal parameter",
        ["Checkpoint", "cosine v, v̂", "absolute cosine b2", "max plane angle (°)", "‖v‖",
         "‖v‖ / mean norm", "‖μ̂_H − μ̂_T‖", "Δ loss additive (pp)",
         "Δ loss angular θ<0 (pp)", "Δ loss angular θ>0 (pp)"],
        rows + new_rows(new, columns),
    )


# --------------------------------------------------------------------------
# 4-5. Centroid groups


def old_same_parameter(path, suffixes) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t")
    frame = frame[frame["method"].isin(["additive_normalized", "angular_normalized"])]
    reference, *others = suffixes
    rows = []
    for other in others:
        part = frame.dropna(subset=[f"ndcg_loss_pct_{other}"])
        part = part.assign(
            centroids=other,
            loss_difference_pp=part[f"ndcg_loss_pct_{other}"] - part[f"ndcg_loss_pct_{reference}"],
            gain_difference_pp=part[f"aplt_gain_pct_{other}"] - part[f"aplt_gain_pct_{reference}"],
        )
        rows.append(part)
    frame = pd.concat(rows)
    frame["method"] = frame["method"].str.replace("_normalized", "")
    return (
        frame.groupby(["dataset", "method", "centroids", "control_value"])[
            ["loss_difference_pp", "gain_difference_pp"]
        ].mean().reset_index()
    )


def metric_columns(frame, centroids, key_dataset="group"):
    """Loss and gain differences at alpha 0.4 and theta -30/30 as named columns."""
    out = {}
    for method, strength, name in (("additive", 0.4, "a04"), ("angular", -30.0, "tm30"),
                                   ("angular", 30.0, "t30")):
        part = frame[(frame["method"] == method) & (frame["alpha"] == strength)
                     & (frame["centroids"] == centroids)]
        for _, row in part.iterrows():
            key = tuple(row[k] for k in key_dataset)
            out.setdefault(key, {})[f"dloss_{name}"] = row["loss_difference_pp"]
            out[key][f"dgain_{name}"] = row["gain_difference_pp"]
    return out


METRIC_HEADER = ["Δ loss α=0.4", "Δ APLT α=0.4", "Δ loss θ=−30°", "Δ APLT θ=−30°",
                 "Δ loss θ=30°", "Δ APLT θ=30°"]
METRIC_KEYS = ["dloss_a04", "dgain_a04", "dloss_tm30", "dgain_tm30", "dloss_t30", "dgain_t30"]


def centroid_tables() -> None:
    variants = common.read_tsv("45_centroid_variants_seed_mean.tsv")
    group_geo = common.read_tsv("4_group_definition_per_checkpoint.tsv")
    geo_values = ["raw_direction_angle_deg", "normalized_direction_angle_deg",
                  "raw_vector_norm_ratio_extreme_over_current",
                  "normalized_contrast_norm_ratio_extreme_over_current",
                  "angular_normalized_principal_angle_max_deg",
                  "extreme_head_interaction_share_pct", "extreme_tail_interaction_share_pct"]
    new = case_mean(group_geo, geo_values)
    metrics = metric_columns(variants, "extreme_10", ("group", "model"))
    for key in METRIC_KEYS:
        new[key] = [metrics.get((r.group, r.model), {}).get(key, np.nan) for r in new.itertuples()]
    common.write_tsv(new, "4_group_definition_summary.tsv")
    old_geo = pd.read_csv(OLD / "steering/direction_group_ablation/geometry.tsv", sep="\t")
    old = old_geo.groupby("dataset")[geo_values[:5]].mean()
    old_stats = pd.read_csv(OLD / "steering/direction_group_ablation/group_stats.tsv", sep="\t")
    old_stats = old_stats[old_stats["strategy"] == "extreme_10"].groupby("dataset").mean(numeric_only=True)
    old["extreme_head_interaction_share_pct"] = old_stats["estimation_head_interaction_share_pct"]
    old["extreme_tail_interaction_share_pct"] = old_stats["estimation_tail_interaction_share_pct"]
    old_metrics = old_same_parameter(
        OLD / "steering/direction_group_ablation/same_parameter_differences.tsv",
        ["cumulative_80", "extreme_10"],
    ).rename(columns={"control_value": "alpha"})
    om = metric_columns(old_metrics, "extreme_10", ("dataset",))
    for key in METRIC_KEYS:
        old[key] = [om.get((d,), {}).get(key, np.nan) for d in old.index]
    columns = geo_values + METRIC_KEYS
    rows = [[OLD_ROWS[d], *[fmt(old.loc[d, c], 2) for c in columns]] for d in OLD_ROWS]
    markdown(
        "4. Centroids from the extreme 10% against the cumulative 80% partition",
        ["Checkpoint", "raw angle (°)", "norm. angle (°)", "raw ‖v‖ ratio",
         "norm. contrast ratio", "max norm. plane angle (°)", "% interactions top 10%",
         "% interactions bottom 10%", *METRIC_HEADER],
        rows + new_rows(new, columns, 2),
    )
    threshold_tables(variants)


def threshold_tables(variants) -> None:
    geo = common.read_tsv("5_min_interactions_per_checkpoint.tsv")
    geo = geo[geo["min_interactions"] > 0]
    values = ["raw_vector_norm_ratio_to_0", "raw_direction_angle_to_0_deg",
              "normalized_direction_angle_to_0_deg",
              "angular_normalized_principal_angle_max_deg_to_0", "tail_kept_pct",
              "tail_interactions_pct"]
    new = case_mean(geo, values, extra=["min_interactions"])
    old_geo = pd.read_csv(OLD / "steering/min_interaction_ablation/geometry.tsv", sep="\t")
    old_geo = old_geo[old_geo["min_interactions"] > 0]
    old = old_geo.groupby(["dataset", "min_interactions"])[values[:4]].mean()
    old_stats = pd.read_csv(OLD / "steering/min_interaction_ablation/group_stats.tsv", sep="\t")
    old_metrics = old_same_parameter(
        OLD / "steering/min_interaction_ablation/same_parameter_differences.tsv",
        ["min_0", "min_5", "min_10", "min_20"],
    ).rename(columns={"control_value": "alpha"})
    tables = []
    for threshold in (5, 10, 20):
        name = f"min_{threshold}"
        part = new[new["min_interactions"] == threshold].copy()
        metrics = metric_columns(variants, name, ("group", "model"))
        for key in METRIC_KEYS:
            part[key] = [metrics.get((r.group, r.model), {}).get(key, np.nan) for r in part.itertuples()]
        part = common.case_order(part)
        tables.append(part)
        om = metric_columns(old_metrics, name, ("dataset",))
        rows = []
        for dataset in OLD_ROWS:
            if (dataset, threshold) not in old.index:
                continue
            stats = old_stats[(old_stats["dataset"] == dataset)
                              & (old_stats["min_interactions"] == threshold)].mean(numeric_only=True)
            kept = stats.get("tail_retained_pct", np.nan)
            share = stats.get("tail_interaction_share_pct", np.nan)
            cells = [*old.loc[(dataset, threshold)].tolist(), kept, share,
                     *[om.get((dataset,), {}).get(k, np.nan) for k in METRIC_KEYS]]
            rows.append([OLD_ROWS[dataset], *[fmt(v, 2) for v in cells]])
        markdown(
            f"5. Centroids with at least {threshold} train interactions against no threshold",
            ["Checkpoint", "raw ‖v‖ ratio", "raw angle (°)", "norm. angle (°)",
             "max norm. plane angle (°)", "% LT items kept", "% interactions of the kept LT",
             *METRIC_HEADER],
            rows + new_rows(part, values + METRIC_KEYS, 2),
        )
    common.write_tsv(pd.concat(tables, ignore_index=True), "5_min_interactions_summary.tsv")


# --------------------------------------------------------------------------
# 6. PCA and 7. covariance


def pca_table() -> None:
    values = ["pc1_explained", "pc1_abs_spearman_log_popularity", "pc2_abs_spearman_log_popularity",
              "pc1_head_tail_auc"]
    new = case_mean(common.read_tsv("6_pca_per_checkpoint.tsv"), values)
    common.write_tsv(new, "6_pca_summary.tsv")
    markdown(
        "6. First principal component of the items and popularity",
        ["Checkpoint", "PC1 variance", "absolute Spearman PC1", "absolute Spearman PC2", "AUC PC1 SH against LT"],
        new_rows(new, values),
    )


def covariance_table() -> None:
    values = ["axis_decoder_angle_deg", "item_coordinate_pearson", "axis_popularity_pearson",
              "decoder_popularity_pearson", "sigma_condition", "c_dot_w", "cosine_b_c",
              "identity_error_w", "identity_error_b"]
    frame = common.read_tsv("7_covariance_per_checkpoint.tsv")
    if not frame["valid"].all():
        raise ValueError("Degenerate covariance geometry in some checkpoint")
    new = case_mean(frame, values)
    common.write_tsv(new, "7_covariance_summary.tsv")
    old_runs = {
        "old: ML100K MF-BPR random (seeds 42 and 123)": [
            "covariance_aware_attenuation/runs/movielens_100k_seed_42",
            "covariance_aware_attenuation/runs/movielens_100k_seed_123"],
        "old: ML1M MF-BPR random (seed 42)": ["covariance_aware_attenuation/runs/movielens_1m_seed_42"],
        "old: ML1M MF-BPR temporal (seed 42)": [
            "covariance_aware_attenuation_temporal_1m/runs/movielens_1m_temporal_seed_42"],
        "old: Amazon MF-BPR temporal (seed 42)": [
            "covariance_aware_attenuation_amazon_video_games/runs/amazon_video_games_2014_5core_temporal_seed_42"],
    }
    rows = []
    for name, paths in old_runs.items():
        found = []
        for path in paths:
            found.append(find_keys(json.loads((OLD / "steering" / path / "metadata.json").read_text())))
        cells = [np.mean([f.get(v, np.nan) for f in found]) for v in values]
        rows.append([name, *[fmt(c, 3) for c in cells]])
    new_cells = [
        [label(r.group, r.model), *[fmt(getattr(r, v), 3) if not v.startswith("identity")
                                    else f"{getattr(r, v):.1e}" for v in values]]
        for r in new.itertuples()
    ]
    markdown(
        "7. Covariance-aware attenuation: direction w against b and conditions of the method",
        ["Checkpoint", "angle w, b (°)", "Pearson x_i^T b, x_i^T w", "Pearson x_i^T b, y",
         "Pearson x_i^T w, y", "condition number Σ", "c^T w", "cosine b, c",
         "identity error (w)", "identity error (b)"],
        rows + new_cells,
    )


def find_keys(value, out=None) -> dict:
    out = {} if out is None else out
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, (int, float)) and key not in out:
                out[key] = float(item)
            else:
                find_keys(item, out)
    return out


# --------------------------------------------------------------------------
# 8. Direction controls


def old_controls() -> pd.DataFrame:
    base = OLD / "steering/posthoc_discovery/direction_ablation_tradeoffs/reversed_global_history/additional_temporal"
    mean = pd.read_csv(base / "mean_curve_points.tsv", sep="\t")
    frames = [mean[["dataset", "method", "alpha", "ndcg_binary_loss_pct", "aplt_gain_pct"]]]
    gray = []
    for run, dataset in (("movielens_1m_seed42", "movielens_1m"), ("movielens_1m_seed123", "movielens_1m"),
                         ("amazon_video_games_2014_5core_seed42", "amazon_video_games_2014_5core")):
        frame = pd.read_csv(base / "runs" / run / "gray_direction_comparison.tsv", sep="\t")
        frame = frame[frame["method"] == "profile_global_history"].assign(dataset=dataset)
        gray.append(frame[["dataset", "method", "alpha", "ndcg_binary_loss_pct", "aplt_gain_pct"]])
    gray = pd.concat(gray).groupby(["dataset", "method", "alpha"]).mean().reset_index()
    frame = pd.concat([*frames, gray], ignore_index=True)
    frame["variant"] = frame["method"].map(CONTROL_NAMES)
    return frame.rename(columns={"ndcg_binary_loss_pct": "loss", "aplt_gain_pct": "gain"})


def controls_tables() -> None:
    summary = common.read_tsv("8_direction_controls_summary.tsv")
    curves = common.read_tsv("8_direction_controls_seed_mean_curves.tsv")
    old = old_controls()
    old_rows = {
        "movielens_1m": "old: ML1M MF-BPR temporal, test (seeds 42 and 123)",
        "amazon_video_games_2014_5core": "old: Amazon MF-BPR temporal, test (seed 42)",
    }
    variants = list(CONTROL_LABELS)
    rows = []
    for dataset, name in old_rows.items():
        part = old[(old["dataset"] == dataset) & (old["alpha"] == 0.05)].set_index("variant")
        rows.append([name, *[f"{-part.loc[v, 'loss']:+.2f} / {part.loc[v, 'gain']:+.1f}" for v in variants]])
    for group, model in summary[["group", "model"]].drop_duplicates().itertuples(index=False):
        part = summary[(summary["group"] == group) & (summary["model"] == model)].set_index("variant")
        rows.append([label(group, model),
                     *[f"{-part.loc[v, 'loss_at_0.05']:+.2f} / {part.loc[v, 'gain_at_0.05']:+.1f}" for v in variants]])
    markdown(
        "8a. Direction controls at α = 0.05: % change of nDCG@10 / of APLT@10",
        ["Checkpoint", *[CONTROL_LABELS[v] for v in variants]],
        rows,
    )
    rows = []
    for dataset, name in old_rows.items():
        cells = []
        for v in variants:
            part = old[(old["dataset"] == dataset) & (old["variant"] == v)].copy()
            reading = common.budget_scores(part)
            cells.append(f"{reading['V0']:.1f} ({reading['joint_points']})")
        rows.append([name, *cells])
    for group, model in summary[["group", "model"]].drop_duplicates().itertuples(index=False):
        part = summary[(summary["group"] == group) & (summary["model"] == model)].set_index("variant")
        rows.append([label(group, model),
                     *[f"{part.loc[v, 'V0']:.1f} ({int(part.loc[v, 'joint_points'])})" for v in variants]])
    markdown(
        "8b. Direction controls: largest % APLT@10 gain without nDCG@10 loss "
        "(in brackets the values of α > 0 with a joint gain)",
        ["Checkpoint", *[CONTROL_LABELS[v] for v in variants]],
        rows,
    )
    rows = []
    for dataset, name in old_rows.items():
        cells = []
        for v in variants:
            part = old[(old["dataset"] == dataset) & (old["variant"] == v)].copy()
            cells.append(f"{common.budget_scores(part)['V5']:.1f}")
        rows.append([name, *cells])
    for group, model in summary[["group", "model"]].drop_duplicates().itertuples(index=False):
        part = summary[(summary["group"] == group) & (summary["model"] == model)].set_index("variant")
        rows.append([label(group, model), *[f"{part.loc[v, 'V5']:.1f}" for v in variants]])
    markdown(
        "8c. Direction controls: largest % APLT@10 gain with nDCG@10 loss "
        "of at most 5%",
        ["Checkpoint", *[CONTROL_LABELS[v] for v in variants]],
        rows,
    )
    plot_controls(curves)


def plot_controls(curves, max_loss=10.0) -> None:
    figure, axes = plt.subplots(
        len(common.GROUPS), len(common.MODELS), figsize=(18, 12), constrained_layout=True
    )
    for row, group in enumerate(common.GROUPS):
        for column, model in enumerate(common.MODELS):
            axis = axes[row, column]
            case = curves[(curves["group"] == group) & (curves["model"] == model)]
            for index, (variant, name) in enumerate(CONTROL_LABELS.items()):
                part = case[(case["variant"] == variant) & (case["loss"] <= max_loss)].sort_values("alpha")
                axis.plot(part["loss"], part["gain"], color=common.PALETTE[index],
                          linewidth=2.2 if variant == "residual" else 1.4, label=name)
            axis.axvline(0, color="#6b7280", linewidth=0.8, linestyle=":")
            axis.axhline(0, color="#6b7280", linewidth=0.8, linestyle=":")
            axis.set_xlim(right=max_loss)
            axis.set_title(label(group, model))
            axis.grid(alpha=0.3)
            if row == len(common.GROUPS) - 1:
                axis.set_xlabel("validation nDCG@10 loss vs baseline (%)")
            if column == 0:
                axis.set_ylabel("validation APLT@10 gain vs baseline (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=7)
    figure.suptitle("Direction controls of the residual: seed-averaged validation curves")
    figure.savefig(common.FIGURES / "8_direction_controls.png", dpi=130)
    plt.close(figure)


def main() -> None:
    common.FIGURES.mkdir(parents=True, exist_ok=True)
    direction_popularity()
    norm_popularity()
    raw_normalized()
    centroid_tables()
    pca_table()
    covariance_table()
    controls_tables()
    (common.OUT / "comparison_tables.md").write_text("\n".join(TABLES))
    print(f"wrote {len(TABLES)} tables")


if __name__ == "__main__":
    main()
