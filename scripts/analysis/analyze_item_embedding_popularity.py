#!/usr/bin/env python3
"""Measure how item popularity is encoded in BPR item embeddings.

The analysis separates the raw embedding into an angular channel (unit-normalized
embedding) and a radial channel (embedding norm). Independent ridge regressions
predict log training interaction counts from each representation using repeated
out-of-sample item splits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]

from scripts.steering.item_steering_mvp import load_split  # noqa: E402
from scripts.common.thesis_recsys_common import (
    RANDOM_HOLDOUT_RUNS,
    cleanup_static_figures,
    run_paths,
)  # noqa: E402

OUT_DIR = ROOT / "experiments/analysis/item_embedding_popularity"
N_REPEATS = 30
TEST_RATIO = 0.20
INNER_FOLDS = 5
RIDGE_ALPHAS = np.array([0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0])
EPS = 1e-12

CHANNEL_LABELS = {
    "raw_embedding": "raw embedding",
    "angular_unit_embedding": "normalized embedding",
    "radial_log_norm": "log norm",
    "radial_norm": "radial: norm",
    "radial_log_norm_polynomial": "radial: log-norm polynomial",
    "shuffled_angular_control": "shuffled angular control",
}


@dataclass
class RidgeModel:
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: float
    weights: np.ndarray

    def predict(self, values: np.ndarray) -> np.ndarray:
        standardized = (values - self.x_mean) / self.x_scale
        return self.y_mean + standardized @ self.weights


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> RidgeModel:
    x_mean = x.mean(axis=0)
    x_scale = x.std(axis=0)
    x_scale[x_scale < EPS] = 1.0
    standardized = (x - x_mean) / x_scale
    y_mean = float(y.mean())
    centered_y = y - y_mean
    gram = standardized.T @ standardized
    penalty = alpha * np.eye(gram.shape[0], dtype=np.float64)
    weights = np.linalg.pinv(gram + penalty) @ standardized.T @ centered_y
    return RidgeModel(x_mean=x_mean, x_scale=x_scale, y_mean=y_mean, weights=weights)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = y_true - y_pred
    denominator = float(np.square(y_true - y_true.mean()).sum())
    r2 = (
        1.0 - float(np.square(residual).sum()) / denominator
        if denominator > EPS
        else float("nan")
    )
    mae = float(np.abs(residual).mean())
    pearson = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > EPS else 0.0
    return {"r2": r2, "mae": mae, "prediction_pearson": pearson}


def adjusted_r2(r2: float, n_observations: int, n_predictors: int) -> float:
    denominator = n_observations - n_predictors - 1
    if denominator <= 0:
        return float("nan")
    return 1.0 - (1.0 - r2) * (n_observations - 1) / denominator


def choose_alpha(x: np.ndarray, y: np.ndarray, seed: int) -> float:
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y)), INNER_FOLDS)
    scores: list[tuple[float, float]] = []
    all_indices = np.arange(len(y))
    for alpha in RIDGE_ALPHAS:
        fold_scores = []
        for validation in folds:
            training = np.setdiff1d(all_indices, validation, assume_unique=True)
            model = fit_ridge(x[training], y[training], float(alpha))
            fold_scores.append(
                regression_metrics(y[validation], model.predict(x[validation]))["r2"]
            )
        scores.append((float(np.mean(fold_scores)), float(alpha)))
    return max(scores, key=lambda value: (value[0], -value[1]))[1]


def polynomial_features(values: np.ndarray, degree: int) -> np.ndarray:
    return np.concatenate([values**power for power in range(1, degree + 1)], axis=1)


def choose_polynomial_degree_alpha(
    values: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> tuple[int, float]:
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(y)), INNER_FOLDS)
    all_indices = np.arange(len(y))
    candidates: list[tuple[float, int, float]] = []
    for degree in range(1, 6):
        features = polynomial_features(values, degree)
        for alpha in RIDGE_ALPHAS:
            fold_scores = []
            for validation in folds:
                training = np.setdiff1d(all_indices, validation, assume_unique=True)
                model = fit_ridge(features[training], y[training], float(alpha))
                fold_scores.append(
                    regression_metrics(
                        y[validation], model.predict(features[validation])
                    )["r2"]
                )
            candidates.append((float(np.mean(fold_scores)), degree, float(alpha)))
    _, degree, alpha = max(
        candidates, key=lambda value: (value[0], -value[1], -value[2])
    )
    return degree, alpha


def evaluate_channel(
    x: np.ndarray,
    y: np.ndarray,
    run_seed: int,
    channel: str,
    shuffled_target: bool = False,
) -> tuple[list[dict[str, float | int | str]], dict[str, np.ndarray]]:
    rows: list[dict[str, float | int | str]] = []
    diagnostic: dict[str, np.ndarray] = {}
    for repeat in range(N_REPEATS):
        split_seed = 10_000 + repeat
        rng = np.random.default_rng(split_seed)
        indices = rng.permutation(len(y))
        n_test = max(1, int(round(TEST_RATIO * len(indices))))
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        train_y = y[train_indices].copy()
        if shuffled_target:
            train_y = np.random.default_rng(run_seed * 1000 + repeat).permutation(
                train_y
            )
        alpha = choose_alpha(x[train_indices], train_y, run_seed * 1000 + repeat)
        model = fit_ridge(x[train_indices], train_y, alpha)
        predictions = model.predict(x[test_indices])
        metrics = regression_metrics(y[test_indices], predictions)
        metrics["adjusted_r2"] = adjusted_r2(
            metrics["r2"], len(test_indices), x.shape[1]
        )
        rows.append(
            {
                "channel": channel,
                "repeat": repeat,
                "split_seed": split_seed,
                "ridge_alpha": alpha,
                **metrics,
            }
        )
        if repeat == 0:
            diagnostic = {
                "item_indices": test_indices,
                "actual": y[test_indices],
                "predicted": predictions,
            }
    return rows, diagnostic


def evaluate_radial_polynomial(
    log_norm: np.ndarray,
    y: np.ndarray,
    run_seed: int,
) -> tuple[list[dict[str, float | int | str]], dict[str, np.ndarray]]:
    rows: list[dict[str, float | int | str]] = []
    diagnostic: dict[str, np.ndarray] = {}
    for repeat in range(N_REPEATS):
        split_seed = 10_000 + repeat
        indices = np.random.default_rng(split_seed).permutation(len(y))
        n_test = max(1, int(round(TEST_RATIO * len(indices))))
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]
        degree, alpha = choose_polynomial_degree_alpha(
            log_norm[train_indices], y[train_indices], run_seed * 1000 + repeat
        )
        train_features = polynomial_features(log_norm[train_indices], degree)
        test_features = polynomial_features(log_norm[test_indices], degree)
        model = fit_ridge(train_features, y[train_indices], alpha)
        predictions = model.predict(test_features)
        metrics = regression_metrics(y[test_indices], predictions)
        metrics["adjusted_r2"] = adjusted_r2(metrics["r2"], len(test_indices), degree)
        rows.append(
            {
                "channel": "radial_log_norm_polynomial",
                "repeat": repeat,
                "split_seed": split_seed,
                "ridge_alpha": alpha,
                "polynomial_degree": degree,
                **metrics,
            }
        )
        if repeat == 0:
            diagnostic = {
                "item_indices": test_indices,
                "actual": y[test_indices],
                "predicted": predictions,
            }
    return rows, diagnostic


def prepare_run(
    run: dict[str, object],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    checkpoint_path, train_path, test_path = run_paths(run)
    train, _, _, raw_items = load_split(train_path, test_path)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    item_embeddings = (
        state["item_embedding.weight"][:-1].float().numpy().astype(np.float64)
    )
    if len(raw_items) != len(item_embeddings):
        raise ValueError(f"Item mapping mismatch for {run['run_id']}")

    counts_by_index = (
        train.groupby("iidx")
        .size()
        .reindex(range(len(raw_items)), fill_value=0)
        .to_numpy(dtype=np.float64)
    )
    observed = counts_by_index > 0
    embeddings = item_embeddings[observed]
    counts = counts_by_index[observed]
    norms = np.linalg.norm(embeddings, axis=1)
    unit_embeddings = embeddings / np.maximum(norms[:, None], EPS)
    target = np.log(counts)
    features = {
        "raw_embedding": embeddings,
        "angular_unit_embedding": unit_embeddings,
        "radial_log_norm": np.log(np.maximum(norms, EPS))[:, None],
        "radial_norm": norms[:, None],
    }
    items = pd.DataFrame(
        {
            "run_id": run["run_id"],
            "dataset": run["dataset"],
            "seed": run["seed"],
            "item_id": np.asarray(raw_items)[observed],
            "interaction_count_train": counts.astype(int),
            "log_interaction_count_train": target,
            "embedding_norm": norms,
            "log_embedding_norm": np.log(np.maximum(norms, EPS)),
        }
    )
    return items, features, target, embeddings


def summarize(repeats: pd.DataFrame) -> pd.DataFrame:
    return (
        repeats.groupby(["dataset", "run_id", "seed", "channel"], as_index=False)
        .agg(
            n_repeats=("repeat", "size"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            prediction_pearson_mean=("prediction_pearson", "mean"),
            prediction_pearson_std=("prediction_pearson", "std"),
            adjusted_r2_mean=("adjusted_r2", "mean"),
            adjusted_r2_std=("adjusted_r2", "std"),
            median_ridge_alpha=("ridge_alpha", "median"),
            median_polynomial_degree=("polynomial_degree", "median"),
        )
        .sort_values(["dataset", "seed", "channel"])
    )


def plot_r2(
    summary: pd.DataFrame,
    figures: Path,
    metric: str = "r2",
    output_name: str = "popularity_channel_r2.png",
    metric_label: str = "R^2",
) -> Path:
    plotted_channels = ["raw_embedding", "angular_unit_embedding", "radial_log_norm"]
    runs = list(summary["run_id"].drop_duplicates())
    colors = ["#334155", "#2563eb", "#ea580c"]
    x = np.arange(len(runs), dtype=float)
    width = 0.22
    fig, ax = plt.subplots(figsize=(14, 7.5))
    for channel_index, (channel, color) in enumerate(zip(plotted_channels, colors)):
        subset = (
            summary[summary["channel"] == channel].set_index("run_id").reindex(runs)
        )
        positions = x + (channel_index - 1.0) * width
        ax.bar(
            positions,
            subset[f"{metric}_mean"],
            width,
            yerr=subset[f"{metric}_std"],
            capsize=4,
            label=CHANNEL_LABELS[channel],
            color=color,
            alpha=0.92,
        )
    ax.axhline(0.0, color="#0f172a", linewidth=1.2)
    ax.set_xticks(
        x,
        [run.replace("movielens_", "ML-").replace("_seed_", "\nseed ") for run in runs],
    )
    ax.set_ylabel(f"Test {metric_label} on log interaction count")
    fig.suptitle(
        "Popularity signal in BPR item embeddings",
        fontsize=18,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.945,
        "Mean and standard deviation over 30 repeated 80/20 item splits; ridge penalty selected on training items.",
        ha="center",
        va="center",
        color="#64748b",
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        frameon=True,
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    path = figures / output_name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_ml1m_diagnostics(
    items: pd.DataFrame,
    diagnostics: dict[str, dict[str, np.ndarray]],
    figures: Path,
) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.8))
    ax = axes[0]
    ax.scatter(
        items["log_embedding_norm"],
        items["log_interaction_count_train"],
        s=12,
        alpha=0.28,
        color="#ea580c",
    )
    slope, intercept = np.polyfit(
        items["log_embedding_norm"], items["log_interaction_count_train"], 1
    )
    xx = np.linspace(
        items["log_embedding_norm"].min(), items["log_embedding_norm"].max(), 200
    )
    ax.plot(xx, slope * xx + intercept, color="#9a3412", linewidth=2)
    corr = (
        items[["log_embedding_norm", "log_interaction_count_train"]].corr().iloc[0, 1]
    )
    ax.set_title(f"Radial association (Pearson r={corr:.3f})", fontweight="bold")
    ax.set_xlabel("log item-embedding norm")
    ax.set_ylabel("log train interaction count")

    for ax, channel, title, color in [
        (axes[1], "radial_log_norm", "Radial test predictions", "#ea580c"),
        (
            axes[2],
            "radial_log_norm_polynomial",
            "Nonlinear radial predictions",
            "#f59e0b",
        ),
        (axes[3], "angular_unit_embedding", "Angular test predictions", "#2563eb"),
    ]:
        actual = diagnostics[channel]["actual"]
        predicted = diagnostics[channel]["predicted"]
        ax.scatter(actual, predicted, s=16, alpha=0.35, color=color)
        low = min(actual.min(), predicted.min())
        high = max(actual.max(), predicted.max())
        ax.plot(
            [low, high], [low, high], linestyle="--", color="#475569", linewidth=1.5
        )
        r2 = regression_metrics(actual, predicted)["r2"]
        ax.set_title(f"{title} ($R^2$={r2:.3f})", fontweight="bold")
        ax.set_xlabel("actual log train interaction count")
        ax.set_ylabel("predicted")
    fig.suptitle(
        "MovieLens 1M seed 42 - radial and angular popularity signal",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )
    for ax in axes:
        ax.grid(alpha=0.24)
    fig.tight_layout()
    path = figures / "movielens_1m_channel_diagnostics.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figures = cleanup_static_figures(OUT_DIR)
    repeat_rows: list[dict[str, object]] = []
    item_frames: list[pd.DataFrame] = []
    correlation_rows: list[dict[str, object]] = []
    ml1m_diagnostics: dict[str, dict[str, np.ndarray]] = {}
    ml1m_items: pd.DataFrame | None = None

    for run in RANDOM_HOLDOUT_RUNS:
        items, features, target, _ = prepare_run(run)
        item_frames.append(items)
        correlation_rows.append(
            {
                "dataset": run["dataset"],
                "run_id": run["run_id"],
                "seed": run["seed"],
                "n_items": len(items),
                "pearson_norm_log_popularity": items[
                    ["embedding_norm", "log_interaction_count_train"]
                ]
                .corr()
                .iloc[0, 1],
                "pearson_log_norm_log_popularity": items[
                    ["log_embedding_norm", "log_interaction_count_train"]
                ]
                .corr()
                .iloc[0, 1],
                "spearman_norm_popularity": items[
                    ["embedding_norm", "interaction_count_train"]
                ]
                .corr(method="spearman")
                .iloc[0, 1],
            }
        )
        for channel, values in features.items():
            rows, diagnostic = evaluate_channel(
                values, target, int(run["seed"]), channel
            )
            for row in rows:
                repeat_rows.append(
                    {
                        "dataset": run["dataset"],
                        "run_id": run["run_id"],
                        "seed": run["seed"],
                        **row,
                    }
                )
            if run["run_id"] == "movielens_1m_seed_42":
                ml1m_diagnostics[channel] = diagnostic

        polynomial_rows, polynomial_diagnostic = evaluate_radial_polynomial(
            features["radial_log_norm"], target, int(run["seed"])
        )
        for row in polynomial_rows:
            repeat_rows.append(
                {
                    "dataset": run["dataset"],
                    "run_id": run["run_id"],
                    "seed": run["seed"],
                    **row,
                }
            )
        if run["run_id"] == "movielens_1m_seed_42":
            ml1m_diagnostics["radial_log_norm_polynomial"] = polynomial_diagnostic

        shuffled_rows, _ = evaluate_channel(
            features["angular_unit_embedding"],
            target,
            int(run["seed"]),
            "shuffled_angular_control",
            shuffled_target=True,
        )
        for row in shuffled_rows:
            repeat_rows.append(
                {
                    "dataset": run["dataset"],
                    "run_id": run["run_id"],
                    "seed": run["seed"],
                    **row,
                }
            )
        if run["run_id"] == "movielens_1m_seed_42":
            ml1m_items = items

    repeats = pd.DataFrame(repeat_rows)
    summary = summarize(repeats)
    correlations = pd.DataFrame(correlation_rows)
    items_all = pd.concat(item_frames, ignore_index=True)
    repeats.to_csv(OUT_DIR / "regression_repeats.tsv", sep="\t", index=False)
    summary.to_csv(OUT_DIR / "regression_summary.tsv", sep="\t", index=False)
    correlations.to_csv(OUT_DIR / "norm_correlations.tsv", sep="\t", index=False)
    items_all.to_csv(OUT_DIR / "item_features.tsv", sep="\t", index=False)
    plot_r2(summary, figures)
    plot_r2(
        summary,
        figures,
        metric="adjusted_r2",
        output_name="popularity_channel_adjusted_r2.png",
        metric_label="adjusted $R^2$",
    )
    if ml1m_items is None:
        raise RuntimeError("MovieLens 1M diagnostics were not prepared")
    plot_ml1m_diagnostics(ml1m_items, ml1m_diagnostics, figures)

    metadata = {
        "purpose": "Test whether BPR item popularity is encoded in radial and/or angular embedding channels.",
        "target": "natural logarithm of the number of train interactions per item; only train-observed items are included",
        "reported_metrics": "test R2, classical adjusted test R2 using nominal predictor count, MAE, prediction Pearson correlation",
        "channels": {
            "raw_embedding": "full learned item embedding",
            "angular_unit_embedding": "row-normalized learned item embedding",
            "radial_log_norm": "log item-embedding norm as one scalar feature",
            "radial_norm": "item-embedding norm as one scalar feature",
            "radial_log_norm_polynomial": "polynomial basis of log norm, with degree 1-5 selected using training items only",
            "shuffled_angular_control": "normalized embedding with permuted training targets",
        },
        "evaluation": {
            "item_test_ratio": TEST_RATIO,
            "repeats": N_REPEATS,
            "inner_folds": INNER_FOLDS,
            "ridge_alphas": RIDGE_ALPHAS.tolist(),
            "split_scope": "items, not user interactions",
            "leakage_control": "popularity target uses training interactions only; ridge alpha is selected without test items",
            "adjusted_r2": "1 - (1 - R2) * (n - 1) / (n - p - 1), with p=64 for raw/normalized and p equal to polynomial degree for the radial polynomial probe",
        },
        "runs": RANDOM_HOLDOUT_RUNS,
    }
    (OUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print("\nNorm correlations\n", correlations.to_string(index=False))


if __name__ == "__main__":
    main()
