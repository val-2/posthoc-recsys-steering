#!/usr/bin/env python3
"""Run normalization-control steering experiments for the thesis.

Why this script exists:
- it isolates whether additive vs angular differences are due to the transform
  itself or to normalization choices;
- this runner reuses existing BPR checkpoints/splits and performs only post-hoc
  inference-time steering;
- static plots are generated with matplotlib/seaborn;
- exploratory browser plots are generated with Plotly.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
from scripts.plots import plot_steering_comparison as base_plots  # noqa: E402
from scripts.common.thesis_recsys_common import (  # noqa: E402
    GroupKey,
    RANDOM_HOLDOUT_RUNS,
    ROOT,
    X_AXIS_TICKS,
    X_AXIS_VIEW,
    cleanup_interactive_figures,
    cleanup_static_figures,
    remove_legacy_dashboards,
    run_paths,
    visible_y_limits,
)

OUT_DIR = ROOT / "experiments/steering/normalization_controls"
MMR_SUMMARY = ROOT / "experiments/steering/mmr_baseline/aggregate_summary.tsv"
XQUAD_SUMMARY = ROOT / "experiments/steering/xquad_baseline/aggregate_summary.tsv"

ALPHAS = [
    -1.00,
    -0.80,
    -0.60,
    -0.50,
    -0.40,
    -0.35,
    -0.30,
    -0.25,
    -0.20,
    -0.15,
    -0.10,
    -0.05,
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
]
DEGREES = [
    -180,
    -150,
    -120,
    -90,
    -60,
    -45,
    -30,
    -20,
    -15,
    -10,
    -5,
    0,
    5,
    10,
    15,
    20,
    30,
    45,
    60,
    90,
    120,
    150,
    180,
]

RUNS = RANDOM_HOLDOUT_RUNS

METRICS = [
    "nDCG",
    "Recall",
    "APLT",
    "ARP",
    "ItemCoverage",
    "ShannonEntropy",
    "Gini",
    "PopREO",
    "ndcg_loss_pct",
    "aplt_gain_pct",
    "arp_reduction_pct",
    "coverage_gain_pct",
    "gini_reduction_pct",
    "popreo_reduction_pct",
    "steering_vector_norm",
    "raw_normalized_steering_vector_cosine",
]

PLOT_METRICS = [
    ("aplt_gain_pct_mean", "APLT gain (%)", "aplt_gain_pct"),
    ("coverage_gain_pct_mean", "Coverage gain (%)", "coverage_gain_pct"),
    ("arp_reduction_pct_mean", "ARP reduction (%)", "arp_reduction_pct"),
    ("gini_reduction_pct_mean", "Gini reduction (%)", "gini_reduction_pct"),
    ("popreo_reduction_pct_mean", "PopREO reduction (%)", "popreo_reduction_pct"),
]

COLORS = {
    "tail_only_additive": "#0f766e",
    "tail_only_additive_norm_preserve": "#0f766e",
    "tail_only_angular_relative": "#2563eb",
    "tail_only_angular_relative_raw": "#2563eb",
    "MMR": "#f97316",
    "smooth_xquad": "#ec4899",
    "baseline": "#374151",
    "target": "#dc2626",
}
LINESTYLES = {
    "tail_only_additive": "-",
    "tail_only_additive_norm_preserve": "--",
    "tail_only_angular_relative": "-",
    "tail_only_angular_relative_raw": "--",
    "MMR": "-.",
    "smooth_xquad": ":",
}
LABELS = {
    "tail_only_additive": "additive raw",
    "tail_only_additive_norm_preserve": "additive normalized",
    "tail_only_angular_relative": "angular normalized",
    "tail_only_angular_relative_raw": "angular raw",
    "MMR": "MMR reranking",
    "smooth_xquad": "Smooth xQuAD reranking",
}
KEY_CONTROLS = {
    "tail_only_additive": {
        -1.00,
        -0.80,
        -0.60,
        -0.40,
        -0.30,
        -0.20,
        -0.10,
        0.10,
        0.20,
        0.30,
        0.40,
        0.60,
        0.80,
        1.00,
    },
    "tail_only_additive_norm_preserve": {
        -1.00,
        -0.80,
        -0.60,
        -0.40,
        -0.30,
        -0.20,
        -0.10,
        0.10,
        0.20,
        0.30,
        0.40,
        0.60,
        0.80,
        1.00,
    },
    "tail_only_angular_relative": {
        -180.0,
        -120.0,
        -90.0,
        -60.0,
        -45.0,
        -30.0,
        -20.0,
        20.0,
        30.0,
        45.0,
        60.0,
        90.0,
        120.0,
        180.0,
    },
    "tail_only_angular_relative_raw": {
        -180.0,
        -120.0,
        -90.0,
        -60.0,
        -45.0,
        -30.0,
        -20.0,
        20.0,
        30.0,
        45.0,
        60.0,
        90.0,
        120.0,
        180.0,
    },
    "MMR": {0.0, 0.3, 0.5, 0.7, 1.0},
    "smooth_xquad": {0.0, 0.3, 0.5, 0.7, 1.0},
}


def seed_stat_label(n_seeds: int) -> str:
    return f"mean/std over {n_seeds} seeds" if n_seeds > 1 else "single seed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run steering normalization controls.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate per-run steering outputs even if summary.tsv exists.",
    )
    parser.add_argument(
        "--skip-steering",
        action="store_true",
        help="Only aggregate and plot existing per-run outputs.",
    )
    return parser.parse_args()


def run_command(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def run_steering(out_dir: Path, force: bool, skip: bool) -> None:
    for run in RUNS:
        run_out = out_dir / "runs" / str(run["run_id"])
        summary = run_out / "summary.tsv"
        checkpoint, train, test = run_paths(run)
        for path in [checkpoint, train, test]:
            if not path.exists():
                raise FileNotFoundError(path)
        if skip or (summary.exists() and not force):
            print(f"Skipping existing steering output for {run['run_id']}", flush=True)
            continue
        run_out.mkdir(parents=True, exist_ok=True)
        run_command(
            [
                sys.executable,
                "-m",
                "scripts.steering.item_steering_mvp",
                "--checkpoint-path",
                str(checkpoint),
                "--train-path",
                str(train),
                "--test-path",
                str(test),
                "--dataset-name",
                str(run["dataset"]),
                "--run-id",
                str(run["run_id"]),
                "--out-dir",
                str(run_out),
                "--purpose",
                "Normalization-control steering run: additive normalized vs angular raw without retraining.",
                "--transforms",
                "tail_only_additive",
                "tail_only_additive_norm_preserve",
                "--alphas",
                *[str(value) for value in ALPHAS],
                "--angular-transforms",
                "tail_only_angular_relative",
                "tail_only_angular_relative_raw",
                "--degrees",
                *[str(value) for value in DEGREES],
            ]
        )


def method_control(row: pd.Series) -> tuple[str, str, float]:
    transform = str(row.get("transform", ""))
    angular = str(row.get("angular_transform", ""))
    if transform in {"tail_only_additive", "tail_only_additive_norm_preserve"}:
        return transform, "alpha", float(row["alpha"])
    if angular in {"tail_only_angular_relative", "tail_only_angular_relative_raw"}:
        return angular, "degree", float(row["degree"])
    return transform, "unknown", 0.0


def collect_results(out_dir: Path) -> pd.DataFrame:
    frames = []
    for run in RUNS:
        summary_path = out_dir / "runs" / str(run["run_id"]) / "summary.tsv"
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)
        summary = pd.read_csv(summary_path, sep="\t")
        summary["dataset"] = run["dataset"]
        summary["seed"] = run["seed"]
        summary["run_id"] = run["run_id"]
        summary["test_splitting_strategy"] = run["split"]
        summary["test_splitting_ratio"] = run["ratio"]
        method_data = summary.apply(method_control, axis=1, result_type="expand")
        summary["method"] = method_data[0]
        summary["control_type"] = method_data[1]
        summary["control_value"] = method_data[2]
        frames.append(summary)
    results = pd.concat(frames, ignore_index=True, sort=False)

    group_cols = [
        "dataset",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "method",
        "embedding_normalization",
        "control_type",
        "control_value",
    ]
    agg_spec = {
        metric: ["mean", "std"] for metric in METRICS if metric in results.columns
    }
    grouped = results.groupby(group_cols, dropna=False)
    aggregate = grouped.agg(agg_spec)
    aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
    aggregate = aggregate.reset_index()
    seed_counts = grouped["seed"].nunique().reset_index(name="n_seeds")
    aggregate = aggregate.merge(seed_counts, on=group_cols, how="left")

    baseline = aggregate[
        aggregate["method"].eq("tail_only_additive")
        & aggregate["control_value"].eq(0.0)
    ].copy()
    baseline["method"] = "baseline_BPR"
    baseline["embedding_normalization"] = "baseline"
    baseline["control_type"] = "baseline"
    baseline["control_value"] = 0.0
    aggregate_with_baseline = pd.concat(
        [aggregate, baseline], ignore_index=True, sort=False
    )

    results.to_csv(out_dir / "aggregate_results.tsv", sep="\t", index=False)
    aggregate_with_baseline.to_csv(
        out_dir / "aggregate_summary.tsv", sep="\t", index=False
    )
    return aggregate_with_baseline


def load_mmr_reference() -> pd.DataFrame:
    if not MMR_SUMMARY.exists():
        return pd.DataFrame()
    mmr = pd.read_csv(MMR_SUMMARY, sep="\t")
    mmr = mmr[mmr["method"].eq("MMR")].copy()
    if mmr.empty:
        return mmr
    mmr["embedding_normalization"] = "reranking"
    mmr["control_type"] = "lambda"
    mmr["control_value"] = mmr["lambda"].astype(float)
    return mmr


def load_smooth_xquad_reference() -> pd.DataFrame:
    if not XQUAD_SUMMARY.exists():
        return pd.DataFrame()
    xquad = pd.read_csv(XQUAD_SUMMARY, sep="\t")
    xquad = xquad[xquad["method"].eq("smooth_xquad")].copy()
    if xquad.empty:
        return xquad
    xquad["embedding_normalization"] = "reranking"
    xquad["control_type"] = "lambda"
    xquad["control_value"] = xquad["lambda"].astype(float)
    return xquad


def add_reference_methods(aggregate: pd.DataFrame) -> pd.DataFrame:
    references = [
        frame
        for frame in [load_mmr_reference(), load_smooth_xquad_reference()]
        if not frame.empty
    ]
    if not references:
        return aggregate
    reference = pd.concat(references, ignore_index=True, sort=False)
    common_columns = sorted(set(aggregate.columns) | set(reference.columns))
    return pd.concat(
        [
            aggregate.reindex(columns=common_columns),
            reference.reindex(columns=common_columns),
        ],
        ignore_index=True,
        sort=False,
    )


def control_label(method: str, value: float) -> str:
    if method in {"MMR", "smooth_xquad"}:
        return f"lambda={value:.1f}"
    if method.startswith("tail_only_additive"):
        return f"a={value:+.2f}"
    return f"{value:+.0f} deg"


def annotate_key_points(
    ax: plt.Axes, data: pd.DataFrame, method: str, y_col: str
) -> None:
    key_values = KEY_CONTROLS.get(method, set())
    for _, row in data.iterrows():
        control = round(float(row["control_value"]), 2)
        x = float(row["ndcg_loss_pct_mean"])
        y = float(row[y_col])
        if control not in key_values or x < 1.1:
            continue
        if abs(x) < 0.25 and abs(y) < 8:
            continue
        label = control_label(method, control)
        offset_x = 6 if x < 5 else -38
        offset_y = 7 if y >= 0 else -12
        ax.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=(offset_x, offset_y),
            fontsize=8.5,
            color=COLORS[method],
            weight="bold",
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.75,
            },
        )


def draw_method(ax: plt.Axes, group_df: pd.DataFrame, method: str, y_col: str) -> None:
    data = (
        group_df[group_df["method"].eq(method)]
        .dropna(subset=["ndcg_loss_pct_mean", y_col])
        .sort_values("control_value")
    )
    if data.empty:
        return
    is_reranker = method in {"MMR", "smooth_xquad"}
    markersize = 5.2 if is_reranker else 4.8
    linewidth = 2.5 if is_reranker else 2.2
    ax.plot(
        data["ndcg_loss_pct_mean"],
        data[y_col],
        marker="o",
        markersize=markersize,
        linewidth=linewidth,
        color=COLORS[method],
        linestyle=LINESTYLES[method],
        label=LABELS[method],
    )
    annotate_key_points(ax, data, method, y_col)


def configure_axis(ax: plt.Axes, y_label: str) -> None:
    ax.axvline(
        5,
        color=COLORS["target"],
        linestyle="--",
        linewidth=1.5,
        label="5% nDCG loss target",
    )
    ax.axhline(0, color="#9ca3af", linewidth=1.0, alpha=0.8)
    ax.scatter([0], [0], color=COLORS["baseline"], s=62, zorder=5, label="BPR baseline")
    ax.annotate(
        "BPR baseline",
        (0, 0),
        textcoords="offset points",
        xytext=(8, -16),
        fontsize=9,
        weight="bold",
        color=COLORS["baseline"],
    )
    ax.set_xlabel("nDCG@10 loss (%)")
    ax.set_ylabel(y_label)
    ax.set_xlim(*X_AXIS_VIEW)
    ax.set_xticks(X_AXIS_TICKS)
    ax.grid(True, color="#e5e7eb", linewidth=0.9)
    ax.spines[["top", "right"]].set_visible(False)


def plot_metric(
    key: GroupKey,
    group_df: pd.DataFrame,
    y_col: str,
    y_label: str,
    suffix: str,
    figures_dir: Path,
) -> list[Path]:
    n_seeds = int(group_df["n_seeds"].max())
    stat = seed_stat_label(n_seeds)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.6), sharey=True)
    fig.suptitle(f"{key.dataset} - {y_label}", fontsize=20, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.925,
        f"{key.split}, ratio={key.ratio:g}; {stat}.",
        ha="center",
        fontsize=11,
        color="#6b7280",
    )

    panels = [
        (
            axes[0],
            "Normalized",
            [
                "tail_only_additive_norm_preserve",
                "tail_only_angular_relative",
                "MMR",
                "smooth_xquad",
            ],
        ),
        (
            axes[1],
            "Non-normalized",
            [
                "tail_only_additive",
                "tail_only_angular_relative_raw",
                "MMR",
                "smooth_xquad",
            ],
        ),
    ]
    for ax, title, methods in panels:
        ax.set_title(title, fontsize=14, fontweight="bold")
        configure_axis(ax, y_label)
        for method in methods:
            draw_method(ax, group_df, method, y_col)
        ax.legend(loc="best", fontsize=8.5, frameon=True)

    all_data = group_df[group_df["method"].ne("baseline_BPR")].dropna(
        subset=["ndcg_loss_pct_mean", y_col]
    )
    if not all_data.empty:
        limits = visible_y_limits(all_data, y_col)
        if limits is not None:
            for ax in axes:
                ax.set_ylim(*limits)

    fig.tight_layout(rect=[0.02, 0.02, 1, 0.9])
    png_path = figures_dir / f"{key.slug}_{suffix}.png"
    fig.savefig(png_path, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [png_path]


def hover_template(method: str, y_label: str) -> str:
    if method in {"MMR", "smooth_xquad"}:
        control_name = "lambda"
    elif method.startswith("tail_only_additive"):
        control_name = "alpha"
    else:
        control_name = "degree"
    return (
        f"<b>{LABELS[method]}</b><br>"
        f"{control_name}: %{{customdata[0]}}<br>"
        "nDCG loss: %{x:.3f}%<br>"
        f"{y_label}: " + "%{y:.3f}%<br>"
        "n seeds: %{customdata[1]}<extra></extra>"
    )


def add_plotly_method_trace(
    fig: go.Figure,
    group_df: pd.DataFrame,
    method: str,
    y_col: str,
    y_label: str,
    row: int,
    col: int,
) -> None:
    data = (
        group_df[group_df["method"].eq(method)]
        .dropna(subset=["ndcg_loss_pct_mean", y_col])
        .sort_values("control_value")
    )
    if data.empty:
        return
    dash = "dash" if LINESTYLES[method] in {"--", ":"} else "solid"
    if LINESTYLES[method] == "-.":
        dash = "dashdot"
    if LINESTYLES[method] == ":":
        dash = "dot"
    control_values = data["control_value"].map(
        lambda value: f"{value:.2f}"
        if method in {"MMR", "smooth_xquad"}
        else f"{value:+.2f}"
        if method.startswith("tail_only_additive")
        else f"{value:+.0f} deg"
    )
    fig.add_trace(
        go.Scatter(
            x=data["ndcg_loss_pct_mean"],
            y=data[y_col],
            mode="lines+markers",
            name=LABELS[method],
            legendgroup=method,
            showlegend=col == 1,
            customdata=list(zip(control_values, data["n_seeds"])),
            hovertemplate=hover_template(method, y_label),
            line={"color": COLORS[method], "width": 2.6, "dash": dash},
            marker={"color": COLORS[method], "size": 8},
        ),
        row=row,
        col=col,
    )


def configure_plotly_panel(fig: go.Figure, y_label: str, row: int, col: int) -> None:
    fig.add_vline(
        x=5,
        line={"color": COLORS["target"], "width": 1.5, "dash": "dash"},
        row=row,
        col=col,
    )
    fig.add_hline(
        y=0,
        line={"color": "#9ca3af", "width": 1.0},
        row=row,
        col=col,
    )
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers",
            name="BPR baseline",
            legendgroup="baseline",
            showlegend=col == 1,
            marker={"color": COLORS["baseline"], "size": 11},
            hovertemplate="<b>BPR baseline</b><br>nDCG loss: 0.000%<br>"
            + f"{y_label}: 0.000%<extra></extra>",
        ),
        row=row,
        col=col,
    )


def plot_interactive_metric(
    key: GroupKey,
    group_df: pd.DataFrame,
    y_col: str,
    y_label: str,
    suffix: str,
    interactive_dir: Path,
) -> Path:
    n_seeds = int(group_df["n_seeds"].max())
    stat = seed_stat_label(n_seeds)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Normalized", "Non-normalized"),
        horizontal_spacing=0.09,
    )
    panels = [
        (
            1,
            [
                "tail_only_additive_norm_preserve",
                "tail_only_angular_relative",
                "MMR",
                "smooth_xquad",
            ],
        ),
        (
            2,
            [
                "tail_only_additive",
                "tail_only_angular_relative_raw",
                "MMR",
                "smooth_xquad",
            ],
        ),
    ]
    for col, methods in panels:
        configure_plotly_panel(fig, y_label, row=1, col=col)
        for method in methods:
            add_plotly_method_trace(
                fig, group_df, method, y_col, y_label, row=1, col=col
            )

    fig.update_layout(
        title={
            "text": (
                f"{key.dataset} - {y_label}<br>"
                f"<sup>{key.split}, ratio={key.ratio:g}; {stat}. Zoom/pan enabled; hover points for control values.</sup>"
            ),
            "x": 0.5,
            "xanchor": "center",
        },
        template="plotly_white",
        width=1450,
        height=650,
        legend={"orientation": "h", "y": 1.12, "x": 0.5, "xanchor": "center"},
        margin={"l": 70, "r": 40, "t": 130, "b": 70},
    )
    fig.update_xaxes(
        title_text="nDCG@10 loss (%)",
        range=list(X_AXIS_VIEW),
        tickvals=X_AXIS_TICKS,
        showgrid=True,
        gridcolor="#e5e7eb",
    )
    y_limits = visible_y_limits(group_df[group_df["method"].ne("baseline_BPR")], y_col)
    if y_limits is None:
        fig.update_yaxes(title_text=y_label, showgrid=True, gridcolor="#e5e7eb")
    else:
        fig.update_yaxes(
            title_text=y_label, range=list(y_limits), showgrid=True, gridcolor="#e5e7eb"
        )

    html_path = interactive_dir / f"{key.slug}_{suffix}.html"
    fig.write_html(html_path, include_plotlyjs="cdn", full_html=True)
    return html_path


def write_plots(out_dir: Path, aggregate: pd.DataFrame) -> None:
    base_plots.configure_matplotlib()
    sns.set_theme(style="whitegrid")
    plot_data = add_reference_methods(aggregate)
    remove_legacy_dashboards(out_dir)
    figures_dir = cleanup_static_figures(out_dir)
    interactive_dir = cleanup_interactive_figures(out_dir)
    produced: list[Path] = []
    interactive: list[Path] = []
    group_cols = ["dataset", "test_splitting_strategy", "test_splitting_ratio"]
    for values, group_df in plot_data.groupby(group_cols, dropna=False):
        key = GroupKey(str(values[0]), str(values[1]), float(values[2]))
        for y_col, y_label, suffix in PLOT_METRICS:
            produced.extend(
                plot_metric(key, group_df, y_col, y_label, suffix, figures_dir)
            )
            interactive.append(
                plot_interactive_metric(
                    key, group_df, y_col, y_label, suffix, interactive_dir
                )
            )
    (figures_dir / "FIGURES.md").write_text(
        "# Normalization-control figures\n\n"
        "Generated with matplotlib/seaborn via the project UV environment. These PNG files are the official static figures.\n\n"
        "MMR and Smooth xQuAD are included as external post-hoc reranking references in both panels; they are not normalized/non-normalized embedding transforms. Binary xQuAD is intentionally excluded from these main comparison plots.\n\n"
        "The x-axis view is fixed to `[-5, 25]` nDCG loss percentage points with ticks at `0, 5, 10, 15, 20`. Extreme configurations remain in the TSV outputs and interactive figures, but do not set the static PNG view.\n\n"
        + "\n".join(f"- `{path.name}`" for path in sorted(produced)),
        encoding="utf-8",
    )
    (interactive_dir / "README.md").write_text(
        "# Interactive normalization-control figures\n\n"
        "These browser-explorable figures mirror the PNG plots in `../figures/` and are generated with Plotly, not handwritten HTML/SVG.\n\n"
        "MMR and Smooth xQuAD are included as external post-hoc reranking references in both panels. Binary xQuAD stays only in the separate xQuAD baseline folder.\n\n"
        "Use them for local inspection, zooming and hover labels. The initial x-axis view is `[-5, 25]` nDCG loss percentage points, matching the PNGs, but the full data remains available interactively. The PNG files remain the official static figures for reports.\n\n"
        + "\n".join(f"- `{path.name}`" for path in sorted(interactive)),
        encoding="utf-8",
    )


def validate_sanity(out_dir: Path) -> None:
    checks = [
        ("tail_only_additive", "alpha", 0.0),
        ("tail_only_additive_norm_preserve", "alpha", 0.0),
        ("tail_only_angular_relative", "degree", 0.0),
        ("tail_only_angular_relative_raw", "degree", 0.0),
    ]
    metrics = ["nDCG", "Recall", "APLT", "ARP", "ItemCoverage", "Gini", "PopREO"]
    for run in RUNS:
        summary = pd.read_csv(
            out_dir / "runs" / str(run["run_id"]) / "summary.tsv", sep="\t"
        )
        baseline = summary[
            (summary["transform"].eq("tail_only_additive")) & (summary["alpha"].eq(0.0))
        ].iloc[0]
        for method, control, value in checks:
            if control == "alpha":
                row = summary[
                    (summary["transform"].eq(method)) & (summary["alpha"].eq(value))
                ]
            else:
                row = summary[
                    (summary["angular_transform"].eq(method))
                    & (summary["degree"].eq(value))
                ]
            if row.empty:
                raise AssertionError(
                    f"Missing sanity row {run['run_id']} {method} {value}"
                )
            row = row.iloc[0]
            for metric in metrics:
                if abs(float(row[metric]) - float(baseline[metric])) > 1e-9:
                    raise AssertionError(
                        f"Sanity failed {run['run_id']} {method} {metric}: {row[metric]} != {baseline[metric]}"
                    )


def write_readme(out_dir: Path) -> None:
    (out_dir / "README.md").write_text(
        "# Steering normalization controls\n\n"
        "This experiment isolates normalization as a confound in the additive-vs-angular steering comparison. "
        "It reuses existing BPR checkpoints/splits and performs no retraining.\n\n"
        "Important plotting rule: figures are generated only through plotting libraries available in the UV environment. "
        "Official static figures are PNG files generated with `matplotlib`/`seaborn`; exploratory browser figures are generated with Plotly under `interactive/`. Handwritten HTML/SVG is intentionally not produced.\n\n"
        "Compared variants:\n\n"
        "- `tail_only_additive`: raw additive long-tail steering.\n"
        "- `tail_only_additive_norm_preserve`: additive steering with direction estimated from row-normalized item embeddings, followed by restoring each modified item embedding to its original norm.\n"
        "- `tail_only_angular_relative`: angular steering with a plane estimated from row-normalized item embeddings.\n"
        "- `tail_only_angular_relative_raw`: angular steering with a plane estimated from raw item embeddings.\n\n"
        "The plots also include external post-hoc reranking baselines when available: `MMR` from `experiments/steering/mmr_baseline/aggregate_summary.tsv` and only `smooth_xquad` from `experiments/steering/xquad_baseline/aggregate_summary.tsv`. They are shown in both panels because they are not embedding-normalization variants. `binary_xquad` remains excluded from these main plots to keep the comparison readable.\n\n"
        "The additive alpha grid is extended up to `[-1.00, 1.00]` to inspect whether the response curve saturates or breaks beyond the original `[-0.40, 0.40]` range.\n\n"
        "The angular degree grid is extended up to `[-180, 180]` to inspect the full rotation response around the estimated two-dimensional plane.\n\n"
        "The figures report relative percentage metrics: APLT gain, coverage gain, ARP reduction, Gini reduction, and PopREO reduction.\n\n"
        "Static PNG figures use a fixed x-axis view from `-5` to `25` nDCG loss percentage points, with ticks at `0, 5, 10, 15, 20`, so extreme stress-test points do not hide the useful elbow region. The complete set of computed points remains in `aggregate_results.tsv`, `aggregate_summary.tsv`, and the Plotly files under `interactive/`.\n\n"
        "## Exact formulas\n\n"
        "Notation:\n\n"
        "- `p_u` is the BPR user embedding.\n"
        "- `q_i` is the BPR item embedding.\n"
        "- `H` is the short-head item set.\n"
        "- `T` is the long-tail item set.\n"
        "- `m_i = 1[i in T]` is the long-tail mask.\n"
        "- `eps = 1e-8` is used for numerical stability.\n"
        "- The baseline score is `s(u, i) = p_u^T q_i`.\n"
        "- The steered score is `s'(u, i) = p_u^T q_i'`.\n\n"
        "### Additive raw: `tail_only_additive`\n\n"
        "```text\n"
        "mu_head_raw = mean(q_i | i in H)\n"
        "mu_tail_raw = mean(q_i | i in T)\n"
        "v_raw = mu_head_raw - mu_tail_raw\n"
        "q_i' = q_i + alpha * m_i * v_raw\n"
        "```\n\n"
        "This non-normalized variant can change both direction and norm of each modified item embedding.\n\n"
        "### Additive normalized: `tail_only_additive_norm_preserve`\n\n"
        "```text\n"
        "normalize(x) = x / max(||x||, eps)\n"
        "x_i = normalize(q_i)\n"
        "mu_head_norm = mean(x_i | i in H)\n"
        "mu_tail_norm = mean(x_i | i in T)\n"
        "v_norm = normalize(mu_head_norm - mu_tail_norm)\n"
        "z_i = q_i + alpha * m_i * v_norm\n"
        "q_i' = ||q_i|| * normalize(z_i)              if m_i = 1\n"
        "q_i' = q_i                                  if m_i = 0\n"
        "```\n\n"
        "This is the symmetric additive control: the direction is estimated from normalized item directions, and the transformed long-tail embeddings are returned to their original norms.\n\n"
        "### Angular normalized: `tail_only_angular_relative`\n\n"
        "```text\n"
        "x_i = q_i / max(||q_i||, eps)\n"
        "mu_head = mean(x_i | i in H)\n"
        "mu_tail = mean(x_i | i in T)\n"
        "b1 = normalize(mu_head - mu_tail)\n"
        "r_i = x_i - (x_i^T b1) b1\n"
        "b2 = first_PC({r_i})\n"
        "b2 = normalize(b2 - (b2^T b1) b1)\n"
        "```\n\n"
        "The raw item embedding is then projected onto `(b1, b2)`, the plane component is rotated by `theta = degree * pi / 180`, and the embedding is reconstructed as `q_i' = q_perp_i + rotate(q_parallel_i, theta)`.\n\n"
        "### Angular raw: `tail_only_angular_relative_raw`\n\n"
        "This is identical to angular normalized, except `b1`, residualization, and PCA are estimated from raw `q_i` instead of row-normalized `x_i`.\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_steering(args.out_dir, force=args.force, skip=args.skip_steering)
    aggregate = collect_results(args.out_dir)
    validate_sanity(args.out_dir)
    write_plots(args.out_dir, aggregate)
    write_readme(args.out_dir)
    print(f"Wrote normalization controls to {args.out_dir}")


if __name__ == "__main__":
    main()
