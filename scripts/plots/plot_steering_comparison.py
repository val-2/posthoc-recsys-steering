#!/usr/bin/env python3
"""Generate Matplotlib comparison plots for the first steering report.

The figures are thesis-owned artifacts derived from existing TSV summaries. They
compare BPR baseline, tail-only additive steering, and tail-only angular steering
without touching the external WarpRec checkout or retraining the recommender.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADDITIVE_SUMMARY = (
    ROOT / "experiments/steering/item_steering_tail_refined/summary.tsv"
)
DEFAULT_ADDITIVE_POSITIVE_RESULTS = (
    ROOT / "experiments/steering/item_steering_mvp/results.tsv"
)
DEFAULT_ANGULAR_SUMMARY = (
    ROOT / "experiments/steering/item_angular_steering/summary.tsv"
)
DEFAULT_OUT_DIR = ROOT / "experiments/steering/comparison_plots"

COLORS = {
    "baseline": "#4b5563",
    "additive_negative": "#0f766e",
    "additive_positive": "#14b8a6",
    "angular_positive": "#2563eb",
    "angular_negative": "#60a5fa",
    "target": "#dc2626",
    "grid": "#e5e7eb",
}

BASELINE_LABEL_DISTANCE = 0.12
MIN_LABEL_NDCG_LOSS_PCT = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot steering comparisons with Matplotlib."
    )
    parser.add_argument(
        "--additive-summary", type=Path, default=DEFAULT_ADDITIVE_SUMMARY
    )
    parser.add_argument(
        "--additive-positive-results",
        type=Path,
        default=DEFAULT_ADDITIVE_POSITIVE_RESULTS,
        help="Source for positive-alpha additive points not present in the refined sweep.",
    )
    parser.add_argument("--angular-summary", type=Path, default=DEFAULT_ANGULAR_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 140,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.edgecolor": "#d1d5db",
            "axes.linewidth": 1.0,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.8,
            "grid.alpha": 0.85,
        }
    )


def add_relative_columns(frame: pd.DataFrame, baseline: pd.Series) -> pd.DataFrame:
    frame = frame.copy()
    frame["ndcg_loss_pct"] = (baseline["nDCG"] - frame["nDCG"]) / baseline["nDCG"] * 100
    frame["recall_loss_pct"] = (
        (baseline["Recall"] - frame["Recall"]) / baseline["Recall"] * 100
    )
    frame["aplt_gain_x"] = frame["APLT"] / baseline["APLT"]
    frame["arp_reduction_pct"] = (
        (baseline["ARP"] - frame["ARP"]) / baseline["ARP"] * 100
    )
    frame["coverage_gain_pct"] = (
        (frame["ItemCoverage"] - baseline["ItemCoverage"])
        / baseline["ItemCoverage"]
        * 100
    )
    if "ShannonEntropy" in frame.columns and "ShannonEntropy" in baseline.index:
        frame["entropy_gain_pct"] = (
            (frame["ShannonEntropy"] - baseline["ShannonEntropy"])
            / baseline["ShannonEntropy"]
            * 100
        )
    frame["gini_reduction_pct"] = (
        (baseline["Gini"] - frame["Gini"]) / baseline["Gini"] * 100
    )
    frame["popreo_reduction_pct"] = (
        (baseline["PopREO"] - frame["PopREO"]) / baseline["PopREO"] * 100
    )
    return frame


def load_additive(additive_path: Path, positive_path: Path) -> pd.DataFrame:
    additive = pd.read_csv(additive_path, sep="\t").copy()
    if positive_path.exists():
        positive = pd.read_csv(positive_path, sep="\t")
        if "transform" in positive.columns:
            positive = positive.loc[
                positive["transform"].eq("tail_only_additive")
                & positive["alpha"].gt(0.0)
            ].copy()
        else:
            positive = positive.loc[positive["alpha"].gt(0.0)].copy()
        positive = positive.loc[
            :, [col for col in additive.columns if col in positive.columns]
        ]
        additive = pd.concat([additive, positive], ignore_index=True, sort=False)

    additive = additive.drop_duplicates(subset=["alpha"], keep="first").sort_values(
        "alpha"
    )
    baseline = additive.loc[additive["alpha"].eq(0.0)].head(1)
    if not baseline.empty:
        additive = add_relative_columns(additive, baseline.iloc[0])

    additive["method"] = "additive"
    additive["control"] = additive["alpha"].astype(float)
    additive["control_label"] = additive["control"].map(
        lambda value: f"alpha={value:+.2f}"
    )
    return additive


def load_points(
    additive_path: Path, additive_positive_path: Path, angular_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    additive = load_additive(additive_path, additive_positive_path)
    angular = pd.read_csv(angular_path, sep="\t").copy()
    angular["method"] = "angular"
    angular["control"] = angular["degree"].astype(float)
    angular["control_label"] = angular["control"].map(lambda value: f"{value:+.0f} deg")
    if "PopRSP" not in angular.columns:
        angular["PopRSP"] = float("nan")
        angular["poprsp_reduction_pct"] = float("nan")

    baseline = additive.loc[additive["control"].eq(0.0)].head(1).copy()
    if baseline.empty:
        baseline = angular.loc[angular["control"].eq(0.0)].head(1).copy()
    baseline["method"] = "baseline"
    baseline["control"] = 0.0
    baseline["control_label"] = "BPR baseline"

    points = pd.concat([baseline, additive, angular], ignore_index=True, sort=False)
    selected = select_key_points(baseline, additive, angular)
    return points, selected, additive, angular


def select_key_points(
    baseline: pd.DataFrame, additive: pd.DataFrame, angular: pd.DataFrame
) -> pd.DataFrame:
    picks = [
        ("BPR baseline", baseline, "baseline", 0.0),
        ("Additive alpha=-0.20", additive, "additive", -0.20),
        ("Additive alpha=-0.30", additive, "additive", -0.30),
        ("Additive alpha=+0.25", additive, "additive", 0.25),
        ("Additive alpha=+0.50", additive, "additive", 0.50),
        ("Angular 30 deg", angular, "angular", 30.0),
        ("Angular 45 deg", angular, "angular", 45.0),
    ]
    rows = []
    for label, frame, method, control in picks:
        match = frame.loc[frame["control"].sub(control).abs() < 1e-9].copy()
        if match.empty:
            continue
        row = match.iloc[0].copy()
        row["label"] = label
        row["method"] = method
        row["control"] = control
        rows.append(row)
    return pd.DataFrame(rows)


def save_figure(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def split_series(points: pd.DataFrame) -> list[tuple[str, pd.DataFrame, str, str]]:
    return [
        (
            "additive alpha < 0",
            points.loc[
                points["method"].eq("additive") & points["control"].le(0)
            ].sort_values("control"),
            COLORS["additive_negative"],
            "-",
        ),
        (
            "additive alpha > 0",
            points.loc[
                points["method"].eq("additive") & points["control"].ge(0)
            ].sort_values("control"),
            COLORS["additive_positive"],
            "--",
        ),
        (
            "angular +deg",
            points.loc[
                points["method"].eq("angular") & points["control"].ge(0)
            ].sort_values("control"),
            COLORS["angular_positive"],
            "-",
        ),
        (
            "angular -deg",
            points.loc[
                points["method"].eq("angular") & points["control"].le(0)
            ].sort_values("control"),
            COLORS["angular_negative"],
            "--",
        ),
    ]


def tradeoff_label(row: pd.Series) -> str:
    if row["method"] == "additive":
        return f"a={float(row['control']):+.2f}"
    if row["method"] == "angular":
        return f"{float(row['control']):+.0f} deg"
    return str(row["control_label"])


def label_offset(row: pd.Series, position: int) -> tuple[int, int]:
    control = float(row["control"])
    method = row["method"]
    if method == "additive" and control < 0:
        return (12, 13 if position % 2 == 0 else -18)
    if method == "additive":
        return (12, -16 - 11 * (position % 3))
    if method == "angular" and control < 0:
        return (-54, 13 if position % 2 == 0 else -16)
    return (12, 13 if position % 2 == 0 else -18)


def is_near_baseline(
    row: pd.Series, baseline: pd.Series, points: pd.DataFrame, y_col: str
) -> bool:
    if row["ndcg_loss_pct"] < MIN_LABEL_NDCG_LOSS_PCT:
        return True
    x_span = points["ndcg_loss_pct"].max() - points["ndcg_loss_pct"].min()
    y_span = points[y_col].max() - points[y_col].min()
    if x_span == 0 or y_span == 0:
        return True
    x_distance = (row["ndcg_loss_pct"] - baseline["ndcg_loss_pct"]) / x_span
    y_distance = (row[y_col] - baseline[y_col]) / y_span
    return (x_distance**2 + y_distance**2) ** 0.5 < BASELINE_LABEL_DISTANCE


def annotate_tradeoff_points(ax: plt.Axes, points: pd.DataFrame, y_col: str) -> None:
    baseline = points.loc[points["method"].eq("baseline")].head(1)
    if baseline.empty:
        return
    baseline_row = baseline.iloc[0]
    arrowprops = {
        "arrowstyle": "-",
        "color": "#6b7280",
        "linewidth": 0.8,
        "shrinkA": 0,
        "shrinkB": 4,
    }
    bbox = {
        "boxstyle": "round,pad=0.18",
        "facecolor": "white",
        "edgecolor": "#d1d5db",
        "alpha": 0.92,
    }
    candidates = points.loc[~points["method"].eq("baseline")].sort_values(
        ["method", "control"]
    )
    for position, (_, row) in enumerate(candidates.iterrows()):
        if is_near_baseline(row, baseline_row, points, y_col):
            continue
        ax.annotate(
            tradeoff_label(row),
            (float(row["ndcg_loss_pct"]), float(row[y_col])),
            xytext=label_offset(row, position),
            textcoords="offset points",
            fontsize=7.7,
            color="#111827",
            bbox=bbox,
            arrowprops=arrowprops,
        )


def plot_tradeoff(
    points: pd.DataFrame,
    y_col: str,
    y_label: str,
    title: str,
    subtitle: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    for label, subset, color, linestyle in split_series(points):
        if subset.empty:
            continue
        ax.plot(
            subset["ndcg_loss_pct"],
            subset[y_col],
            marker="o",
            linewidth=2.0,
            markersize=5,
            color=color,
            linestyle=linestyle,
            label=label,
        )

    baseline = points.loc[points["method"].eq("baseline")].head(1)
    if not baseline.empty:
        ax.scatter(
            baseline["ndcg_loss_pct"],
            baseline[y_col],
            s=70,
            color=COLORS["baseline"],
            zorder=5,
            label="BPR baseline",
        )
        ax.annotate(
            "baseline",
            (float(baseline["ndcg_loss_pct"].iloc[0]), float(baseline[y_col].iloc[0])),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
        )

    annotate_tradeoff_points(ax, points, y_col)
    ax.axvline(
        5, color=COLORS["target"], linestyle=":", linewidth=1.8, label="5% target"
    )
    ax.set_title(title, loc="left", fontweight="bold", pad=18)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color="#6b7280")
    ax.set_xlabel("nDCG@10 loss (%)")
    ax.set_ylabel(y_label)
    ax.grid(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
    ax.margins(x=0.06, y=0.12)
    save_figure(fig, out_path)


def plot_control_curves(
    additive: pd.DataFrame, angular: pd.DataFrame, out_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2), sharey="row")
    fig.suptitle(
        "Steering response curves", x=0.06, ha="left", fontsize=16, fontweight="bold"
    )
    fig.text(
        0.06,
        0.94,
        "How accuracy and beyond-accuracy react as the control parameter changes.",
        fontsize=9,
        color="#6b7280",
    )

    panels = [
        (
            axes[0, 0],
            additive.sort_values("control"),
            "APLT",
            "Additive alpha -> APLT@10",
            "alpha",
            COLORS["additive_negative"],
        ),
        (
            axes[0, 1],
            angular.sort_values("control"),
            "APLT",
            "Angular degree -> APLT@10",
            "degree",
            COLORS["angular_positive"],
        ),
        (
            axes[1, 0],
            additive.sort_values("control"),
            "nDCG",
            "Additive alpha -> nDCG@10",
            "alpha",
            COLORS["additive_negative"],
        ),
        (
            axes[1, 1],
            angular.sort_values("control"),
            "nDCG",
            "Angular degree -> nDCG@10",
            "degree",
            COLORS["angular_positive"],
        ),
    ]

    for ax, frame, metric, title, x_label, color in panels:
        ax.plot(
            frame["control"],
            frame[metric],
            marker="o",
            linewidth=2.0,
            markersize=5,
            color=color,
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel(x_label)
        ax.set_ylabel(f"{metric}@10" if metric == "APLT" else metric)
        ax.grid(True)
        if x_label == "degree":
            ax.set_xticks([-45, -30, -15, 0, 15, 30, 45])
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_figure(fig, out_path)


def plot_heatmap(selected: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        ("ndcg_loss_pct", "nDCG loss %"),
        ("aplt_gain_x", "APLT gain x"),
        ("coverage_gain_pct", "Coverage gain %"),
        ("arp_reduction_pct", "ARP red. %"),
        ("gini_reduction_pct", "Gini red. %"),
        ("popreo_reduction_pct", "PopREO red. %"),
    ]
    table = selected.set_index("label")[[col for col, _ in metrics]].copy()

    fig_width = 12.2
    fig_height = max(4.2, 0.62 * len(table) + 2.2)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    max_abs = table.abs().max().replace(0, 1)
    scaled = table / max_abs
    cmap = LinearSegmentedColormap.from_list(
        "report_heat", ["#fecaca", "#f9fafb", "#bbf7d0"]
    )
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    ax.imshow(scaled.to_numpy(), cmap=cmap, norm=norm, aspect="auto")

    ax.set_title(
        "Selected configurations heatmap", loc="left", fontweight="bold", pad=18
    )
    ax.text(
        0,
        1.03,
        "Positive beyond-accuracy changes are green; nDCG loss is treated as cost.",
        transform=ax.transAxes,
        fontsize=9,
        color="#6b7280",
    )
    ax.set_xticks(
        range(len(metrics)), [label for _, label in metrics], rotation=25, ha="right"
    )
    ax.set_yticks(range(len(table.index)), table.index)
    ax.tick_params(length=0)

    for row_idx, (_, row) in enumerate(table.iterrows()):
        for col_idx, (col, _) in enumerate(metrics):
            suffix = "x" if col == "aplt_gain_x" else "%"
            ax.text(
                col_idx,
                row_idx,
                f"{row[col]:.2f}{suffix}",
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#111827",
            )

    ax.set_frame_on(False)
    fig.tight_layout()
    save_figure(fig, out_path)


def compact_selected(selected: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "label",
        "method",
        "control",
        "nDCG",
        "ndcg_loss_pct",
        "Recall",
        "APLT",
        "aplt_gain_x",
        "ARP",
        "arp_reduction_pct",
        "ItemCoverage",
        "coverage_gain_pct",
        "ShannonEntropy",
        "entropy_gain_pct",
        "Gini",
        "gini_reduction_pct",
        "PopREO",
        "popreo_reduction_pct",
    ]
    return selected.loc[
        :, [column for column in columns if column in selected.columns]
    ].copy()


def write_figures_index(out_dir: Path) -> None:
    figures = [
        ("Accuracy vs long-tail exposure", "tradeoff_ndcg_loss_vs_aplt.png"),
        ("Accuracy vs catalog coverage", "tradeoff_ndcg_loss_vs_coverage.png"),
        ("Accuracy vs PopREO reduction", "tradeoff_ndcg_loss_vs_popreo_reduction.png"),
        ("Control response curves", "control_response_curves.png"),
        ("Selected configurations heatmap", "selected_configurations_heatmap.png"),
    ]
    lines = [
        "# Steering comparison figures",
        "",
        "Generated with Matplotlib. No HTML dashboard is produced.",
        "",
    ]
    lines.extend(f"- **{title}**: `{filename}`" for title, filename in figures)
    (out_dir / "FIGURES.md").write_text("\n".join(lines), encoding="utf-8")


def write_readme(out_dir: Path) -> None:
    lines = [
        "# Steering comparison plots",
        "",
        "This folder contains thesis-owned Matplotlib comparison figures for BPR baseline, tail-only additive steering, and tail-only angular steering.",
        "",
        "## Why these plots exist",
        "",
        "The figures make the central thesis trade-off easier to inspect: how much beyond-accuracy improvement is obtained for a given accuracy loss, without retraining the recommender.",
        "",
        "## Inputs",
        "",
        f"- Additive summary: `{DEFAULT_ADDITIVE_SUMMARY}`",
        f"- Additive positive-alpha source: `{DEFAULT_ADDITIVE_POSITIVE_RESULTS}`",
        f"- Angular summary: `{DEFAULT_ANGULAR_SUMMARY}`",
        "",
        "## Outputs",
        "",
        "- `tradeoff_ndcg_loss_vs_aplt.png`: nDCG loss versus APLT.",
        "- `tradeoff_ndcg_loss_vs_coverage.png`: nDCG loss versus ItemCoverage.",
        "- `tradeoff_ndcg_loss_vs_popreo_reduction.png`: nDCG loss versus PopREO reduction.",
        "- `control_response_curves.png`: metric response as alpha/degree changes.",
        "- `selected_configurations_heatmap.png`: compact comparison of baseline and key candidate configurations.",
        "- `selected_configurations.tsv`: numeric values behind the heatmap.",
        "- `FIGURES.md`: Markdown index of the generated static figures.",
        "",
        "In the trade-off plots, additive steering is split into negative and positive alpha branches. Angular steering is split into positive and negative degree branches.",
        "",
        "## Reading note",
        "",
        "Lower nDCG loss is better. Higher APLT gain, coverage gain, ARP reduction, Gini reduction, and PopREO reduction are better.",
        "",
        "## Current interpretation",
        "",
        "`Angular 30 deg` is the conservative angular point: it improves long-tail exposure with small nDCG loss. `Additive alpha=-0.30` remains the stronger beyond-accuracy point among the current tested configurations. Positive additive alpha values are kept as a sanity branch and show the opposite trend.",
        "",
        "## Reproducibility",
        "",
        "Regenerate the figures with:",
        "",
        "```bash",
        "warprec/.venv/bin/python -m scripts.plots.plot_steering_comparison",
        "```",
        "",
        f"Last generated: `{datetime.now().isoformat(timespec='seconds')}`.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    points, selected, additive, angular = load_points(
        args.additive_summary,
        args.additive_positive_results,
        args.angular_summary,
    )

    compact_selected(selected).to_csv(
        args.out_dir / "selected_configurations.tsv", sep="\t", index=False
    )
    plot_tradeoff(
        points,
        "APLT",
        "APLT@10",
        "Accuracy vs long-tail exposure",
        "Baseline, additive, and angular item steering on BPR/MovieLens 100K.",
        args.out_dir / "tradeoff_ndcg_loss_vs_aplt.png",
    )
    plot_tradeoff(
        points,
        "ItemCoverage",
        "ItemCoverage@10",
        "Accuracy vs catalog coverage",
        "Coverage shows how broadly recommendation exposure spreads across items.",
        args.out_dir / "tradeoff_ndcg_loss_vs_coverage.png",
    )
    plot_tradeoff(
        points,
        "popreo_reduction_pct",
        "PopREO reduction (%)",
        "Accuracy vs popularity-exposure fairness",
        "PopREO reduction is used as a first popularity-bias fairness signal.",
        args.out_dir / "tradeoff_ndcg_loss_vs_popreo_reduction.png",
    )
    plot_control_curves(additive, angular, args.out_dir / "control_response_curves.png")
    plot_heatmap(selected, args.out_dir / "selected_configurations_heatmap.png")
    write_figures_index(args.out_dir)
    write_readme(args.out_dir)

    print(f"Wrote comparison plots to {args.out_dir}")
    for path in sorted(args.out_dir.iterdir()):
        print(path)


if __name__ == "__main__":
    main()
