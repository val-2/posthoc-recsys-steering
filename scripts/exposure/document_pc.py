"""Audience step against Popularity Compensation on the test set: curves and long-tail coverage.

Writes ``pc_curves_test.png`` and ``pc_coverage_test.png`` into ``--out`` and prints the
comparison of the list measures at a 1% and 5% loss of nDCG@10.

    PYTHONPATH=. python -m scripts.exposure.document_pc --out <document folder>/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.exposure import document_figures
from scripts.exposure.document_figures import GROUPS, MODELS, curves

NAMES = {"audience step": "x084", "Popularity Compensation": "x095", "uniform bonus": "A0"}
COLORS = {"audience step": "#D55E00", "Popularity Compensation": "#CC79A7", "uniform bonus": "#0072B2"}


def sources(study: Path) -> dict:
    cohort = study / "cohort_metrics"
    return {"audience step": cohort / "addendum/test/budget_points.tsv",
            "Popularity Compensation": cohort / "controls/x095_popularity_compensation_b0/test/budget_points.tsv",
            "uniform bonus": cohort / "test/budget_points.tsv"}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, default=document_figures.STUDY,
                        help="folder of the exposure search (runs/, cohort_metrics/)")
    parser.add_argument("--out", type=Path, required=True, help="folder of the figures")
    args = parser.parse_args(argv)
    document_figures.set_study(args.study)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 9})

    points = {}
    for label, path in sources(args.study).items():
        frame = pd.read_csv(path, sep="\t")
        points[label] = frame[frame.method == NAMES[label]].set_index(["budget", "group", "model", "seed"])

    fig, axes = plt.subplots(3, 4, figsize=(11, 7.6))
    for row, group in enumerate(GROUPS):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            for key, label in (("step", "audience step"), ("pc", "Popularity Compensation")):
                frames = [d for d in curves(key, "test") if d.group.iloc[0] == group and d.model.iloc[0] == model]
                mean = pd.concat(frames).groupby("alpha")[["nDCG_binary", "APLT"]].mean()
                base = mean.iloc[0]
                mean = mean[mean.nDCG_binary >= 0.85 * base.nDCG_binary]
                ax.plot(mean.nDCG_binary, mean.APLT, color=COLORS[label], linewidth=1.5, label=label)
            ax.plot(base.nDCG_binary, base.APLT, "o", color="black", markersize=4, label="no intervention")
            ax.axvline(0.95 * base.nDCG_binary, color="gray", linewidth=0.6, linestyle=":")
            ax.axvline(0.99 * base.nDCG_binary, color="gray", linewidth=0.6, linestyle=":")
            ax.grid(alpha=0.25)
            ax.set_title(f"{GROUPS[group]}, {MODELS[model]}")
            if col == 0:
                ax.set_ylabel("APLT@10")
            if row == 2:
                ax.set_xlabel("nDCG@10")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Test set, mean of five seeds. Dotted lines: 1% and 5% loss of nDCG@10", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out / "pc_curves_test.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, budget in zip(axes, (1.0, 5.0)):
        width = 0.26
        for k, label in enumerate(points):
            values = [100 * points[label].loc[budget].xs(g, level="group").lt_distinct_share.mean() for g in GROUPS]
            bars = ax.bar([x + (k - 1) * width for x in range(3)], values, width, color=COLORS[label], label=label)
            ax.bar_label(bars, fmt="%.0f", fontsize=8)
        ax.set_xticks(range(3), GROUPS.values())
        ax.set_title(f"Long-tail coverage at a {budget:g}% loss of nDCG@10 (test)")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("long-tail items recommended (%)")
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "pc_coverage_test.png", dpi=150)

    step, pc = points["audience step"], points["Popularity Compensation"]
    for budget in (1.0, 5.0):
        for column in ("lt_distinct_share", "aplt", "lt_top100_share", "gini"):
            cells = []
            for group in GROUPS:
                a = step.loc[budget].xs(group, level="group")[column]
                b = pc.loc[budget].xs(group, level="group")[column]
                cells.append(f"{group.split('_')[0]} step {a.mean():.3f} pc {b.mean():.3f} "
                             f"step higher {int((a > b).sum())}/20")
            print(budget, column, " | ".join(cells))
    for budget in (1.0, 5.0):
        a = step.loc[budget].xs("lastfm_provided", level="group").lt_distinct_share
        b = pc.loc[budget].xs("lastfm_provided", level="group").lt_distinct_share
        print(budget, "lastfm coverage by model (step, pc, step higher of 5):")
        print(pd.DataFrame({"step": a.groupby(level=0).mean(), "pc": b.groupby(level=0).mean(),
                            "higher": (a > b).groupby(level=0).sum()}).round(3).to_string())


if __name__ == "__main__":
    main()
