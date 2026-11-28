#!/usr/bin/env python3
"""Render the completed capacity pilot; no scoring, metrics or selection."""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/steering/mf_softmax_capacity"


def main():
    frame = pd.read_csv(OUT / "run/metrics.tsv", sep="\t").query("cohort == 'all'")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), layout="constrained")
    metrics = [
        ("nDCG_binary", "Binary nDCG@10 ↑", 1, ".5f"),
        ("tail_recall", "Recall@10 of relevant tail items (%) ↑", 100, ".4f"),
        ("arp_excess", "Popularity above the train history ↓", 1, ".2f"),
        ("personal_tv_pp", "Personal TV from the history (points) ↓", 1, ".2f"),
    ]
    for ax, (metric, title, scale, fmt) in zip(axes.flat, metrics):
        for stage, offset, color, label in [
            ("before", -0.18, "#9d9d9d", "Baseline"),
            ("after", 0.18, "#8052a5", "Residual"),
        ]:
            values = (
                frame[frame.stage.eq(stage)].sort_values("dim")[metric].to_numpy()
                * scale
            )
            bars = ax.bar(
                np.arange(2) + offset, values, width=0.34, color=color, label=label
            )
            ax.bar_label(
                bars, labels=[format(v, fmt) for v in values], padding=3, fontsize=9
            )
        ax.set_title(title, fontsize=11)
        ax.set_xticks([0, 1], ["128 dimensions", "256 dimensions"])
        ax.set_ylim(0, frame[metric].max() * scale * 1.2)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    selected = json.loads((OUT / "run/selections.json").read_text())["policies"]
    alphas = ", ".join(f"{selected[str(d)]['alpha']:.5f} ({d})" for d in (128, 256))
    fig.suptitle(
        f"MF-softmax · MovieLens100K temporal · seed42\nAlpha selected on validation: {alphas}",
        fontsize=12,
    )
    fig.savefig(OUT / "capacity_pilot.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
