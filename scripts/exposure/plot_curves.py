"""Plot the seed-averaged nDCG-APLT curves of selected methods.

One panel per dataset/model case, with the relative nDCG@10 loss on the x axis
and the relative APLT@10 gain on the y axis, both with respect to the baseline
of the case. The curves are those the harness saved, so the figure shows the
whole grid of each method and no selected point. The vertical lines mark the
two budgets of the research, 0% and 5%.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.exposure import harness

GROUPS = ("ml100k_temporal", "lastfm_provided", "amazon_temporal")
MODELS = ("bpr", "mf_softmax", "lightgcn", "lightgcn_softmax")
GROUP_LABELS = {
    "ml100k_temporal": "MovieLens100K",
    "lastfm_provided": "LastFM",
    "amazon_temporal": "Amazon Video Games",
}
MODEL_LABELS = {
    "bpr": "MF-BPR",
    "mf_softmax": "MF-softmax",
    "lightgcn": "LightGCN-BPR",
    "lightgcn_softmax": "LightGCN-softmax",
}
PALETTE = (
    "#2563eb",
    "#dc2626",
    "#16a34a",
    "#9333ea",
    "#ea580c",
    "#0891b2",
    "#ca8a04",
    "#db2777",
    "#4b5563",
)


def mean_curves(name: str, phase: str) -> pd.DataFrame:
    frame = harness.curves(name, phase)
    mean = (
        frame.groupby(["group", "model", "alpha"], sort=False)[["nDCG_binary", "APLT"]]
        .mean()
        .reset_index()
    )
    base = mean[mean["alpha"] == 0].set_index(["group", "model"])
    mean = mean.join(base[["nDCG_binary", "APLT"]], on=["group", "model"], rsuffix="_0")
    mean["loss"] = 100 * (1 - mean["nDCG_binary"] / mean["nDCG_binary_0"])
    mean["gain"] = 100 * (mean["APLT"] / mean["APLT_0"] - 1)
    return mean


def plot(names: list[str], phase: str, output, max_loss: float) -> None:
    curves = {name: mean_curves(name, phase) for name in names}
    lowest = min(float(frame["loss"].min()) for frame in curves.values())
    figure, axes = plt.subplots(
        len(GROUPS), len(MODELS), figsize=(18, 12), constrained_layout=True
    )
    for row, group in enumerate(GROUPS):
        for column, model in enumerate(MODELS):
            axis = axes[row, column]
            for index, name in enumerate(names):
                case = curves[name]
                case = case[(case["group"] == group) & (case["model"] == model)]
                case = case.sort_values("alpha")
                visible = case[case["loss"] <= max_loss]
                axis.plot(
                    visible["loss"],
                    visible["gain"],
                    color=PALETTE[index % len(PALETTE)],
                    linestyle="--" if name.startswith("ref_") else "-",
                    linewidth=1.6,
                    label=name,
                )
            for budget in harness.BUDGETS:
                axis.axvline(budget, color="#6b7280", linewidth=0.8, linestyle=":")
            axis.set_xlim(min(-1.0, lowest - 0.2), max_loss)
            axis.set_title(f"{GROUP_LABELS[group]} · {MODEL_LABELS[model]}")
            if row == len(GROUPS) - 1:
                axis.set_xlabel("nDCG@10 loss vs baseline (%)")
            if column == 0:
                axis.set_ylabel("APLT@10 gain vs baseline (%)")
            axis.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4)
    figure.suptitle(f"Seed-averaged {phase} curves")
    figure.savefig(output, dpi=130)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--phase", choices=("validation", "test"), default="validation")
    parser.add_argument("--max-loss", type=float, default=10.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plot(args.methods, args.phase, args.output, args.max_loss)


if __name__ == "__main__":
    main()
