"""Trade-off curves on MovieLens 100K with the random split, validation and test.

Writes ``random_curves_all.png`` and ``random_curves_step_pc.png`` into ``--out`` and prints the
gains at 0%, 1% and 5% loss of nDCG@10.

    PYTHONPATH=. python -m scripts.exposure.document_random --out <document folder>/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.exposure.document_figures import MODELS, STUDY, gain

RUNS = STUDY / "transfer/runs"
OUT = Path("figures")
METHODS = {
    "audience step": ("x084_fair_audience_uniform_candidates", "#D55E00"),
    "Popularity Compensation": ("x095_popularity_compensation_b0", "#CC79A7"),
    "uniform bonus": ("x063_uniform_tail_bonus_control", "#0072B2"),
    "additive steering, raw": ("ref_item_additive_raw", "#56B4E9"),
    "attenuation, norm-preserving": ("ref_attenuation_norm_preserve", "#009E73"),
    "residual": ("ref_calib_residual_r3", "#999999"),
}


def curves(method, phase):
    files = sorted((RUNS / method / phase).glob("ml100k_random__*.tsv"))
    return [pd.read_csv(f, sep="\t").sort_values("alpha") for f in files]


def figure(name, methods, pdf=False):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 9})
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6))
    for row, phase in enumerate(("validation", "test")):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            for label in methods:
                method, color = METHODS[label]
                frames = [d for d in curves(method, phase) if d.model.iloc[0] == model]
                if not frames:
                    continue
                mean = pd.concat(frames).groupby("alpha")[["nDCG_binary", "APLT"]].mean()
                base = mean.iloc[0]
                mean = mean[mean.nDCG_binary >= 0.85 * base.nDCG_binary]
                ax.plot(mean.nDCG_binary, mean.APLT, color=color, linewidth=1.4, label=label)
            ax.plot(base.nDCG_binary, base.APLT, "o", color="black", markersize=4, label="no intervention")
            for loss in (0.99, 0.95):
                ax.axvline(loss * base.nDCG_binary, color="gray", linewidth=0.6, linestyle=":")
            ax.grid(alpha=0.25)
            ax.set_title(f"{MODELS[model]}, {phase}")
            if col == 0:
                ax.set_ylabel("APLT@10")
            if row == 1:
                ax.set_xlabel("nDCG@10")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("MovieLens 100K, random split, mean of five seeds. Dotted lines: 1% and 5% loss of nDCG@10",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    fig.savefig(OUT / f"{name}.png", dpi=150)
    if pdf:
        fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def numbers():
    for phase in ("validation", "test"):
        rows = []
        for label, (method, _) in METHODS.items():
            for d in curves(method, phase):
                for budget in (0.0, 1.0, 5.0):
                    value, reach = gain(d, budget)
                    rows.append(dict(method=label, model=d.model.iloc[0], seed=d.seed.iloc[0],
                                     budget=budget, gain=value, reach=reach))
        data = pd.DataFrame(rows)
        print("#####", phase, data[data.budget == 5].groupby("method").size().to_dict())
        print("not reaching 5%:", data[(data.budget == 5) & (data.reach < 5)].groupby("method").size().to_dict())
        for budget in (0.0, 1.0, 5.0):
            pivot = data[data.budget == budget].pivot_table(index=["model", "seed"], columns="method", values="gain")
            print(budget, "means", pivot.mean().round(4).to_dict())
            step = pivot["audience step"]
            print(budget, "step ahead (ties):", {o: (int((step > pivot[o]).sum()), int((step == pivot[o]).sum()))
                                                   for o in pivot.columns if o != "audience step"})
            rel = {o: round(float(((pivot[o] / step - 1) * 100).replace([np.inf, -np.inf], np.nan).mean()), 1)
                   for o in pivot.columns if o != "audience step"}
            print(budget, "other relative to step %:", rel)
        pivot = data[data.budget == 5].pivot_table(index=["model", "seed"], columns="method", values="gain")
        print(pivot.groupby(level=0).mean().round(4).to_string())


def main(argv=None) -> None:
    global RUNS, OUT
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, default=STUDY,
                        help="folder of the exposure search (transfer/runs/)")
    parser.add_argument("--out", type=Path, required=True, help="folder of the figures")
    args = parser.parse_args(argv)
    RUNS, OUT = args.study / "transfer/runs", args.out
    OUT.mkdir(parents=True, exist_ok=True)
    figure("random_curves_all", list(METHODS))
    figure("random_curves_step_pc", ["audience step", "Popularity Compensation", "uniform bonus"])
    numbers()


if __name__ == "__main__":
    main()
