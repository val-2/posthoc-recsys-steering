"""APLT@10 against nDCG@10 on MovieLens100K with the random split.

The curves are those saved by ``evaluate.py`` in ``transfer/runs``: nothing is
evaluated here. Every panel is one model, validation in the first row and test
in the second. For every strength of a method nDCG@10 and APLT@10 are averaged
over the five seeds, and the curve joins the strengths in increasing order. It
is cut where its relative nDCG@10 loss first reaches 15%, with the last segment
interpolated at that loss. The dashed vertical lines mark 1% and 5% loss and
the black dot is the model without intervention.

``random_curves_all.png`` holds x084 (the audience step), x095 (Popularity
Compensation, beta = 0), A0 (uniform bonus), the raw additive, the
norm-preserving attenuation and the residual R3. ``random_curves_step.png``
holds only x084, x095 and A0.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.exposure import plot_curves
from scripts.exposure.transfer import common, summarize

OUT = common.OUT / "figures"
MAX_LOSS = 15.0
BUDGETS = (1.0, 5.0)
METHODS = {
    "x084_fair_audience_uniform_candidates": ("audience step (x084)", "#D55E00", "-"),
    "x095_popularity_compensation_b0": ("Popularity Compensation (x095)", "#CC79A7", "-"),
    "x063_uniform_tail_bonus_control": ("uniform bonus (A0)", "#0072B2", "-"),
    "ref_item_additive_raw": ("additive raw", "#56B4E9", "--"),
    "ref_attenuation_norm_preserve": ("norm-preserving attenuation", "#009E73", "-."),
    "ref_calib_residual_r3": ("residual R3", "#777777", "--"),
}
SHORT = tuple(METHODS)[:3]


def visible(case: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """nDCG@10 and APLT@10 of a mean curve up to the first 15% loss."""
    case = case.sort_values("alpha")
    loss = case["loss"].to_numpy()
    ndcg, aplt = case["nDCG_binary"].to_numpy(), case["APLT"].to_numpy()
    above = np.flatnonzero(loss > MAX_LOSS)
    if not len(above):
        return ndcg, aplt
    i = above[0]
    w = (MAX_LOSS - loss[i - 1]) / (loss[i] - loss[i - 1])
    return tuple(np.append(v[:i], v[i - 1] + w * (v[i] - v[i - 1])) for v in (ndcg, aplt))


def plot(names: tuple, curves: dict, output: str) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    for row, phase in enumerate(("validation", "test")):
        for column, model in enumerate(plot_curves.MODELS):
            axis = axes[row, column]
            for name in names:
                label, color, style = METHODS[name]
                case = curves[phase, name]
                x, y = visible(case[case["model"] == model])
                axis.plot(x, y, color=color, linestyle=style, linewidth=1.8, label=label)
            case = case[case["model"] == model]
            base = case[case["alpha"] == 0].iloc[0]
            axis.plot(
                base["nDCG_binary"], base["APLT"], "o", color="black", markersize=6,
                markeredgecolor="white", zorder=5, label="no intervention",
            )
            for budget in BUDGETS:
                x = base["nDCG_binary"] * (1 - budget / 100)
                axis.axvline(x, color="#6b7280", linewidth=0.9, linestyle="--", zorder=0)
                axis.text(
                    x, 0.985, f"{budget:g}%", transform=axis.get_xaxis_transform(), fontsize=8,
                    color="#4b5563", ha="center", va="top",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
                )
            axis.set_ylim(bottom=0)
            axis.margins(y=0.08)
            axis.set_title(f"{plot_curves.MODEL_LABELS[model]}, {phase}")
            axis.grid(alpha=0.25)
            if column == 0:
                axis.set_ylabel("APLT@10")
            if row == 1:
                axis.set_xlabel("nDCG@10")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False)
    figure.suptitle(
        "APLT@10 (higher is better), MovieLens100K, random split, mean over 5 seeds. "
        "Dashed lines: 1% and 5% nDCG@10 loss; curves cut at 15%"
    )
    OUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / output, dpi=150)
    plt.close(figure)


def main() -> None:
    jobs = summarize.plan_jobs([common.ML_GROUP])
    curves = {
        (phase, name): summarize.mean_curves(summarize.curves(name, phase, jobs))
        for phase in ("validation", "test")
        for name in METHODS
    }
    plot(tuple(METHODS), curves, "random_curves_all.png")
    plot(SHORT, curves, "random_curves_step.png")


if __name__ == "__main__":
    main()
