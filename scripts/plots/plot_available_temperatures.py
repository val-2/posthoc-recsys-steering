#!/usr/bin/env python3
"""Plot saved temperature curves for available backbones, without scoring.

Reuse the thesis paired layout, summaries and axis limits. Missing SASRec data
are declared, never filled with another model or a single-temperature curve.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from scripts.common import softmax_gpu_common as common
from scripts.plots import plot_backbone_comparison as plotting
from scripts.plots import plot_publication_temperature_tradeoffs as temperature

ROOT = common.ROOT
OUT = ROOT / "experiments/steering/available_temperature_comparisons"
METHODS = temperature.METHODS
ALPHAS = common.six.PROFILE
CMAP = LinearSegmentedColormap.from_list(
    "yellow_red_black", ["#f5d36a", "#e32722", "#101010"]
)
COLORS = dict(zip(METHODS[:-1], [to_hex(CMAP(float(x))) for x in np.linspace(0, 1, 7)]))
COLORS["residual_uniform"] = "#101010"


def plot_pair(before, after, group, model, *, family="temperature", output_dir=OUT):
    if family == "temperature":
        methods, grids, labels, colors = (
            METHODS,
            dict.fromkeys(METHODS, ALPHAS),
            temperature.LABELS,
            COLORS,
        )
        legend_order, columns = temperature.LEGEND_ORDER, 4
    elif family == "six":
        methods, grids, labels, colors = (
            common.six.METHODS,
            common.six.GRIDS,
            common.six.LABELS,
            common.six.COLORS,
        )
        legend_order, columns = methods, 3
    else:
        raise ValueError("Unknown comparison family")
    frames = [before, after]
    if (
        set(before.seed) != set(after.seed)
        or before.epochs.iloc[0] != after.epochs.iloc[0]
    ):
        raise ValueError("Unmatched seed or training budget")
    summaries = [plotting.summary(f, methods, grids) for f in frames]
    xlim, ylim = plotting.shared_limits(tuple(summaries), methods)
    fig, axes = plotting.figure_layout()
    audits = []
    for side, (frame, mean) in enumerate(zip(frames, summaries)):
        for row, (metric, label) in enumerate(common.six.covariance.METRICS):
            ax = axes[row, side]
            for method in methods:
                curve = mean[mean.method.eq(method)].sort_values("alpha")
                style = (
                    "--"
                    if method in ("axis_original", "residual_uniform")
                    else "-."
                    if method == "axis_attenuation_norm_preserve"
                    else "-"
                )
                ax.plot(
                    curve.ndcg_binary_loss_pct,
                    curve[metric],
                    color=colors[method],
                    linewidth=2,
                    linestyle=style,
                    label=labels[method],
                    marker="o" if method == "profile_euclidean" else None,
                    markersize=2.5,
                )
            ax.axvline(5, color="#94a3b8", linestyle=":", linewidth=1)
            ax.axvline(0, color="#cbd5e1", linewidth=0.8)
            ax.scatter([0], [0], color="#111827", s=20, zorder=5)
            xticks = MaxNLocator(nbins=5).tick_values(*xlim)
            ax.set_xticks(
                np.unique(
                    np.r_[xticks[(xticks >= xlim[0]) & (xticks <= xlim[1])], 12.0]
                )
            )
            ax.set_yticks(MaxNLocator(nbins=5).tick_values(*ylim[metric]))
            ax.set(
                xlim=xlim,
                ylim=ylim[metric],
                title=label,
                xlabel="Binary nDCG@10 loss (%)" if side == 0 else "",
            )
            common.six.covariance.configure(ax)
            if side:
                left = axes[row, 0]
                assert (
                    ax.get_xlim() == left.get_xlim()
                    and ax.get_ylim() == left.get_ylim()
                )
                np.testing.assert_array_equal(ax.get_xticks(), left.get_xticks())
                np.testing.assert_array_equal(ax.get_yticks(), left.get_yticks())
                audits.append(
                    dict(
                        metric=metric,
                        xlim=list(ax.get_xlim()),
                        ylim=list(ax.get_ylim()),
                        xticks=ax.get_xticks().tolist(),
                        yticks=ax.get_yticks().tolist(),
                        paired=True,
                        xlabels=[left.get_xlabel(), ax.get_xlabel()],
                    )
                )
        bounds = axes[0, side].get_position()
        seeds = "five seeds" if frame.seed.nunique() == 5 else "seed 42 (pilot)"
        fig.text(
            (bounds.x0 + bounds.x1) / 2,
            0.892,
            f"{model} | {'BPR' if side == 0 else 'Softmax'} loss\nmax {int(frame.epochs.iloc[0])} epochs | {seeds}\n"
            + plotting.baseline_text(frame),
            ha="center",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            linespacing=1.5,
        )
    title = (
        "Residual candidate temperature"
        if family == "temperature"
        else "Six post-hoc steering methods"
    )
    fig.suptitle(
        f"{model} | {title}\n{common.TITLES[group]}",
        y=0.99,
        fontsize=17,
        fontweight="bold",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [methods.index(m) for m in legend_order]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.952),
        ncol=columns,
        frameon=False,
        fontsize=10,
    )
    footer = (
        "Yellow: low temperature. Red: intermediate. Black: x4; dashed black: uniform weights. Each loss has its own baseline."
        if family == "temperature"
        else "Negative x: higher accuracy. Higher y: larger metric benefit. Frozen encoder states; each loss has its own baseline; seed 42."
    )
    fig.text(0.5, 0.012, footer, ha="center", fontsize=9, color="#64748b")
    directory = output_dir / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    name = f"report-loss-{group}-{model.lower()}-{family}.png"
    path = directory / name
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return dict(
        group=group,
        model=model,
        filename=name,
        path=str(path.relative_to(ROOT)),
        sha256=common.sha(path),
        rows=5,
        columns=2,
        seeds=sorted(int(s) for s in before.seed.unique()),
        axis_audit=audits,
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [common.OUT / "all_results.tsv", common.REVISION / "bpr_results.tsv"]
    sources = {str(p.relative_to(ROOT)): common.sha(p) for p in paths}
    softmax, bpr = [common.table(p) for p in paths]
    figures = []
    for group in common.GROUPS:
        for name, model in common.BACKBONES.items():
            pair = [
                f[
                    f.group.eq(group)
                    & f.model.eq(name)
                    & f.family.eq("temperature")
                    & f.top_k.eq(10)
                ]
                for f in (bpr, softmax)
            ]
            if pair[0].empty and pair[1].empty:
                continue
            if any(f.empty for f in pair):
                raise ValueError("Only one loss available for a matched pair")
            figures.append(plot_pair(*pair, group, model))
    sasrec = (
        ROOT / "experiments/steering/sasrec_gpu_pilot/temperature_sweep/results.tsv"
    )
    missing = []
    if sasrec.exists():
        audit = common.read(sasrec.parent / "complete.json")
        assert audit["passed"] and audit["no_training"] and audit["no_selection"]
        assert common.sha(sasrec) == audit["outputs"]["results.tsv"]
        frame = common.table(sasrec)
        figures.append(
            plot_pair(
                *[
                    frame[frame.loss.eq(loss) & frame.top_k.eq(10)]
                    for loss in ("bpr", "softmax")
                ],
                "ml100k_temporal",
                "SASRec",
            )
        )
        sources[str(sasrec.relative_to(ROOT))] = common.sha(sasrec)
    else:
        missing.append("SASRec 100K: CUDA temperature sweep not available yet")
    for name, expected in sources.items():
        assert common.sha(ROOT / name) == expected
    common.save(
        OUT / "figures.json",
        dict(
            passed=True,
            figures=figures,
            sources=sources,
            palette=COLORS,
            no_training=True,
            no_scoring_on_host=True,
            missing=missing,
        ),
    )
    lines = [
        "# Temperature plots for the available models",
        "Index of separate plot variants: same curves and checkpoints, yellow–red–black gradient with increasing temperature. They do not replace the PNGs already in the report. BPR on the left, softmax on the right; five metrics, with identical axes and ticks in each row. The PNGs come from the thesis plotting code, with no new training or CPU scoring.",
        "Temperatures: 0.5, 1, 1.5, 2, 2.5, 3, 4 and uniform weights; alpha 0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8. The test curves are descriptive. Solid black = 4×, dashed black = uniform. MF and LightGCN: five seeds. SASRec: only the 100K temporal pilot with seed 42, with no extrapolation to other datasets.",
        "For readability the x axis stops at a 12% nDCG loss and still shows the gains left of zero; the full data stay in the source TSVs. The nine original report figures are unchanged and the new SASRec PNG is only in this folder: nothing is inserted into or replaced in the report automatically.",
    ]
    for item in figures:
        lines += [
            f"## {common.TITLES[item['group']]} — {item['model']}",
            f"![{item['model']}](figures/{item['filename']})",
        ]
    lines.extend(missing)
    (OUT / "README.md").write_text("\n\n".join(lines) + "\n")
    print(f"Rendered {len(figures)} paired PNGs; missing: {missing}")


if __name__ == "__main__":
    main()
