"""Compact RQ1 overview figure of chapter 5 (summary_aplt_ndcg.pdf).

Chapter 5 (Section 5.1.1) needs a single readable summary figure comparing the
best-performing variant of each post-hoc family (raw additive steering,
norm-preserving attenuation, xQuAD smooth and the personal residual with t = 1)
on APLT@10 against nDCG@10. Plotting one representative model (MF-BPR) across
all four datasets in a 2x2 grid keeps the body figure readable while the full
16-case curves move to Appendix A.1.

Reads the 5-seed test means of the curves block, curves/curves_means.tsv, from a run directory
of `scripts.thesis` or from results/thesis (same layout).

    python -m scripts.plots.plot_thesis_summary_rq1 --results results/thesis --out summary_aplt_ndcg.pdf
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


GROUPS = [
    ("ml100k_temporal", "MovieLens 100K"),
    ("ml1m_temporal", "MovieLens 1M"),
    ("amazon_temporal", "Amazon Video Games"),
    ("lastfm_provided", "LastFM"),
]
MODEL = "bpr"
MODEL_LABEL = "MF-BPR"

MAIN_METHODS = [
    ("additive_raw", "Raw additive steering", "#0072B2", 1.35),
    ("attenuation_norm_preserving", "Norm-preserving attenuation", "#009E73", 1.35),
    ("xquad_smooth", "xQuAD smooth", "#D98300", 1.35),
    ("residual", "Personal residual ($t = 1$)", "#8C1D5C", 1.85),
]
EPS = 1e-12
CUT = 0.85

plt.rcParams.update(
    {
        "font.size": 8.5,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "legend.fontsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
    }
)


def visible_segment(x: np.ndarray, y: np.ndarray, low: float) -> tuple[np.ndarray, np.ndarray]:
    px = np.concatenate([np.linspace(a, b, 50) for a, b in zip(x[:-1], x[1:])])
    py = np.concatenate([np.linspace(a, b, 50) for a, b in zip(y[:-1], y[1:])])
    mask = px >= low
    return px[mask], py[mask]


def operating_point(df: pd.DataFrame, base_ndcg: float, share: float) -> pd.Series:
    ok = df[df["nDCG_binary"] >= share * base_ndcg * (1 - EPS)]
    return ok.loc[ok["APLT"].idxmax()]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="run directory or results/thesis")
    parser.add_argument("--out", type=Path, required=True, help="output PDF")
    args = parser.parse_args(argv)
    raw = pd.read_csv(args.results / "curves" / "curves_means.tsv", sep="\t")
    method_ids = [m[0] for m in MAIN_METHODS]
    data = raw[(raw["model"] == MODEL) & (raw["method"].isin(method_ids))].copy()

    fig, axes = plt.subplots(2, 2, figsize=(15.5 / 2.54, 11.6 / 2.54))
    axes_flat = axes.ravel()

    for idx, (group_id, group_title) in enumerate(GROUPS):
        ax = axes_flat[idx]
        xs, ys = [], []
        base_ndcg = None
        base_aplt = None

        for method_id, _, color, lw in MAIN_METHODS:
            df = data[(data["group"] == group_id) & (data["method"] == method_id)].sort_values("param")
            base = df[df["param"] == 0.0].iloc[0]
            base_ndcg = float(base["nDCG_binary"])
            base_aplt = float(base["APLT"])
            low = CUT * base_ndcg

            x = df["nDCG_binary"].to_numpy()
            y = df["APLT"].to_numpy()
            vx, vy = visible_segment(x, y, low)
            xs.append(vx)
            ys.append(vy)

            z = 4 if method_id == "residual" else 3
            ax.plot(x, y, color=color, linewidth=lw, zorder=z)

            p0 = operating_point(df, base_ndcg, 1.0)
            p5 = operating_point(df, base_ndcg, 0.95)
            if p0["param"] > 0.0:
                ax.plot(
                    p0["nDCG_binary"],
                    p0["APLT"],
                    marker="o",
                    markersize=4.2,
                    markerfacecolor="white",
                    markeredgecolor=color,
                    markeredgewidth=1.1,
                    zorder=z + 2,
                )
            ax.plot(
                p5["nDCG_binary"],
                p5["APLT"],
                marker="s",
                markersize=4.0,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=0.5,
                zorder=z + 2,
            )

        xs_all = np.concatenate(xs)
        ys_all = np.concatenate(ys)
        low = CUT * base_ndcg
        dx = xs_all.max() - low
        dy = ys_all.max() - ys_all.min()
        ax.set_xlim(low, xs_all.max() + 0.07 * dx)
        ax.set_ylim(max(0.0, ys_all.min() - 0.06 * dy), ys_all.max() + 0.07 * dy)

        ax.axvline(base_ndcg, color="0.35", linewidth=0.75, linestyle="--", zorder=1)
        ax.axvline(0.95 * base_ndcg, color="0.65", linewidth=0.75, linestyle=":", zorder=1)
        ax.plot(base_ndcg, base_aplt, "o", color="black", markersize=4.5, zorder=7)

        ax.set_title(f"{group_title} ({MODEL_LABEL})", pad=4)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.tick_params(length=2.5, pad=2)
        ax.grid(alpha=0.25, linewidth=0.45)
        if idx in (0, 2):
            ax.set_ylabel("APLT@10")
        if idx in (2, 3):
            ax.set_xlabel("nDCG@10")

    method_handles = [
        Line2D([], [], color=color, linewidth=lw, label=label)
        for _, label, color, lw in MAIN_METHODS
    ]
    ref_handles = [
        Line2D([], [], linestyle="", marker="o", markersize=4.5, color="black", label="Base model"),
        Line2D([], [], color="0.35", linewidth=0.8, linestyle="--", label="Base nDCG@10"),
        Line2D([], [], color="0.65", linewidth=0.8, linestyle=":", label="5% nDCG@10 loss"),
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor="0.25",
            markeredgewidth=1.1,
            label="No-loss operating point",
        ),
        Line2D(
            [],
            [],
            linestyle="",
            marker="s",
            markersize=4.0,
            markerfacecolor="0.25",
            markeredgecolor="white",
            markeredgewidth=0.5,
            label="5%-loss operating point",
        ),
    ]

    fig.legend(
        handles=method_handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.095),
        columnspacing=1.8,
        handlelength=2.2,
    )
    fig.legend(
        handles=ref_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.004),
        columnspacing=1.2,
        handlelength=1.8,
    )
    fig.tight_layout(rect=(0, 0.185, 1, 1), h_pad=0.9, w_pad=0.9)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
