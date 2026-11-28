"""Numbers and figures of the audience-step document.

Reads the saved curves and summaries of the exposure search (``--study``, by default
``harness.OUT``) and writes into ``--out``:
- numbers.txt: every table used in the document, recomputed from the per-checkpoint curves;
- figures/*.pdf and figures/*.png: the trade-off curves.
Nothing is evaluated here: the script only reads files that already exist.

    PYTHONPATH=. python -m scripts.exposure.document_figures --out <document folder>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.exposure import harness

STUDY = harness.OUT
RUNS = STUDY / "runs"
GROUPS = {"ml100k_temporal": "MovieLens 100K", "amazon_temporal": "Amazon Video Games",
          "lastfm_provided": "LastFM"}
MODELS = {"bpr": "MF-BPR", "mf_softmax": "MF-softmax", "lightgcn": "LightGCN-BPR",
          "lightgcn_softmax": "LightGCN-softmax"}
METHODS = {
    "step": "x084_fair_audience_uniform_candidates",
    "uniform": "x063_uniform_tail_bonus_control",
    "additive": "ref_item_additive_raw",
    "att_norm": "ref_attenuation_norm_preserve",
    "residual": "ref_calib_residual_r3",
    "user_side": "x001_tail_mass_gradient",
    "A2": "x069_unweighted_audience_alone",
    "A3": "x068_log_audience_alone",
    "A4": "x067_fair_audience_alone",
    "exp1": "x085_log_audience_uniform_candidates",
    "unit_users": "x086_fair_audience_uniform_unit_users",
    "no_weight": "x087_audience_uniform_unweighted",
    "grad_length": "x088_fair_audience_uniform_gradient_length",
    "cand100": "x089_fair_audience_uniform_100",
    "cand400": "x090_fair_audience_uniform_400",
    "cand_all": "x091_fair_audience_uniform_all_candidates",
    "all_items": "x092_fair_audience_uniform_all_items",
    "graded_user": "x093_graded_bonus_user_scale",
    "graded_global": "x094_graded_bonus_global_scale",
    "pc": "x095_popularity_compensation_b0",
}
BUDGETS = (0.0, 1.0, 5.0)
THESIS_STYLES = {"step": ("audience step", "#D55E00", "-"),
                 "additive": ("additive steering, raw", "#0072B2", "-"),
                 "att_norm": ("attenuation, norm-preserving", "#009E73", "-"),
                 "residual": ("residual", "#CC79A7", "-")}
BONUS_STYLES = {"step": ("audience step", "#D55E00", "-"),
                "uniform": ("uniform bonus", "#0072B2", "-"),
                "graded_global": ("graded bonus", "#009E73", "-"),
                "pc": ("Popularity Compensation", "#CC79A7", "-")}


def set_study(study: Path) -> None:
    """Read the curves and summaries from ``study`` instead of ``harness.OUT``."""
    global STUDY, RUNS
    STUDY, RUNS = Path(study), Path(study) / "runs"


def curves(method, phase):
    files = sorted((RUNS / METHODS[method] / phase).glob("*.tsv"))
    return [pd.read_csv(f, sep="\t").sort_values("alpha") for f in files]


def gain(df, budget):
    """Absolute APLT@10 gain at an nDCG@10 loss budget, interpolated on the curve of one checkpoint."""
    n0, a0 = df.nDCG_binary.iloc[0], df.APLT.iloc[0]
    loss = (100 * (1 - df.nDCG_binary / n0)).to_numpy()
    absolute = (df.APLT - a0).to_numpy()
    best = max([0.0] + [g for l, g in zip(loss, absolute) if l <= budget + 1e-12])
    for k in range(len(loss) - 1):
        x, y = loss[k], loss[k + 1]
        if (x - budget) * (y - budget) < 0:
            value = absolute[k] + (budget - x) / (y - x) * (absolute[k + 1] - absolute[k])
            best = max(best, value)
    return best, loss.max()


def table(phase, methods):
    rows = []
    for method in methods:
        for df in curves(method, phase):
            for budget in BUDGETS:
                value, reach = gain(df, budget)
                rows.append(dict(method=method, group=df.group.iloc[0], model=df.model.iloc[0],
                                 seed=df.seed.iloc[0], budget=budget, gain=value, reach=reach,
                                 ndcg0=df.nDCG_binary.iloc[0], aplt0=df.APLT.iloc[0]))
    return pd.DataFrame(rows)


def report(phase, out, methods=tuple(METHODS)):
    data = table(phase, methods)
    if data.empty:
        return
    present = [m for m in methods if m in set(data.method)]
    print(f"\n################ {phase.upper()} ################", file=out)
    counts = data[data.budget == 5].groupby("method").size().to_dict()
    print("checkpoints per method:", {m: counts[m] for m in present}, file=out)
    short = data[(data.budget == 5) & (data.reach < 5)].groupby(["method", "group"]).size()
    print("curves that do not reach 5% loss:", short.to_dict(), file=out)
    base = data[(data.method == "step") & (data.budget == 5)]
    print("\nbaseline nDCG@10 and APLT@10 (mean of 5 seeds)", file=out)
    print(base.groupby(["group", "model"])[["ndcg0", "aplt0"]].mean().round(4).to_string(), file=out)
    print("\nbaseline per dataset", file=out)
    print(base.groupby("group")[["ndcg0", "aplt0"]].mean().round(4).to_string(), file=out)
    for budget in BUDGETS:
        pivot = data[data.budget == budget].pivot_table(index=["group", "model", "seed"],
                                                        columns="method", values="gain")[present]
        print(f"\n=== budget {budget:g}%: mean absolute APLT@10 gain per dataset", file=out)
        print(pivot.groupby(level=0).mean().round(4).T.to_string(), file=out)
        print(f"\n=== budget {budget:g}%: step against each method, checkpoints won by the step "
              "(ties), mean relative difference of the other method", file=out)
        for other in present:
            if other == "step":
                continue
            cells = []
            for group in GROUPS:
                a, b = pivot["step"].xs(group, level=0), pivot[other].xs(group, level=0)
                rel = ((b / a - 1) * 100).replace([np.inf, -np.inf], np.nan).mean()
                cells.append(f"{group.split('_')[0]} {int((a > b).sum())}/20 "
                             f"({int((a == b).sum())}) {rel:+.1f}%")
            total = int((pivot["step"] > pivot[other]).sum())
            print(f"{other:14s} " + " | ".join(cells) + f" | total {total}/60", file=out)
    pivot = data[data.budget == 5].pivot_table(index=["group", "model", "seed"], columns="method",
                                               values="gain")[present]
    print("\n=== 5%: mean absolute gain per dataset and model", file=out)
    keep = [m for m in ("step", "A4", "uniform", "additive", "att_norm", "residual", "user_side",
                        "graded_user", "graded_global", "pc") if m in present]
    print(pivot[keep].groupby(level=[0, 1]).mean().round(4).to_string(), file=out)
    for other in ("additive", "uniform", "residual", "pc"):
        if other in present:
            wins = (pivot["step"] > pivot[other]).groupby(level=[0, 1]).sum()
            print(f"\nstep against {other}: seeds won out of 5", file=out)
            print(wins.unstack().to_string(), file=out)


def cohorts(out):
    cols = ["aplt", "lt_distinct_share", "lt_distinct", "gini", "lt_top100_share", "slots_niche",
            "corr_tail", "lt_precision", "tv", "coverage", "replaced"]
    sources = {"validation": [STUDY / "cohort_metrics/dataset_means.tsv",
                              STUDY / "cohort_metrics/addendum/validation/dataset_means.tsv"],
               "test": [STUDY / "cohort_metrics/test/dataset_means.tsv",
                        STUDY / "cohort_metrics/addendum/test/dataset_means.tsv"]}
    for control in sorted((STUDY / "cohort_metrics/controls").glob("*")):
        for phase in ("validation", "test"):
            for candidate in (control / phase / "dataset_means.tsv", control / "dataset_means.tsv"):
                if candidate.exists() and (phase == "validation" or "test" in str(candidate)):
                    sources[phase].append(candidate)
    for phase, files in sources.items():
        frames = []
        for f in files:
            if f.exists():
                frame = pd.read_csv(f, sep="\t")
                frame["source"] = str(f.relative_to(STUDY))
                frames.append(frame)
        data = pd.concat(frames).drop_duplicates(["budget", "group", "method"], keep="last")
        print(f"\n################ COHORT MEASURES, {phase.upper()} ################", file=out)
        for budget in (5.0, 1.0):
            part = data[data.budget == budget].set_index(["group", "method"])[cols].round(4)
            print(f"\n--- equal loss {budget:g}%", file=out)
            print(part.to_string(), file=out)


def figure(name, phase, methods, folder: Path):
    """Trade-off curves of ``methods`` (key to label, colour, dash), saved in ``folder``."""
    width = 14.85 / 2.54
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm",
                         "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(4, 3, figsize=(width, 7.2))
    for row, model in enumerate(MODELS):
        for col, group in enumerate(GROUPS):
            ax = axes[row, col]
            base = None
            for key, (label, color, dash) in methods.items():
                frames = [df for df in curves(key, phase)
                          if df.group.iloc[0] == group and df.model.iloc[0] == model]
                if not frames:
                    continue
                mean = pd.concat(frames).groupby("alpha")[["nDCG_binary", "APLT"]].mean()
                base = mean.iloc[0]
                mean = mean[mean.nDCG_binary >= 0.85 * base.nDCG_binary]
                ax.plot(mean.nDCG_binary, mean.APLT, color=color, linestyle=dash, linewidth=1.1,
                        label=label)
            ax.plot(base.nDCG_binary, base.APLT, "o", color="black", markersize=3.5,
                    label="no intervention", zorder=5)
            ax.axvline(0.95 * base.nDCG_binary, color="gray", linewidth=0.5, linestyle=":")
            ax.tick_params(length=2, pad=1.5)
            ax.grid(alpha=0.25, linewidth=0.4)
            if row == 0:
                ax.set_title(GROUPS[group])
            if col == 0:
                ax.set_ylabel(f"{MODELS[model]}\nAPLT@10")
            if row == 3:
                ax.set_xlabel("nDCG@10")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.6)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf")
    fig.savefig(folder / f"{name}.png", dpi=170)
    plt.close(fig)


def has(method, phase):
    return len(list((RUNS / METHODS[method] / phase).glob("*.tsv"))) == 60


def build(out: Path) -> None:
    """numbers.txt and the figures of the document, written into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "numbers.txt", "w") as numbers:
        for phase in ("test", "validation"):
            complete = []
            for method in METHODS:
                if has(method, phase):
                    complete.append(method)
                else:
                    print(f"{phase}: {method} has no complete curves, skipped", file=numbers)
            report(phase, numbers, tuple(complete))
        cohorts(numbers)
    figure("tradeoff_test", "test", THESIS_STYLES, out / "figures")
    for phase in ("validation", "test"):
        if all(has(m, phase) for m in BONUS_STYLES):
            figure(f"bonus_{phase}", phase, BONUS_STYLES, out / "figures")
    print("done", file=sys.stderr)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", type=Path, default=STUDY,
                        help="folder of the exposure search (runs/, cohort_metrics/)")
    parser.add_argument("--out", type=Path, required=True,
                        help="document folder that receives numbers.txt and figures/")
    args = parser.parse_args(argv)
    set_study(args.study)
    build(args.out)


if __name__ == "__main__":
    main()
