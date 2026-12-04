"""Figures of chapter 5, drawn from the tables of the analysis blocks.

Every figure reads only `--results DIR`, which is either a run directory of `scripts.thesis` or the
saved tables in `results/thesis` (same layout: one subfolder per block). Vector PDFs at the text
width of the thesis; some figures also get a PNG copy for quick viewing. Panels: datasets in
columns, models in rows. Black dot: model without intervention. All curves and bars are means of
the five seeds on the test set.

Figures (file names as in the thesis):
- curves_{steering,attenuation}_{softmax,bpr}_{APLT,ARP,ItemCoverage,Gini,PopREO}.pdf: metric
  against nDCG@10 along the grid of each method, with the re-ranking baselines (curves);
- temperature_tradeoff_{softmax,bpr}.pdf, temperature_replaced.pdf: residual at the temperatures
  t (temperature);
- directions_tradeoff_{softmax,bpr}.pdf: the direction controls (direction_controls);
- candidates_tradeoff_{softmax,bpr}.pdf: 200 against 500 candidates (candidates);
- cohorts_{tv,ndcg}_{softmax,bpr}.pdf, cohorts_deciles_<dataset>.pdf: residual by user cohort at
  the points selected on validation (selection_cohorts, cohort_deciles);
- user_shares_{tv,ndcg}.pdf: share of users whose TV or nDCG@10 goes up, stays, goes down
  (user_shares);
- r0r3_tradeoff_{softmax,bpr}.pdf, r0r3_replaced.pdf, r0r3_tv.pdf: the variants R0-R3 of the
  residual (dense_grid, list_changes, calibration_tv);
- angular_plane_ml100k_mf_bpr.pdf: long-tail items in the angular steering plane (angular_plane).

`tradeoff`, `with_baselines`, `FAMILIES` and `GROUPS` are also used by
`scripts.exposure.thesis_steering_figures`.

    python -m scripts.thesis.figures --results results/thesis --out OUT
"""
import argparse
import functools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WIDTH = 14.85 / 2.54  # text width of the thesis, inches
DATASETS = {"ml100k_temporal": "MovieLens 100K", "ml1m_temporal": "MovieLens 1M",
            "amazon_temporal": "Amazon Video Games", "lastfm_provided": "LastFM"}
FILES = {"ml100k_temporal": "ml100k", "ml1m_temporal": "ml1m", "amazon_temporal": "amazon", "lastfm_provided": "lastfm"}
MODELS = {"mf_softmax": "MF-softmax", "lightgcn_softmax": "LightGCN-softmax",
          "bpr": "MF-BPR", "lightgcn": "LightGCN-BPR"}
GROUPS = {"softmax": ["mf_softmax", "lightgcn_softmax"], "bpr": ["bpr", "lightgcn"]}
X_FLOOR = 0.85  # left edge of the trade-off panels, as a fraction of the baseline nDCG
LABEL = {"nDCG_binary": "nDCG@10", "APLT": "APLT@10", "ARP": "ARP@10", "ItemCoverage": "Item Coverage@10",
         "Gini": "Gini@10", "PopREO": "PopREO@10"}
COHORT_NAMES = {"niche": "niche", "intermediate": "intermediate", "mainstream": "mainstream"}
SHORT = ["niche", "interm.", "mainstr."]
RULES = {"nDCG_rule": ("nDCG rule", "#0072B2"), "APLT_rule": ("APLT rule", "#E69F00")}

_BASE_RC = {"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.titlesize": 8,
            "axes.labelsize": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42}
# Curves (trade-off and along-alpha figures) and bars (cohorts and user shares) use slightly
# different tick and legend sizes; the R0-R3 figures take the curve ticks and the bar legend.
CURVES_RC = {**_BASE_RC, "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.1}
BARS_RC = {**_BASE_RC, "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
R0R3_RC = {**_BASE_RC, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.1}


def styled(rc):
    """Draw and save the figure with the rcParams `rc` on top of the matplotlib defaults."""
    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            with plt.rc_context(rc):
                return function(*args, **kwargs)
        return wrapper
    return decorate


def read(results, block, name, **kwargs):
    return pd.read_csv(Path(results) / block / name, sep="\t", **kwargs)


def row_label(ax, name, ylabel):
    """Y label of the first panel of a row; the row name becomes a title above the row (see layout_rows)."""
    ax.set_ylabel(ylabel)
    ax.row_name = name


def layout_rows(fig, rect=(0, 0, 1, 1), h_pad=0.6, w_pad=0.4):
    """tight_layout with room for a bold title above each row of panels, centered on the row."""
    named = [ax for ax in fig.axes if hasattr(ax, "row_name")]
    size = FontProperties(size=plt.rcParams["axes.titlesize"]).get_size_in_points()
    height = 1.6 * size / (fig.get_figheight() * 72)
    fig.tight_layout(rect=(rect[0], rect[1], rect[2], rect[3] - height), h_pad=h_pad + 2.0, w_pad=w_pad)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    for first in named:
        row = [ax for ax in fig.axes if ax.get_subplotspec() is not None
               and ax.get_subplotspec().rowspan.start == first.get_subplotspec().rowspan.start]
        top = max(ax.get_tightbbox(renderer).y1 for ax in row)
        left, right = min(ax.get_position().x0 for ax in row), max(ax.get_position().x1 for ax in row)
        y = to_fig.transform((0, top))[1] + 0.3 * size / (fig.get_figheight() * 72)
        fig.text((left + right) / 2, y, first.row_name, ha="center", va="bottom", fontweight="bold",
                 fontsize=size)


def save(fig, path, png=False):
    fig.savefig(path)
    if png:
        fig.savefig(path.with_suffix(".png"), dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------- trade-off curves


def strip(styles):
    return {n: {k: v for k, v in s.items() if k != "label_text"} for n, s in styles.items()}


@styled(CURVES_RC)
def tradeoff(frame, key, styles, models, path, metric="APLT", param="alpha", marked=None, legend_cols=4,
             extra_handles=(), keep_panels=False):
    """Metric against nDCG@10, one curve per value of `key`, each ordered by `param`.

    With keep_panels, legend rows beyond two make the figure taller instead of the panels shorter."""
    labels = [s.get("label_text", n) for n, s in styles.items()]
    styles = strip(styles)
    rows = int(np.ceil((len(styles) + 1 + min(len(extra_handles), 1)) / legend_cols))
    height = 1.75 * len(models) + 0.65
    if keep_panels and rows > 2:
        height *= (1 - 0.035 - 0.035 * 2) / (1 - 0.035 - 0.035 * rows)
    fig, axes = plt.subplots(len(models), len(DATASETS), figsize=(WIDTH, height), squeeze=False)
    for r, model in enumerate(models):
        for c, group in enumerate(DATASETS):
            ax = axes[r, c]
            x = frame[frame.group.eq(group) & frame.model.eq(model)]
            base = x[x.is_base].iloc[0]
            shown = []
            for name, style in styles.items():
                y = x[x[key].eq(name)].sort_values(param)
                if y.empty:
                    continue
                line, = ax.plot(y.nDCG_binary, y[metric], **{"linestyle": "-", "zorder": 2, **style})
                np.testing.assert_allclose(line.get_ydata(), y[metric].to_numpy())
                if marked:
                    m = y[y[param].isin(marked)]
                    ax.plot(m.nDCG_binary, m[metric], "o", color=style["color"], markersize=2.2, zorder=3)
                shown.append(y)
            ax.axvline(base.nDCG_binary, color="black", linestyle=(0, (3, 2)), linewidth=0.6, zorder=1)
            ax.plot(base.nDCG_binary, base[metric], "o", color="black", markersize=3.4, zorder=4)
            left = X_FLOOR * base.nDCG_binary
            inside = pd.concat(shown)
            inside = inside[inside.nDCG_binary.ge(left)]
            right = inside.nDCG_binary.max()
            pad = 0.04 * (right - left)
            ax.set_xlim(left, right + pad)
            top, bottom = max(inside[metric].max(), base[metric]), min(inside[metric].min(), base[metric])
            span = (top - bottom) or abs(top) * 0.1 or 1
            ax.set_ylim(bottom - 0.05 * span, top + 0.05 * span)
            ax.tick_params(length=2, pad=1.5)
            ax.xaxis.set_major_locator(plt.MaxNLocator(2))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.set_title(DATASETS[group])
            if c == 0:
                row_label(ax, MODELS[model], LABEL[metric])
            if r == len(models) - 1:
                ax.set_xlabel("nDCG@10")
    handles = [Line2D([], [], **{"linestyle": "-", **s}) for s in styles.values()]
    handles += [Line2D([], [], color="black", marker="o", linestyle="none", markersize=3.4), *extra_handles[0:1]]
    labels += ["base model"] + list(extra_handles[1:2])
    rows = int(np.ceil(len(handles) / legend_cols))
    fig.legend(handles, labels, loc="lower center", ncol=legend_cols, frameon=False, handlelength=1.8,
               columnspacing=1.0, bbox_to_anchor=(0.5, 0))
    layout_rows(fig, rect=(0, 0.035 + 0.035 * rows, 1, 1), h_pad=0.6, w_pad=0.4)
    save(fig, path, png=True)


@styled(CURVES_RC)
def along_alpha(frame, key, styles, path, value="replaced_share", ylabel="replaced (%)", scale=100):
    fig, axes = plt.subplots(4, len(DATASETS), figsize=(WIDTH, 5.0), sharex=True, sharey=True)
    for r, model in enumerate(MODELS):
        for c, group in enumerate(DATASETS):
            ax = axes[r, c]
            x = frame[frame.group.eq(group) & frame.model.eq(model)]
            for name, style in styles.items():
                y = x[x[key].eq(name)].sort_values("alpha")
                ax.plot(y.alpha, scale * y[value], **{"linestyle": "-", **strip({0: style})[0]})
            ax.set_xlim(0, 0.8)
            ax.set_ylim(0, 100)
            ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
            ax.set_yticks([0, 50, 100])
            ax.grid(alpha=0.25, linewidth=0.4)
            ax.tick_params(length=2, pad=1.5)
            ax.set_title(DATASETS[group])
            if c == 0:
                row_label(ax, MODELS[model], ylabel)
            if r == 3:
                ax.set_xlabel(r"$\alpha$")
    handles = [Line2D([], [], **{"linestyle": "-", **strip({0: s})[0]}) for s in styles.values()]
    labels = [s.get("label_text", n) for n, s in styles.items()]
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False, bbox_to_anchor=(0.5, 0))
    rows = int(np.ceil(len(labels) / 5))
    layout_rows(fig, rect=(0, 0.03 + 0.03 * rows, 1, 1), h_pad=0.5, w_pad=0.4)
    save(fig, path, png=True)


# ---------------------------------------------------------------- curves (methods of chapter 3)
RESIDUAL_STYLE = dict(color="#CC79A7", linewidth=1.4, label_text="residual ($t = 1$)")
FAMILIES = {
    "steering": {
        "additive_raw": dict(color="#0072B2", label_text="additive raw"),
        "additive_normalized": dict(color="#56B4E9", label_text="additive normalized"),
        "angular_raw+": dict(color="#D55E00", label_text=r"angular raw, $\theta > 0$"),
        "angular_raw-": dict(color="#D55E00", linestyle=(0, (3, 1.5)), label_text=r"angular raw, $\theta < 0$"),
        "angular_normalized+": dict(color="#009E73", label_text=r"angular norm., $\theta > 0$"),
        "angular_normalized-": dict(color="#009E73", linestyle=(0, (3, 1.5)), label_text=r"angular norm., $\theta < 0$"),
        "residual": RESIDUAL_STYLE},
    "attenuation": {
        "attenuation_simple": dict(color="#0072B2", label_text="simple"),
        "attenuation_norm_preserving": dict(color="#56B4E9", label_text="norm-preserving"),
        "attenuation_covariance": dict(color="#D55E00", label_text="covariance-aware"),
        "attenuation_covariance_b": dict(color="#E69F00", label_text=r"covariance-aware on $b$"),
        "residual": RESIDUAL_STYLE},
    "reranking": {
        "mmr": dict(color="#0072B2", label_text="MMR"),
        "xquad_binary": dict(color="#D55E00", label_text="xQuAD binary"),
        "xquad_smooth": dict(color="#E69F00", label_text="xQuAD smooth"),
        "residual": RESIDUAL_STYLE},
}

# Re-ranking baselines drawn in the steering and attenuation figures: greys with distinct
# dash patterns, thinner than the methods and below them (zorder 1.5, above the base line).
BASELINE_STYLES = {
    "mmr": dict(color="#8c8c8c", linewidth=0.9, zorder=1.5, label_text="MMR (baseline)"),
    "xquad_binary": dict(color="#404040", linewidth=0.9, linestyle=(0, (4, 1.5, 1, 1.5)), zorder=1.5,
                         label_text="xQuAD binary (baseline)"),
    "xquad_smooth": dict(color="#404040", linewidth=1.0, linestyle=(0, (1, 1.2)), zorder=1.5,
                         label_text="xQuAD smooth (baseline)"),
}
CURVE_METRICS = ("APLT", "ARP", "ItemCoverage", "Gini", "PopREO")


def with_baselines(styles):
    """Family styles with the baselines after the methods and before the residual."""
    methods = {n: s for n, s in styles.items() if n != "residual"}
    return {**methods, **BASELINE_STYLES, "residual": styles["residual"]}


def curves_frame(results):
    """Curves means with one curve per sign of the angle for the angular methods."""
    frame = read(results, "curves", "curves_means.tsv")
    frame["is_base"] = frame.param.eq(0) & frame.method.eq("residual")
    parts = [frame[~frame.method.str.startswith("angular")].assign(curve=lambda f: f.method)]
    for method in ("angular_raw", "angular_normalized"):
        x = frame[frame.method.eq(method)]
        parts.append(x[x.param.ge(0)].assign(curve=method + "+"))
        parts.append(x[x.param.le(0)].assign(curve=method + "-"))
    return pd.concat(parts, ignore_index=True)


def curves(results, out):
    frame = curves_frame(results)
    for family in ("steering", "attenuation"):
        styles = with_baselines(FAMILIES[family])
        for loss, models in GROUPS.items():
            for metric in CURVE_METRICS:
                tradeoff(frame, "curve", styles, models, out / f"curves_{family}_{loss}_{metric}.pdf", metric=metric,
                         param="param", legend_cols=4 if family != "attenuation" else 3, keep_panels=True)


# ---------------------------------------------------------------- temperature, directions, candidates
T_ORDER = ["0.5", "1", "1.5", "2", "2.5", "3", "4"]
D_STYLES = {
    "residual": dict(color="#CC79A7", label_text=r"$h_u - m_u$ (residual)"),
    "history": dict(color="#0072B2", label_text=r"$h_u$"),
    "neg_candidates": dict(color="#D55E00", label_text=r"$-m_u$"),
    "history_catalog": dict(color="#009E73", label_text=r"$h_u - \bar q$"),
    "permuted": dict(color="#6b6b6b", label_text=r"$h_{\psi(u)} - m_u$"),
    "mean_history": dict(color="#E69F00", label_text=r"$\bar h - m_u$"),
}
E_STYLES = {
    200: dict(color="#CC79A7", label_text="200 candidates"),
    500: dict(color="#0072B2", linestyle=(0, (4, 1.5)), label_text="500 candidates"),
}
MARKED = [0.2, 0.4, 0.8]


def temperature_styles():
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#f2d64b", "#d7301f", "#000000"])
    styles = {t: dict(color=cmap(i / (len(T_ORDER) - 1)), label_text=f"$t = {t}$") for i, t in enumerate(T_ORDER)}
    styles["uniform"] = dict(color="#4a90c2", linestyle=(0, (4, 1.5)), label_text="uniform")
    return styles


def temperature(results, out):
    frame = read(results, "temperature", "curves_means.tsv", dtype={"t": str})
    frame = frame[frame.phase.eq("test")]
    frame["is_base"] = frame.alpha.eq(0) & frame.t.eq("1")
    styles = temperature_styles()
    for loss, models in GROUPS.items():
        tradeoff(frame, "t", styles, models, out / f"temperature_tradeoff_{loss}.pdf", marked=MARKED, legend_cols=5)
    along_alpha(frame, "t", styles, out / "temperature_replaced.pdf")


def directions(results, out):
    frame = read(results, "direction_controls", "curves_means.tsv")
    frame["is_base"] = frame.alpha.eq(0) & frame.control.eq("residual")
    for loss, models in GROUPS.items():
        tradeoff(frame, "control", D_STYLES, models, out / f"directions_tradeoff_{loss}.pdf", marked=MARKED,
                 legend_cols=4)


def candidates(results, out):
    frame = read(results, "candidates", "curves_means.tsv")
    frame = frame[frame.phase.eq("test")]
    frame["is_base"] = frame.alpha.eq(0) & frame.candidates.eq(200)
    for loss, models in GROUPS.items():
        tradeoff(frame, "candidates", E_STYLES, models, out / f"candidates_tradeoff_{loss}.pdf", marked=MARKED,
                 legend_cols=3)


# ---------------------------------------------------------------- cohorts
BASE = ("base model", "black")
HISTORY = ("history", "#009E73")
# Height of the 2x4 figures: two of them, with their captions, share one float page in chapter 5.
PANEL_HEIGHT = 3.4
LEGEND_SPACE = 0.21  # inches kept at the bottom for the legend


def bar_style(ax):
    ax.tick_params(length=2, pad=1.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.4)
    ax.set_axisbelow(True)


def patch_legend(fig, entries):
    fig.legend([Patch(color=color) for _, color in entries], [name for name, _ in entries],
               loc="lower center", ncol=len(entries), frameon=False, bbox_to_anchor=(0.5, 0))


@styled(BARS_RC)
def cohort_panels(out, name, draw, ylabel, entries):
    """One figure for the softmax models and one for the BPR models: models in rows, datasets in columns."""
    for loss, models in GROUPS.items():
        fig, axes = plt.subplots(2, len(DATASETS), figsize=(WIDTH, PANEL_HEIGHT), sharex=True)
        for r, model in enumerate(models):
            for c, group in enumerate(DATASETS):
                ax = axes[r, c]
                draw(ax, group, model)
                ax.set_xticks(range(3))
                ax.set_xticklabels(SHORT, rotation=30, ha="right", rotation_mode="anchor")
                bar_style(ax)
                ax.set_title(DATASETS[group])
                if c == 0:
                    row_label(ax, MODELS[model], ylabel)
        patch_legend(fig, entries)
        layout_rows(fig, rect=(0, LEGEND_SPACE / PANEL_HEIGHT, 1, 1), h_pad=0.8, w_pad=0.6)
        save(fig, out / f"{name}_{loss}.pdf")


@styled(BARS_RC)
def deciles(results, out, c):
    """One figure per dataset: models in rows, cohorts in columns, deciles on the x axis."""
    d = read(results, "cohort_deciles", "deciles_means.tsv")
    assert len(d) == 4 * len(DATASETS) * 3 * 4
    columns = [f"d{k}" for k in range(1, 11)]
    np.testing.assert_allclose(d[columns].sum(1), 1)
    # The mean TV of each cohort recomputed with the decile shares equals the one of the cohort tables.
    check = d[d.config.isin(RULES)].merge(c, left_on=["group", "model", "cohort", "config"],
                                         right_on=["group", "model", "cohort", "rule"])
    assert len(check) == 4 * len(DATASETS) * 3 * 2
    np.testing.assert_allclose(check.tv, check.tv_residual, atol=1e-12)
    series = {"baseline": BASE, **RULES, "history": HISTORY}
    x = np.arange(1, 11)
    for group in DATASETS:
        fig, axes = plt.subplots(4, len(COHORT_NAMES), figsize=(WIDTH, 6.4), sharex=True, sharey="row")
        for r, model in enumerate(MODELS):
            rows = d[d.group.eq(group) & d.model.eq(model)]
            top = 100 * rows[columns].to_numpy().max()
            for k, cohort in enumerate(COHORT_NAMES):
                ax = axes[r, k]
                for j, (config, (_, color)) in enumerate(series.items()):
                    y = rows[rows.cohort.eq(cohort) & rows.config.eq(config)]
                    assert len(y) == 1
                    ax.bar(x + (j - 1.5) * 0.21, 100 * y[columns].to_numpy().ravel(), 0.21, color=color)
                ax.set_xticks(x)
                ax.set_xlim(0.4, 10.6)
                ax.set_ylim(0, 1.08 * top)
                bar_style(ax)
                ax.set_title(COHORT_NAMES[cohort])
                if k == 0:
                    row_label(ax, MODELS[model], "number of items (%)")
                if r == 3:
                    ax.set_xlabel("popularity decile")
        patch_legend(fig, list(series.values()))
        layout_rows(fig, rect=(0, 0.03, 1, 1), h_pad=0.8, w_pad=0.6)
        save(fig, out / f"cohorts_deciles_{FILES[group]}.pdf")


def cohorts(results, out):
    c = read(results, "selection_cohorts", "cohorts_means.tsv")
    assert len(c) == 4 * len(DATASETS) * 3 * 2
    c["x"] = c.cohort.map({n: i for i, n in enumerate(COHORT_NAMES)})

    def tv(ax, group, model):
        x = c[c.group.eq(group) & c.model.eq(model)]
        base = x[x.rule.eq("nDCG_rule")].sort_values("x")
        other = x[x.rule.eq("APLT_rule")].sort_values("x")
        np.testing.assert_allclose(base.tv_baseline.to_numpy(), other.tv_baseline.to_numpy())
        ax.bar(base.x - 0.27, base.tv_baseline, 0.27, color=BASE[1])
        for k, (rule, (_, color)) in enumerate(RULES.items()):
            y = x[x.rule.eq(rule)].sort_values("x")
            bars = ax.bar(y.x + k * 0.27, y.tv_residual, 0.27, color=color)
            np.testing.assert_allclose([b.get_height() for b in bars], y.tv_residual.to_numpy())
        ax.set_ylim(0, 0.75)
        ax.set_yticks([0, 0.25, 0.5, 0.75])

    cohort_panels(out, "cohorts_tv", tv, "TV", [BASE] + list(RULES.values()))

    def ndcg(ax, group, model):
        x = c[c.group.eq(group) & c.model.eq(model)]
        for k, (rule, (_, color)) in enumerate(RULES.items()):
            y = x[x.rule.eq(rule)].sort_values("x")
            ax.bar(y.x + (k - 0.5) * 0.36, 100 * (y.nDCG_residual / y.nDCG_baseline - 1), 0.36, color=color)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        if x.alpha.eq(0).all():
            ax.set_ylim(-1, 1)
            ax.text(1, 0.75, r"$\alpha = 0$ selected" "\nin every seed", ha="center", va="center",
                    transform=ax.get_xaxis_transform(), fontsize=7.5)

    cohort_panels(out, "cohorts_ndcg", ndcg, r"$\Delta$nDCG@10 (%)", list(RULES.values()))
    deciles(results, out, c)


# ---------------------------------------------------------------- user shares
SHARES_HEIGHT = 5.4
SHARES_LEGEND_SPACE = 0.36  # inches kept at the bottom for the two-row legend
HATCHES = {"nDCG_rule": ("nDCG rule (left)", None), "APLT_rule": ("APLT rule (right)", "////")}


@styled(BARS_RC)
def user_shares_figure(frame, columns, path):
    """columns: {column: (label, color)} stacked from the bottom; two bars per cohort, one per rule."""
    fig, axes = plt.subplots(4, len(DATASETS), figsize=(WIDTH, SHARES_HEIGHT), sharex=True)
    for r, model in enumerate(MODELS):
        for c, group in enumerate(DATASETS):
            ax = axes[r, c]
            x = frame[frame.group.eq(group) & frame.model.eq(model)]
            for k, (rule, (_, hatch)) in enumerate(HATCHES.items()):
                y = x[x.rule.eq(rule)].set_index("cohort").loc[list(COHORT_NAMES)]
                bottom = np.zeros(len(y))
                for col, (_, color) in columns.items():
                    ax.bar(np.arange(3) + (k - 0.5) * 0.4, 100 * y[col], 0.36, bottom=bottom, color=color,
                           edgecolor="white", linewidth=0.3, hatch=hatch)
                    bottom += 100 * y[col].to_numpy()
            ax.set_ylim(0, 100)
            ax.set_xticks(range(3))
            ax.set_xticklabels(SHORT, rotation=30, ha="right", rotation_mode="anchor")
            ax.tick_params(length=2, pad=1.5)
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.grid(axis="y", alpha=0.25, linewidth=0.4)
            ax.set_axisbelow(True)
            ax.set_title(DATASETS[group])
            if c == 0:
                row_label(ax, MODELS[model], "users (%)")
    handles = [Patch(color=color) for _, color in columns.values()]
    handles += [Patch(facecolor="white", edgecolor="#333333", linewidth=0.6, hatch=h) for _, h in HATCHES.values()]
    labels = [name for name, _ in columns.values()] + [name for name, _ in HATCHES.values()]
    order = [0, 3, 1, 4, 2]  # matplotlib fills columns first: colours on the first row, rules on the second
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0),
               columnspacing=1.2, handlelength=1.6)
    layout_rows(fig, rect=(0, SHARES_LEGEND_SPACE / SHARES_HEIGHT, 1, 1), h_pad=0.6, w_pad=0.5)
    save(fig, path, png=True)


def user_shares(results, out):
    frame = read(results, "user_shares", "user_shares_means.tsv")
    frame = frame[frame.cohort.isin(COHORT_NAMES)]
    user_shares_figure(frame, {"tv_down": ("closer to history", "#009E73"), "tv_same": ("same TV", "#d9d9d9"),
                               "tv_up": ("further from history", "#D55E00")}, out / "user_shares_tv.pdf")
    user_shares_figure(frame, {"ndcg_up": ("nDCG@10 up", "#009E73"), "ndcg_same": ("unchanged", "#d9d9d9"),
                               "ndcg_down": ("down", "#D55E00")}, out / "user_shares_ndcg.pdf")


# ---------------------------------------------------------------- R0-R3
R0R3_MODELS = {"bpr": "MF-BPR", "lightgcn": "LightGCN-BPR", "mf_softmax": "MF-softmax",
               "lightgcn_softmax": "LightGCN-softmax"}
R0R3_COLORS = {"R0": "#6b6b6b", "R1": "#0072B2", "R2": "#E69F00", "R3": "#CC79A7"}
R0R3_MARKED = [0.1, 0.2, 0.4, 0.8]
R0R3_EXTRA = [1.0, 2.0, 4.0, 8.0]
# Points cited in chapter 5 that must be visible: (group, model, method, alpha). On MovieLens 1M
# with LightGCN-BPR, R2 and R3 at alpha = 0.2 lose more than 15% of nDCG@10 and fall left of the
# panel, so the alpha = 0.2 points are required on the other three datasets only.
CITED = [("lastfm_provided", "mf_softmax", "R0", 0.58)] + [
    (g, m, v, 0.2) for g in DATASETS if g != "ml1m_temporal" for m in R0R3_MODELS for v in ("R2", "R3")]


def no_loss_peaks(curves):
    """Largest APLT among points with mean nDCG at least the baseline, per case and variant."""
    rows = []
    for (g, m), x in curves.groupby(["group", "model"]):
        base = x[x.alpha.eq(0)].iloc[0]
        for v, y in x[x.alpha.gt(0)].groupby("method"):
            ok = y[y.nDCG_binary.ge(base.nDCG_binary)]
            if len(ok):
                rows.append((g, m, v, ok.loc[ok.APLT.idxmax(), "alpha"]))
    return rows


@styled(R0R3_RC)
def r0r3_tradeoff(curves, models, path):
    fig, axes = plt.subplots(len(models), len(DATASETS), figsize=(WIDTH, 1.75 * len(models) + 0.5))
    visible = set(CITED) | set(no_loss_peaks(curves))
    for r, model in enumerate(models):
        for c, group in enumerate(DATASETS):
            ax = axes[r, c]
            x = curves[curves.group.eq(group) & curves.model.eq(model)]
            base = x[x.alpha.eq(0)].iloc[0]
            for method, color in R0R3_COLORS.items():
                y = x[x.method.eq(method)].sort_values("alpha")
                line, = ax.plot(y.nDCG_binary, y.APLT, "-", color=color, zorder=2)
                np.testing.assert_array_equal(line.get_xdata(), y.nDCG_binary.to_numpy())
                np.testing.assert_array_equal(line.get_ydata(), y.APLT.to_numpy())
                m = y[y.alpha.isin(R0R3_MARKED)]
                ax.plot(m.nDCG_binary, m.APLT, "o", color=color, markersize=2.6, zorder=3)
                e = y[y.alpha.isin(R0R3_EXTRA)]
                ax.plot(e.nDCG_binary, e.APLT, "o", markerfacecolor="white", markeredgecolor=color,
                        markeredgewidth=0.8, markersize=3.0, zorder=3)
            ax.axvline(base.nDCG_binary, color="black", linestyle=(0, (3, 2)), linewidth=0.6, zorder=1)
            ax.plot(base.nDCG_binary, base.APLT, "o", color="black", markersize=3.4, zorder=4)
            left = X_FLOOR * base.nDCG_binary
            inside = x[x.nDCG_binary.ge(left)]
            right = inside.nDCG_binary.max()
            pad = 0.04 * (right - left)
            ax.set_xlim(left, right + pad)
            top, bottom = inside.APLT.max(), min(inside.APLT.min(), base.APLT)
            ax.set_ylim(bottom - 0.05 * (top - bottom), top + 0.05 * (top - bottom))
            for g, mo, v, a in visible:
                if (g, mo) == (group, model):
                    p = x[x.method.eq(v) & np.isclose(x.alpha, a)].iloc[0]
                    assert left <= p.nDCG_binary <= right + pad, (g, mo, v, a)
            ax.tick_params(length=2, pad=1.5)
            ax.xaxis.set_major_locator(plt.MaxNLocator(2))
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.set_title(DATASETS[group])
            if c == 0:
                row_label(ax, R0R3_MODELS[model], "APLT@10")
            if r == len(models) - 1:
                ax.set_xlabel("nDCG@10")
    handles = [Line2D([], [], color=col, marker="o", markersize=2.6) for col in R0R3_COLORS.values()]
    handles += [Line2D([], [], color="black", marker="o", linestyle="none", markersize=3.4),
                Line2D([], [], color="grey", marker="o", markerfacecolor="white", linestyle="none", markersize=3.0)]
    labels = list(R0R3_COLORS) + ["base model", r"$\alpha \in \{1, 2, 4, 8\}$"]
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, handlelength=1.6,
               columnspacing=1.0, bbox_to_anchor=(0.5, 0))
    layout_rows(fig, rect=(0, 0.07, 1, 1), h_pad=0.6, w_pad=0.4)
    save(fig, path)


@styled(R0R3_RC)
def r0r3_replaced(shares, path):
    fig, axes = plt.subplots(4, len(DATASETS), figsize=(WIDTH, 5.0), sharex=True, sharey=True)
    for r, model in enumerate(R0R3_MODELS):
        for c, group in enumerate(DATASETS):
            ax = axes[r, c]
            x = shares[shares.group.eq(group) & shares.model.eq(model)]
            for method, color in R0R3_COLORS.items():
                y = x[x.method.eq(method)].sort_values("alpha")
                line, = ax.plot(y.alpha, 100 * y.replaced_share, "-", color=color)
                np.testing.assert_allclose(line.get_ydata(), 100 * y.replaced_share.to_numpy())
            ax.set_xscale("symlog", linthresh=0.05, linscale=0.6)
            ax.set_xlim(0, 8)
            ax.set_ylim(0, 100)
            ax.set_xticks([0, 0.05, 0.2, 0.8, 2, 8])
            ax.set_xticklabels(["0", "0.05", "0.2", "0.8", "2", "8"])
            ax.set_yticks([0, 50, 100])
            ax.grid(alpha=0.25, linewidth=0.4)
            ax.tick_params(length=2, pad=1.5)
            ax.set_title(DATASETS[group])
            if c == 0:
                row_label(ax, R0R3_MODELS[model], "replaced (%)")
            if r == 3:
                ax.set_xlabel(r"$\alpha$")
    handles = [Line2D([], [], color=col) for col in R0R3_COLORS.values()]
    fig.legend(handles, list(R0R3_COLORS), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0))
    layout_rows(fig, rect=(0, 0.04, 1, 1), h_pad=0.5, w_pad=0.4)
    save(fig, path)


@styled(R0R3_RC)
def r0r3_tv(tv, path):
    """TV between history and list along alpha; each panel is cut at 1.25 times the baseline."""
    fig, axes = plt.subplots(4, len(DATASETS), figsize=(WIDTH, 5.4), sharex=True)
    for r, model in enumerate(R0R3_MODELS):
        for c, group in enumerate(DATASETS):
            ax = axes[r, c]
            x = tv[tv.group.eq(group) & tv.model.eq(model)]
            base = x[x.alpha.eq(0)].tv.iloc[0]
            assert np.allclose(x[x.alpha.eq(0)].tv, base)
            for method, color in R0R3_COLORS.items():
                y = x[x.method.eq(method)].sort_values("alpha")
                line, = ax.plot(y.alpha, y.tv, "-", color=color, zorder=2)
                np.testing.assert_array_equal(line.get_ydata(), y.tv.to_numpy())
            ax.axhline(base, color="black", linestyle=(0, (3, 2)), linewidth=0.6, zorder=1)
            ax.set_xscale("symlog", linthresh=0.05, linscale=0.6)
            ax.set_xlim(0, 8)
            low = x.tv.min()
            ax.set_ylim(low - 0.08 * (base - low), 1.25 * base)
            ax.set_xticks([0, 0.05, 0.2, 0.8, 2, 8])
            ax.set_xticklabels(["0", "0.05", "0.2", "0.8", "2", "8"])
            ax.yaxis.set_major_locator(plt.MaxNLocator(4))
            ax.grid(alpha=0.25, linewidth=0.4)
            ax.tick_params(length=2, pad=1.5)
            ax.set_title(DATASETS[group])
            if c == 0:
                row_label(ax, R0R3_MODELS[model], "TV")
            if r == 3:
                ax.set_xlabel(r"$\alpha$")
    handles = [Line2D([], [], color=col) for col in R0R3_COLORS.values()]
    handles.append(Line2D([], [], color="black", linestyle=(0, (3, 2)), linewidth=0.6))
    fig.legend(handles, list(R0R3_COLORS) + ["base model"], loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0))
    layout_rows(fig, rect=(0, 0.04, 1, 1), h_pad=0.5, w_pad=0.4)
    save(fig, path)


def r0r3(results, out):
    dense = read(results, "dense_grid", "curves_means.tsv")
    dense = dense[dense.phase.eq("test")].drop(columns="phase")
    r0r3_tradeoff(dense, ["bpr", "lightgcn"], out / "r0r3_tradeoff_bpr.pdf")
    r0r3_tradeoff(dense, ["mf_softmax", "lightgcn_softmax"], out / "r0r3_tradeoff_softmax.pdf")
    r0r3_replaced(read(results, "list_changes", "replaced_means.tsv"), out / "r0r3_replaced.pdf")
    r0r3_tv(read(results, "calibration_tv", "tv_means.tsv"), out / "r0r3_tv.pdf")


# ---------------------------------------------------------------- angular plane
HEAD, TAIL = "#D55E00", "#0072B2"
PLANE_HEIGHT = 2.45
PLANE_CASE = ("ml100k_temporal", "bpr")
PLANE_SLUG = {"mf_softmax": "mf_softmax", "lightgcn_softmax": "lightgcn_softmax", "bpr": "mf_bpr",
              "lightgcn": "lightgcn_bpr"}


def plane_panel(ax, d, moved_c1, moved_c2, title):
    head, tail = d["is_head"], ~d["is_head"]
    faded = moved_c1 is not None
    ax.scatter(d["c1"][head], d["c2"][head], s=2, color=HEAD, alpha=0.15 if faded else 0.45, lw=0, rasterized=True)
    ax.scatter(d["c1"][tail], d["c2"][tail], s=2, color=TAIL, alpha=0.15 if faded else 0.45, lw=0, rasterized=True)
    before = np.array([d["c1"][tail].mean(), d["c2"][tail].mean()])
    if faded:
        s = d["sample"]
        ax.quiver(d["c1"][s], d["c2"][s], moved_c1[s] - d["c1"][s], moved_c2[s] - d["c2"][s], angles="xy",
                  scale_units="xy", scale=1, width=0.0025, headwidth=4, headlength=4.5, color="#333333", alpha=0.45)
        after = np.array([moved_c1[tail].mean(), moved_c2[tail].mean()])
        if np.linalg.norm(after - before) > 0:
            ax.annotate("", xy=after, xytext=before, arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1))
        ax.scatter(*after, s=26, color="black", zorder=5)
    ax.scatter(*before, s=26, facecolor="white", edgecolor="black", lw=1, zorder=6)
    ax.axhline(0, color="grey", lw=0.4, zorder=0)
    ax.axvline(0, color="grey", lw=0.4, zorder=0)
    ax.set_title(title, fontsize=8)
    ax.tick_params(length=2, pad=1.5)


def plane_points(results, group, model):
    """Item coordinates and reading points of one case, as written by the angular_plane block."""
    meta = [m for m in json.loads((Path(results) / "angular_plane/plane_points.json").read_text())
            if (m["group"], m["model"]) == (group, model)]
    assert len(meta) == 1, (group, model)
    meta = meta[0]
    frame = read(results, "angular_plane", "plane_points.tsv", float_precision="round_trip")
    frame = frame[frame.group.eq(group) & frame.model.eq(model) & frame.seed.eq(meta["seed"])].sort_values("item")
    assert frame.item.to_numpy().tolist() == list(range(len(frame)))
    d = {k: frame[k].to_numpy() for k in ("c1", "c2")}
    d["is_head"] = frame.is_head.to_numpy(dtype=bool)
    d["sample"] = np.flatnonzero(frame.sampled.to_numpy(dtype=bool))
    for name in ("additive", "angular"):
        d[f"{name}_c1"], d[f"{name}_c2"] = frame[f"{name}_c1"].to_numpy(), frame[f"{name}_c2"].to_numpy()
    return d, meta


@styled(CURVES_RC)
def angular_plane(results, out):
    """Three panels with the coordinates along b_1 and b_2: (a) no intervention, (b) additive raw,
    (c) angular raw at their reading points; arrows for the 200 sampled long-tail items and for
    the long-tail centroid (MovieLens 100K, MF-BPR, first seed, raw variant)."""
    group, model = PLANE_CASE
    d, meta = plane_points(results, group, model)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, PLANE_HEIGHT), sharex=True, sharey=True)
    theta = float(meta["theta"])
    plane_panel(axes[0], d, None, None, "(a) base model")
    plane_panel(axes[1], d, d["additive_c1"], d["additive_c2"], rf"(b) additive raw, $\alpha = {float(meta['alpha']):g}$")
    plane_panel(axes[2], d, d["angular_c1"], d["angular_c2"], rf"(c) angular raw, $\theta = {theta:g}^\circ$")
    s = d["sample"]
    xs = np.concatenate([d["c1"], d["additive_c1"][s], d["angular_c1"][s]])
    ys = np.concatenate([d["c2"], d["additive_c2"][s], d["angular_c2"][s]])
    pad = lambda v: (v.min() - 0.04 * np.ptp(v), v.max() + 0.04 * np.ptp(v))  # noqa: E731
    axes[0].set_xlim(*pad(xs))
    axes[0].set_ylim(*pad(ys))
    axes[1].set_xlabel(r"coordinate along $b_1$ (popularity direction)")
    axes[0].set_ylabel(r"coordinate along $b_2$")
    handles = [Line2D([], [], marker="o", ls="", color=HEAD, markersize=3.5, label="short-head"),
               Line2D([], [], marker="o", ls="", color=TAIL, markersize=3.5, label="long-tail"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="black", markersize=5,
                      label="long-tail centroid"),
               Line2D([], [], marker="o", ls="", color="black", markersize=5, label="long-tail centroid, moved")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0), handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.6)
    save(fig, out / f"angular_plane_{FILES[group]}_{PLANE_SLUG[model]}.pdf", png=True)


FIGURES = {"curves": curves, "temperature": temperature, "directions": directions, "candidates": candidates,
           "cohorts": cohorts, "user_shares": user_shares, "r0r3": r0r3, "angular_plane": angular_plane}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="run directory or results/thesis")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("which", nargs="*", choices=list(FIGURES), help="figure groups (default: all)")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.which or FIGURES:
        FIGURES[name](args.results, args.out)
    print("WROTE", len(list(args.out.glob("*.pdf"))), "PDFs to", args.out, flush=True)


if __name__ == "__main__":
    main()
