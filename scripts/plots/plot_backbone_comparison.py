#!/usr/bin/env python3
"""Render paired historical/tuned trade-offs and, optionally, a report section.

Only six-method and temperature curves are compared. Metric panels are re-rendered
with matching axes. The Markdown report (see ``scripts.common.report_paths``) is
updated only when it exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from scripts.common.report_paths import REPORT, copy_to_report, report_enabled
from scripts.steering import refresh_matched_report_curves as curves
from scripts.steering import complete_optimized_six_method_curves as additional

OUT = additional.OUT
HEADING = "## Effect of backbone tuning on steering"
THEORY_HEADING = "## Training of the tuned backbones"
DATASETS = curves.variants.DATASETS
SPLITS = {
    "temporal": "temporal holdout per user",
    "random": "random holdout per user",
    "global_temporal": "global temporal holdout",
    "provided_test_random_validation": "provided test, random validation",
}
COLS = ["ndcg_binary_loss_pct", *[m for m, _ in curves.six.covariance.METRICS]]
X_MAX = 12.0


def summary(frame: pd.DataFrame, methods: tuple, grids: dict) -> pd.DataFrame:
    frame = frame[frame.method.isin(methods) & frame.top_k.eq(10)].copy()
    if frame.empty or frame.epochs.nunique() != 1:
        raise ValueError("Empty or mixed training-budget curve")
    if frame.duplicated(["seed", "method", "alpha"]).any():
        raise ValueError("Duplicate seed/parameter point")
    for seed in frame.seed.unique():
        for method in methods:
            if set(frame[frame.seed.eq(seed) & frame.method.eq(method)].alpha) != set(
                grids[method]
            ):
                raise ValueError(f"Incomplete sweep: {seed}/{method}")
    if not np.allclose(frame.ndcg_binary_loss_pct, -frame.ndcg_gain_pct):
        raise ValueError("Inconsistent nDCG gain/loss")
    if not np.allclose(frame.loc[frame.alpha.eq(0), COLS], 0.0, atol=1e-10):
        raise ValueError("Nonbaseline zero point")
    return frame.groupby(["method", "alpha"], as_index=False)[COLS].mean()


def shared_limits(summaries: tuple, methods: tuple) -> tuple:
    left = min(-1.2, min(float(s.ndcg_binary_loss_pct.min()) for s in summaries) - 0.5)
    xlim = (left, X_MAX)
    limits = {}
    for metric, _ in curves.six.covariance.METRICS:
        visible = [0.0]
        for data in summaries:
            visible.extend(
                data.loc[data.ndcg_binary_loss_pct.between(*xlim), metric].dropna()
            )
            # Include boundary crossings of segments, as in the original plotter.
            for method in methods:
                xy = (
                    data[data.method.eq(method)]
                    .sort_values("alpha")[[COLS[0], metric]]
                    .to_numpy()
                )
                for (x0, y0), (x1, y1) in zip(xy, xy[1:]):
                    for boundary in xlim:
                        if min(x0, x1) < boundary < max(x0, x1):
                            visible.append(y0 + (y1 - y0) * (boundary - x0) / (x1 - x0))
        low, high = min(visible), max(visible)
        pad = max((high - low) * 0.1, 0.1)
        limits[metric] = (low - pad, high + pad)
    return xlim, limits


def baseline_text(frame: pd.DataFrame) -> str:
    base = frame[frame.alpha.eq(0)].drop_duplicates("seed").nDCG_binary
    value = f"{base.mean():.6f}"
    value += f" +/- {base.std(ddof=1):.6f}" if len(base) > 1 else " (one seed)"
    return f"Baseline binary nDCG@10: {value}"


def figure_layout() -> tuple:
    """One metric per row, historical/tuned columns: exactly two panels per row."""
    fig, axes = plt.subplots(
        len(curves.six.covariance.METRICS), 2, figsize=(15, 22), squeeze=False
    )
    fig.subplots_adjust(
        left=0.075, right=0.98, bottom=0.04, top=0.84, wspace=0.07, hspace=0.40
    )
    for left, right in axes:
        left.set_xlabel("Binary nDCG@10 loss (%)")
        right.set_xlabel("")
    return fig, axes


def verify_same_split(
    before: pd.DataFrame, after: pd.DataFrame, model: str, family: str
) -> dict:
    if after.group.nunique() != 1:
        raise ValueError("Expected one tuned group")
    group = after.group.iloc[0]
    retained = family == "six_methods" and model == "bpr" and group != "ml100k_random"
    expected = None
    for run_id, seed in (
        before[["run_id", "seed"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        if family == "temperature":
            audit = curves.read(
                curves.temperature.OUT / "runs" / run_id / "complete.json"
            )
            hashes = {
                name: audit["identity"]["sources"][f"source/{name}"]
                for name in ("train.tsv", "validation.tsv", "test.tsv")
            }
        else:
            origin = curves.six.OUT if model == "bpr" else curves.light.OUT
            audit = curves.read(origin / "runs" / run_id / "checks.json")
            hashes = {
                name: audit["source_sha256"][name]
                for name in ("train.tsv", "validation.tsv", "test.tsv")
            }
        directory = (
            (curves.RETAINED if retained else curves.OUT)
            / "runs"
            / f"{group}_{model}_s{seed}"
        )
        new = curves.read(
            directory / ("residual_complete.json" if retained else "complete.json")
        )
        if any(
            value != new["identity"]["source"][name] for name, value in hashes.items()
        ):
            raise ValueError("Historical and tuned curves use different data splits")
        if expected is not None and expected != hashes:
            raise ValueError("Training seeds do not share the same data split")
        expected = hashes
    return expected


def plot_pair(
    before: pd.DataFrame,
    after: pd.DataFrame,
    dataset: str,
    split: str,
    model: str,
    family: str,
    *,
    output_dir=None,
    source_verifier=None,
    filename_suffix="",
    allow_epoch_increase=False,
) -> dict:
    before = before[before.top_k.eq(10)].copy()
    after = after[after.top_k.eq(10)].copy()
    if (
        before.empty
        or after.empty
        or before.epochs.nunique() != 1
        or after.epochs.nunique() != 1
    ):
        raise ValueError("Expected one epoch budget per side")
    historical_cap, tuned_cap = int(before.epochs.iloc[0]), int(after.epochs.iloc[0])
    if tuned_cap < historical_cap or (
        tuned_cap != historical_cap and not allow_epoch_increase
    ):
        raise ValueError(
            "Epoch budgets differ; identical historical/tuned epoch budgets required "
            "unless it is explicitly increased (never decreased)"
        )
    if set(after.seed) != set(curves.SEEDS):
        raise ValueError("Five tuned seeds are required")
    split_hashes = (source_verifier or verify_same_split)(before, after, model, family)
    if family == "six_methods":
        after["method"] = after.method.replace({"residual": "profile_euclidean"})
        methods, labels, colors = (
            curves.six.METHODS,
            curves.six.LABELS,
            curves.six.COLORS,
        )
        grids, order, columns = curves.six.GRIDS, curves.light.LEGEND_ORDER, 3
        title = "six post-hoc steering methods"
    else:
        methods, labels, colors = (
            curves.temperature.METHODS,
            curves.temperature.LABELS,
            curves.temperature.COLORS,
        )
        grids = dict.fromkeys(methods, (0.0, *curves.study.ALPHAS))
        order, columns, title = (
            curves.temperature.LEGEND_ORDER,
            4,
            "residual temperature",
        )
    means = (summary(before, methods, grids), summary(after, methods, grids))
    xlim, ylim = shared_limits(means, methods)
    fig, axes = figure_layout()
    ticks_x = MaxNLocator(nbins=5).tick_values(*xlim)
    ticks_x = np.unique(
        np.r_[ticks_x[(ticks_x >= xlim[0]) & (ticks_x <= xlim[1])], X_MAX]
    )
    axis_audit = []
    for side, data in enumerate(means):
        for index, (metric, label) in enumerate(curves.six.covariance.METRICS):
            ax = axes[index, side]
            for method in methods:
                line = data[data.method.eq(method)].sort_values("alpha")
                style = (
                    "--"
                    if method in ("axis_original", "residual_uniform")
                    else "-."
                    if method == "axis_attenuation_norm_preserve"
                    else "-"
                )
                ax.plot(
                    line.ndcg_binary_loss_pct,
                    line[metric],
                    color=colors[method],
                    linestyle=style,
                    linewidth=2.0,
                    marker="o" if method == "profile_euclidean" else None,
                    markersize=2.7,
                    label=labels[method],
                )
            ax.axvline(5, color="#dc2626", linestyle=":", linewidth=1.1)
            ax.axvline(0, color="#cbd5e1", linewidth=0.8)
            ax.scatter([0], [0], color="#111827", s=20, zorder=5)
            ticks_y = MaxNLocator(nbins=5).tick_values(*ylim[metric])
            ax.set_xticks(ticks_x)
            ax.set_yticks(ticks_y)
            ax.set(xlim=xlim, ylim=ylim[metric], title=label)
            curves.six.covariance.configure(ax)
            ax.tick_params(labelsize=9)
            if side:
                old_ax = axes[index, 0]
                if not (
                    ax.get_xlim() == old_ax.get_xlim()
                    and ax.get_ylim() == old_ax.get_ylim()
                    and np.array_equal(ax.get_xticks(), old_ax.get_xticks())
                    and np.array_equal(ax.get_yticks(), old_ax.get_yticks())
                ):
                    raise ValueError("Paired axes or ticks differ")
                axis_audit.append(
                    dict(
                        metric=metric,
                        xlim=ax.get_xlim(),
                        ylim=ax.get_ylim(),
                        xticks=ax.get_xticks().tolist(),
                        yticks=ax.get_yticks().tolist(),
                        row=index,
                        columns=[0, 1],
                        xlabels=[old_ax.get_xlabel(), ax.get_xlabel()],
                        identical_left_right=True,
                    )
                )
        frame = before if side == 0 else after
        seeds = "/".join(str(s) for s in sorted(frame.seed.unique()))
        bounds = axes[0, side].get_position()
        fig.text(
            (bounds.x0 + bounds.x1) / 2,
            0.892,
            ("Historical baseline" if side == 0 else "Validation-tuned baseline") + "\n"
            f"max {int(frame.epochs.iloc[0])} epochs | seeds {seeds}\n"
            + baseline_text(frame),
            ha="center",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            linespacing=1.5,
        )
    fig.suptitle(
        f"{DATASETS[dataset]} - {model.upper()} - {title}",
        y=0.986,
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.965,
        f"{SPLITS[split]}; binary nDCG@10; paired historical / tuned backbones",
        ha="center",
        color="#64748b",
        fontsize=11,
    )
    handles, names = axes[0, 0].get_legend_handles_labels()
    positions = [methods.index(m) for m in order]
    fig.legend(
        [handles[i] for i in positions],
        [names[i] for i in positions],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.949),
        ncol=columns,
        frameon=False,
        fontsize=10.5,
    )
    footnote = (
        "Different epoch caps: comparison includes increased training budget, not tuning alone."
        if historical_cap != tuned_cap
        else "Each row compares the same metric with identical axes and ticks."
    )
    fig.text(
        0.5,
        0.012,
        "Negative x: higher accuracy. Higher y: larger metric benefit. " + footnote,
        ha="center",
        fontsize=9.5,
        color="#64748b",
    )
    name = (
        f"report-{dataset}_{split}_{model}_{family}_baseline_pair{filename_suffix}.png"
    )
    path = (output_dir or OUT) / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    copy_to_report(path, name)
    residual = "profile_euclidean" if family == "six_methods" else "residual"
    illustration = []
    for frame in (before, after):
        point = frame[frame.method.eq(residual) & frame.alpha.eq(0.05)]
        illustration.append(
            dict(
                ndcg_gain_pct=float(point.ndcg_gain_pct.mean()),
                aplt_gain_pct=float(point.aplt_gain_pct.mean()),
            )
        )
    return dict(
        dataset=dataset,
        split=split,
        model=model,
        family=family,
        filename=name,
        historical_seeds=sorted(map(int, before.seed.unique())),
        tuned_seeds=sorted(map(int, after.seed.unique())),
        historical_epochs=int(before.epochs.iloc[0]),
        tuned_epochs=int(after.epochs.iloc[0]),
        budgets_matched=historical_cap == tuned_cap,
        layout=dict(
            rows=len(axes), columns=axes.shape[1], pairing="one metric per row"
        ),
        axes=axis_audit,
        split_sha256=split_hashes,
        residual_alpha005=illustration,
        sha256=curves.old.digest(path),
    )


def plot_current(frame, dataset, split, model, *, output_dir, filename_suffix=""):
    """Show new BPR curves without falsely pairing historical cap100 with150/300."""
    frame = frame.assign(method=frame.method.replace({"residual": "profile_euclidean"}))
    methods, labels, colors = curves.six.METHODS, curves.six.LABELS, curves.six.COLORS
    means = summary(frame, methods, curves.six.GRIDS)
    if set(frame.seed) != set(curves.SEEDS):
        raise ValueError("Five new BPR seeds required")
    xlim, ylim = shared_limits((means,), methods)
    fig, axes = plt.subplots(5, 1, figsize=(9, 20))
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.05, top=0.85, hspace=0.45)
    audits = []
    for ax, (metric, label) in zip(axes, curves.six.covariance.METRICS):
        for method in methods:
            line = means[means.method.eq(method)].sort_values("alpha")
            style = (
                "--"
                if method == "axis_original"
                else "-."
                if method == "axis_attenuation_norm_preserve"
                else "-"
            )
            ax.plot(
                line.ndcg_binary_loss_pct,
                line[metric],
                color=colors[method],
                linestyle=style,
                linewidth=2,
                label=labels[method],
            )
        ax.axvline(5, color="#dc2626", linestyle=":", linewidth=1.1)
        ax.axvline(0, color="#cbd5e1", linewidth=0.8)
        ax.scatter([0], [0], color="#111827", s=20, zorder=5)
        ax.set(
            xlim=xlim, ylim=ylim[metric], title=label, xlabel="Binary nDCG@10 loss (%)"
        )
        curves.six.covariance.configure(ax)
        audits.append(dict(metric=metric, xlim=ax.get_xlim(), ylim=ax.get_ylim()))
    fig.suptitle(
        f"{DATASETS[dataset]} - {model.upper()}\nSix post-hoc steering methods",
        y=0.985,
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.94,
        f"{SPLITS[split]}; five seeds; max {int(frame.epochs.iloc[0])} epochs\n"
        + baseline_text(frame)
        + "\nNew Linux series only; historical cap100 kept separately",
        ha="center",
        va="top",
        fontsize=10,
        linespacing=1.5,
    )
    handles, names = axes[0].get_legend_handles_labels()
    positions = [methods.index(m) for m in curves.light.LEGEND_ORDER]
    fig.legend(
        [handles[i] for i in positions],
        [names[i] for i in positions],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    name = f"report-{dataset}_{split}_{model}_six_methods_current{filename_suffix}.png"
    path = output_dir / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    copy_to_report(path, name)
    return dict(
        dataset=dataset,
        split=split,
        model=model,
        family="six_methods",
        paired=False,
        filename=name,
        layout=dict(rows=5, columns=1),
        axes=audits,
        tuned_epochs=int(frame.epochs.iloc[0]),
        sha256=curves.old.digest(path),
    )


def load_sources() -> tuple:
    optimized, _ = curves.load_bundle()
    sources = {
        "historical_six": curves.six.OUT / "all_results.tsv",
        "historical_lightgcn": curves.light.OUT / "all_results.tsv",
        "historical_temperature": curves.temperature.OUT / "all_results.tsv",
        "optimized": curves.OUT / "all_results.tsv",
        "retained_max100": curves.RETAINED / "all_results.tsv",
    }
    historical = pd.concat(
        [
            pd.read_csv(sources["historical_six"], sep="\t").assign(model="bpr"),
            pd.read_csv(sources["historical_lightgcn"], sep="\t"),
        ],
        ignore_index=True,
    )
    temperature = pd.read_csv(sources["historical_temperature"], sep="\t")
    return (
        historical,
        temperature,
        optimized,
        {key: curves.old.digest(path) for key, path in sources.items()},
    )


def selected_tables() -> list[str]:
    lines = []
    cases = (
        "ml100k_temporal",
        "ml1m_temporal",
        "amazon_temporal",
        "lastfm_provided",
        "ml100k_global",
        "ml100k_random",
    )
    for group in cases:
        root = curves.baseline_root(group)
        plan = curves.read(root / group / "bpr/plan.json")
        label = f"{DATASETS[plan['dataset']]} — {SPLITS[plan['split']]}, five seeds"
        lines += [
            "",
            f"| {label} — Model | Epoch cap | Dimension | Learning rate | Regularization | Layers | Binary nDCG@10 | Binary nDCG@20 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        sources = [(root, model) for case, model in curves.GROUPS if case == group]
        if group in additional.GROUPS:
            sources.insert(0, (curves.previous.BASELINES, "bpr"))
        for origin, model in sources:
            selection = curves.read(origin / group / model / "selection.json")
            plan = curves.read(origin / group / model / "plan.json")
            cap = selection["epoch_budget"]
            if (
                selection["test_used"]
                or len(plan["settings"]) != 40
                or selection["selection_seeds"] != [42, 123, 2026]
                or len({json.dumps(hp, sort_keys=True) for hp in plan["settings"]})
                != 40
            ):
                raise ValueError("Unexpected backbone search protocol")
            completed = curves.read(origin / group / model / "complete.json")
            final = pd.read_csv(origin / group / model / "final_training.tsv", sep="\t")
            if (
                not completed["all_five_seeds"]
                or len(final) != 5
                or set(final.seed) != set(curves.SEEDS)
                or not final.max_epochs.eq(cap).all()
                or not final.best_epoch.between(1, cap).all()
            ):
                raise ValueError("Incomplete or over-budget final baseline training")
            hp = selection["hyperparameters"]
            results = pd.DataFrame(completed["results"])
            values = []
            for cutoff in (10, 20):
                points = results[results.top_k.eq(cutoff)].nDCG_binary
                values.append(f"{points.mean():.6f} ± {points.std(ddof=1):.6f}")
            lines.append(
                f"| {'BPR' if model == 'bpr' else 'LightGCN'} | {cap} | {hp['dim']} | {hp['lr']:g} | {hp['reg']:g} | {hp.get('layers', '—')} | {' | '.join(values)} |"
            )
    return lines + [""]


def baseline_comparison() -> pd.DataFrame:
    """Same split, seeds and epoch cap; descriptive test means, never selection."""
    historical = pd.read_csv(curves.temperature.OUT / "all_results.tsv", sep="\t")
    historical = historical[historical.method.eq("baseline")]
    results = pd.read_csv(curves.BASELINES / "test_baselines.tsv", sep="\t")
    rows = []
    for group, model in curves.previous.GROUPS:
        plan = curves.read(curves.BASELINES / group / model / "plan.json")
        selected = curves.read(curves.BASELINES / group / model / "selection.json")
        before = historical[
            historical.dataset.eq(plan["dataset"])
            & historical.split.eq(plan["split"])
            & historical.model.eq(model)
        ]
        after = results[results["case"].eq(group) & results.model.eq(model)]
        if set(before.seed) != set(curves.SEEDS) or set(before.epochs) != {
            plan["epoch_budget"]
        }:
            raise ValueError("Historical baseline comparison is not matched")
        for cutoff in (10, 20):
            a, b = (
                frame[frame.top_k.eq(cutoff)].nDCG_binary for frame in (before, after)
            )
            rows.append(
                dict(
                    group=group,
                    dataset=plan["dataset"],
                    split=plan["split"],
                    model=model,
                    max_epochs=plan["epoch_budget"],
                    top_k=cutoff,
                    seeds=5,
                    historical_mean=a.mean(),
                    historical_sd=a.std(ddof=1),
                    tuned_mean=b.mean(),
                    tuned_sd=b.std(ddof=1),
                    relative_change_pct=(b.mean() / a.mean() - 1) * 100,
                    selected_hyperparameters=json.dumps(
                        selected["hyperparameters"], sort_keys=True
                    ),
                )
            )
    return pd.DataFrame(rows)


def report_section(manifest: dict) -> str:
    lines = [
        HEADING,
        "The section checks whether the benefits of steering persist with tuned backbones, repeating the "
        "six-method comparisons and the temperature sensitivity.",
        "### Hyperparameter search and validation",
        "The training of BPR and LightGCN keeps the previous splits: per-user temporal holdout for MovieLens "
        "and Amazon, provided test and random validation for LastFM. BPR on MovieLens 100K with the global "
        "and random splits is included as well.",
        "",
        "| Hyperparameter | BPR | LightGCN |",
        "| --- | --- | --- |",
        "| Embedding dimension | 32, 64, 128 | 32, 64, 128 |",
        "| Learning rate | 0.0003, 0.001, 0.003, 0.01 | 0.001, 0.003, 0.01, 0.03 |",
        "| L2 regularization | 0.00001, 0.0001, 0.001, 0.01 | 0.00001, 0.0001, 0.001, 0.01 |",
        "| Propagation layers | Not applicable | 1, 2, 3, 4 |",
        "",
        "The space holds 48 BPR and 192 LightGCN combinations and is not searched exhaustively. "
        "For each model and protocol 40 distinct configurations are fixed, two reference ones included.",
        "1. The 40 configurations are evaluated on training seed `42`; the three with the best validation binary nDCG@10 are kept.",
        "2. The three finalists are compared on seeds `42/123/2026`; the best validation mean is chosen.",
        "3. The hyperparameters are frozen and evaluated on the five seeds `42/123/2026/7/99`.",
        "The epoch cap is identical in every historical/tuned pair: 100 for BPR in the first six-method "
        "comparisons, 150 for BPR on MovieLens 1M in the temperature comparisons, 300 for the other "
        "temperature comparisons and for LightGCN in the six-method comparisons. BPR uses the whole budget; "
        "LightGCN keeps the historical patience of 60 epochs without improvement. The checkpoint with the best "
        "validation binary nDCG@10, measured every 5 epochs, is saved. The test is evaluated only after the "
        "hyperparameters are chosen, at top-10 and top-20 on the full catalog, excluding train and validation. "
        "The seeds share the same split. The cap is a compute budget, not a convergence check, and it can "
        "differ from the epoch of the selected checkpoint.",
        "### Selected configurations",
        "The tables report the hyperparameters chosen on validation and the test nDCG as mean ± sample "
        "standard deviation over five seeds.",
        *selected_tables(),
        "With the same split, cap and seeds, test nDCG@10 is higher in eight of the nine groups; the exception "
        "is MovieLens 1M with LightGCN. Tuning on validation does not guarantee an improvement on test.",
        "### How to read the pairs",
        "Each figure shows the historical backbone on the left and the tuned one on the right, with identical "
        "axes for each metric. The curves show the mean percentage change against the list of the same "
        "backbone without steering: negative x values mean higher binary nDCG@10; positive y values mean "
        "higher APLT/coverage or lower ARP/Gini/PopREO. The 5% line is only a reference, not a selection "
        "at a common loss.",
        r"The residual varies $\alpha\in\{0,0.01,0.025,0.05,0.1,0.2,0.4,0.8\}$; the attenuations vary "
        r"$\lambda$ from 0 to 1 in steps of 0.05; additive normalized uses the previous grid up to "
        r"$\alpha=3$. For the temperature the multipliers 0.5, 1, 1.5, 2, 2.5, 3, 4 are compared with the "
        "limit of uniform weights over the same 200 baseline candidates. Light yellow marks low temperatures, "
        "red and black high ones; the dashed black line uses uniform weights.",
        "Formulas, steering grids, splits and metrics stay fixed; the embeddings and the candidates produced "
        "by the model change. The first BPR comparisons go from one or two seeds to five; LightGCN and the "
        "temperature comparisons keep the same five historical seeds. Small numerical differences due to "
        "parallelism remain possible. The test curves are descriptive: they do not select alpha or temperatures.",
        "### Six-method comparison",
        "The comparison covers simple attenuation, norm-preserving attenuation, covariance-aware attenuation "
        "on $b$ and on $w$, additive normalized and the personal residual.",
    ]
    for family in ("six_methods", "temperature"):
        if family == "temperature":
            lines += [
                "### Temperatures of the personal residual",
                "Only the residual is kept and the concentration of the candidate weights changes; "
                "all curves vary the same strength grid.",
            ]
        for row in manifest["figures"]:
            if row["family"] != family:
                continue
            label = f"{DATASETS[row['dataset']]} — {SPLITS[row['split']]}, {row['model'].upper()}"
            lines += ["", f"**{label}.**", f"![[img/{row['filename']}]]"]
    row = next(
        r
        for r in manifest["figures"]
        if r["dataset"] == "movielens_1m"
        and r["model"] == "lightgcn"
        and r["family"] == "temperature"
    )
    old, new = row["residual_alpha005"]
    percent = lambda value: f"{value:+.2f}%"
    lines += [
        "",
        "### Reading the comparison",
        "Tuning changes the trade-off without improving it uniformly. For example, at $\\alpha=0.05$ "
        "and the original temperature, on MovieLens 1M with LightGCN the nDCG change goes from "
        f"{percent(old['ndcg_gain_pct'])} to {percent(new['ndcg_gain_pct'])}, while APLT goes from "
        f"{percent(old['aplt_gain_pct'])} to {percent(new['aplt_gain_pct'])}. "
        "A more accurate backbone therefore does not imply a systematically larger or smaller relative "
        "gain from steering.",
    ]
    return "\n".join(lines).rstrip() + "\n"


def updated_text(text: str, manifest: dict) -> str:
    section = report_section(manifest)
    if HEADING in text:
        prefix, previous = text.split(HEADING, 1)
        suffix = ""
        following = re.search(r"\n## ", previous)
        if following:
            suffix = previous[following.start() :]
        text = (
            prefix.rstrip()
            + "\n\n\n"
            + section.rstrip()
            + ("\n\n\n" + suffix.lstrip("\n") if suffix else "\n")
        )
    else:
        text = text.rstrip() + "\n\n\n" + section
    if THEORY_HEADING not in text:
        theory = (
            THEORY_HEADING + "\n"
            f"Experiments: [[#{HEADING[3:]}|Effect of tuning]].\n"
            "The backbones are strengthened to check whether the benefits of steering persist with "
            "hyperparameters chosen more extensively. BPR uses dot-product scores and the pairwise softplus "
            "loss of the negative score minus the positive one, averaged over interactions, with L2 "
            "regularization on the user, positive-item and negative-item embeddings. Adam updates batches of "
            "2048 interactions; for each training positive an unobserved item is drawn uniformly. The "
            "embeddings use Xavier normal initialization; the rating value does not weight the loss.\n"
            "For a set $\\mathcal B$ of triples $(u,i,j)$, with training positive $i$ and negative $j$, "
            "the objective is:\n"
            "$$\n"
            "\\mathcal L_{\\mathcal B}=\\frac{1}{|\\mathcal B|}\\sum_{(u,i,j)\\in\\mathcal B}"
            "\\log(1+e^{s_{uj}-s_{ui}})+\\frac{\\rho}{2|\\mathcal B|}"
            "\\sum_{(u,i,j)\\in\\mathcal B}(\\|e_u^{(0)}\\|^2+\\|e_i^{(0)}\\|^2+\\|e_j^{(0)}\\|^2).\n"
            "$$\n"
            "Here $\\rho$ is the regularization of the grid and $e^{(0)}$ are the non-propagated "
            "parameters: the embeddings used directly by BPR, the base embeddings of LightGCN.\n"
            "LightGCN ([He et al., SIGIR 2020](https://arxiv.org/abs/2002.02126)) propagates the "
            "representations on the bipartite graph built from train only, with degree normalization, and "
            "averages the initial embedding with those of the following layers. It uses the same pairwise BPR "
            "objective and regularizes the sampled initial embeddings, not the propagated ones. The gradient is "
            "accumulated over all interactions before a single Adam update per epoch: a full-batch adaptation, "
            "not the minibatch schedule of the paper. Number of layers, grid and validation selection are given "
            "in the experimental comparison. After training both models stay frozen during steering.\n"
        )
        text = text.replace("# Experiments\n", theory + "\n\n# Experiments\n", 1)
    return text


def publish(manifest: dict, figures_only: bool = False) -> None:
    if not report_enabled():
        print(f"Report {REPORT} not found: section not written.")
        return
    previous = REPORT.read_text()
    updated = updated_text(previous, manifest)
    if not figures_only:
        if REPORT.read_text() != previous:
            raise ValueError("Report edited concurrently")
        REPORT.write_text(updated)
    curves.old.save_json(
        OUT / "report_publication.json",
        dict(
            report_before_sha256=hashlib.sha256(previous.encode()).hexdigest(),
            report_after_sha256=curves.old.digest(REPORT),
            figures=len(manifest["figures"]),
            historical_figures_preserved=True,
            scope="separate paired section",
        ),
    )


def main(figures_only: bool = False) -> None:
    historical, old_temperature, optimized, sources = load_sources()
    rows = []
    for dataset in curves.light.DATASETS:
        for model in ("bpr", "lightgcn"):
            old = historical[
                historical.dataset.eq(dataset)
                & historical.split.eq("temporal")
                & historical.model.eq(model)
                & historical.epochs.eq(100 if model == "bpr" else 300)
            ]
            new = optimized[
                optimized.dataset.eq(dataset)
                & optimized.split.eq("temporal")
                & optimized.model.eq(model)
                & optimized.family.eq("six_methods")
            ]
            rows.append(plot_pair(old, new, dataset, "temporal", model, "six_methods"))
    dataset, split, model = "movielens_100k", "random", "bpr"
    before = historical[
        historical.dataset.eq(dataset)
        & historical.split.eq(split)
        & historical.model.eq(model)
        & historical.epochs.eq(100)
    ]
    after = optimized[
        optimized.dataset.eq(dataset)
        & optimized.split.eq(split)
        & optimized.model.eq(model)
        & optimized.family.eq("six_methods")
    ]
    rows.append(plot_pair(before, after, dataset, split, model, "six_methods"))
    for (dataset, split, model), old in old_temperature.groupby(
        ["dataset", "split", "model"], sort=True
    ):
        new = optimized[
            optimized.dataset.eq(dataset)
            & optimized.split.eq(split)
            & optimized.model.eq(model)
            & optimized.family.eq("temperature")
        ]
        rows.append(plot_pair(old, new, dataset, split, model, "temperature"))
    manifest = dict(
        figures=rows,
        source_sha256=sources,
        new_training=False,
        plotter_sha256=curves.old.digest(Path(__file__)),
        historical_report_commit="bc297ad5",
        paired_axes_verified=True,
        epoch_budgets_matched=True,
        omitted=[],
    )
    curves.old.save_json(OUT / "figures.json", manifest)
    baseline_comparison().to_csv(
        OUT / "matched_baseline_comparison.tsv", sep="\t", index=False
    )
    publish(manifest, figures_only)
    print(f"Published {len(rows)} old/new pairs; historical report figures retained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true")
    main(parser.parse_args().figures_only)
