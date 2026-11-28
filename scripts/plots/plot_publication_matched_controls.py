#!/usr/bin/env python3
"""Show frozen equal-movement controls in the thesis trade-off layout.

These are measured points, not alpha sweeps: confidence uses alpha=0.1 and
three history fractions; margin protection uses validation-selected settings.
No rankings, model parameters, or source metric files are changed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from scripts.common.report_paths import copy_to_report
from scripts.plots.plot_publication_variant_tradeoffs import (
    DATASETS,
    FIGURE_GROUPS,
    SEEDS,
    SPLITS,
)
from scripts.steering.run_covariance_aware_attenuation import METRICS, configure

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/steering/publication_study"
OUT = STUDY / "report_view/matched_controls"
SOURCES = {
    "confidence": STUDY / "consolidated/development_stress.tsv",
    "movement": STUDY / "consolidated/robust_vs_equal_mean_movement.tsv",
    "geometry": STUDY / "margin_matched_results.tsv",
    "geometry_summary": STUDY / "consolidated/matched_six_metric_summary.tsv",
}
FRACTIONS = {
    1.0: ("o", "100% history"),
    0.5: ("s", "50% history"),
    0.25: ("^", "25% history"),
}
LABELS = {
    "robust": "confidence-aware residual",
    "global_gate": "common multiplier (global gate)",
    "margin05": "margin protection",
    "matched_radial": "residual at matched per-user step",
}
COLORS = {
    "robust": "#64748b",
    "global_gate": "#0f766e",
    "margin05": "#1e293b",
    "matched_radial": "#7c3aed",
}
VALUES = ["ndcg_gain_pct", *[metric for metric, _ in METRICS]]
ABSOLUTE = {
    "ndcg_gain_pct": "nDCG_binary",
    "aplt_gain_pct": "APLT",
    "coverage_gain_pct": "ItemCoverage",
    "arp_reduction_pct": "ARP",
    "gini_reduction_pct": "Gini",
    "popreo_reduction_pct": "PopREO",
}


def source_hashes() -> dict:
    return {
        key: hashlib.sha256(path.read_bytes()).hexdigest()
        for key, path in SOURCES.items()
    }


def check_relative_metrics(data: pd.DataFrame, keys: list[str]) -> None:
    """Each gain must use its own unchanged baseline, before seed averaging."""
    for _, group in data.groupby(keys, dropna=False):
        baseline = group[group.method.eq("baseline")]
        if len(baseline) != 1 or group.method.duplicated().any():
            raise ValueError("Expected one baseline and one row per paired method")
        for relative, absolute in ABSOLUTE.items():
            sign = -1 if relative.endswith("reduction_pct") else 1
            expected = sign * 100 * (group[absolute] / baseline[absolute].iloc[0] - 1)
            if not np.allclose(group[relative], expected, rtol=1e-7, atol=1e-7):
                raise ValueError(f"Incorrect baseline-relative metric: {relative}")


def load_controls() -> tuple[pd.DataFrame, pd.DataFrame]:
    stress = pd.read_csv(SOURCES["confidence"], sep="\t")
    confidence = stress[
        stress.top_k.eq(10)
        & stress.config.isin(
            ["baseline", "diagnostic_robust:.1", "diagnostic_global_gate:.1"]
        )
    ].copy()
    movement = pd.read_csv(SOURCES["movement"], sep="\t")
    keys = ["run_id", "history_fraction"]
    check_relative_metrics(confidence, keys)
    if len(confidence) != 81 or confidence.run_id.nunique() != 9:
        raise ValueError("Expected nine development runs and 27 three-method controls")
    paired = confidence.pivot(index=keys, columns="method", values="nDCG_binary")
    expected = movement.set_index(keys).sort_index()
    if not paired.index.equals(expected.index):
        raise ValueError("Unpaired confidence controls")
    if not np.allclose(
        paired.robust - paired.global_gate,
        expected.robust_minus_global_ndcg,
        rtol=1e-7,
        atol=1e-12,
    ):
        raise ValueError("Confidence contrast differs from the consolidated evidence")
    if not np.allclose(
        expected.mean_robust_motion_all,
        expected.mean_global_motion_all,
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError("Confidence controls have unequal mean movement")
    selected = confidence[confidence.method.ne("baseline")]
    if not np.allclose(selected.alpha, 0.1) or set(selected.history_fraction) != set(
        FRACTIONS
    ):
        raise ValueError("Unexpected confidence alpha or history fractions")
    confidence["model"] = "bpr"

    geometry = pd.read_csv(SOURCES["geometry"], sep="\t")
    geometry = geometry[geometry.top_k.eq(10)].copy()
    check_relative_metrics(geometry, ["run_id"])
    groups = geometry.groupby(["dataset", "split", "model"])
    if len(geometry) != 135 or set(groups.groups) != set(FIGURE_GROUPS):
        raise ValueError("Expected all nine final groups and 45 paired geometry runs")
    for _, group in groups:
        if (
            set(group.seed) != SEEDS
            or not group.groupby("seed").method.nunique().eq(3).all()
        ):
            raise ValueError("Incomplete geometry seed pairs")
    summary = pd.read_csv(SOURCES["geometry_summary"], sep="\t")
    summary = summary[summary.top_k.eq(10)]
    for key, group in groups:
        pairs = group.pivot(index="seed", columns="method", values=VALUES)
        for metric in VALUES:
            row = summary[
                summary.dataset.eq(key[0])
                & summary.split.eq(key[1])
                & summary.model.eq(key[2])
                & summary.metric.eq(metric)
            ].iloc[0]
            actual = (pairs[metric].margin05 - pairs[metric].matched_radial).mean()
            if not np.isclose(actual, row.mean_margin_minus_radial_pp, atol=1e-9):
                raise ValueError(
                    "Geometry contrast differs from the consolidated evidence"
                )
    return confidence, geometry


def aggregate(data: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    records = []
    for key, group in data.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row.update(
            n_seeds=group.seed.nunique(),
            seeds=",".join(map(str, sorted(group.seed.unique()))),
        )
        for metric in VALUES:
            row[metric] = float(group[metric].mean())
            row[metric + "_sd"] = (
                float(group[metric].std(ddof=1)) if len(group) > 1 else np.nan
            )
        row["ndcg_binary_loss_pct"] = -row["ndcg_gain_pct"]
        records.append(row)
    return pd.DataFrame(records)


def limits(values) -> tuple[float, float]:
    low, high = min(0.0, min(values)), max(0.0, max(values))
    padding = max((high - low) * 0.12, 0.04)
    return low - padding, high + padding


def plot_points(group: pd.DataFrame, kind: str, output_dir: Path = OUT) -> Path:
    """Reuse the five thesis metrics and style, without inventing parameter curves."""
    dataset, split, model = (
        group[field].iloc[0] for field in ("dataset", "split", "model")
    )
    methods = (
        ("robust", "global_gate")
        if kind == "confidence"
        else ("margin05", "matched_radial")
    )
    keys = ["method", "history_fraction"] if kind == "confidence" else ["method"]
    selected = group[group.method.isin(methods)]
    means = aggregate(selected, keys)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.7))
    x_values = -selected.ndcg_gain_pct
    for ax, (metric, title) in zip(axes.flat, METRICS):
        for _, pair in (
            means.groupby("history_fraction")
            if kind == "confidence"
            else [(None, means)]
        ):
            ax.plot(
                pair.ndcg_binary_loss_pct,
                pair[metric],
                color="#cbd5e1",
                linewidth=1.0,
                zorder=1,
            )
        for method in methods:
            rows = means[means.method.eq(method)]
            if kind == "geometry":
                per_seed = selected[selected.method.eq(method)]
                ax.scatter(
                    -per_seed.ndcg_gain_pct,
                    per_seed[metric],
                    color=COLORS[method],
                    marker="s" if method == "margin05" else "o",
                    s=22,
                    alpha=0.28,
                    zorder=2,
                )
            for row in rows.itertuples():
                marker = (
                    FRACTIONS[row.history_fraction][0]
                    if kind == "confidence"
                    else ("s" if method == "margin05" else "o")
                )
                ax.scatter(
                    row.ndcg_binary_loss_pct,
                    getattr(row, metric),
                    color=COLORS[method],
                    marker=marker,
                    s=75,
                    edgecolors="white",
                    linewidth=0.6,
                    zorder=4,
                )
        ax.axvline(0, color="#cbd5e1", linewidth=0.8)
        ax.scatter([0], [0], color="#111827", s=25, zorder=5)
        ax.set(
            title=title,
            xlabel="Binary nDCG@10 loss (%)",
            xlim=limits(x_values),
            ylim=limits(selected[metric]),
        )
        configure(ax)
    axes.flat[-1].axis("off")
    title = (
        "confidence at equal mean movement"
        if kind == "confidence"
        else "margin direction at equal per-user step"
    )
    fig.suptitle(
        f"{DATASETS[dataset]} - {model.upper()} - {title}",
        fontsize=19,
        fontweight="bold",
        y=0.99,
    )
    seeds = ",".join(map(str, sorted(group.seed.unique())))
    if kind == "confidence":
        epochs = int(group.epochs.iloc[0])
        subtitle = f"{SPLITS.get(split, split + '-holdout per user')}; seeds {seeds}; max {epochs} epochs; alpha=0.1"
        suffix = f"max{epochs}_confidence_matched"
    else:
        subtitle = f"{SPLITS[split]}; five training seeds; validation-selected settings; small markers = seeds, large = means"
        suffix = f"{model}_geometry_matched"
    fig.text(0.5, 0.945, subtitle, ha="center", color="#64748b", fontsize=11)
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[method],
            marker="s" if method == "margin05" else "o",
            linestyle="None",
            markersize=7,
            label=LABELS[method],
        )
        for method in methods
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=2,
        frameon=False,
        fontsize=10.5,
    )
    if kind == "confidence":
        symbols = [
            Line2D(
                [],
                [],
                color="#475569",
                marker=marker,
                linestyle="None",
                markersize=7,
                label=label,
            )
            for marker, label in FRACTIONS.values()
        ]
        fig.legend(
            handles=symbols,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.877),
            ncol=3,
            frameon=False,
            fontsize=10,
        )
    fig.tight_layout(
        rect=(0, 0, 1, 0.835 if kind == "confidence" else 0.865), h_pad=2.0, w_pad=1.6
    )
    target = output_dir / "figures" / f"{dataset}_{split}_{suffix}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=170, bbox_inches="tight")
    plt.close(fig)
    copy_to_report(target, f"report-{target.name}")
    return target


def report_lines(kind: str) -> list[str]:
    metadata = json.loads((OUT / "figures.json").read_text())
    if metadata["sources_sha256"] != source_hashes():
        raise ValueError(
            "Matched-control figures have stale source data; regenerate them"
        )
    lines = []
    for row in metadata["figures"]:
        if row["kind"] != kind:
            continue
        title = f"{DATASETS[row['dataset']]} — {SPLITS.get(row['split'], 'random-holdout per user')}, {row['model'].upper()}"
        if kind == "confidence":
            title += f", up to {row['epochs']} epochs, seeds {row['seeds']}"
        else:
            title += ", five seeds"
        lines += ["", f"**{title}.**", f"![[img/report-{row['file']}]]"]
    return lines


def main() -> None:
    before = source_hashes()
    confidence, geometry = load_controls()
    OUT.mkdir(parents=True, exist_ok=True)
    aggregate(
        confidence,
        ["dataset", "split", "model", "epochs", "method", "history_fraction"],
    ).to_csv(OUT / "confidence_summary.tsv", sep="\t", index=False)
    aggregate(geometry, ["dataset", "split", "model", "method"]).to_csv(
        OUT / "geometry_summary.tsv", sep="\t", index=False
    )
    figures = []
    for kind, data, keys in (
        ("confidence", confidence, ["dataset", "split", "model", "epochs"]),
        ("geometry", geometry, ["dataset", "split", "model"]),
    ):
        for _, group in data.groupby(keys, sort=True):
            target = plot_points(group, kind)
            row = {
                field: group[field].iloc[0] for field in ("dataset", "split", "model")
            }
            row.update(
                kind=kind,
                file=target.name,
                seeds=",".join(map(str, sorted(group.seed.unique()))),
            )
            if kind == "confidence":
                row["epochs"] = int(group.epochs.iloc[0])
            figures.append(row)
            print(target, flush=True)
    if source_hashes() != before:
        raise ValueError("Source data changed while plotting")
    (OUT / "figures.json").write_text(
        json.dumps(
            {
                "sources_sha256": before,
                "top_k": 10,
                "figures": figures,
                "rankings_recomputed": False,
                "alpha_sweep": False,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
