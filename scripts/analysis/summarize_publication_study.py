#!/usr/bin/env python3
"""Consolidate every completed comparison without selecting winners on test.

Outputs include negative results and no-op selections. Mean and standard
deviation are across training seeds on a fixed split, not independent datasets.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.steering import run_publication_study as study
from scripts.steering import run_posthoc_discovery as old
from scripts.checks.diagnose_publication_study import audit_saved

LABELS = {
    "residual": "Residual, 200 candidates",
    "residual_k500": "Residual, 500 candidates",
    "residual_t2": "Residual, doubled temperature",
    "robust": "Residual with confidence",
    "magnitude": "Magnitude shrinkage",
    "global_gate": "Global reduced step",
    "margin05": "Margin protection",
    "robust_margin05": "Confidence + margins",
    "rocchio": "Adapted Rocchio",
    "rocchio_robust": "Rocchio with confidence",
    "history_pop": "History + popularity penalty",
    "fold_hard1": "One BPR step, hard negatives",
    "fold_uniform1": "One BPR step, uniform negatives",
    "fold_hard_robust": "BPR step with confidence",
    "calibration_joint": "Joint calibration",
    "calibration_independent": "Separate calibration",
    "tten": "TTEN normalization",
    "reform": "Adapted REFORM",
}
DISPLAY = (
    "residual",
    "residual_t2",
    "residual_k500",
    "magnitude",
    "global_gate",
    "robust",
    "margin05",
    "robust_margin05",
    "rocchio",
    "history_pop",
    "calibration_joint",
    "reform",
)


def plot_group(frame, path, title, methods=DISPLAY):
    part = frame[frame.method.isin(methods)].copy()
    part["order"] = part.method.map({v: i for i, v in enumerate(methods)})
    part = part.sort_values("order")
    fig, ax = plt.subplots(figsize=(10, 6.2))
    positions = np.arange(len(part))
    ax.errorbar(
        part.mean_ndcg_gain,
        positions,
        xerr=part.std_ndcg_gain.fillna(0),
        fmt="o",
        capsize=3,
    )
    labels = [
        f"{LABELS.get(r.method, r.method)}  [{int(r.all_six)}/{int(r.runs)}]"
        for r in part.itertuples()
    ]
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.axvline(0, linestyle="--", linewidth=0.8)
    ax.set_xlabel(
        "Relative nDCG@10 change (%): mean ± standard deviation across seeds"
    )
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.02,
        0.015,
        "[x/n] = runs with all six metrics strictly better. Seeds share the split. No-ops included.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def summarize(audit=False):
    frames = []
    audits = []
    phases = []
    solvers = []
    for result in sorted((study.OUT / "runs").iterdir()):
        if not (result / "complete.json").exists():
            continue
        source = old.OUT / result.name
        development = source.exists()
        if not development:
            source = study.OUT / "backbones" / result.name
        if not source.exists():
            raise ValueError("Missing known source for completed output")
        manifest = json.loads((source / "manifest.json").read_text())
        configs = json.loads((result / "selected.json").read_text())["configs"]
        data = pd.read_csv(result / "test_metrics.tsv", sep="\t")
        relative_error = 0.0
        for k in (10, 20):
            mask = data.top_k.eq(k)
            baseline = data[mask & data.method.eq("baseline")].iloc[0]
            for absolute, relative in old.RELATIVE.items():
                sign = -1 if relative.endswith("reduction_pct") else 1
                expected = (
                    sign * 100 * (data.loc[mask, absolute] / baseline[absolute] - 1)
                )
                delta = np.abs(expected - data.loc[mask, relative])
                relative_error = max(relative_error, float(delta.max()))
                if not np.allclose(
                    expected,
                    data.loc[mask, relative],
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                ):
                    raise ValueError("Relative metric mismatch")
        data["all_six"] = data[list(old.RELATIVE.values())].gt(1e-10).all(axis=1)
        data["noop"] = data.config.map(lambda x: configs[x].get("noop", False))
        data["params"] = data.config.map(
            lambda x: json.dumps(configs[x], sort_keys=True)
        )
        data["run_id"] = result.name
        data["dataset"] = manifest["dataset"]
        data["split"] = manifest["split"]
        data["model"] = manifest.get("model", "bpr")
        data["seed"] = manifest["seed"]
        data["max_epochs"] = manifest["epochs"]
        data["cohort"] = (
            "development"
            if development
            else "transfer"
            if manifest["dataset"] == "lastfm" or manifest["split"] == "global_temporal"
            else "replication"
        )
        stats = pd.read_csv(result / "paired_statistics.tsv", sep="\t")
        stats["top_k"] = 10
        data = data.merge(stats, on=["config", "top_k"], how="left")
        frames.append(data)
        complete = json.loads((result / "complete.json").read_text())
        phases.append({"run_id": result.name, **complete})
        if audit:
            item = audit_saved(source, result)
            item["relative_error"] = relative_error
            audits.append(item)
        if (result / "test_solver_checks.json").exists():
            for key, value in json.loads(
                (result / "test_solver_checks.json").read_text()
            ).items():
                solvers.append({"run_id": result.name, "config": key, **value})
    all_data = pd.concat(frames, ignore_index=True)
    all_data.to_csv(study.OUT / "all_selected_results.tsv", sep="\t", index=False)
    primary = all_data[all_data.top_k.eq(10)]
    keys = ["cohort", "dataset", "split", "model", "max_epochs", "method"]
    summary = (
        primary.groupby(keys, dropna=False)
        .agg(
            runs=("seed", "size"),
            mean_ndcg_gain=("ndcg_gain_pct", "mean"),
            std_ndcg_gain=("ndcg_gain_pct", "std"),
            min_ndcg_gain=("ndcg_gain_pct", "min"),
            max_ndcg_gain=("ndcg_gain_pct", "max"),
            mean_aplt_gain=("aplt_gain_pct", "mean"),
            mean_coverage_gain=("coverage_gain_pct", "mean"),
            mean_arp_reduction=("arp_reduction_pct", "mean"),
            mean_gini_reduction=("gini_reduction_pct", "mean"),
            mean_popreo_reduction=("popreo_reduction_pct", "mean"),
            all_six=("all_six", "sum"),
            noops=("noop", "sum"),
            mean_hurt_fraction=("hurt_fraction", "mean"),
            mean_tail_recall=("tail_recall_micro", "mean"),
            mean_changed_items=("changed_items", "mean"),
            mean_relative_move=("mean_relative_move", "mean"),
            mean_ndcg=("nDCG_binary", "mean"),
            mean_aplt=("APLT", "mean"),
            mean_coverage=("ItemCoverage", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(study.OUT / "grouped_results.tsv", sep="\t", index=False)
    pd.DataFrame(phases).to_csv(
        study.OUT / "execution_summary.tsv", sep="\t", index=False
    )
    pd.DataFrame(solvers).to_csv(
        study.OUT / "margin_solver_summary.tsv", sep="\t", index=False
    )
    counts = {
        "completed_comparisons": len(phases),
        "validation_configurations": sum(x["n_validation_configs"] for x in phases),
        "test_configurations": sum(x["n_test_configs"] for x in phases),
        "test_metric_rows": len(all_data),
        "groups_are_fixed_splits_not_independent_datasets": True,
    }
    old.save_json(study.OUT / "summary_counts.json", counts)
    if audit:
        old.save_json(
            study.OUT / "all_saved_outputs_audit.json",
            {
                "runs": audits,
                "absolute_checks": sum(x["checks"] for x in audits),
                "relative_checks": len(all_data) * 6,
            },
        )
    figures = study.OUT / "figures"
    figures.mkdir(exist_ok=True)
    for key, group in summary[summary.cohort.ne("development")].groupby(
        ["cohort", "dataset", "split", "model", "max_epochs"]
    ):
        cohort, dataset, split, model, epochs = key
        if int(group.runs.min()) != 5:
            continue
        path = figures / f"{dataset}_{split}_{model}_comparison.png"
        display = {
            "movielens_100k": "MovieLens 100K",
            "movielens_1m": "MovieLens 1M",
            "amazon_video_games_2014_5core": "Amazon Video Games 5-core",
            "lastfm": "LastFM",
        }[dataset]
        split_display = {
            "temporal": "Per-user temporal",
            "global_temporal": "Global temporal",
            "provided_test_random_validation": "Provided test + random validation",
        }.get(split, split)
        title = f"{display} — {model.upper()}\n{split_display}, five training seeds"
        plot_group(group, path, title)
    stress = []
    matched = []
    for file in (study.OUT / "diagnostics").glob("*/stress_metrics.tsv"):
        stress.append(pd.read_csv(file, sep="\t"))
        d = pd.read_csv(file.parent / "matched_motion.tsv", sep="\t")
        d["run_id"] = file.parent.name
        matched.append(d)
    if stress:
        pd.concat(stress).to_csv(
            study.OUT / "stress_all_results.tsv", sep="\t", index=False
        )
        pd.concat(matched).to_csv(
            study.OUT / "matched_motion_all.tsv", sep="\t", index=False
        )
    print(json.dumps(counts, indent=2), flush=True)
    print(
        summary[(summary.cohort.ne("development")) & summary.method.isin(DISPLAY)][
            [
                "dataset",
                "split",
                "model",
                "method",
                "runs",
                "mean_ndcg_gain",
                "std_ndcg_gain",
                "mean_aplt_gain",
                "all_six",
                "noops",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    summarize(parser.parse_args().audit)
