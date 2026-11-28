#!/usr/bin/env python3
"""Audit and summarize the nine completed paired core runs, excluding ablations.

Purpose: consolidate already observed results before adding them to the thesis.
The audit independently recomputes six test metrics from saved recommendations,
checks split/selection provenance, and writes only new summary artifacts. It
does not select configurations, train a model, or read ablation results.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.common.report_paths import copy_to_report
from scripts.steering import item_steering_mvp as historical
from scripts.steering.run_posthoc_discovery import digest, save_json, RELATIVE

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/steering/posthoc_discovery"
RUNS = (
    ("movielens_100k", "temporal", 42, ""),
    ("movielens_100k", "temporal", 123, ""),
    ("movielens_100k", "random", 42, ""),
    ("movielens_100k", "random", 123, ""),
    ("movielens_1m", "temporal", 42, ""),
    ("movielens_1m", "temporal", 123, ""),
    ("amazon_video_games_2014_5core", "temporal", 42, ""),
    ("movielens_100k", "temporal", 42, "_epochs300"),
    ("movielens_100k", "temporal", 123, "_epochs300"),
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_run(directory: Path) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads((directory / "manifest.json").read_text())
    selected = json.loads((directory / "selected.json").read_text())
    checkpoint_hash = digest(directory / "checkpoint.pt")
    require(checkpoint_hash == selected["checkpoint_sha256"], "Changed checkpoint")
    require(
        digest(directory / "validation_metrics.tsv") == selected["validation_sha256"],
        "Changed validation metrics after selection",
    )
    splits = {}
    for name in ("train", "validation", "test"):
        path = directory / f"{name}.tsv"
        require(digest(path) == manifest["split_sha256"][name], f"Changed {name} split")
        splits[name] = pd.read_csv(path, sep="\t")
    nu, ni = manifest["n_users"], manifest["n_items"]
    keys = [
        frame.uidx.to_numpy(dtype=np.int64) * ni + frame.iidx.to_numpy(dtype=np.int64)
        for frame in splits.values()
    ]
    all_keys = np.concatenate(keys)
    require(
        len(np.unique(all_keys)) == len(all_keys),
        "Duplicate or overlapping split pairs",
    )
    if manifest["split"] == "temporal":
        bounds = [
            frame.groupby("uidx").timestamp.agg(["min", "max"])
            for frame in splits.values()
        ]
        for before, after in zip(bounds, bounds[1:]):
            common = before.index.intersection(after.index)
            require(
                bool((before.loc[common, "max"] <= after.loc[common, "min"]).all()),
                "Chronological order violation",
            )
    known = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    seen = sparse.csr_matrix(
        (np.ones(len(known), dtype=np.int8), (known.uidx, known.iidx)), shape=(nu, ni)
    )
    counts = np.bincount(splits["train"].iidx.to_numpy(), minlength=ni)
    head, tail = historical.compute_head_tail(torch.from_numpy(counts).float(), 0.8)
    tail_mask = np.zeros(ni, dtype=bool)
    tail_mask[tail.numpy()] = True
    targets = {
        int(u): set(g.iidx.to_numpy().tolist())
        for u, g in splits["test"].groupby("uidx")
    }
    valid = np.array(sorted(targets), dtype=np.int64)
    gt_tail = sum(sum(tail_mask[i] for i in targets[u]) for u in valid)
    gt_head = sum(len(targets[u]) for u in valid) - gt_tail
    require(gt_tail > 0 and gt_head > 0, "Undefined popularity-group retrieval rates")
    observed = pd.read_csv(directory / "test_metrics.tsv", sep="\t")
    require(
        not observed.duplicated(["config", "top_k"]).any(), "Duplicated metric rows"
    )
    max_error = 0.0
    max_arp_precision_delta = 0.0
    checks = 0
    independent = []
    with np.load(directory / "test_recommendations.npz", allow_pickle=False) as archive:
        require(
            set(archive.files) == set(selected["configs"]),
            "Ranking/selection key mismatch",
        )
        for key in archive.files:
            ranking = archive[key]
            require(ranking.shape == (nu, 20), "Incomplete ranking shape")
            require(
                bool(((ranking >= 0) & (ranking < ni)).all()),
                "Item outside train catalogue",
            )
            require(
                bool((np.diff(np.sort(ranking, axis=1), axis=1) != 0).all()),
                "Repeated item",
            )
            rows = np.repeat(np.arange(nu), 20)
            require(
                np.asarray(seen[rows, ranking.ravel()]).sum() == 0,
                "Known item recommended",
            )
            for k in (10, 20):
                recs = ranking[valid, :k]
                hit = np.array(
                    [
                        [int(i) in targets[int(u)] for i in row]
                        for u, row in zip(valid, recs)
                    ],
                    dtype=bool,
                )
                discounts = 1 / np.log2(np.arange(2, k + 2))
                idcg = np.array(
                    [discounts[: min(k, len(targets[int(u)]))].sum() for u in valid]
                )
                exposure = np.bincount(recs.ravel(), minlength=ni)
                cumulative = np.cumsum(np.sort(exposure))
                rates = np.array(
                    [
                        np.count_nonzero(hit & ~tail_mask[recs]) / gt_head,
                        np.count_nonzero(hit & tail_mask[recs]) / gt_tail,
                    ]
                )
                metrics = {
                    "nDCG_binary": float(np.mean((hit @ discounts) / idcg)),
                    "APLT": float(tail_mask[recs].mean()),
                    "ItemCoverage": float(len(np.unique(recs))),
                    # The original evaluator averages float32 popularity counts.
                    # Reproduce that convention and separately retain the float64
                    # difference instead of hiding it inside a looser tolerance.
                    "ARP": float(counts[recs].astype(np.float32).mean()),
                    "Gini": float(
                        (ni + 1 - 2 * cumulative.sum() / exposure.sum()) / (ni - 1)
                    ),
                    "PopREO": float(rates.std() / rates.mean()),
                }
                max_arp_precision_delta = max(
                    max_arp_precision_delta,
                    abs(float(counts[recs].mean()) - metrics["ARP"]),
                )
                row = observed[observed.config.eq(key) & observed.top_k.eq(k)]
                require(len(row) == 1, "Missing configuration/cutoff")
                require(
                    int(row.iloc[0].n_users) == len(valid),
                    "Incorrect evaluated-user count",
                )
                require(
                    row.iloc[0].method == selected["configs"][key]["method"],
                    "Incorrect method label",
                )
                require(
                    float(row.iloc[0].alpha)
                    == float(selected["configs"][key]["alpha"]),
                    "Incorrect alpha label",
                )
                for metric, value in metrics.items():
                    error = abs(value - float(row.iloc[0][metric]))
                    max_error = max(max_error, error)
                    require(
                        error < 1e-10,
                        f"{directory.name}: {key} @{k}: {metric} disagrees",
                    )
                    checks += 1
                independent.append({"config": key, "top_k": k, **metrics})
    independently_computed = pd.DataFrame(independent)
    max_relative_error = 0.0
    relative_checks = 0
    for k in (10, 20):
        group = independently_computed[independently_computed.top_k.eq(k)]
        baseline = group[group.config.eq("baseline")].iloc[0]
        for _, computed in group.iterrows():
            saved = observed[
                observed.top_k.eq(k) & observed.config.eq(computed.config)
            ].iloc[0]
            for metric, relative in RELATIVE.items():
                sign = -1 if relative.endswith("reduction_pct") else 1
                require(float(baseline[metric]) > 0, "Undefined relative baseline")
                value = (
                    sign * 100 * (float(computed[metric]) / float(baseline[metric]) - 1)
                )
                error = abs(value - float(saved[relative]))
                require(error < 1e-9, f"Incorrect relative metric: {relative}")
                max_relative_error = max(max_relative_error, error)
                relative_checks += 1
    selection = json.loads((directory / "training_selection.json").read_text())
    require(
        selection["checkpoint_sha256"] == checkpoint_hash, "Changed training selection"
    )
    for key in selected["configs"]:
        part = observed[observed.config.eq(key)]
        require(len(part) == 2, "Unexpected number of cutoffs")
    require(
        digest(directory / "checkpoint.pt") == checkpoint_hash,
        "Checkpoint changed during audit",
    )
    observed = observed.assign(
        run_id=directory.name,
        dataset=manifest["dataset"],
        split=manifest["split"],
        seed=manifest["seed"],
        max_epochs=manifest["epochs"],
        selected_epoch=selection["epoch"],
    )
    observed["validation_joint_success"] = observed.config.map(
        lambda key: selected["configs"][key].get("validation_joint_success", False)
    )
    observed["all_six_strictly_improve"] = (
        observed[list(RELATIVE.values())].gt(0).all(axis=1)
    )
    audit = {
        "run_id": directory.name,
        "metric_checks": checks,
        "max_absolute_error": max_error,
        "relative_metric_checks": relative_checks,
        "max_relative_error_pct": max_relative_error,
        "arp_float64_difference_max": max_arp_precision_delta,
        "arp_reproduction_dtype": "float32 mean; separate float64 reference",
        "checkpoint_sha256": checkpoint_hash,
        "split_hashes_match": True,
        "validation_selection_hash_matches": True,
        "split_pairs_disjoint": True,
        "ranking_mask_and_uniqueness": True,
        "weak_temporal_order_checked": manifest["split"] == "temporal",
        "n_users_test": len(valid),
        "train_size": len(splits["train"]),
        "validation_size": len(splits["validation"]),
        "test_size": len(splits["test"]),
    }
    return observed, audit


def plot_profile(row: pd.Series, path: Path, title: str) -> None:
    labels = [
        "Binary nDCG",
        "Long-tail exposure",
        "Coverage",
        "ARP reduction",
        "Gini reduction",
        "PopREO reduction",
    ]
    values = row[list(RELATIVE.values())].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    bars = ax.barh(labels[::-1], values[::-1])
    ax.bar_label(bars, labels=[f"{x:+.2f}%" for x in values[::-1]], padding=5)
    ax.set_xlim(min(0, float(values.min()) * 1.2), float(values.max()) * 1.2)
    ax.set_xlabel("Relative improvement over the own baseline (%)")
    ax.set_title(
        title
        + f"\nEuclidean residual, alpha={row.alpha:g}, checkpoint epoch {row.selected_epoch}"
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.02,
        0.015,
        "Parameter selected on validation; test measures at top-10. No statistical inference.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = (
        list(fig.texts) + list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]
    )
    texts += list(ax.get_yticklabels())
    lo, hi = ax.get_xlim()
    texts += [
        label
        for location, label in zip(ax.get_xticks(), ax.get_xticklabels())
        if lo <= location <= hi
    ]
    for text in texts:
        if text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            require(
                box.x0 >= -2
                and box.y0 >= -2
                and box.x1 <= fig.bbox.width + 2
                and box.y1 <= fig.bbox.height + 2,
                "Figure text outside canvas",
            )
    fig.savefig(path, dpi=180)
    plt.close(fig)
    copy_to_report(path, "report-posthoc-" + path.name)


def main() -> None:
    torch.set_num_threads(2)
    frames, audits = [], []
    for dataset, split, seed, suffix in RUNS:
        path = OUT / f"{dataset}_{split}_split20261006_seed{seed}_paired{suffix}"
        frame, audit = audit_run(path)
        frames.append(frame)
        audits.append(audit)
        print(
            "verified",
            path.name,
            "max metric error",
            audit["max_absolute_error"],
            flush=True,
        )
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(OUT / "paired_core_summary.tsv", sep="\t", index=False)
    profiles = combined[combined.method.eq("profile_euclidean")].copy()
    profiles.to_csv(OUT / "paired_selected_profile.tsv", sep="\t", index=False)
    save_json(
        OUT / "paired_saved_outputs_audit.json",
        {
            "scope": "nine paired core runs; no ablation results read",
            "script_sha256": digest(Path(__file__)),
            "runs": audits,
        },
    )
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    for dataset, epochs, title, name in (
        (
            "movielens_100k",
            300,
            "MovieLens 100K temporal, seed 42, training up to 300 epochs",
            "ml100k_temporal_300_seed42_profile.png",
        ),
        (
            "amazon_video_games_2014_5core",
            100,
            "Amazon Video Games 5-core temporal, seed 42",
            "amazon_temporal_seed42_profile.png",
        ),
    ):
        row = profiles[
            profiles.dataset.eq(dataset)
            & profiles["split"].eq("temporal")
            & profiles.seed.eq(42)
            & profiles.max_epochs.eq(epochs)
            & profiles.top_k.eq(10)
        ].iloc[0]
        plot_profile(row, figures / name, title)
    print("Total independent metric checks:", sum(x["metric_checks"] for x in audits))
    print(
        "Total relative metric checks:",
        sum(x["relative_metric_checks"] for x in audits),
    )
    print(
        "All-six gains for profile_euclidean, top-10:",
        int(profiles[profiles.top_k.eq(10)].all_six_strictly_improve.sum()),
        "/",
        len(RUNS),
    )


if __name__ == "__main__":
    main()
