#!/usr/bin/env python3
"""Summarize the predeclared alpha=0.05 temperature comparison, without tuning."""

from __future__ import annotations

import json

import pandas as pd

from scripts.plots import plot_publication_temperature_tradeoffs as temperature


def main():
    data = pd.read_csv(temperature.OUT / "all_results.tsv", sep="\t")
    summary = temperature.curves.summarize(data)
    point = summary[
        summary.top_k.eq(10)
        & summary.alpha.eq(0.05)
        & summary.method.isin(temperature.METHODS)
    ].copy()
    point.to_csv(temperature.OUT / "alpha005_summary.tsv", sep="\t", index=False)
    relative = list(temperature.old.RELATIVE.values())
    paired = []
    for key, group in point.groupby(["dataset", "split", "model"], sort=True):
        original = group[group.method.eq("residual")].iloc[0]
        double = group[group.method.eq("residual_t2")].iloc[0]
        for row in group.itertuples(index=False):
            paired.append(
                {
                    "dataset": key[0],
                    "split": key[1],
                    "model": key[2],
                    "method": row.method,
                    **{
                        f"{metric}_vs_original": getattr(row, metric) - original[metric]
                        for metric in relative
                    },
                    **{
                        f"{metric}_vs_double": getattr(row, metric) - double[metric]
                        for metric in relative
                    },
                    "all_six_better_than_original": all(
                        getattr(row, metric) > original[metric] for metric in relative
                    ),
                    "all_six_better_than_double": all(
                        getattr(row, metric) > double[metric] for metric in relative
                    ),
                }
            )
    paired = pd.DataFrame(paired)
    paired.to_csv(
        temperature.OUT / "alpha005_paired_differences.tsv", sep="\t", index=False
    )
    counts = paired.groupby("method")[
        ["all_six_better_than_original", "all_six_better_than_double"]
    ].sum()
    print(
        point[["dataset", "split", "model", "method", *relative]].to_string(index=False)
    )
    print("\nPaired counts at the same predeclared alpha (not a ranking of methods):")
    print(counts.to_string())
    audits = [
        json.loads(p.read_text())
        for p in (temperature.OUT / "runs").glob("*/complete.json")
    ]
    if len(audits) != 45 or any(not a["sources_unchanged"] for a in audits):
        raise ValueError("Expected 45 completed, source-preserving audits")
    checks = {
        "runs": len(audits),
        "rows": len(data),
        "figures": 9,
        "selected_rankings_replayed": sum(
            a["selected_methods_replayed"] for a in audits
        ),
        "maximum_previous_curve_error": max(
            a["previous_curve_max_error"] for a in audits
        ),
        "same_step_length": all(a["same_step_length"] for a in audits),
        "source_sha256": temperature.old.digest(temperature.OUT / "all_results.tsv"),
    }
    temperature.old.save_json(temperature.OUT / "checks.json", checks)


if __name__ == "__main__":
    main()
