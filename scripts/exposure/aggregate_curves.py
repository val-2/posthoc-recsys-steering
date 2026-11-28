"""Alternative summaries of the seed-averaged nDCG-APLT curves.

The harness scores a method by V_b, the largest relative APLT@10 gain among
the measured grid points with relative nDCG@10 loss at most b percent, and by
the means S_0 and S_5 over the 12 cases. These summaries depend on how densely
the grid samples the curve and give each case the same weight whatever the
size of its gains. This script reads the saved curves and computes, for every
case, summaries that do not depend on the grid density:

- ``V{b}``: the harness value on the measured points, for b in 0, 1 and 5;
- ``I{b}``: the same maximum over the piecewise-linear curve through the
  measured points, so a segment that crosses the budget contributes its point
  at loss b;
- ``area``: the mean of I_b over budgets b from 0 to 5 percent in steps of
  0.05, the area under the frontier divided by its width;
- ``abs5``: the absolute APLT@10 gain at the point that gives I_5.

The tables report these values per case, their means per dataset and their
means over the 12 cases.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.exposure import harness

BUDGETS = np.round(np.arange(0, 5.0001, 0.05), 2)
OUT = harness.OUT / "aggregations"


def mean_curves(name: str, phase: str) -> pd.DataFrame:
    frame = harness.curves(name, phase)
    mean = (
        frame.groupby(["group", "model", "alpha"], sort=False)[["nDCG_binary", "APLT"]]
        .mean()
        .reset_index()
    )
    base = mean[mean["alpha"] == 0].set_index(["group", "model"])
    mean = mean.join(base[["nDCG_binary", "APLT"]], on=["group", "model"], rsuffix="_0")
    mean["loss"] = 100 * (1 - mean["nDCG_binary"] / mean["nDCG_binary_0"])
    mean["gain"] = 100 * (mean["APLT"] / mean["APLT_0"] - 1)
    mean["absolute"] = mean["APLT"] - mean["APLT_0"]
    return mean


def frontier(loss, gain, absolute, budget):
    """Best gain on the polyline with loss <= budget, with its absolute gain."""
    best, best_abs = 0.0, 0.0
    feasible = loss <= budget + 1e-12
    for index in np.flatnonzero(feasible):
        if gain[index] > best:
            best, best_abs = gain[index], absolute[index]
    for index in range(len(loss) - 1):
        a, b = loss[index], loss[index + 1]
        if (a - budget) * (b - budget) < 0:
            weight = (budget - a) / (b - a)
            value = gain[index] + weight * (gain[index + 1] - gain[index])
            if value > best:
                best = value
                best_abs = absolute[index] + weight * (
                    absolute[index + 1] - absolute[index]
                )
    return best, best_abs


def case_summary(case: pd.DataFrame) -> dict:
    case = case.sort_values("alpha")
    loss = case["loss"].to_numpy()
    gain = case["gain"].to_numpy()
    absolute = case["absolute"].to_numpy()
    row = {}
    for budget in (0, 1, 5):
        measured = gain[loss <= budget + 1e-12]
        row[f"V{budget}"] = max(0.0, float(measured.max())) if len(measured) else 0.0
        row[f"I{budget}"] = frontier(loss, gain, absolute, budget)[0]
    row["area"] = float(np.mean([frontier(loss, gain, absolute, b)[0] for b in BUDGETS]))
    row["abs5"] = frontier(loss, gain, absolute, 5)[1]
    return row


def summarize(names: list[str], phase: str) -> pd.DataFrame:
    rows = []
    for name in names:
        mean = mean_curves(name, phase)
        for (group, model), case in mean.groupby(["group", "model"], sort=False):
            rows.append({"method": name, "group": group, "model": model, **case_summary(case)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*")
    parser.add_argument("--phase", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    names = args.methods or [
        name
        for name in harness.results()["method"]
        if (harness.OUT / "runs" / name / args.phase).exists()
    ]
    table = summarize(list(dict.fromkeys(names)), args.phase)
    OUT.mkdir(parents=True, exist_ok=True)
    columns = ["V0", "V1", "V5", "I0", "I1", "I5", "area", "abs5"]
    table.to_csv(OUT / f"{args.phase}_cases.tsv", sep="\t", index=False, float_format="%.4f")
    by_group = table.groupby(["method", "group"], sort=False)[columns].mean().reset_index()
    by_group.to_csv(OUT / f"{args.phase}_groups.tsv", sep="\t", index=False, float_format="%.4f")
    overall = table.groupby("method", sort=False)[columns].mean().reset_index()
    overall.to_csv(OUT / f"{args.phase}_overall.tsv", sep="\t", index=False, float_format="%.4f")
    print(overall.to_string(index=False, float_format=lambda v: f"{v:8.2f}"))


if __name__ == "__main__":
    main()
