"""Paired comparisons of methods over the seeds of every case.

``aggregate_curves.py`` summarizes the seed-averaged curve of each case. This
script works one checkpoint at a time: on the curve of every checkpoint it
computes the interpolated relative APLT@10 gain at 0%, 1% and 5% relative
nDCG@10 loss (``I0``, ``I1``, ``I5``), the absolute APLT@10 gain at each of
these points (``abs0``, ``abs1``, ``abs5``) and the area under the frontier
between 0% and 5% (``area``), with the functions of ``aggregate_curves.py``.
Two methods are then compared on the same checkpoint, so the seed is paired.

For every pair (A, B) and every case the table reports the mean of each
summary for A and B over the 5 seeds, the mean relative difference of
``abs5`` and how many seeds favor A on ``abs0``, ``abs1``, ``abs5`` and
``area``, with the ties. The same counts are summed per dataset,
over 20 checkpoints, and over the 60 checkpoints. No statistical test is
computed.
"""

import argparse

import numpy as np
import pandas as pd

from scripts.exposure import aggregate_curves, harness

OUT = harness.OUT / "aggregations"
SUMMARIES = ("I0", "I1", "I5", "abs0", "abs1", "abs5", "area")
LADDER = {
    "A0": "x063_uniform_tail_bonus_control",
    "A1": "ref_item_additive_raw",
    "A2": "x069_unweighted_audience_alone",
    "A3": "x068_log_audience_alone",
    "A4": "x067_fair_audience_alone",
}
DEFAULT_PAIRS = (
    ("A1", "A0"),
    ("A2", "A0"),
    ("A2", "A1"),
    ("A3", "A2"),
    ("A4", "A3"),
    ("A4", "A2"),
    ("A4", "A1"),
    ("A4", "A0"),
    ("x070_share_audience_alone", "A2"),
    ("x071_deficit_weighted_bonus_log", "A0"),
    ("x072_deficit_weighted_bonus_fair", "A0"),
)


def checkpoint_summaries(name: str, phase: str) -> pd.DataFrame:
    return curve_summaries(harness.curves(name, phase), name)


def curve_summaries(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = []
    for (group, model, seed), curve in frame.groupby(["group", "model", "seed"]):
        curve = curve.sort_values("alpha")
        ndcg, aplt = curve["nDCG_binary"].to_numpy(), curve["APLT"].to_numpy()
        loss = 100 * (1 - ndcg / ndcg[0])
        gain = 100 * (aplt / aplt[0] - 1)
        absolute = aplt - aplt[0]
        i0, abs0 = aggregate_curves.frontier(loss, gain, absolute, 0)
        i1, abs1 = aggregate_curves.frontier(loss, gain, absolute, 1)
        i5, abs5 = aggregate_curves.frontier(loss, gain, absolute, 5)
        rows.append(
            {
                "method": name,
                "group": group,
                "model": model,
                "seed": seed,
                "I0": i0,
                "I1": i1,
                "I5": i5,
                "abs0": abs0,
                "abs1": abs1,
                "abs5": abs5,
                "area": float(
                    np.mean(
                        [
                            aggregate_curves.frontier(loss, gain, absolute, b)[0]
                            for b in aggregate_curves.BUDGETS
                        ]
                    )
                ),
                "reaches5": bool(loss.max() >= 5),
            }
        )
    return pd.DataFrame(rows)


def compare(table: pd.DataFrame, first: str, second: str, expected: int = 60) -> pd.DataFrame:
    key = ["group", "model", "seed"]
    a = table[table["method"] == first].set_index(key)
    b = table[table["method"] == second].set_index(key)
    if len(a) != expected or len(b) != expected:
        raise ValueError(f"{first} or {second} does not have {expected} checkpoints")
    b = b.loc[a.index]
    paired = pd.DataFrame(index=a.index)
    for column in SUMMARIES:
        paired[f"{column}_A"] = a[column]
        paired[f"{column}_B"] = b[column]
    paired["rel_abs5"] = 100 * (a["abs5"] / b["abs5"].where(b["abs5"] != 0) - 1)
    for column in ("abs0", "abs1", "abs5", "area"):
        paired[f"wins_{column}"] = (a[column] > b[column]).astype(int)
        paired[f"ties_{column}"] = (a[column] == b[column]).astype(int)
    paired = paired.reset_index()
    paired.insert(0, "B", second)
    paired.insert(0, "A", first)
    return paired


def reduce(paired: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    means = [f"{c}_{s}" for c in SUMMARIES for s in "AB"] + ["rel_abs5"]
    grouped = paired.groupby(["A", "B", *by], sort=False)
    table = grouped[means].mean()
    for column in ("abs0", "abs1", "abs5", "area"):
        table[f"wins_{column}"] = grouped[f"wins_{column}"].sum()
        table[f"ties_{column}"] = grouped[f"ties_{column}"].sum()
    table["n"] = grouped.size()
    return table.reset_index()


def resolve(label: str) -> str:
    return LADDER.get(label, label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair", nargs=2, action="append", metavar=("A", "B"), help="A is compared with B"
    )
    parser.add_argument("--phase", choices=("validation", "test"), default="validation")
    parser.add_argument("--tag", default="ladder", help="suffix of the output files")
    args = parser.parse_args()
    pairs = [(resolve(a), resolve(b)) for a, b in (args.pair or DEFAULT_PAIRS)]
    names = list(dict.fromkeys(name for pair in pairs for name in pair))
    table = pd.concat([checkpoint_summaries(name, args.phase) for name in names])
    paired = pd.concat([compare(table, a, b) for a, b in pairs])
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"paired_{args.phase}_{args.tag}"
    table.to_csv(OUT / f"{stem}_checkpoints.tsv", sep="\t", index=False, float_format="%.6f")
    cases = reduce(paired, ["group", "model"])
    groups = reduce(paired, ["group"])
    overall = reduce(paired, [])
    cases.to_csv(OUT / f"{stem}_cases.tsv", sep="\t", index=False, float_format="%.4f")
    groups.to_csv(OUT / f"{stem}_groups.tsv", sep="\t", index=False, float_format="%.4f")
    overall.to_csv(OUT / f"{stem}_overall.tsv", sep="\t", index=False, float_format="%.4f")
    short = ["A", "B", "group", "abs5_A", "abs5_B", "rel_abs5", "wins_abs5", "wins_area", "n"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(groups[short].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(overall[[c for c in short if c != "group"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
