"""x084 on the random split of MovieLens100K, next to the methods already there.

x084 is A4 with uniform weights on the 200 candidates instead of the softmax.
``evaluate.py`` evaluated it on the 20 checkpoints of the transfer check, in
validation and on the test, after the nine methods of ``evaluate.METHODS``.

``compare`` works on the curve of every checkpoint with the definitions of
``paired_seeds.py``: the absolute APLT@10 gain at 0%, 1% and 5% interpolated
relative nDCG@10 loss, and the paired comparisons of x084 with A4, A0, A2, A3,
the raw additive, the norm-preserving attenuation and the residual R3, per
model (5 seeds) and on the 20 checkpoints.

``lists`` recomputes the top-10 lists of x084, A4, A0 and the raw additive at
the two ends of the bracket around 1% and 5% loss with
``cohort_metrics.compute_checkpoint``, which checks nDCG@10 and APLT@10 against
the saved curve. ``exposure`` interpolates the exposure metrics in both phases.
In validation A4, A0 and the raw additive must equal the points published in
``cohort_metrics/transfer``. ``compare`` also writes the summary of x084 on the seed-averaged curves, with
the columns of ``summarize.py``. The tables are written by ``tables.py``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.exposure import cohort_metrics, harness, paired_seeds
from scripts.exposure.transfer import common, summarize

STEP = "x084_fair_audience_uniform_candidates"
PHASES = ("validation", "test")
REFERENCES = {
    "A4": "x067_fair_audience_alone",
    "A0": "x063_uniform_tail_bonus_control",
    "A2": "x069_unweighted_audience_alone",
    "A3": "x068_log_audience_alone",
    "additive raw": "ref_item_additive_raw",
    "norm-preserving attenuation": "ref_attenuation_norm_preserve",
    "R3": "ref_calib_residual_r3",
}
LISTS = (
    ("x084", STEP),
    ("A4", REFERENCES["A4"]),
    ("A0", REFERENCES["A0"]),
    ("A1", REFERENCES["additive raw"]),
)


def compare() -> None:
    jobs = summarize.plan_jobs([common.ML_GROUP])
    cases = []
    for phase in PHASES:
        mean = summarize.mean_curves(summarize.curves(STEP, phase, jobs))
        cases += [
            {"method": STEP, "phase": phase, "model": model, **summarize.case_summary(case)}
            for model, case in mean.groupby("model", sort=False)
        ]
        table = pd.concat(
            [
                paired_seeds.curve_summaries(summarize.curves(name, phase, jobs), name)
                for name in (STEP, *REFERENCES.values())
            ],
            ignore_index=True,
        )
        paired = pd.concat(
            [
                paired_seeds.compare(table, STEP, name, expected=20)
                for name in REFERENCES.values()
            ],
            ignore_index=True,
        )
        stem = common.OUT / f"x084_{phase}"
        table.to_csv(f"{stem}_checkpoints.tsv", sep="\t", index=False, float_format="%.6f")
        for suffix, by in (("cases", ["model"]), ("groups", [])):
            paired_seeds.reduce(paired, by).to_csv(
                f"{stem}_paired_{suffix}.tsv", sep="\t", index=False, float_format="%.6f"
            )
    pd.DataFrame(cases).to_csv(
        common.OUT / "x084_summary_cases.tsv", sep="\t", index=False, float_format="%.6f"
    )


@dataclass(frozen=True)
class ListSource(cohort_metrics.Source):
    """The four list methods on the transfer checkpoints, in either phase."""

    @property
    def methods(self) -> tuple:
        return LISTS

    @property
    def out(self) -> Path:
        return common.OUT / "x084_lists" / self.phase


def list_source(phase: str) -> ListSource:
    return ListSource(common.ML_GROUP, (common.ML_GROUP,), phase)


def exposure() -> None:
    parts = []
    for phase in PHASES:
        source = list_source(phase)
        points, receipts = cohort_metrics.load_points(source)
        check = cohort_metrics.verification(points)
        print(check.to_string(index=False))
        frame = cohort_metrics.interpolate(points, receipts, source.jobs(), source.methods)
        harness.write_table(check, source.out / "verification.tsv")
        harness.write_table(frame, source.out / "budget_points.tsv")
        parts.append(frame.assign(phase=phase))
    published = pd.read_csv(
        cohort_metrics.TRANSFER / common.ML_GROUP / "budget_points.tsv",
        sep="\t",
        float_precision="round_trip",
    )
    keys = ["method", "group", "model", "seed", "budget"]
    metrics = list(cohort_metrics.METRICS)
    shared = ["baseline", "A0", "A1", "A4"]
    own = parts[0][parts[0].method.isin(shared)].set_index(keys)[metrics].sort_index()
    theirs = published[published.method.isin(shared)].set_index(keys)[metrics].sort_index()
    if not own.index.equals(theirs.index) or not np.array_equal(
        own.to_numpy(), theirs.to_numpy(), equal_nan=True
    ):
        raise ValueError("The validation points differ from the published ones")
    harness.write_table(pd.concat(parts, ignore_index=True), common.OUT / "x084_exposure.tsv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("compare", "lists", "exposure"))
    parser.add_argument("--phase", choices=PHASES, default="validation", help="phase of lists")
    args = parser.parse_args()
    if args.step == "compare":
        compare()
    elif args.step == "lists":
        cohort_metrics.compute(list_source(args.phase))
    else:
        exposure()


if __name__ == "__main__":
    main()
