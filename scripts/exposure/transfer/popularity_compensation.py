"""x095 with beta = 0 on the random split of MovieLens100K, next to x084.

x095 is the Popularity Compensation of Zhu et al. (WSDM 2021). Its beta and its
grid were fixed in ``popularity_bonus_plan.md`` on the validation of the three
original datasets. ``evaluate.py`` evaluated it on the 20 checkpoints of the
transfer check, in validation and on the test, after x084.

The readings are those of ``uniform_candidates.py``. ``compare`` works on the
curve of every checkpoint with the definitions of ``paired_seeds.py`` and
compares x095 with x084, A0 and the raw additive. ``lists`` recomputes the
top-10 lists of x095 at the two ends of the brackets around 1% and 5% loss with
``cohort_metrics.compute_checkpoint``, which checks nDCG@10 and APLT@10 against
the saved curve. ``exposure`` interpolates the exposure metrics and puts them
beside the published points of x084, A0 and the raw additive: the strength-zero
lists of x095 must equal the published baseline. The tables are written by
``tables.py``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.exposure import cohort_metrics, harness, paired_seeds
from scripts.exposure.transfer import common, summarize, uniform_candidates

STEP = "x095_popularity_compensation_b0"
PHASES = uniform_candidates.PHASES
REFERENCES = {
    "`x084`": uniform_candidates.STEP,
    "A0": uniform_candidates.REFERENCES["A0"],
    "additive raw": uniform_candidates.REFERENCES["additive raw"],
}


@dataclass(frozen=True)
class ListSource(cohort_metrics.Source):
    """x095 on the transfer checkpoints, in either phase."""

    @property
    def methods(self) -> tuple:
        return (("x095", STEP),)

    @property
    def out(self) -> Path:
        return common.OUT / "x095_lists" / self.phase


def list_source(phase: str) -> ListSource:
    return ListSource(common.ML_GROUP, (common.ML_GROUP,), phase)


def compare() -> None:
    jobs = summarize.plan_jobs([common.ML_GROUP])
    cases = []
    for phase in PHASES:
        frames = {
            name: summarize.curves(name, phase, jobs) for name in (STEP, *REFERENCES.values())
        }
        cases += [
            {"method": STEP, "phase": phase, "model": model, **summarize.case_summary(case)}
            for model, case in summarize.mean_curves(frames[STEP]).groupby("model", sort=False)
        ]
        table = pd.concat(
            [paired_seeds.curve_summaries(frame, name) for name, frame in frames.items()],
            ignore_index=True,
        )
        paired = pd.concat(
            [
                paired_seeds.compare(table, STEP, name, expected=20)
                for name in REFERENCES.values()
            ],
            ignore_index=True,
        )
        stem = common.OUT / f"x095_{phase}"
        table.to_csv(f"{stem}_checkpoints.tsv", sep="\t", index=False, float_format="%.6f")
        for suffix, by in (("cases", ["model"]), ("groups", [])):
            paired_seeds.reduce(paired, by).to_csv(
                f"{stem}_paired_{suffix}.tsv", sep="\t", index=False, float_format="%.6f"
            )
    pd.DataFrame(cases).to_csv(
        common.OUT / "x095_summary_cases.tsv", sep="\t", index=False, float_format="%.6f"
    )


def exposure() -> None:
    published = pd.read_csv(
        common.OUT / "x084_exposure.tsv", sep="\t", float_precision="round_trip"
    )
    keys = ["model", "seed", "budget"]
    metrics = list(cohort_metrics.METRICS)
    parts = []
    for phase in PHASES:
        source = list_source(phase)
        points, receipts = cohort_metrics.load_points(source)
        check = cohort_metrics.verification(points)
        print(check.to_string(index=False))
        frame = cohort_metrics.interpolate(points, receipts, source.jobs(), source.methods)
        harness.write_table(check, source.out / "verification.tsv")
        harness.write_table(frame, source.out / "budget_points.tsv")
        theirs = published[(published.phase == phase) & (published.method == "baseline")]
        own = frame[frame.method == "baseline"].set_index(keys)[metrics].sort_index()
        theirs = theirs.set_index(keys)[metrics].sort_index()
        if not own.index.equals(theirs.index) or not np.array_equal(
            own.to_numpy(), theirs.to_numpy(), equal_nan=True
        ):
            raise ValueError("The baseline lists differ from the published ones")
        parts.append(frame[frame.method == "x095"].assign(phase=phase))
    beside = published[published.method.isin(["baseline", "x084", "A0", "A1"])]
    harness.write_table(
        pd.concat([*parts, beside], ignore_index=True), common.OUT / "x095_exposure.tsv"
    )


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
