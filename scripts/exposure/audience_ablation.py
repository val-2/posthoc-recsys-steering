"""List measures of the audience-step ablation along the strength, on the test.

The ladder goes from the uniform bonus to the audience step and each step adds one thing:
A0 the uniform bonus (x063), A1 the raw additive, A2 the direction of the audience without
weight (x087), A3 the weight (1 - P_u)/P_u (x085) and A4 the weight (1 - P_u)/P_u^2, which is
the audience step (x084). From A2 on, every step weights the 200 candidates uniformly, as the
audience step does: the earlier ladder A2-A4 (x069, x068, x067) uses softmax
weights instead, because it was defined before x084 replaced x067. The test curves exist on
the 60 checkpoints. ``coverage_curves.py`` recomputed the lists of A0, A1 and x084 on a subset
of the grid; this script does the same for A2 and A3, on the test only, so that the ladder can
be drawn on ARP, Item Coverage, Gini and PopREO as well.

``grid_points`` is the rule of ``coverage_curves.grid_points`` for any list of methods:
strength zero, two points before 0.5% loss and the points closest to the first crossing of
0.5-15% loss on the seed-averaged curve, shared by the five seeds, plus the 1% and 5% brackets
of each checkpoint. ``check-rule`` verifies that it gives the shared points of
``coverage_curves`` for A0, A1 and x084. ``lists`` recomputes the lists with
``selected_points.coverage_checkpoint``, which stops if nDCG@10 or APLT@10 differ from the
saved curve, and ``summary`` checks strength zero against the measures of the model without
intervention (``--baseline``, by default ``coverage_curves/baseline.tsv``) and writes the seed
means of the shared points.

    PYTHONPATH=. python -m scripts.exposure.audience_ablation check-rule
    PYTHONPATH=. python -m scripts.exposure.audience_ablation lists --workers 2
    PYTHONPATH=. python -m scripts.exposure.audience_ablation summary
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from scripts.exposure import cohort_metrics, coverage_curves, harness, registry, selected_points

LADDER = registry.AUDIENCE_LADDER
LABELS = {name: label for label, name in LADDER.items()}
NEW = ("A2", "A3")
PHASE = "test"
OUT = harness.OUT / "audience_ablation"
KEY = ["group", "model", "seed"]
TOLERANCE = 1e-12
BASELINE = coverage_curves.OUT / "baseline.tsv"


def grid_points(jobs: list[dict], curve, names) -> pd.DataFrame:
    """The grid indices of ``coverage_curves.grid_points`` for ``names`` on ``jobs``.

    ``curve(name, job)`` returns the saved curve of one checkpoint.
    """
    rows = []
    for name in names:
        by_case: dict = {}
        for job in jobs:
            by_case.setdefault((job["group"], job["model"]), []).append((job, curve(name, job)))
        for (group, model), items in by_case.items():
            mean = sum(c[["nDCG_binary"]].to_numpy() for _, c in items) / len(items)
            loss = coverage_curves.losses(pd.DataFrame(mean, columns=["nDCG_binary"]))
            shared = {0, *(coverage_curves.crossing(loss, t) for t in coverage_curves.TARGETS)}
            above = np.flatnonzero(loss >= coverage_curves.MAX_LOSS)
            shared.add(int(above[0]) if len(above) else len(loss) - 1)
            start = coverage_curves.crossing(loss, coverage_curves.TARGETS[0])
            shared |= {round(start / 3), round(2 * start / 3)}
            for job, saved in items:
                own = {
                    b[end]
                    for budget in (1.0, 5.0)
                    for b in [cohort_metrics.bracket(saved, budget)]
                    for end in ("lo", "hi")
                }
                for index in sorted(shared | own):
                    rows.append({"name": name, "group": group, "model": model, "seed": int(job["seed"]),
                                 "grid_index": index, "shared": index in shared})
    return pd.DataFrame(rows)


def saved(name: str, job: dict) -> pd.DataFrame:
    return selected_points.read(name, PHASE, job)


def check_rule() -> None:
    """The rule gives the shared points that coverage_curves used for A0, A1 and x084."""
    names = [LADDER[label] for label in ("A0", "A1", "x084")]
    mine = grid_points(harness.jobs(), saved, names)
    theirs = pd.concat([pd.read_csv(path, sep="\t") for path in
                        sorted((coverage_curves.OUT / "points" / PHASE).glob("*.tsv"))], ignore_index=True)
    groups = {job["group"] for job in harness.jobs()}
    theirs = theirs[theirs.name.isin(names) & theirs.group.isin(groups)]
    columns = ["name", *KEY, "grid_index"]
    a = mine[mine.shared][columns].sort_values(columns).reset_index(drop=True)
    b = theirs[theirs.shared][columns].sort_values(columns).reset_index(drop=True)
    if not a.equals(b):
        raise ValueError("The rule does not give the shared points of coverage_curves")
    extra = mine.merge(theirs[columns], on=columns, how="left", indicator=True)
    if (extra._merge != "both").any():
        raise ValueError("A bracket point is missing from coverage_curves")
    print(f"rule: {len(a)} shared points and {len(mine)} points in all as in coverage_curves")


def point_path(job: dict):
    return OUT / "points" / PHASE / f"{job['group']}__{job['model']}__s{job['seed']}.tsv"


def compute(job: dict, points: pd.DataFrame) -> float:
    started = time.monotonic()
    frame = selected_points.coverage_checkpoint(job, points, PHASE, extended=True)
    chosen = points[(points.group == job["group"]) & (points.model == job["model"])
                    & (points.seed == int(job["seed"]))]
    frame = frame.merge(chosen[["name", "grid_index", "shared"]], on=["name", "grid_index"],
                        validate="one_to_one")
    frame["method"] = frame["name"].map(LABELS)
    frame.insert(0, "phase", PHASE)
    harness.write_table(frame, point_path(job))
    return time.monotonic() - started


def lists(workers: int) -> None:
    harness.check_ranking_kernel()
    points = grid_points(harness.jobs(), saved, [LADDER[label] for label in NEW])
    tasks = [(job, points) for job in harness.jobs() if not point_path(job).exists()]
    started, failures = time.monotonic(), 0
    with ProcessPoolExecutor(max_workers=workers, initializer=harness.initialized) as pool:
        futures = {pool.submit(compute, *task): task for task in tasks}
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future][0]
            label = f"{job['group']}/{job['model']}/s{job['seed']}"
            try:
                print(f"[{done}/{len(tasks)}] {label} {future.result():.1f}s", flush=True)
            except Exception:  # noqa: BLE001 - reported after all checkpoints
                failures += 1
                print(f"[{done}/{len(tasks)}] {label} FAILED", flush=True)
                traceback.print_exc()
    print(f"lists: {time.monotonic() - started:.0f}s", flush=True)
    if failures:
        raise RuntimeError(f"{failures} checkpoints failed")


def mean_curves(points: pd.DataFrame) -> pd.DataFrame:
    """Seed means of the shared points, with the columns of coverage_curves/mean_curves.tsv."""
    metrics = coverage_curves.METRICS
    means = (
        points[points.shared]
        .groupby(["phase", "group", "model", "method", "grid_index", "alpha"], sort=False)
        .agg(seeds=("seed", "size"), **{m: (m, "mean") for m in ("ndcg", "aplt", *metrics)})
        .reset_index()
    )
    if (means.seeds != 5).any():
        raise ValueError("A shared grid point does not cover the five seeds")
    return means


def summary(baseline: Path = BASELINE) -> None:
    points = pd.concat([pd.read_csv(point_path(job), sep="\t", float_precision="round_trip")
                        for job in harness.jobs()], ignore_index=True)
    base = pd.read_csv(baseline, sep="\t", float_precision="round_trip")
    base = base[base.phase == PHASE]
    measures = ["aplt", *coverage_curves.METRICS]
    zero = points[points.grid_index == 0].merge(base, on=KEY, suffixes=("", "_base"), validate="many_to_one")
    if len(zero) != 60 * len(NEW):
        raise ValueError(f"{len(zero)} points at strength 0")
    rows = []
    for measure in measures:
        reference = zero[f"{measure}_base"].abs()
        # Absolute where the reference is 0 (the replaced share at strength 0).
        difference = (zero[measure] - zero[f"{measure}_base"]).abs() / reference.where(reference > 0, 1)
        rows.append({"measure": measure, "points": len(zero), "max_relative_difference": difference.max()})
    check = pd.DataFrame(rows)
    harness.write_table(check, OUT / "check_strength_zero.tsv")
    print(check.to_string(index=False))
    if (check.max_relative_difference > TOLERANCE).any():
        raise ValueError("Strength 0 differs from the model without intervention")
    means = mean_curves(points)
    harness.write_table(means, OUT / "mean_curves.tsv")
    print(f"mean curves: {len(means)} points")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("check-rule", "lists", "summary"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--baseline", type=Path, default=BASELINE,
                        help="list measures of the model without intervention, per checkpoint")
    args = parser.parse_args()
    if args.step == "check-rule":
        check_rule()
    elif args.step == "lists":
        lists(args.workers)
    else:
        summary(args.baseline)


if __name__ == "__main__":
    main()
