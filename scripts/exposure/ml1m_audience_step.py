"""The audience step (x084) and its ablation on the 20 MovieLens 1M checkpoints of the thesis.

The 60 checkpoints of ``harness.jobs()`` cover MovieLens 100K, Amazon Video Games and LastFM.
This script runs the evaluation of the harness (``harness.evaluate_job``) on the 20 MovieLens 1M
checkpoints of the thesis manifest, with the output folder redirected at run time, in this process
and in each worker: the curves are written under ``ml1m_audience_step/`` instead of ``runs/``. The methods are the five steps of the ablation ladder of ``audience_ablation.py``,
from the uniform bonus (A0) to the audience step. None of them has a parameter chosen on
MovieLens 1M, so only the test is evaluated.

- ``curves``: the whole grid of every method on the 20 checkpoints (nDCG@10 and APLT@10).
- ``lists``: the lists at the grid points of ``audience_ablation.grid_points`` (the rule of
  ``coverage_curves.py``), recomputed by ``selected_points.coverage_checkpoint``, which stops if
  nDCG@10 or APLT@10 differ from the saved curve.
- ``summary``: checks every method and checkpoint at strength 0 against the per-seed rows of
  the model without intervention in the thesis curves of MovieLens 1M (``--neutral-rows``, the
  per-seed table of the curves block, saved in ``results/thesis/curves/curves_per_seed.tsv``) and
  writes the mean over the seeds of the shared points,
  with the columns of ``coverage_curves/mean_curves.tsv``.

    PYTHONPATH=. python -m scripts.exposure.ml1m_audience_step curves --workers 2
    PYTHONPATH=. python -m scripts.exposure.ml1m_audience_step lists --workers 2
    PYTHONPATH=. python -m scripts.exposure.ml1m_audience_step summary
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from scripts.exposure import audience_ablation, coverage_curves, harness, selected_points

NAMES = list(audience_ablation.LADDER.values())
GROUP = "ml1m_temporal"
PHASE = "test"
NEUTRAL_ROWS = harness.ROOT / "results/thesis/curves/curves_per_seed.tsv"
OUT = harness.OUT / "ml1m_audience_step"
KEY = ["group", "model", "seed"]
MEASURES = {"ndcg": "nDCG_binary", "aplt": "APLT", "arp": "ARP", "distinct": "ItemCoverage",
            "gini": "Gini", "popreo": "PopREO"}
TOLERANCE = 1e-9
WORKERS = 2


def redirect() -> None:
    """Point the harness at the output folder here."""
    harness.OUT = OUT


def start_worker() -> None:
    harness.initialized()
    redirect()


def jobs() -> list[dict]:
    plan = harness.manifest_jobs((GROUP,))
    if len(plan) != 20:
        raise ValueError("The manifest must hold 20 MovieLens 1M checkpoints")
    return sorted(plan, key=lambda job: (job["model"], job["seed"]))


def pool_run(tasks: list, function) -> None:
    failures = 0
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=start_worker) as pool:
        futures = {pool.submit(function, *task): task for task in tasks}
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future][0]
            label = f"{job['model']}/s{job['seed']}"
            try:
                result = future.result()
                seconds = result["seconds"] if isinstance(result, dict) else result
                print(f"[{done}/{len(tasks)}] {label} {seconds:.1f}s", flush=True)
            except Exception:  # noqa: BLE001 - reported after all checkpoints
                failures += 1
                print(f"[{done}/{len(tasks)}] {label} FAILED", flush=True)
                traceback.print_exc()
    if failures:
        raise RuntimeError(f"{failures} checkpoints failed")


# --------------------------------------------------------------------------
# Curves


def curves() -> None:
    for name in NAMES:
        harness.load_method(name)
    harness.check_ranking_kernel()
    value = harness.harness_digest()
    started = time.monotonic()
    pool_run([(job, PHASE, NAMES, value) for job in jobs()], harness.evaluate_job)
    print(f"curves: {time.monotonic() - started:.0f}s", flush=True)


def saved_curve(name: str, job: dict) -> pd.DataFrame:
    path = harness.output_path(name, PHASE, job)
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


# --------------------------------------------------------------------------
# Lists


class Source:
    """The two calls of ``coverage_checkpoint`` on a cohort_metrics Source."""

    def context(self, job: dict):
        return harness.load_context(job, PHASE)

    def curve_path(self, name: str, job: dict) -> Path:
        return harness.output_path(name, PHASE, job)


def point_path(job: dict) -> Path:
    return OUT / "points" / PHASE / f"{job['group']}__{job['model']}__s{job['seed']}.tsv"


def compute(job: dict, points: pd.DataFrame) -> float:
    started = time.monotonic()
    frame = selected_points.coverage_checkpoint(job, points, PHASE, Source(), extended=True)
    chosen = points[(points.model == job["model"]) & (points.seed == int(job["seed"]))]
    frame = frame.merge(chosen[["name", "grid_index", "shared"]], on=["name", "grid_index"],
                        validate="one_to_one")
    frame["method"] = frame["name"].map(audience_ablation.LABELS)
    frame.insert(0, "phase", PHASE)
    harness.write_table(frame, point_path(job))
    return time.monotonic() - started


def lists() -> None:
    harness.check_ranking_kernel()
    points = audience_ablation.grid_points(jobs(), saved_curve, NAMES)
    tasks = [(job, points) for job in jobs() if not point_path(job).exists()]
    started = time.monotonic()
    pool_run(tasks, compute)
    print(f"lists: {time.monotonic() - started:.0f}s", flush=True)


# --------------------------------------------------------------------------
# Summary


def summary(neutral_rows: Path = NEUTRAL_ROWS) -> None:
    catalog = len(harness.load_embeddings(jobs()[0])[1])
    points = pd.concat([pd.read_csv(point_path(job), sep="\t", float_precision="round_trip")
                        for job in jobs()], ignore_index=True)
    points["distinct"] = points.coverage * catalog
    zero = points[points.grid_index == 0]
    thesis = pd.read_csv(neutral_rows, sep="\t", float_precision="round_trip")
    thesis = thesis[(thesis.method == "residual") & (thesis.param == 0)]
    merged = zero.merge(thesis, on=KEY, validate="many_to_one")
    if len(merged) != 20 * len(NAMES):
        raise ValueError(f"{len(merged)} points share strength 0 with the thesis")
    rows = []
    for mine, theirs in MEASURES.items():
        relative = ((merged[mine] - merged[theirs]) / merged[theirs]).abs().max()
        rows.append({"measure": theirs, "points": len(merged), "max_relative_difference": relative})
    check = pd.DataFrame(rows)
    harness.write_table(check, OUT / "check_strength_zero.tsv")
    print(check.to_string(index=False))
    if (check.max_relative_difference > TOLERANCE).any():
        raise ValueError("Strength 0 differs from the thesis model without intervention")
    means = audience_ablation.mean_curves(points)
    harness.write_table(means, OUT / "mean_curves.tsv")
    reach = []
    for name in NAMES:
        for job in jobs():
            loss = coverage_curves.losses(saved_curve(name, job))
            reach.append({"method": audience_ablation.LABELS[name], **{k: job[k] for k in KEY},
                          "max_loss": float(loss.max()), "reaches_5": bool((loss >= 5).any())})
    reach = pd.DataFrame(reach)
    harness.write_table(reach, OUT / "reach.tsv")
    print(f"mean curves: {len(means)} points")
    print("checkpoints that reach 5% loss:", reach.groupby("method", sort=False).reaches_5.sum().to_dict())


def main() -> None:
    global WORKERS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("curves", "lists", "summary"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--neutral-rows", type=Path, default=NEUTRAL_ROWS,
                        help="per-seed curves with the rows of the model without intervention "
                             "(method residual, param 0)")
    args = parser.parse_args()
    WORKERS = args.workers
    redirect()
    if args.step == "summary":
        summary(args.neutral_rows)
    else:
        {"curves": curves, "lists": lists}[args.step]()


if __name__ == "__main__":
    sys.exit(main())
