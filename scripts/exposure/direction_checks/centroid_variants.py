"""Validation metrics of normalized steering with alternative centroid groups.

The direction of normalized additive and angular steering is estimated from
the centroids of the short-head and long-tail items. Two preliminary studies
changed only the items used for these centroids, while steering was still
applied to the canonical long-tail and the metrics used the canonical
partition: the 10% most and least popular items (``extreme_10``) and the
removal of items with fewer than 5, 10 or 20 train interactions
(``min_5``/``min_10``/``min_20``). They compared the variants at the same
strength, mainly at alpha = 0.40 and theta = 30 degrees.

This script repeats the comparison on validation for the 60 final checkpoints,
at alpha in {0.4, 1.0} for normalized additive steering and at
theta in {-30, 30} degrees for normalized angular steering. The transforms are
those of the harness references (``additive_normalized_items`` and
``apply_angular_transform`` with the normalized plane); only the long-tail
columns of the score matrix are recomputed, because the other items are not
modified. The ``cumulative_80`` variant must reproduce the saved
``ref_item_additive_normalized`` and ``ref_item_angular_normalized`` runs at the
strengths they share.
"""

from __future__ import annotations

import argparse

from scripts.exposure.direction_checks import common  # noqa: I001 (sets threads)

import numpy as np
import pandas as pd

from scripts.exposure import harness
from scripts.exposure.methods._shared import additive_normalized_items
from scripts.steering import item_steering_mvp as steering
from scripts.steering.run_popularity_axis_attenuation import popularity_axis

NAME = "45_centroid_variants"
RUNS = common.OUT / "runs" / NAME
VARIANTS = ("cumulative_80", "extreme_10", "min_5", "min_10", "min_20")
ADDITIVE = (0.4, 1.0)
ANGULAR = (-30.0, 30.0)
REFERENCES = {
    "additive": "ref_item_additive_normalized",
    "angular": "ref_item_angular_normalized",
}


def estimation_groups(context, variant):
    counts = context.counts.float()
    if variant == "cumulative_80":
        return context.head, context.tail
    if variant == "extreme_10":
        return steering.compute_direction_estimation_groups(counts, "extreme_10")
    threshold = int(variant.split("_")[1])
    return steering.filter_direction_estimation_groups(
        context.head, context.tail, counts, threshold
    )


def available(context) -> list[str]:
    """Variants whose estimation groups are not empty on this dataset."""
    tail_counts = context.counts[context.tail]
    return [
        variant
        for variant in VARIANTS
        if not variant.startswith("min_") or (tail_counts >= int(variant[4:])).any()
    ]


def prepare(context):
    """Modified long-tail rows for every available variant and strength."""
    items, tail = context.items, context.tail
    state = {}
    for variant in available(context):
        head_used, tail_used = estimation_groups(context, variant)
        axis = popularity_axis(items, head_used, tail_used)
        plane = steering.compute_angular_plane(
            items, head_used, tail_used, "item_pca_residual", True
        )
        for strength in ADDITIVE:
            modified = additive_normalized_items(items, tail, axis, strength)
            state[("additive", variant, strength)] = modified[tail]
        for degree in ANGULAR:
            modified, _ = steering.apply_angular_transform(
                items, degree, plane["b1"], plane["b2"], "tail_only_angular_relative", tail
            )
            state[("angular", variant, degree)] = modified[tail]
    return state


def scorer(method, variant):
    def block_scores(context, state, rows, scores, strength):
        scores[:, context.tail] = context.users[rows] @ state[(method, variant, strength)].T
        return scores

    return block_scores


def run(groups=None, limit=None) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    nonlinear, strengths = {}, {}
    for variant in VARIANTS:
        nonlinear[f"additive:{variant}"] = scorer("additive", variant)
        strengths[f"additive:{variant}"] = ADDITIVE
        nonlinear[f"angular:{variant}"] = scorer("angular", variant)
        strengths[f"angular:{variant}"] = ANGULAR
    for job in common.selected_jobs(groups, limit):
        path = RUNS / f"{common.run_id(job)}.tsv"
        if path.exists():
            continue
        context, _, _, _ = harness.load_context(job, common.PHASE)
        names = [name for name in nonlinear if name.split(":")[1] in available(context)]
        frame = common.evaluate(
            job,
            prepare,
            nonlinear={name: nonlinear[name] for name in names},
            strengths={name: strengths[name] for name in names},
        )
        harness.write_table(frame, path)
        print(f"{common.run_id(job)} done", flush=True)


def check_references(curves: pd.DataFrame) -> float:
    gaps = []
    for job in harness.jobs():
        for method, reference in REFERENCES.items():
            saved = pd.read_csv(harness.output_path(reference, "validation", job), sep="\t")
            mine = curves[
                (curves["group"] == job["group"])
                & (curves["model"] == job["model"])
                & (curves["seed"] == job["seed"])
                & (curves["variant"] == f"{method}:cumulative_80")
            ]
            shared = mine.merge(saved, on="alpha", suffixes=("", "_saved"))
            if len(shared) < 3:
                raise ValueError("Too few shared strengths with the reference run")
            for column in ("nDCG_binary", "APLT"):
                gaps.append(np.abs(shared[column] - shared[f"{column}_saved"]).max())
    return float(max(gaps))


def summarize() -> None:
    curves = pd.concat(
        [pd.read_csv(path, sep="\t") for path in sorted(RUNS.glob("*.tsv"))], ignore_index=True
    )
    if curves[["group", "model", "seed"]].drop_duplicates().shape[0] != 60:
        raise ValueError("Incomplete centroid-variant runs")
    gap = check_references(curves)
    curves[["method", "centroids"]] = curves["variant"].str.split(":", expand=True)
    curves = common.relative_to_baseline(curves, ["group", "model", "seed", "variant"])
    common.write_tsv(curves, f"{NAME}_per_checkpoint.tsv")
    mean = (
        curves.groupby(["group", "model", "method", "centroids", "alpha"], sort=False)[
            ["nDCG_binary", "APLT", "changed_top10"]
        ]
        .mean()
        .reset_index()
    )
    mean = common.relative_to_baseline(mean, ["group", "model", "method", "centroids"])
    reference = mean[mean["centroids"] == "cumulative_80"].set_index(
        ["group", "model", "method", "alpha"]
    )[["loss", "gain"]]
    mean = mean.join(reference, on=["group", "model", "method", "alpha"], rsuffix="_cumulative_80")
    mean["loss_difference_pp"] = mean["loss"] - mean["loss_cumulative_80"]
    mean["gain_difference_pp"] = mean["gain"] - mean["gain_cumulative_80"]
    mean = mean[mean["alpha"] != 0]
    common.write_tsv(common.case_order(mean), f"{NAME}_seed_mean.tsv")
    print(f"cumulative_80 matches the harness references (max gap {gap:.1e})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    common.initialize()
    if not args.summarize_only:
        run(args.groups, args.limit)
    if args.groups is None and args.limit is None:
        summarize()


if __name__ == "__main__":
    main()
