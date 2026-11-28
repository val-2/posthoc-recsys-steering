"""Direction controls of the personal residual on the 60 final checkpoints.

Section 3.4.3 of the thesis replaces the residual r_u = h_u - m_u with simpler
directions d_u and keeps the step p'_u = p_u + alpha ||p_u|| d_u / ||d_u||, so
that for the same alpha only the direction changes. The preliminary study ran
on two MF-BPR checkpoints of MovieLens 1M (temporal split, at most 100 epochs)
and on the test set. Here the same directions, built as in
``run_posthoc_discovery.recommend_configs``, are evaluated on validation for the
60 final checkpoints along the 80-point grid of the harness:

- ``residual``: h_u - m_u, with m_u the softmax centroid of the top-200 eligible
  items at temperature max(SD of their scores, 0.05) (R3, t = 1);
- ``history``: h_u;
- ``negative_candidates``: -m_u;
- ``history_minus_catalog``: h_u - q_bar, with q_bar the catalog centroid;
- ``shuffled_history``: h_pi(u) - m_u, pi a random user permutation (NumPy
  generator with seed 271828, as in the original study);
- ``mean_history``: h_bar - m_u, h_bar the mean of the history centroids;
- ``mean_history_inverted``: m_u - h_bar, the reversed control of the old figure.

Every direction gives a score change linear in alpha, so the curves use the
pruned ranking kernel of the harness. The residual curve must reproduce the
saved ``ref_calib_residual_r3`` validation run of the harness.
"""

from __future__ import annotations

import argparse

from scripts.exposure.direction_checks import common  # noqa: I001 (sets threads)

import numpy as np
import pandas as pd
import torch

from scripts.exposure import harness
from scripts.plots.plot_publication_temperature_tradeoffs import candidate_mean
from scripts.steering import residual_stationarity as geometry

NAME = "8_direction_controls"
RUNS = common.OUT / "runs" / NAME
DIRECTIONS = (
    "residual",
    "history",
    "negative_candidates",
    "history_minus_catalog",
    "shuffled_history",
    "mean_history",
    "mean_history_inverted",
)


def prepare(context):
    permutation = torch.from_numpy(
        np.random.default_rng(271828).permutation(len(context.users))
    )
    return {
        "permutation": permutation,
        "catalog": context.items.mean(0),
        "mean_history": context.profile.mean(0),
        "cache": {},
    }


def components(context, state, rows, scores):
    """History and candidate centroids of a block, computed once per block."""
    key = int(rows[0])
    if key not in state["cache"]:
        top = scores.topk(200)
        if not top.values.isfinite().all():
            raise ValueError("Fewer than 200 admissible candidates")
        state["cache"] = {
            key: (
                context.profile[rows],
                candidate_mean(top.values, context.items[top.indices], 1.0),
            )
        }
    return state["cache"][key]


def direction(name):
    def block_delta(context, state, rows, scores):
        history, candidates = components(context, state, rows, scores)
        if name == "residual":
            value = history - candidates
        elif name == "history":
            value = history
        elif name == "negative_candidates":
            value = -candidates
        elif name == "history_minus_catalog":
            value = history - state["catalog"]
        elif name == "shuffled_history":
            value = context.profile[state["permutation"][rows]] - candidates
        elif name == "mean_history":
            value = state["mean_history"] - candidates
        elif name == "mean_history_inverted":
            value = candidates - state["mean_history"]
        else:
            raise ValueError(name)
        return geometry.unit_step(value, context.users[rows]) @ context.items.T

    return block_delta


def run(groups=None, limit=None) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    linear = {name: direction(name) for name in DIRECTIONS}
    for job in common.selected_jobs(groups, limit):
        path = RUNS / f"{common.run_id(job)}.tsv"
        if path.exists():
            continue
        frame = common.evaluate(job, prepare, linear=linear)
        harness.write_table(frame, path)
        print(f"{common.run_id(job)} done", flush=True)


def check_reference(curves: pd.DataFrame) -> float:
    """Largest gap between the residual curve and the saved harness run."""
    gaps = []
    for job in harness.jobs():
        saved = pd.read_csv(harness.output_path("ref_calib_residual_r3", "validation", job), sep="\t")
        mine = curves[
            (curves["group"] == job["group"])
            & (curves["model"] == job["model"])
            & (curves["seed"] == job["seed"])
            & (curves["variant"] == "residual")
        ]
        np.testing.assert_allclose(mine["alpha"].to_numpy(), saved["alpha"].to_numpy())
        for column in ("nDCG_binary", "APLT", "changed_top10"):
            gaps.append(np.abs(mine[column].to_numpy() - saved[column].to_numpy()).max())
    return float(max(gaps))


def summarize() -> None:
    curves = pd.concat(
        [pd.read_csv(path, sep="\t") for path in sorted(RUNS.glob("*.tsv"))], ignore_index=True
    )
    if len(curves) != 60 * len(DIRECTIONS) * len(harness.DENSE_GRID):
        raise ValueError("Incomplete direction-control curves")
    gap = check_reference(curves)
    if gap > 1e-12:
        raise AssertionError(f"Residual curve differs from the harness run: {gap}")
    mean = (
        curves.groupby(["group", "model", "variant", "alpha"], sort=False)[
            ["nDCG_binary", "APLT", "changed_top10"]
        ]
        .mean()
        .reset_index()
    )
    mean = common.relative_to_baseline(mean, ["group", "model", "variant"])
    common.write_tsv(mean, f"{NAME}_seed_mean_curves.tsv")
    rows = []
    for (group, model, variant), curve in mean.groupby(["group", "model", "variant"], sort=False):
        at = curve.set_index("alpha")
        rows.append(
            {
                "group": group,
                "model": model,
                "variant": variant,
                **common.budget_scores(curve),
                "loss_at_0.05": float(at.loc[0.05, "loss"]),
                "gain_at_0.05": float(at.loc[0.05, "gain"]),
                "loss_at_0.1": float(at.loc[0.1, "loss"]),
                "gain_at_0.1": float(at.loc[0.1, "gain"]),
            }
        )
    common.write_tsv(common.case_order(pd.DataFrame(rows)), f"{NAME}_summary.tsv")
    print(f"residual curve matches ref_calib_residual_r3 (max gap {gap:.1e})")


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
