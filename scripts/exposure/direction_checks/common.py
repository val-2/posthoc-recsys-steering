"""Shared helpers for the direction checks on the 60 final checkpoints.

The checks reuse the frozen inventory and the train-only context of the
long-tail exposure harness (``harness.jobs`` and ``harness.load_context``), so
embeddings, popularity counts and the 80/20 partition are exactly the ones of
the final experiments. Only the validation phase is ever loaded: the test
interactions of the three datasets stay closed.

Metric evaluation mirrors ``harness.evaluate_job`` (same masks, ranking kernel,
WarpRec nDCG@10 and APLT@10) but writes to the output folder of the checks and
accepts in-memory directions instead of method modules, so the harness and the
methods of the exposure search stay untouched.
"""

from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_name, "1")

from collections.abc import Callable, Iterator  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import sparse  # noqa: E402
from warprec.evaluation.metrics.accuracy.ndcg import nDCGRendle2020  # noqa: E402
from warprec.evaluation.metrics.bias.aplt import APLT  # noqa: E402

from scripts.exposure import harness  # noqa: E402
from scripts.exposure.plot_curves import (  # noqa: E402,F401
    GROUP_LABELS,
    GROUPS,
    MODEL_LABELS,
    MODELS,
    PALETTE,
)
from scripts.steering import residual_stationarity as geometry  # noqa: E402

OUT = harness.OUT / "direction_checks"
FIGURES = OUT / "figures"
PHASE = "validation"
KEY = ["group", "model", "seed"]
CASE = ["group", "model"]


def initialize() -> None:
    """One CPU thread per process."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def selected_jobs(groups=None, limit: int | None = None) -> list[dict]:
    """Final checkpoints, optionally restricted to some datasets."""
    return [job for job in harness.jobs() if not groups or job["group"] in groups][:limit]


def contexts(groups=None, limit=None) -> Iterator[tuple[dict, harness.Context]]:
    """Yield the selected final checkpoints with their validation-phase context."""
    for job in selected_jobs(groups, limit):
        context, _, _, _ = harness.load_context(job, PHASE)
        yield job, context


def run_id(job: dict) -> str:
    return f"{job['group']}__{job['model']}__s{job['seed']}"


def write_tsv(frame: pd.DataFrame, name: str) -> Path:
    path = OUT / name
    harness.write_table(frame, path)
    return path


def read_tsv(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, sep="\t")


def seed_summary(frame: pd.DataFrame, values: list[str], by=None) -> pd.DataFrame:
    """Mean and SD over the five seeds of each dataset/model case."""
    by = list(by or CASE)
    grouped = frame.groupby(by, sort=False)[values]
    summary = grouped.agg(["mean", "std"])
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    summary["n_seeds"] = frame.groupby(by, sort=False)["seed"].nunique()
    return summary.reset_index()


def case_order(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort rows by dataset and model in the order of the thesis figures."""
    order = {group: index for index, group in enumerate(GROUPS)}
    models = {model: index for index, model in enumerate(MODELS)}
    return frame.sort_values(
        ["group", "model"],
        key=lambda column: column.map(order if column.name == "group" else models),
        kind="stable",
    ).reset_index(drop=True)


# --------------------------------------------------------------------------
# Metric curves on validation


def _metrics(context: harness.Context):
    n_users = len(context.users)
    ndcg = nDCGRendle2020(k=harness.TOP_K, num_users=n_users).set_dtype(torch.float64)
    aplt = APLT(
        k=harness.TOP_K, num_users=n_users, item_interactions=context.counts
    ).set_dtype(torch.float64)
    aplt.long_tail = context.tail
    return ndcg, aplt


@torch.no_grad()
def evaluate(
    job: dict,
    prepare: Callable[[harness.Context], dict],
    linear: dict[str, Callable] | None = None,
    nonlinear: dict[str, Callable] | None = None,
    grid=harness.DENSE_GRID,
    strengths=None,
) -> pd.DataFrame:
    """Validation nDCG@10 and APLT@10 of several interventions on one checkpoint.

    ``linear`` maps a name to ``f(context, state, rows, scores) -> delta`` whose
    scores at strength ``a`` are ``scores + a * delta`` (evaluated on ``grid``).
    ``nonlinear`` maps a name to ``f(context, state, rows, scores, strength)``
    returning the modified scores (evaluated on ``strengths[name]``). The
    baseline ranking is checked against the frozen reference of the harness.
    """
    linear, nonlinear = linear or {}, nonlinear or {}
    context, observed, target, reference = harness.load_context(job, PHASE)
    state = prepare(context)
    grids = {name: list(grid) for name in linear}
    grids.update({name: [0.0, *strengths[name]] for name in nonlinear})
    target_counts = np.diff(target.indptr)
    valid_count = int((target_counts > 0).sum())
    ndcg, aplt = _metrics(context)
    points = {
        name: np.empty((len(values), valid_count, 2)) for name, values in grids.items()
    }
    changed = {name: np.zeros(len(values)) for name, values in grids.items()}
    cursor = 0
    for start in range(0, len(context.users), harness.BATCH_SIZE):
        block = context.users[start : start + harness.BATCH_SIZE]
        ids = np.arange(start, start + len(block))
        scores = block @ context.items.T
        geometry.mask_scores(scores, observed, start)
        baseline = scores.topk(20).indices
        np.testing.assert_array_equal(baseline.numpy(), reference[ids])
        keep = target_counts[ids] > 0
        if not keep.any():
            continue
        rows, base, baseline = ids[keep], scores[keep], baseline[keep]
        ideal = torch.from_numpy(
            (np.arange(10)[None, :] < target_counts[rows, None]).astype(np.float64)
        )
        for name, values in grids.items():
            if name in linear:
                delta = linear[name](context, state, rows, base.clone())
                if delta.shape != base.shape or not delta.isfinite().all():
                    raise ValueError(f"{name}: invalid score increment")
                ranked = [
                    baseline,
                    *harness.ranked_chunks(base, delta.float(), values[1:]),
                ]
            else:
                ranked = [baseline]
                for strength in values[1:]:
                    modified = nonlinear[name](
                        context, state, rows, base.clone(), strength
                    ).float()
                    harness.mask_rows(modified, observed, rows)
                    ranked.append(modified.topk(20).indices)
            ranks = torch.stack(ranked)
            seen = observed[
                np.broadcast_to(rows[None, :, None], ranks[..., :10].shape).ravel(),
                ranks[..., :10].numpy().ravel(),
            ]
            if seen.nnz if sparse.issparse(seen) else np.any(seen):
                raise ValueError(f"{name}: observed item in a ranking")
            metric_values, overlap = harness.block_metrics(
                ranks, baseline, rows, ideal, target, ndcg, aplt
            )
            points[name][:, cursor : cursor + len(rows)] = metric_values
            changed[name] += overlap
        cursor += len(rows)
    if cursor != valid_count:
        raise ValueError("Not every user with validation items was evaluated")
    frames = []
    for name, values in grids.items():
        means = points[name].mean(axis=1)
        frames.append(
            pd.DataFrame(
                {
                    "group": job["group"],
                    "model": job["model"],
                    "seed": job["seed"],
                    "variant": name,
                    "alpha": values,
                    "nDCG_binary": means[:, 0],
                    "APLT": means[:, 1],
                    "changed_top10": changed[name] / valid_count,
                    "users": valid_count,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def relative_to_baseline(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Add the nDCG@10 loss and APLT@10 gain (in %) relative to alpha = 0."""
    base = frame[frame["alpha"] == 0].set_index(by)[["nDCG_binary", "APLT"]]
    frame = frame.join(base, on=by, rsuffix="_0")
    frame["loss"] = 100 * (1 - frame["nDCG_binary"] / frame["nDCG_binary_0"])
    frame["gain"] = 100 * (frame["APLT"] / frame["APLT_0"] - 1)
    return frame.drop(columns=["nDCG_binary_0", "APLT_0"])


def budget_scores(curve: pd.DataFrame) -> dict:
    """Harness reading of one seed-averaged curve: best APLT gain at 0% and 5%."""
    curve = curve.sort_values("alpha")
    row = {"max_loss": float(curve["loss"].max())}
    for budget in harness.BUDGETS:
        feasible = curve[curve["loss"] <= budget + 1e-12]
        best = feasible.loc[feasible["gain"].idxmax()]
        row[f"V{budget}"] = float(best["gain"])
        row[f"alpha{budget}"] = float(best["alpha"])
    positive = curve[curve["alpha"] > 0]
    joint = positive[(positive["loss"] <= 0) & (positive["gain"] > 0)]
    row["joint_points"] = int(len(joint))
    return row
