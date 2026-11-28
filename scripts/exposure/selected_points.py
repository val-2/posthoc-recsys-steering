"""Strengths selected on validation and read on the test, with a loss budget.

The test tables of the research read every curve at an interpolated 5%
relative nDCG@10 loss of the test curve itself, so the test nDCG decides where
the test is read. This script follows instead the APLT rule of the thesis
(Chapter 4, "Selection of the residual parameters"), extended to a budget b:
for every checkpoint (dataset, model, seed) and method, the selected strength
alpha* is the grid point with the highest validation APLT@10 among those whose
validation nDCG@10 loss is at most b. Ties go to the higher validation
nDCG@10 and then to the smaller alpha. The grid includes alpha = 0, so with b =
0 the rule can keep the model without intervention. Budgets are 0%, 1% and 5%.

``select`` reads the saved validation and test curves, picks alpha* on
validation and reports at alpha* the realized test nDCG@10 loss and the
absolute and relative test APLT@10 gains. It also compares pairs of methods
checkpoint by checkpoint at their own alpha*, next to the reading at equal
interpolated test loss of ``paired_seeds.py``. No statistical test is computed.

``coverage`` recomputes the test top-10 lists at every selected alpha* with the
arithmetic of the harness (``block_delta`` with ``ranked_chunks``, or
``block_scores`` with ``mask_rows``), checks that the recomputed nDCG@10 and
APLT@10 equal the saved test curve, and measures the long-tail coverage and the
distinct long-tail items with ``cohort_metrics.exposure_metrics``. Nothing is
chosen on the test.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from warprec.evaluation.metrics.accuracy.ndcg import nDCGRendle2020
from warprec.evaluation.metrics.bias.aplt import APLT

from scripts.exposure import cohort_metrics, harness, paired_seeds, registry
from scripts.steering import residual_stationarity as geometry

OUT = harness.OUT / "selected_points"
BUDGETS = (0.0, 1.0, 5.0)
ADDED = registry.ADDENDUM
LABELS = {
    "x063_uniform_tail_bonus_control": "A0",
    "ref_item_additive_raw": "A1",
    "x069_unweighted_audience_alone": "A2",
    "x068_log_audience_alone": "A3",
    "x067_fair_audience_alone": "A4",
    "ref_attenuation_norm_preserve": "att_norm",
    "ref_calib_residual_r3": "R3",
    "ref_user_dense": "dense",
    "x001_tail_mass_gradient": "x001",
    "x048_oracle_head_decorrelation": "x048",
    "x057_oracle_decorrelation_fair": "x057",
    "x082_negative_candidates_control": "x082",
    "x084_fair_audience_uniform_candidates": "x084",
}
PAIRS = (
    ("x084", "A0"),
    ("x084", "A1"),
    ("x084", "A2"),
    ("x084", "A4"),
    ("x084", "x001"),
    ("R3", "x082"),
)
KEY = ["group", "model", "seed"]


def methods() -> list[str]:
    return [*registry.FINAL_METHODS, *ADDED]


def select_index(curve: pd.DataFrame, budget: float) -> int:
    """APLT rule: highest APLT within the budget, then higher nDCG, then smaller alpha."""
    ndcg = curve["nDCG_binary"].to_numpy()
    loss = 100 * (1 - ndcg / ndcg[0])
    eligible = np.flatnonzero(ndcg >= ndcg[0]) if budget == 0 else np.flatnonzero(
        loss <= budget + 1e-12
    )
    order = np.lexsort(
        (
            curve["alpha"].to_numpy()[eligible],
            -ndcg[eligible],
            -curve["APLT"].to_numpy()[eligible],
        )
    )
    return int(eligible[order[0]])


def read(name: str, phase: str, job: dict) -> pd.DataFrame:
    return pd.read_csv(
        harness.output_path(name, phase, job), sep="\t", float_precision="round_trip"
    )


def select(names: list[str] | None = None, labels: dict = LABELS) -> pd.DataFrame:
    rows = []
    for name in methods() if names is None else names:
        for job in harness.jobs():
            val, test = read(name, "validation", job), read(name, "test", job)
            if not np.array_equal(val["alpha"].to_numpy(), test["alpha"].to_numpy()):
                raise ValueError(f"{name}: validation and test grids differ")
            for budget in BUDGETS:
                index = select_index(val, budget)
                row = {
                    "method": labels[name],
                    "name": name,
                    "group": job["group"],
                    "model": job["model"],
                    "seed": int(job["seed"]),
                    "budget": budget,
                    "grid_index": index,
                    "alpha": float(val["alpha"].iloc[index]),
                }
                for phase, curve in (("val", val), ("test", test)):
                    ndcg, aplt = curve["nDCG_binary"], curve["APLT"]
                    row[f"{phase}_loss"] = 100 * (1 - ndcg.iloc[index] / ndcg.iloc[0])
                    row[f"{phase}_abs"] = aplt.iloc[index] - aplt.iloc[0]
                    row[f"{phase}_rel"] = 100 * (aplt.iloc[index] / aplt.iloc[0] - 1)
                    row[f"{phase}_aplt0"] = aplt.iloc[0]
                rows.append(row)
    return pd.DataFrame(rows)


def equal_loss(names: list[str] | None = None, labels: dict = LABELS) -> pd.DataFrame:
    """Per-checkpoint absolute test gains at interpolated 0, 1 and 5% test loss."""
    frames = []
    for name in methods() if names is None else names:
        table = paired_seeds.checkpoint_summaries(name, "test")
        for budget, column in zip(BUDGETS, ("abs0", "abs1", "abs5")):
            part = table[KEY].copy()
            part["method"] = labels[name]
            part["budget"] = budget
            part["interp_abs"] = table[column].to_numpy()
            frames.append(part)
    return pd.concat(frames, ignore_index=True)


def pair_table(points: pd.DataFrame, interp: pd.DataFrame, pairs: tuple = PAIRS) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        for budget in BUDGETS:
            for group, _ in points.groupby("group", sort=False):
                pick = lambda m, frame, column: (  # noqa: E731
                    frame[
                        (frame.method == m) & (frame.budget == budget) & (frame.group == group)
                    ]
                    .set_index(KEY)[column]
                    .sort_index()
                )
                xa, xb = pick(a, points, "test_abs"), pick(b, points, "test_abs")
                ia, ib = pick(a, interp, "interp_abs"), pick(b, interp, "interp_abs")
                va, vb = pick(a, points, "val_abs"), pick(b, points, "val_abs")
                rows.append(
                    {
                        "A": a,
                        "B": b,
                        "group": group,
                        "budget": budget,
                        "selected_abs_A": xa.mean(),
                        "selected_abs_B": xb.mean(),
                        "selected_wins": int((xa > xb).sum()),
                        "selected_ties": int((xa == xb).sum()),
                        "val_wins": int((va > vb).sum()),
                        "val_ties": int((va == vb).sum()),
                        "interp_abs_A": ia.mean(),
                        "interp_abs_B": ib.mean(),
                        "interp_wins": int((ia > ib).sum()),
                        "interp_ties": int((ia == ib).sum()),
                        "n": len(xa),
                    }
                )
    table = pd.DataFrame(rows)
    side_sel = table.selected_wins - (table.n - table.selected_ties) / 2
    side_int = table.interp_wins - (table.n - table.interp_ties) / 2
    diff_sel = table.selected_abs_A - table.selected_abs_B
    diff_int = table.interp_abs_A - table.interp_abs_B
    table["changes"] = (side_sel * side_int < 0) | (diff_sel * diff_int < 0)
    return table


def dataset_means(points: pd.DataFrame) -> pd.DataFrame:
    means = (
        points.groupby(["method", "group", "budget"], sort=False)
        .agg(
            alpha=("alpha", "mean"),
            zero_alpha=("alpha", lambda a: int((a == 0).sum())),
            val_loss=("val_loss", "mean"),
            test_loss=("test_loss", "mean"),
            test_loss_max=("test_loss", "max"),
            val_abs=("val_abs", "mean"),
            test_abs=("test_abs", "mean"),
            test_rel=("test_rel", "mean"),
        )
        .reset_index()
    )
    over = points.assign(over=points.test_loss > points.budget + 1e-12)
    means["over_budget"] = (
        over.groupby(["method", "group", "budget"], sort=False)["over"].sum().to_numpy()
    )
    return means


def run_select() -> None:
    points = select()
    OUT.mkdir(parents=True, exist_ok=True)
    harness.write_table(points, OUT / "points.tsv")
    means = dataset_means(points)
    harness.write_table(means, OUT / "datasets.tsv")
    pairs = pair_table(points, equal_loss())
    harness.write_table(pairs, OUT / "pairs.tsv")
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(means.round(4).to_string(index=False))
        print(pairs.round(4).to_string(index=False))


# --------------------------------------------------------------------------
# Lists at the selected strengths


@torch.no_grad()
def coverage_checkpoint(
    job: dict, points: pd.DataFrame, phase: str = "test", source=None, extended: bool = False
) -> pd.DataFrame:
    """Lists at the grid points of one checkpoint; ``source`` is a cohort_metrics Source.

    With ``extended`` the records also hold ``tv`` and ``replaced`` with the
    definitions of ``cohort_metrics.py``, and ARP@10 and PopREO@10 with those of
    WarpRec and the frozen short-head and long-tail: ARP is the
    mean train count of the recommended items, averaged over the evaluated
    users, and PopREO is the population standard deviation over the mean of the
    two rates hits/relevant items, pooled over the evaluated users per group.
    """
    chosen = points[
        (points.group == job["group"])
        & (points.model == job["model"])
        & (points.seed == int(job["seed"]))
    ]
    context, observed, target, reference = (
        harness.load_context(job, phase) if source is None else source.context(job)
    )
    target_counts = np.diff(target.indptr)
    valid = np.flatnonzero(target_counts > 0)
    n_users = len(context.users)
    ndcg = nDCGRendle2020(k=harness.TOP_K, num_users=n_users).set_dtype(torch.float64)
    aplt = APLT(k=harness.TOP_K, num_users=n_users, item_interactions=context.counts).set_dtype(
        torch.float64
    )
    aplt.long_tail = context.tail
    tail = context.tail_mask.numpy()
    boundary = cohort_metrics.boundary_items(context)
    plans = {}
    for name in chosen["name"].unique():
        module, grid = harness.load_method(name)
        indices = sorted(set(chosen.loc[chosen.name == name, "grid_index"]) | {0})
        plans[name] = (module, grid, indices, module.prepare(context))
    values = {name: np.empty((len(p[2]), len(valid), 2)) for name, p in plans.items()}
    appearances = {
        name: np.zeros((len(p[2]), len(context.items)), dtype=np.int64)
        for name, p in plans.items()
    }
    hits = {name: np.zeros((len(p[2]), 2), dtype=np.int64) for name, p in plans.items()}
    relevant = target[valid].indices
    in_tail = tail[relevant].sum()
    if extended:
        _, deciles, history, _ = cohort_metrics.user_tables(context, valid)
        per_user = {name: np.empty((len(p[2]), len(valid), 2)) for name, p in plans.items()}
    group_sizes = np.array([len(relevant) - in_tail, in_tail])
    cursor = 0
    for start in range(0, n_users, harness.BATCH_SIZE):
        block = context.users[start : start + harness.BATCH_SIZE]
        ids = np.arange(start, start + len(block))
        scores = block @ context.items.T
        geometry.mask_scores(scores, observed, start)
        baseline = scores.topk(20).indices
        if reference is not None:
            np.testing.assert_array_equal(baseline.numpy(), reference[ids])
        keep = target_counts[ids] > 0
        if not keep.any():
            continue
        rows, base, baseline = ids[keep], scores[keep], baseline[keep]
        span = slice(cursor, cursor + len(rows))
        ideal = torch.from_numpy(
            (np.arange(10)[None, :] < target_counts[rows, None]).astype(np.float64)
        )
        for name, (module, grid, indices, state) in plans.items():
            strengths = [grid[i] for i in indices if i > 0]
            if not strengths:
                steered = []
            elif module.LINEAR:
                delta = module.block_delta(context, state, rows, base.clone())
                steered = list(harness.ranked_chunks(base, delta.float(), strengths))
            else:
                steered = []
                for strength in strengths:
                    modified = module.block_scores(
                        context, state, rows, base.clone(), strength
                    ).float()
                    harness.mask_rows(modified, observed, rows)
                    steered.append(modified.topk(20).indices)
            ranks = torch.stack([baseline, *steered])
            lists = ranks[..., :10].numpy()
            flat_rows = np.broadcast_to(rows[None, :, None], lists.shape).ravel()
            seen = observed[flat_rows, lists.ravel()]
            if seen.nnz if sparse.issparse(seen) else np.any(seen):
                raise ValueError(f"{name}: observed item in a ranking")
            metric_values, _ = harness.block_metrics(
                ranks, baseline, rows, ideal, target, ndcg, aplt
            )
            values[name][:, span] = metric_values
            if extended:
                shared = (lists[..., None] == baseline.numpy()[None, :, None, :10]).any(-1)
                shares = np.eye(10)[deciles[lists]].mean(2)
                per_user[name][:, span, 0] = 0.5 * np.abs(history[None, span] - shares).sum(-1)
                per_user[name][:, span, 1] = 1 - shared.mean(-1)
                found = np.asarray(target[flat_rows, lists.ravel()]).reshape(lists.shape) > 0
                tail_slots = tail[lists]
                hits[name][:, 0] += (found & ~tail_slots).sum((1, 2))
                hits[name][:, 1] += (found & tail_slots).sum((1, 2))
            for point in range(len(lists)):
                appearances[name][point] += np.bincount(
                    lists[point].ravel(), minlength=len(context.items)
                )
        cursor += len(rows)
    if cursor != len(valid):
        raise ValueError(f"Not every user with {phase} items was evaluated")
    records = []
    for name, (module, grid, indices, _) in plans.items():
        curve = (
            read(name, phase, job)
            if source is None
            else pd.read_csv(
                source.curve_path(name, job), sep="\t", float_precision="round_trip"
            )
        )
        means = np.ascontiguousarray(values[name]).mean(axis=1)
        for point, index in enumerate(indices):
            if (
                means[point, 0] != curve["nDCG_binary"].iloc[index]
                or means[point, 1] != curve["APLT"].iloc[index]
            ):
                raise ValueError(
                    f"{name} {job['group']}/{job['model']}/{job['seed']} index {index}: "
                    f"recomputed nDCG@10 or APLT@10 differ from the saved {phase} curve"
                )
            record = {
                "name": name,
                "method": LABELS.get(name, name),
                "group": job["group"],
                "model": job["model"],
                "seed": int(job["seed"]),
                "grid_index": index,
                "alpha": grid[index],
                "ndcg": means[point, 0],
                "aplt": means[point, 1],
            }
            record.update(cohort_metrics.exposure_metrics(appearances[name][point], tail, boundary))
            if extended:
                record["tv"], record["replaced"] = map(float, per_user[name][point].mean(0))
                rates = hits[name][point] / group_sizes
                counts = context.counts.numpy()
                record["arp"] = float(
                    (appearances[name][point] * counts).sum() / (harness.TOP_K * len(valid))
                )
                record["popreo"] = float(rates.std() / rates.mean())
                record["head_hits"], record["tail_hits"] = map(int, hits[name][point])
                record["head_relevant"], record["tail_relevant"] = map(int, group_sizes)
            records.append(record)
    return pd.DataFrame(records)


def run_coverage(groups: list[str] | None) -> None:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    harness.check_ranking_kernel()
    points = pd.read_csv(OUT / "points.tsv", sep="\t")
    folder = OUT / "coverage"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in harness.jobs() if not groups or j["group"] in groups]
    for done, job in enumerate(jobs, 1):
        path = folder / f"{job['group']}__{job['model']}__s{job['seed']}.tsv"
        if path.exists():
            continue
        started = time.monotonic()
        harness.write_table(coverage_checkpoint(job, points), path)
        print(f"[{done}/{len(jobs)}] {path.stem} {time.monotonic() - started:.1f}s", flush=True)


def summarize_coverage() -> None:
    points = pd.read_csv(OUT / "points.tsv", sep="\t")
    frames = [pd.read_csv(p, sep="\t") for p in sorted((OUT / "coverage").glob("*.tsv"))]
    if len(frames) != len(harness.jobs()):
        raise ValueError(f"{len(frames)} of {len(harness.jobs())} checkpoints computed")
    lists = pd.concat(frames, ignore_index=True)
    merged = points.merge(
        lists[["name", *KEY, "grid_index", "lt_distinct", "lt_distinct_share", "coverage"]],
        on=["name", *KEY, "grid_index"],
        how="left",
        validate="many_to_one",
    )
    if merged["lt_distinct"].isna().any():
        raise ValueError("A selected point has no recomputed list")
    harness.write_table(merged, OUT / "points_coverage.tsv")
    means = (
        merged.groupby(["method", "group", "budget"], sort=False)[
            ["lt_distinct", "lt_distinct_share"]
        ]
        .mean()
        .reset_index()
    )
    harness.write_table(means, OUT / "datasets_coverage.tsv")
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(means.round(4).to_string(index=False))


# --------------------------------------------------------------------------
# Markdown tables

GROUP_LABELS = {
    "amazon_temporal": "Amazon",
    "lastfm_provided": "LastFM",
    "ml100k_temporal": "MovieLens100K",
}
ORDER = ["A0", "A1", "A2", "A3", "A4", "x084", "att_norm", "R3", "dense", "x001", "x048", "x057", "x082"]


def number(value: float, digits: int) -> str:
    if pd.isna(value):
        return "–"
    return f"{value:.{digits}f}".replace("-", "−")


def relative(a: float, b: float) -> float:
    return 100 * (a / b - 1) if b else float("nan")


def count(wins: int, ties: int, n: int) -> str:
    return f"{wins}/{n}" + (f" ({ties} ties)" if ties else "")


def report() -> None:
    """Write TABLES.md from the saved TSVs, so that no number is copied by hand."""
    means = pd.read_csv(OUT / "datasets.tsv", sep="\t")
    cover = pd.read_csv(OUT / "datasets_coverage.tsv", sep="\t")
    means = means.merge(cover, on=["method", "group", "budget"], how="left")
    pairs = pd.read_csv(OUT / "pairs.tsv", sep="\t")
    parts = [
        "# Points chosen in validation and read on the test",
        "Generated by `scripts/exposure/selected_points.py report`. Means over the 20 "
        "checkpoints of each dataset (4 models × 5 seeds). α* is chosen on the validation "
        "with the APLT rule within the budget; all the other columns are read on the test "
        "at α*, except the validation loss.",
    ]
    for budget in BUDGETS:
        parts.append(f"## Budget {number(budget, 0)}%")
        header = (
            "| Method | Dataset | α* = 0 | Val. loss % | Test loss % | Over budget "
            "| Abs. test gain | Rel. test gain % | LT coverage % | Distinct LT items |"
        )
        lines = [header, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method in ORDER:
            for group, label in GROUP_LABELS.items():
                row = means[
                    (means.method == method) & (means.group == group) & (means.budget == budget)
                ].iloc[0]
                lines.append(
                    f"| {method} | {label} | {int(row.zero_alpha)} | {number(row.val_loss, 2)} "
                    f"| {number(row.test_loss, 2)} | {int(row.over_budget)} "
                    f"| {number(row.test_abs, 3)} | {number(row.test_rel, 0)} "
                    f"| {number(100 * row.lt_distinct_share, 1)} | {number(row.lt_distinct, 0)} |"
                )
        parts.append("\n".join(lines))
    parts.append("## Paired comparisons")
    parts.append(
        "Checkpoints out of 20 where the first method has the larger absolute APLT@10 gain. "
        "\"Val. at α*\" compares the validation at the chosen points, \"Test at α*\" the test at "
        "the same points, \"Test at equal loss\" the test interpolated at the same test loss "
        "(the reading of `paired_seeds.py`). The differences are relative between the means of "
        "the two methods. \"Changes\" flags a change of side between the two test readings."
    )
    lines = [
        "| Comparison | Dataset | Budget | Val. at α* | Test at α* | Diff. test at α* % "
        "| Test at equal loss | Diff. at equal loss % | Changes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in pairs.itertuples():
        lines.append(
            f"| {row.A} against {row.B} | {GROUP_LABELS[row.group]} | {number(row.budget, 0)}% "
            f"| {count(row.val_wins, row.val_ties, row.n)} "
            f"| {count(row.selected_wins, row.selected_ties, row.n)} "
            f"| {number(relative(row.selected_abs_A, row.selected_abs_B), 1)} "
            f"| {count(row.interp_wins, row.interp_ties, row.n)} "
            f"| {number(relative(row.interp_abs_A, row.interp_abs_B), 1)} "
            f"| {'**yes**' if row.changes else 'no'} |"
        )
    parts.append("\n".join(lines))
    (OUT / "TABLES.md").write_text("\n\n".join(parts) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("select", "coverage", "summary", "report"))
    parser.add_argument("--groups", nargs="*")
    args = parser.parse_args()
    if args.step == "select":
        run_select()
    elif args.step == "coverage":
        run_coverage(args.groups)
    elif args.step == "summary":
        summarize_coverage()
    else:
        report()


if __name__ == "__main__":
    main()
