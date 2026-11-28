"""Baselines from the literature along the strength: xQuAD and TTEN.

The methods are files of the harness (``methods/lit_*.py``) and are evaluated
with ``harness.py --no-record`` on the 60 checkpoints, in validation and, once,
on the test. This script checks them against the original code and computes
the same list measures as ``coverage_curves.py``.

``check`` compares, on the first 128 users of one checkpoint per dataset,
the batched xQuAD of ``methods/_literature.py`` with ``xquad_select`` of
``scripts/steering/run_xquad_baseline.py`` list by list, and the category
preferences with ``build_user_category_preferences``.

``check-tten`` does the same for TTEN against ``LightGCN.forward`` of the
authors' ``model.py`` (github.com/ml-postech/TTEN), called on the checkpoint
vectors. The authors' repository has no licence, so it is not copied
here: ``--code`` names the folder that holds the clone ``TTEN``.

``lists`` recomputes the top-10 lists on a subset of every curve, as
``coverage_curves.py`` does, and stores the same list measures. ``b-curves``
compares xQuAD on the test with the thesis curves of ``B_curves``.
``summary`` interpolates every checkpoint at 1% and 5% loss and ``figures``
draws the measures against nDCG@10.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import sys
import time
import traceback
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.exposure import cohort_metrics, coverage_curves, harness, plot_curves, selected_points
from scripts.exposure.methods import _literature
from scripts.common.softmax_gpu_common import source_data

OUT = harness.OUT / "literature_baselines"
KEY = ["group", "model", "seed"]
XQUAD_CHECK = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0)
TTEN_CHECK = (0.0125, 0.25, 0.5, 0.75, 1.0)


def thesis_xquad():
    """The thesis module; it imports plotly only for its interactive figures."""
    for name in ("plotly", "plotly.graph_objects", "plotly.subplots"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["plotly.subplots"].make_subplots = None
    from scripts.steering import run_xquad_baseline

    return run_xquad_baseline


def train_frame(job: dict) -> pd.DataFrame:
    frames, _ = source_data(harness.recipe(job["group"]))
    return frames["train"]


def check_xquad(job: dict, users: int = 128) -> list[dict]:
    reference = thesis_xquad()
    context, observed, _, _ = harness.load_context(job, "validation")
    membership = _literature.category_membership(context)
    expected = reference.build_category_membership(len(context.items), context.head, context.tail)
    if not torch.equal(membership, expected):
        raise ValueError("Category membership differs from the thesis function")
    preference = _literature.category_preferences(context, membership)
    original = reference.build_user_category_preferences(
        train_frame(job), len(context.users), expected
    )
    rows = np.arange(users)
    scores = context.users[rows] @ context.items.T
    harness.mask_rows(scores, observed, rows)
    top = scores.topk(200)
    groups = membership[top.indices]
    records = [{
        "check": "category preferences",
        "max_abs_difference": float((preference - original).abs().max()),
    }]
    for method, name in (("binary", "binary_xquad"), ("smooth", "smooth_xquad")):
        for lam in XQUAD_CHECK:
            batched = _literature.xquad_positions(top.values, groups, preference[rows], lam, method)
            equal = 0
            for row in range(users):
                single = reference.xquad_select(
                    top.values[row], groups[row], original[row], lam, name, 10
                )
                equal += int(torch.equal(single, batched[row]))
            records.append({"check": f"xquad {method} lambda={lam}", "equal_lists": equal,
                            "users": users})
    for record in records:
        record["checkpoint"] = f"{job['group']}/{job['model']}/s{job['seed']}"
    return records


def check_jobs() -> list[dict]:
    jobs = [j for j in harness.jobs() if j["model"] == "bpr" and int(j["seed"]) == 7]
    return jobs + [
        j for j in harness.jobs() if j["model"] == "lightgcn_softmax" and int(j["seed"]) == 42
    ]


def check() -> None:
    torch.set_num_threads(2)
    records = [r for job in check_jobs() for r in check_xquad(job)]
    frame = pd.DataFrame(records)
    OUT.mkdir(parents=True, exist_ok=True)
    harness.write_table(frame, OUT / "check_xquad.tsv")
    print(frame.to_string(index=False))
    wrong = frame[(frame.get("equal_lists") < frame.get("users"))]
    if len(wrong) or (frame["max_abs_difference"].fillna(0) > 0).any():
        raise SystemExit("xQuAD differs from the thesis code")


@contextlib.contextmanager
def authors_code(folder: Path):
    """Imports from one clone of the authors; ``cuda()`` is the identity on the CPU."""
    saved = sys.modules.pop("utils", None)
    cuda = torch.Tensor.cuda
    sys.path.insert(0, str(folder))
    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    try:
        yield
    finally:
        torch.Tensor.cuda = cuda
        sys.path.remove(str(folder))
        sys.modules.pop("utils", None)
        if saved is not None:
            sys.modules["utils"] = saved


def authors_module(folder: Path, name: str):
    spec = importlib.util.spec_from_file_location(f"authors_{folder.name}_{name}", folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def harness_top(module, context, state, observed, rows, scores, strength) -> torch.Tensor:
    """Top-20 of a nonlinear method, as ``harness.evaluate_job`` builds it."""
    modified = module.block_scores(context, state, rows, scores.clone(), strength).float()
    harness.mask_rows(modified, observed, rows)
    return modified.topk(20).indices


def check_tten(job: dict, code: Path, users: int = 128) -> list[dict]:
    """Top-20 of ``lit_tten`` against the authors' ``LightGCN.forward``.

    The authors' model sums the layer vectors and scores with them; the
    checkpoint vectors take the place of that sum. ``pred_ratio = -1`` is the
    cosine branch, compared with p = 1.
    """
    folder = code / "TTEN"
    with authors_code(folder):
        model = authors_module(folder, "model")
        context, observed, _, _ = harness.load_context(job, "validation")
        module, _ = harness.load_method("lit_tten")
        state = module.prepare(context)
        rows = np.arange(users)
        scores = context.users[rows] @ context.items.T
        harness.mask_rows(scores, observed, rows)
        empty = sparse.csr_matrix(observed.shape)
        records = []
        for ratio in (-1.0, *TTEN_CHECK):
            fake = types.SimpleNamespace(
                args=types.SimpleNamespace(tten=True, pred_ratio=ratio),
                E_u_list=[context.users],
                E_i_list=[context.items],
                train_csr=observed,
                device="cpu",
            )
            theirs = model.LightGCN.forward(
                fake, torch.from_numpy(rows), None, None, csr=empty, test=True
            )[:, :20]
            p = 1.0 if ratio < 0 else ratio
            ours = harness_top(module, context, state, observed, rows, scores, p)
            records.append({
                "checkpoint": f"{job['group']}/{job['model']}/s{job['seed']}",
                "check": f"tten pred_ratio={ratio} against p={p}",
                "equal_top20": int((theirs == ours).all(1).sum()),
                "equal_top10": int((theirs[:, :10] == ours[:, :10]).all(1).sum()),
                "users": users,
            })
    return records


# --------------------------------------------------------------------------
# List measures along the curves

PHASES = ("validation", "test")
CURVES = {
    "lit_xquad_smooth": "xQuAD smooth",
    "lit_xquad_binary": "xQuAD binary",
    "lit_tten": "TTEN",
}
EXISTING = {name: coverage_curves.LABELS[name] for name in coverage_curves.METHODS}
LABELS = {**EXISTING, **CURVES}
# Per-seed curves of the thesis curves block (its saved copy).
B_CURVES = harness.ROOT / "results/thesis/curves/curves_per_seed.tsv"
B_NAMES = {"lit_xquad_smooth": "xquad_smooth", "lit_xquad_binary": "xquad_binary"}
B_LAMBDAS = tuple(round(0.1 * k, 1) for k in range(11))


def job_name(job: dict) -> str:
    return f"{job['group']}__{job['model']}__s{job['seed']}.tsv"


def read_curve(name: str, phase: str, job: dict) -> pd.DataFrame:
    return pd.read_csv(harness.output_path(name, phase, job), sep="\t", float_precision="round_trip")


def curve_points(name: str, phase: str) -> pd.DataFrame:
    """Grid indices of one curve, chosen as in ``coverage_curves.grid_points``.

    Strength zero, two points before 0.5% loss and the crossings of
    ``coverage_curves.TARGETS`` on the seed-averaged curve are shared by the
    five seeds; every checkpoint adds the two ends of its own 1% and 5%
    brackets. On the test the xQuAD curves also keep the 11 values of
    ``B_curves``.
    """
    rows = []
    by_case: dict = {}
    for job in harness.jobs():
        by_case.setdefault((job["group"], job["model"]), []).append(
            (job, read_curve(name, phase, job))
        )
    for (group, model), items in by_case.items():
        mean = sum(c[["nDCG_binary"]].to_numpy() for _, c in items) / len(items)
        loss = coverage_curves.losses(pd.DataFrame(mean, columns=["nDCG_binary"]))
        shared = {0, *(coverage_curves.crossing(loss, t) for t in coverage_curves.TARGETS)}
        above = np.flatnonzero(loss >= coverage_curves.MAX_LOSS)
        shared.add(int(above[0]) if len(above) else len(loss) - 1)
        start = coverage_curves.crossing(loss, coverage_curves.TARGETS[0])
        shared |= {round(start / 3), round(2 * start / 3)}
        for job, curve in items:
            own = {
                b[end]
                for budget in (1.0, 5.0)
                for b in [cohort_metrics.bracket(curve, budget)]
                for end in ("lo", "hi")
            }
            if phase == "test" and name in B_NAMES:
                grid = curve["alpha"].to_numpy()
                own |= {int(np.flatnonzero(np.isclose(grid, lam))[0]) for lam in B_LAMBDAS}
            for index in sorted(shared | own):
                rows.append({"name": name, "group": group, "model": model,
                             "seed": int(job["seed"]), "grid_index": int(index),
                             "shared": index in shared})
    return pd.DataFrame(rows)


def point_path(name: str, phase: str, job: dict) -> Path:
    return OUT / "points" / name / phase / job_name(job)


def compute_points(name: str, phase: str, job: dict, points: pd.DataFrame) -> float:
    started = time.monotonic()
    source = coverage_curves.source_for(job["group"], phase)
    frame = selected_points.coverage_checkpoint(job, points, phase, source, extended=True)
    chosen = points[
        (points.group == job["group"]) & (points.model == job["model"])
        & (points.seed == int(job["seed"]))
    ]
    frame = frame.merge(
        chosen[["name", "grid_index", "shared"]], on=["name", "grid_index"], validate="one_to_one"
    )
    frame["method"] = LABELS[name]
    frame.insert(0, "phase", phase)
    path = point_path(name, phase, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    harness.write_table(frame, path)
    return time.monotonic() - started


def lists(names: list[str], workers: int) -> None:
    harness.check_ranking_kernel()
    tasks = []
    for name in names:
        for phase in PHASES:
            points = curve_points(name, phase)
            tasks += [(name, phase, job, points) for job in harness.jobs()
                      if not point_path(name, phase, job).exists()]
    failures = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=harness.initialized) as pool:
        futures = {pool.submit(compute_points, *task): task for task in tasks}
        for done, future in enumerate(as_completed(futures), 1):
            name, phase, job, _ = futures[future]
            label = f"{name} {phase} {job['group']}/{job['model']}/s{job['seed']}"
            try:
                print(f"[{done}/{len(tasks)}] {label} {future.result():.1f}s", flush=True)
            except Exception:  # noqa: BLE001 - reported after all checkpoints
                failures += 1
                print(f"[{done}/{len(tasks)}] {label} FAILED", flush=True)
                traceback.print_exc()
    if failures:
        raise RuntimeError(f"{failures} checkpoints failed")


def load_points(names) -> pd.DataFrame:
    """List measures of the new methods and of the four curves of coverage_curves."""
    frames = []
    for phase in PHASES:
        for job in harness.jobs():
            old = pd.read_csv(coverage_curves.point_path(phase, job), sep="\t",
                              float_precision="round_trip")
            frames.append(old[old.name.isin(EXISTING)])
            for name in names:
                path = point_path(name, phase, job)
                if path.exists():
                    frames.append(pd.read_csv(path, sep="\t", float_precision="round_trip"))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# Check of xQuAD against the thesis test curves

B_MEASURES = (("ndcg", "nDCG_binary"), ("aplt", "APLT"), ("arp", "ARP"), ("gini", "Gini"),
              ("distinct", "ItemCoverage"), ("popreo", "PopREO"), ("replaced", "replaced_share"))


def check_b_curves() -> None:
    """xQuAD on the test against ``B_curves``, at its 11 values of lambda."""
    points = load_points(B_NAMES)
    points = points[(points.phase == "test") & points.name.isin(B_NAMES)]
    catalog = {g: len(harness.load_embeddings(next(j for j in harness.jobs() if j["group"] == g))[1])
               for g in plot_curves.GROUPS}
    points = points.assign(distinct=points.coverage * points.group.map(catalog))
    theirs = pd.read_csv(B_CURVES, sep="\t", float_precision="round_trip")
    rows = []
    for name, method in B_NAMES.items():
        ours = points[(points.name == name)].copy()
        ours["param"] = ours["alpha"].round(6)
        ours = ours[ours.param.isin(B_LAMBDAS)]
        other = theirs[theirs.method == method].assign(param=lambda f: f.param.round(6))
        merged = ours.merge(other, on=[*KEY, "param"], validate="one_to_one")
        if len(merged) != 60 * len(B_LAMBDAS):
            raise ValueError(f"{name}: {len(merged)} points shared with B_curves")
        for mine, their in B_MEASURES:
            difference = (merged[mine] - merged[their]).abs()
            rows.append({
                "method": LABELS[name], "metric": their, "points": len(merged),
                "max_abs_difference": float(difference.max()),
                "max_relative_difference": float((difference / merged[their].abs().clip(lower=1e-300)).max()),
                "points_differing_over_1e-9": int((difference > 1e-9 * merged[their].abs().clip(lower=1)).sum()),
            })
    table = pd.DataFrame(rows)
    harness.write_table(table, OUT / "check_b_curves.tsv")
    print(table.to_string(index=False))


def aplt_at(curve: pd.DataFrame, level: float) -> float:
    """APLT@10 at a relative nDCG@10 loss, linear between the grid points; NaN if never reached."""
    curve = curve.sort_values("param")
    ndcg, aplt = curve["nDCG_binary"].to_numpy(), curve["APLT"].to_numpy()
    loss = 100 * (1 - ndcg / ndcg[0])
    above = np.flatnonzero(loss >= level)
    if not len(above) or above[0] == 0:
        return float("nan")
    hi = above[0]
    w = (level - loss[hi - 1]) / (loss[hi] - loss[hi - 1])
    return float(aplt[hi - 1] + w * (aplt[hi] - aplt[hi - 1]))


def control_gain() -> pd.DataFrame:
    """Absolute APLT@10 gain of smooth xQuAD at 5% test loss: B_curves grid and dense grid."""
    theirs = pd.read_csv(B_CURVES, sep="\t", float_precision="round_trip")
    theirs = theirs[theirs.method == "xquad_smooth"]
    rows = []
    for job in harness.jobs():
        key = {k: job[k] for k in KEY}
        coarse = theirs[(theirs.group == job["group"]) & (theirs.model == job["model"])
                        & (theirs.seed == int(job["seed"]))]
        dense = read_curve("lit_xquad_smooth", "test", job).rename(columns={"alpha": "param"})
        for grid, curve in (("B_curves, passo 0,1", coarse), ("griglia densa", dense)):
            base = curve.sort_values("param")["APLT"].iloc[0]
            rows.append({**key, "grid": grid, "gain": aplt_at(curve, 5.0) - base})
    frame = pd.DataFrame(rows)
    table = (frame.groupby(["group", "grid"]).gain
             .agg(mean="mean", reached="count").reset_index())
    harness.write_table(table, OUT / "control_gain_xquad_smooth_5.tsv")
    print(table.to_string(index=False))
    return table


# --------------------------------------------------------------------------
# Values at fixed loss and comparison with x084

LEVELS = (1.0, 5.0)
ORDER = ("x084", "x095", "A0", "A1", "xQuAD smooth", "xQuAD binary", "TTEN")
MEASURES = ("aplt", "lt_distinct_share", "coverage", "arp", "gini", "popreo", "tv", "replaced")
TITLES = {
    "aplt": "APLT@10", "lt_distinct_share": "LT coverage %", "coverage": "Item Coverage %",
    "arp": "ARP", "gini": "Gini", "popreo": "PopREO", "tv": "TV", "replaced": "Replaced %",
}
DIGITS = {"aplt": (1, 4), **coverage_curves.DIGITS}
# x084 is ahead when its value is higher (sign 1) or lower (sign -1).
AHEAD = (
    ("APLT@10", "aplt", 1), ("LT coverage", "lt_distinct_share", 1),
    ("Item Coverage", "coverage", 1), ("ARP", "arp", -1), ("Gini", "gini", -1),
    ("PopREO", "popreo", -1), ("TV", "tv", -1),
)
NAMES = {"A1": "additive raw", "baseline": "no intervention"}
GROUP_TITLES = {"amazon_temporal": "Amazon", "lastfm_provided": "LastFM",
                "ml100k_temporal": "MovieLens100K"}
X084 = "x084_fair_audience_uniform_candidates"


def at_levels(points: pd.DataFrame) -> pd.DataFrame:
    """Every curve method on every checkpoint at 1% and 5% loss, NaN where not reached."""
    rows = []
    for (phase, method, *key), part in points.groupby(["phase", "method", *KEY], sort=False):
        for level in LEVELS:
            value = coverage_curves.at_loss(part, level)
            rows.append({"phase": phase, "method": method, **dict(zip(KEY, key)), "loss": level,
                         "reached": value is not None, **(value or {})})
    return pd.DataFrame(rows)


def check_existing(table: pd.DataFrame) -> None:
    """The four curves of coverage_curves give the same values as its loss_levels.tsv."""
    theirs = pd.read_csv(coverage_curves.OUT / "loss_levels.tsv", sep="\t", float_precision="round_trip")
    ours = table[table.method.isin(EXISTING.values()) & table.reached]
    merged = ours.merge(theirs, on=["phase", "method", *KEY, "loss"], suffixes=("", "_cc"))
    if len(merged) != len(ours):
        raise ValueError("A point at 1% or 5% is missing from coverage_curves")
    worst = max(float((merged[m] - merged[f"{m}_cc"]).abs().max()) for m in MEASURES)
    print(f"x084, x095, A0, A1 against coverage_curves: {len(merged)} points, max difference {worst:.1e}")
    if worst > 1e-12:
        raise ValueError("The values at fixed loss differ from coverage_curves")


def summary(names: list[str]) -> None:
    points = load_points(names)
    means = (
        points[points.shared]
        .groupby(["phase", "group", "model", "method", "grid_index", "alpha"], sort=False)
        .agg(seeds=("seed", "size"), **{m: (m, "mean") for m in ("ndcg", "aplt", *coverage_curves.METRICS)})
        .reset_index()
    )
    if (means.seeds != 5).any():
        raise ValueError("A shared grid point does not cover the five seeds")
    harness.write_table(means, OUT / "mean_curves.tsv")
    table = at_levels(points)
    check_existing(table)
    harness.write_table(table, OUT / "loss_levels.tsv")
    zero = points[points.grid_index == 0].drop_duplicates(["phase", *KEY])
    harness.write_table(zero[["phase", *KEY, "ndcg", *MEASURES]], OUT / "baseline.tsv")
    harness.write_table(budget_summary(table), OUT / "budget_summary.tsv")


def budget_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Means over the checkpoints that reach the loss, and where x084 is ahead."""
    rows = []
    for (phase, group, level), part in table.groupby(["phase", "group", "loss"], sort=False):
        step = part[part.method == "x084"].set_index(KEY)
        for method in [m for m in ORDER if m in set(part.method)]:
            own = part[part.method == method].set_index(KEY)
            reached = own[own.reached]
            row = {"phase": phase, "group": group, "loss": level, "method": method,
                   "checkpoints": len(own), "reached": len(reached),
                   "not_reached": " ".join(f"{m}/s{s}" for _, m, s in own[~own.reached].index)}
            row.update({m: reached[m].mean() for m in MEASURES})
            both = reached.index.intersection(step[step.reached].index)
            row["compared"] = len(both)
            for _, m, sign in AHEAD:
                row[f"x084_ahead_{m}"] = int((sign * (step.loc[both, m] - reached.loc[both, m]) > 0).sum())
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures

STYLE = {
    "x084": ("audience step (x084)", "#D55E00", "-"),
    "x095": ("Popularity Compensation (x095)", "#CC79A7", "-"),
    "A0": ("uniform bonus (A0)", "#0072B2", "-"),
    "A1": ("additive raw", "#56B4E9", "--"),
    "xQuAD smooth": ("xQuAD smooth", "#009E73", "-"),
    "xQuAD binary": ("xQuAD binary", "#009E73", ":"),
    "TTEN": ("TTEN", "#E69F00", "-"),
}
SERIES = {
    "main": ("x084", "x095", "A0", "xQuAD smooth", "TTEN"),
    "second": ("x084", "xQuAD smooth", "xQuAD binary", "A1"),
}
PLOTS = {"aplt": ("aplt", "APLT@10", 1), **coverage_curves.PLOTS}
DIRECTION = {"aplt": "higher is better", **coverage_curves.DIRECTION}


def harness_means(names) -> pd.DataFrame:
    """Seed means of the full saved curves, for APLT@10 against nDCG@10."""
    frames = []
    for name in names:
        for phase in PHASES:
            for job in harness.jobs():
                curve = read_curve(name, phase, job).assign(method=LABELS[name])
                frames.append(curve.assign(grid_index=np.arange(len(curve))))
    frame = pd.concat(frames, ignore_index=True)
    return (
        frame.groupby(["phase", "group", "model", "method", "grid_index", "alpha"], sort=False)
        .agg(ndcg=("nDCG_binary", "mean"), aplt=("APLT", "mean"))
        .reset_index()
    )


def draw(means, metric, series, phase, output, title) -> None:
    plt = coverage_curves.plt
    _, ylabel, scale = PLOTS[metric]
    groups = plot_curves.GROUPS
    figure, axes = plt.subplots(len(groups), 4, figsize=(17, 3.9 * len(groups) + 0.6),
                                constrained_layout=True)
    for row, group in enumerate(groups):
        for column, model in enumerate(plot_curves.MODELS):
            axis = axes[row, column]
            case = means[(means.group == group) & (means.phase == phase) & (means.model == model)]
            for method in series:
                text, color, style = STYLE[method]
                x, y = coverage_curves.visible(case[case.method == method], metric, scale)
                axis.plot(x, y, color=color, linestyle=style, linewidth=1.8, marker="o",
                          markersize=2.8, label=text)
            base = case[case.alpha == 0].iloc[0]
            if metric == "tv":
                axis.axhline(base[metric], color="black", linewidth=0.9, linestyle="--", zorder=0)
            axis.plot(base["ndcg"], scale * base[metric], "o", color="black", markersize=6,
                      markeredgecolor="white", zorder=5, label="no intervention")
            for budget in (1, 5):
                x = base["ndcg"] * (1 - budget / 100)
                axis.axvline(x, color="#6b7280", linewidth=0.9, linestyle="--", zorder=0)
                axis.text(x, 0.985, f"{budget}%", transform=axis.get_xaxis_transform(), fontsize=8,
                          color="#4b5563", ha="center", va="top",
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
            axis.margins(y=0.1)
            if metric in coverage_curves.FROM_ZERO:
                axis.set_ylim(bottom=0)
            axis.set_title(f"{plot_curves.GROUP_LABELS[group]}, {plot_curves.MODEL_LABELS[model]}")
            axis.locator_params(axis="x", nbins=5)
            axis.grid(alpha=0.25)
            if column == 0:
                axis.set_ylabel(ylabel)
            if row == len(groups) - 1:
                axis.set_xlabel("nDCG@10")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False)
    figure.suptitle(title)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / "figures" / output, dpi=150)
    plt.close(figure)


def figures(names: list[str]) -> None:
    means = pd.read_csv(OUT / "mean_curves.tsv", sep="\t", float_precision="round_trip")
    dense = harness_means([*EXISTING, *names])
    note = "mean over 5 seeds. Dashed lines: 1% and 5% nDCG@10 loss; curves cut at 15%"
    for name, series in SERIES.items():
        series = tuple(m for m in series if m in set(means.method))
        for metric, (stem, ylabel, _) in PLOTS.items():
            what = f"{ylabel.split(' (%')[0]} ({DIRECTION[metric]})"
            source = dense if metric == "aplt" else means
            for phase in PHASES:
                draw(source, metric, series, phase, f"{stem}_{phase}_{name}.png",
                     f"{what}, {phase}, {note}")


def check_tten_all(code: Path) -> None:
    torch.set_num_threads(2)
    frame = pd.DataFrame([r for job in check_jobs() for r in check_tten(job, code)])
    OUT.mkdir(parents=True, exist_ok=True)
    harness.write_table(frame, OUT / "check_tten.tsv")
    print(frame.to_string(index=False))


# Figures for an A4 portrait document, in the style of the thesis document.
DOCUMENT_GROUPS = {"ml100k_temporal": "MovieLens 100K", "amazon_temporal": "Amazon Video Games",
                   "lastfm_provided": "LastFM"}
DOCUMENT_MODELS = {"bpr": "MF-BPR", "mf_softmax": "MF-softmax", "lightgcn": "LightGCN-BPR",
                   "lightgcn_softmax": "LightGCN-softmax"}
DOCUMENT_LABELS = {"x084": "audience step", "x095": "Popularity Compensation",
                   "A0": "uniform bonus", "xQuAD smooth": "xQuAD, smooth", "TTEN": "TTEN"}
DOCUMENT_PLOTS = {
    "aplt": ("aplt", "APLT@10 (\u2191)", 1),
    "coverage": ("item_coverage", "Item Coverage % (\u2191)", 100),
    "lt_distinct_share": ("lt_coverage", "Long-tail coverage % (\u2191)", 100),
    "arp": ("arp", "ARP@10 (\u2193)", 1),
    "gini": ("gini", "Gini@10 (\u2193)", 1),
    "popreo": ("popreo", "PopREO@10 (\u2193)", 1),
}


def document_figure(means: pd.DataFrame, metric: str) -> None:
    """One measure against nDCG@10 on the test: models in rows, datasets in columns."""
    plt = coverage_curves.plt
    stem, ylabel, scale = DOCUMENT_PLOTS[metric]
    style = {"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm",
             "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
             "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
             "pdf.fonttype": 42}
    with plt.rc_context(style):
        figure, axes = plt.subplots(4, 3, figsize=(14.85 / 2.54, 7.2))
        for row, model in enumerate(DOCUMENT_MODELS):
            for column, group in enumerate(DOCUMENT_GROUPS):
                axis = axes[row, column]
                case = means[(means.group == group) & (means.phase == "test") & (means.model == model)]
                for method, label in DOCUMENT_LABELS.items():
                    _, color, dash = STYLE[method]
                    x, y = coverage_curves.visible(case[case.method == method], metric, scale)
                    axis.plot(x, y, color=color, linestyle=dash, linewidth=1.1, label=label)
                base = case[case.alpha == 0].iloc[0]
                axis.plot(base["ndcg"], scale * base[metric], "o", color="black", markersize=3.5,
                          label="no intervention", zorder=5)
                axis.axvline(0.95 * base["ndcg"], color="gray", linewidth=0.5, linestyle=":")
                axis.tick_params(length=2, pad=1.5)
                axis.grid(alpha=0.25, linewidth=0.4)
                if row == 0:
                    axis.set_title(DOCUMENT_GROUPS[group])
                if column == 0:
                    axis.set_ylabel(f"{DOCUMENT_MODELS[model]}\n{ylabel}")
                if row == 3:
                    axis.set_xlabel("nDCG@10")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
                      bbox_to_anchor=(0.5, 0))
        figure.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.6)
        folder = OUT / "figures" / "document"
        folder.mkdir(parents=True, exist_ok=True)
        figure.savefig(folder / f"{stem}_test.pdf")
        figure.savefig(folder / f"{stem}_test.png", dpi=170)
        plt.close(figure)


def document_figures(names: list[str]) -> None:
    """The six measures of the document from the saved tables, no new list."""
    means = pd.read_csv(OUT / "mean_curves.tsv", sep="\t", float_precision="round_trip")
    dense = harness_means([*EXISTING, *names])
    for metric in DOCUMENT_PLOTS:
        document_figure(dense if metric == "aplt" else means, metric)


# --------------------------------------------------------------------------
# TABLES.md


def tables() -> None:
    """Markdown tables at 1% and 5% loss from budget_summary.tsv and baseline.tsv."""
    summary = pd.read_csv(OUT / "budget_summary.tsv", sep="\t", float_precision="round_trip")
    summary["not_reached"] = summary["not_reached"].fillna("")
    zero = pd.read_csv(OUT / "baseline.tsv", sep="\t", float_precision="round_trip")
    header = ["Dataset", "Method", "Checkpoint", *TITLES.values(),
              *(f"`x084` better: {title}" for title, _, _ in AHEAD)]
    parts = [
        "# Literature baselines at equal loss",
        "Generated by `scripts/exposure/literature_baselines.py tables` from "
        "`budget_summary.tsv` and `baseline.tsv`. Every value is the mean over the checkpoints of the dataset "
        "that reach the loss, interpolated linearly between the two grid points around it. The Checkpoint "
        "column says how many of the 20 checkpoints reach it. The \"`x084` better\" columns count, among the "
        "checkpoints where both the method and `x084` reach the loss, those where `x084` has the better "
        "value: higher for APLT@10 and the two coverages, lower for ARP, Gini, PopREO and TV. "
        "The share of replaced items has no better direction.",
    ]
    for phase in PHASES[::-1]:
        for level in LEVELS[::-1]:
            rows, missing = [], []
            for group, title in GROUP_TITLES.items():
                base = zero[(zero.phase == phase) & (zero.group == group)]
                rows.append([title, NAMES["baseline"], f"{len(base)}/{len(base)}",
                             *(number(m, base[m].mean()) for m in TITLES), *("–" for _ in AHEAD)])
                part = summary[(summary.phase == phase) & (summary.group == group)
                               & (summary.loss == level)].set_index("method")
                for method in ORDER:
                    row = part.loc[method]
                    reached = int(row["reached"])
                    counts = ["–" if method == "x084" or not reached
                              else f"{int(row[f'x084_ahead_{m}'])}/{int(row['compared'])}"
                              for _, m, _ in AHEAD]
                    values = [number(m, row[m]) if reached else "–" for m in TITLES]
                    rows.append([title, NAMES.get(method, method),
                                 f"{reached}/{int(row['checkpoints'])}", *values, *counts])
                    if row["not_reached"]:
                        missing.append(f"- {title}, {NAMES.get(method, method)}: {row['not_reached']}.")
            parts += [
                f"## {phase.capitalize()}, {level:.0f}% loss",
                coverage_curves.markdown(header, rows),
            ]
            if missing:
                parts += ["Checkpoints that do not reach the loss, as model/seed:", "\n".join(missing)]
    (OUT / "TABLES.md").write_text("\n\n".join(parts) + "\n")


def number(metric: str, value: float) -> str:
    scale, digits = DIGITS[metric]
    return selected_points.number(scale * value, digits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=(
        "check", "check-tten", "lists", "b-curves", "summary", "figures", "document-figures",
        "tables",
    ))
    parser.add_argument("--methods", nargs="+", default=list(CURVES), choices=list(CURVES))
    parser.add_argument("--code", type=Path, help="folder with the clone of the authors")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.step == "check":
        check()
    elif args.step == "check-tten":
        check_tten_all(args.code)
    elif args.step == "lists":
        lists(args.methods, args.workers)
    elif args.step == "b-curves":
        check_b_curves()
        control_gain()
    elif args.step == "summary":
        summary(args.methods)
    elif args.step == "figures":
        figures(args.methods)
    elif args.step == "document-figures":
        document_figures(args.methods)
    elif args.step == "tables":
        tables()


if __name__ == "__main__":
    main()
