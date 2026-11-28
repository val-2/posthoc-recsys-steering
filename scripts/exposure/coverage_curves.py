"""Coverage, ARP, PopREO, TV and replaced items along the strength.

``cohort_metrics.py`` measures the coverage of the long-tail only at 1% and 5%
relative nDCG@10 loss. This script recomputes the top-10 lists of x084 (the
audience step), x095 (Popularity Compensation, beta = 0), A0 (the uniform
bonus) and the raw additive on a subset of the grid, in validation and on the
test, for the 60 checkpoints of the research and the 20 of MovieLens100K with
the random split. It reads methods that were already evaluated in both phases
and evaluates no new curve.

Grid points. For every dataset, model, method and phase the subset is read on
the seed-averaged saved curve, so the five seeds share it: strength zero, two
points before 0.5% loss and the points closest to the first crossing of 0.5, 1,
2, 3, 4, 5, 6.5, 8, 10, 12 and 15% loss. For every checkpoint the two ends of
the 1% and 5% brackets of its own curve are added (``cohort_metrics.bracket``),
so that the coverage interpolated at 1% and 5% is that of ``cohort_metrics.py``.

``lists`` recomputes the lists with ``selected_points.coverage_checkpoint``,
which stops if nDCG@10 or APLT@10 differ from the saved curve, and stores the
exposure metrics of ``cohort_metrics.exposure_metrics``, the personal total
variation, the replaced share, ARP@10 and PopREO@10. Two sets of points join
them for the tables: the 5% bracket of the methods whose lists were already
measured there (R3, x093 and x094; A4 and, in validation, R3 on the random
split) and the strength alpha* selected on validation with a 5% budget.
``summary`` averages the curves over the seeds, interpolates every checkpoint
at fixed losses, checks the values against ``cohort_metrics`` and writes
TABLES.md. ``figures`` draws every measure against nDCG@10.
``check_popularity_metrics.py`` compares ARP and PopREO with WarpRec.
"""

from __future__ import annotations

import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.exposure import cohort_metrics, harness, plot_curves, registry, selected_points
from scripts.exposure.transfer import common
from scripts.exposure.transfer.plot_random_curves import METHODS as STYLE

OUT = harness.OUT / "coverage_curves"
PHASES = ("validation", "test")
RANDOM = common.ML_GROUP
GROUPS = (RANDOM, "lastfm_provided", "ml100k_temporal", "amazon_temporal")
METHODS = tuple(registry.COVERAGE_METHODS)
LABELS = dict(registry.COVERAGE_METHODS)
# Methods of the 5% table that have no curve here, with their published points.
TABLE_ONLY = registry.COVERAGE_TABLE_ONLY
RANDOM_ONLY = registry.COVERAGE_RANDOM_ONLY
ALL_LABELS = {**LABELS, **TABLE_ONLY, **RANDOM_ONLY}
TARGETS = (0.5, 1, 2, 3, 4, 5, 6.5, 8, 10, 12, 15)
LEVELS = (0.5, 1, 2, 3, 5, 8, 10, 15)
MAX_LOSS = 15.0
KEY = ["group", "model", "seed"]
METRICS = ("lt_distinct_share", "lt_distinct", "gini", "lt_top100_share", "coverage", "tv", "replaced",
           "arp", "popreo")
# Measures that cohort_metrics already published at 1% and 5% loss.
PUBLISHED = ("lt_distinct_share", "lt_distinct", "gini", "lt_top100_share", "coverage", "tv", "replaced")
TABLE_LABELS = ("baseline", "x084", "A0", "A1", "A4", "R3", "x093", "x094", "x095")


def source_for(group: str, phase: str) -> cohort_metrics.Source:
    key = RANDOM if group == RANDOM else "original"
    return cohort_metrics.Source(key, (group,), phase)


def jobs_of(group: str) -> list[dict]:
    return source_for(group, "validation").jobs()


def read(group: str, phase: str, name: str, job: dict) -> pd.DataFrame:
    path = source_for(group, phase).curve_path(name, job)
    return pd.read_csv(path, sep="\t", float_precision="round_trip")


def losses(curve: pd.DataFrame) -> np.ndarray:
    ndcg = curve["nDCG_binary"].to_numpy()
    return 100 * (1 - ndcg / ndcg[0])


def crossing(loss: np.ndarray, level: float) -> int:
    """Closest grid index to the first crossing of a loss level."""
    above = np.flatnonzero(loss >= level)
    if not len(above):
        return len(loss) - 1
    hi = int(above[0])
    return hi if hi == 0 or loss[hi] - level <= level - loss[hi - 1] else hi - 1


def table_methods(group: str, phase: str) -> tuple:
    """Methods outside the curves whose lists at 5% loss are already published."""
    if group != RANDOM:
        return tuple(TABLE_ONLY)
    residual = ("ref_calib_residual_r3",) if phase == "validation" else ()
    return (*RANDOM_ONLY, *residual)


def selected_indices() -> pd.DataFrame:
    """alpha* at the 5% validation budget, as published by the APLT rule."""
    old = pd.read_csv(selected_points.OUT / "points.tsv", sep="\t")
    new = pd.read_csv(harness.OUT / "popularity_bonus" / "selected_points.tsv", sep="\t")
    frame = pd.concat([old, new[~new.name.isin(old.name)]], ignore_index=True)
    frame = frame[(frame.budget == 5.0) & frame.name.isin([*METHODS, *TABLE_ONLY])]
    return frame[["name", *KEY, "grid_index"]]


def grid_points(group: str, phase: str) -> pd.DataFrame:
    rows = []
    selected = selected_indices()
    selected = selected[selected.group == group]
    for name in table_methods(group, phase):
        for job in jobs_of(group):
            b = cohort_metrics.bracket(read(group, phase, name, job), 5.0)
            for index in sorted({0, b["lo"], b["hi"]}):
                rows.append({"name": name, "group": group, "model": job["model"],
                             "seed": int(job["seed"]), "grid_index": index, "shared": False})
    for name in METHODS:
        by_model: dict = {}
        for job in jobs_of(group):
            by_model.setdefault(job["model"], []).append((job, read(group, phase, name, job)))
        for model, items in by_model.items():
            mean = sum(c[["nDCG_binary"]].to_numpy() for _, c in items) / len(items)
            mean = pd.DataFrame(mean, columns=["nDCG_binary"])
            loss = losses(mean)
            shared = {0, *(crossing(loss, t) for t in TARGETS)}
            # The first grid point at or beyond 15%, where the figures cut the curve.
            above = np.flatnonzero(loss >= MAX_LOSS)
            shared.add(int(above[0]) if len(above) else len(loss) - 1)
            start = crossing(loss, TARGETS[0])
            shared |= {round(start / 3), round(2 * start / 3)}
            for job, curve in items:
                own = {
                    b[end]
                    for budget in (1.0, 5.0)
                    for b in [cohort_metrics.bracket(curve, budget)]
                    for end in ("lo", "hi")
                }
                for index in sorted(shared | own):
                    rows.append(
                        {
                            "name": name,
                            "group": group,
                            "model": model,
                            "seed": int(job["seed"]),
                            "grid_index": index,
                            "shared": index in shared,
                        }
                    )
    frame = pd.DataFrame(rows)
    if len(selected):
        wanted = selected[selected.name.isin(frame.name.unique())].assign(shared=False)
        frame = pd.concat([frame, wanted], ignore_index=True)
        frame = frame.groupby(["name", *KEY, "grid_index"], as_index=False)["shared"].any()
    return frame


def point_path(phase: str, job: dict):
    name = f"{job['group']}__{job['model']}__s{job['seed']}.tsv"
    return OUT / "points" / phase / name


def compute(group: str, phase: str, job: dict, points: pd.DataFrame) -> float:
    started = time.monotonic()
    frame = selected_points.coverage_checkpoint(
        job, points, phase, source_for(group, phase), extended=True
    )
    chosen = points[(points.model == job["model"]) & (points.seed == int(job["seed"]))]
    frame = frame.merge(
        chosen[["name", "grid_index", "shared"]], on=["name", "grid_index"], validate="one_to_one"
    )
    frame["method"] = frame["name"].map(ALL_LABELS)
    frame.insert(0, "phase", phase)
    path = point_path(phase, job)
    harness.write_table(frame, path)
    return time.monotonic() - started


def lists(groups: list[str], workers: int) -> None:
    harness.check_ranking_kernel()
    started = time.monotonic()
    failures = 0
    for group in groups:
        tasks = []
        for phase in PHASES:
            points = grid_points(group, phase)
            for job in jobs_of(group):
                if not point_path(phase, job).exists():
                    tasks.append((group, phase, job, points))
        with ProcessPoolExecutor(max_workers=workers, initializer=harness.initialized) as pool:
            futures = {pool.submit(compute, *task): task for task in tasks}
            for done, future in enumerate(as_completed(futures), 1):
                _, phase, job, _ = futures[future]
                label = f"{phase} {job['group']}/{job['model']}/s{job['seed']}"
                try:
                    print(f"[{done}/{len(tasks)}] {label} {future.result():.1f}s", flush=True)
                except Exception:  # noqa: BLE001 - reported after all checkpoints
                    failures += 1
                    print(f"[{done}/{len(tasks)}] {label} FAILED", flush=True)
                    traceback.print_exc()
        print(f"{group}: {time.monotonic() - started:.0f}s since the start", flush=True)
    if failures:
        raise RuntimeError(f"{failures} checkpoints failed")


# --------------------------------------------------------------------------
# Summaries


def load() -> pd.DataFrame:
    frames = []
    for group in GROUPS:
        for phase in PHASES:
            for job in jobs_of(group):
                path = point_path(phase, job)
                if path.exists():
                    frames.append(pd.read_csv(path, sep="\t", float_precision="round_trip"))
    return pd.concat(frames, ignore_index=True)


def at_loss(points: pd.DataFrame, level: float) -> dict | None:
    """Metrics of one checkpoint and method at the first crossing of a loss."""
    points = points.sort_values("grid_index")
    ndcg = points["ndcg"].to_numpy()
    loss = 100 * (1 - ndcg / ndcg[0])
    above = np.flatnonzero(loss >= level)
    if not len(above):
        return None
    hi = int(above[0])
    w = (level - loss[hi - 1]) / (loss[hi] - loss[hi - 1])
    lo_row, hi_row = points.iloc[hi - 1], points.iloc[hi]
    return {m: float((1 - w) * lo_row[m] + w * hi_row[m]) for m in (*METRICS, "aplt")}


def published(group: str, phase: str, label: str) -> pd.DataFrame:
    """Points at 1% and 5% already measured by cohort_metrics."""
    cohort = cohort_metrics.OUT
    if group == RANDOM:
        if label == "R3":
            path = cohort_metrics.TRANSFER / RANDOM / "budget_points.tsv"
        else:
            path = common.OUT / ("x095_exposure.tsv" if label == "x095" else "x084_exposure.tsv")
    elif label == "x084":
        path = cohort / "addendum" / phase / "budget_points.tsv"
    elif label in ("x093", "x094", "x095"):
        names = {v: k for k, v in ALL_LABELS.items()}
        path = cohort / "controls" / names[label] / phase / "budget_points.tsv"
    else:
        path = (cohort if phase == "validation" else cohort / phase) / "budget_points.tsv"
    frame = pd.read_csv(path, sep="\t", float_precision="round_trip")
    if "phase" in frame:
        frame = frame[frame.phase == phase]
    return frame[(frame.method == label) & (frame.group == group)]


def check_published(table: pd.DataFrame) -> None:
    """Every measure cohort_metrics has must be equal at 1% and 5% loss."""
    worst, compared = 0.0, 0
    for (phase, method, group), part in table.groupby(["phase", "method", "group"]):
        theirs = published(group, phase, method)
        for level in (1.0, 5.0) if method in LABELS.values() else (5.0,):
            a = part[part.loss == level].set_index(KEY)[list(PUBLISHED)].sort_index()
            b = theirs[(theirs.budget == level) & theirs.reached].set_index(KEY)
            b = b[list(PUBLISHED)].sort_index()
            if not a.index.equals(b.index) or not len(a):
                raise ValueError(f"{phase} {method} {group} {level}: different checkpoints")
            worst = max(worst, float(((a - b).abs() / b.abs()).max().max()))
            compared += a.size
    print(f"published measures at 1% and 5%: {compared} values, max relative difference {worst:.2e}")
    if worst > 1e-10:
        raise ValueError("The measures differ from cohort_metrics")


def summary() -> None:
    points = load()
    curves = points[points.method.isin(LABELS.values())]
    means = (
        curves[curves.shared]
        .groupby(["phase", "group", "model", "method", "grid_index", "alpha"], sort=False)
        .agg(seeds=("seed", "size"), **{m: (m, "mean") for m in ("ndcg", "aplt", *METRICS)})
        .reset_index()
    )
    if (means.seeds != 5).any():
        raise ValueError("A shared grid point does not cover the five seeds")
    harness.write_table(means, OUT / "mean_curves.tsv")
    rows = []
    for (phase, method, *key), part in points.groupby(["phase", "method", *KEY], sort=False):
        levels = LEVELS if method in LABELS.values() else (5.0,)
        for level in levels:
            value = at_loss(part, level)
            if value is not None:
                rows.append({"phase": phase, "method": method, **dict(zip(KEY, key)), "loss": level, **value})
    table = pd.DataFrame(rows)
    check_published(table)
    harness.write_table(table, OUT / "loss_levels.tsv")
    zero = points[points.grid_index == 0].drop_duplicates(["phase", *KEY]).assign(
        method="baseline", loss=0.0
    )
    harness.write_table(
        zero[["phase", "method", *KEY, "loss", *METRICS, "aplt"]], OUT / "baseline.tsv"
    )
    selected = selected_indices().merge(
        points, on=["name", *KEY, "grid_index"], validate="one_to_many"
    )
    if len(selected) != 2 * len(selected_indices()):
        raise ValueError("A selected strength has no recomputed list")
    ours = pd.concat(
        [
            pd.read_csv(selected_points.OUT / "points_coverage.tsv", sep="\t"),
            pd.read_csv(harness.OUT / "popularity_bonus" / "selected_points_coverage.tsv", sep="\t"),
        ]
    ).drop_duplicates(["name", *KEY, "budget"])
    ours = ours[ours.budget == 5.0]
    both = selected[selected.phase == "test"].merge(ours, on=["name", *KEY, "grid_index"])
    if len(both) != len(selected_indices()) or (both.lt_distinct_x != both.lt_distinct_y).any():
        raise ValueError("The lists at alpha* differ from the published ones")
    harness.write_table(
        selected[["phase", "method", "name", *KEY, "grid_index", "alpha", "ndcg", "aplt", *METRICS]],
        OUT / "selected_5.tsv",
    )
    report(table, zero, selected)


# --------------------------------------------------------------------------
# Markdown tables

DIGITS = {
    "lt_distinct_share": (100, 1), "lt_distinct": (1, 0), "gini": (1, 3), "lt_top100_share": (100, 0),
    "coverage": (100, 1), "tv": (1, 3), "replaced": (100, 1), "arp": (1, 1), "popreo": (1, 3),
}
TITLES = {
    "lt_distinct_share": "LT coverage %", "lt_distinct": "LT items", "gini": "Gini",
    "lt_top100_share": "Top 100 %", "coverage": "Item Coverage %", "tv": "TV",
    "replaced": "Replaced %", "arp": "ARP", "popreo": "PopREO",
}
# Better than x084: higher for the coverages (sign -1), lower for the others.
WINS = (
    ("LT coverage", "lt_distinct_share", -1), ("Item Coverage", "coverage", -1), ("ARP", "arp", 1),
    ("Gini", "gini", 1), ("PopREO", "popreo", 1), ("TV", "tv", 1),
)
GROUP_TITLES = {
    "amazon_temporal": "Amazon", "lastfm_provided": "LastFM", "ml100k_temporal": "MovieLens100K",
    RANDOM: "MovieLens100K random",
}
NAMES = {"A1": "additive raw", "baseline": "no intervention"}


def number(metric: str, value: float) -> str:
    scale, digits = DIGITS[metric]
    return selected_points.number(scale * value, digits)


def markdown(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|---|---|" + "---:|" * (len(header) - 2)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def measure_table(frame: pd.DataFrame, zero: pd.DataFrame | None, groups: tuple) -> str:
    """Means per dataset and checkpoints where the method does better than x084."""
    header = ["Dataset", "Method", "APLT@10", *TITLES.values(), *(f"{title} {'>' if sign < 0 else '<'} `x084`" for title, _, sign in WINS)]
    rows = []
    for group in groups:
        step = frame[(frame.method == "x084") & (frame.group == group)].set_index(KEY)
        for label in TABLE_LABELS:
            part = zero if label == "baseline" else frame[frame.method == label]
            if part is None:
                continue
            part = part[part.group == group].set_index(KEY)
            if part.empty:
                continue
            other = step.loc[part.index]
            wins = [
                "–" if label == "x084" else f"{int((sign * (part[m] - other[m]) < 0).sum())}/{len(part)}"
                for _, m, sign in WINS
            ]
            rows.append([
                GROUP_TITLES[group], NAMES.get(label, label), selected_points.number(part["aplt"].mean(), 4),
                *(number(m, part[m].mean()) for m in TITLES), *wins,
            ])
    return markdown(header, rows)


def checkpoint_table(frame: pd.DataFrame, zero: pd.DataFrame, group: str) -> str:
    """ARP / PopREO of every checkpoint."""
    labels = [m for m in TABLE_LABELS if m == "baseline" or m in set(frame[frame.group == group].method)]
    both = pd.concat([zero, frame], ignore_index=True)
    both = both[both.group == group].set_index(["method", "model", "seed"])
    rows = []
    for model in plot_curves.MODELS:
        for seed in sorted(both.loc["baseline"].loc[model].index):
            rows.append([
                plot_curves.MODEL_LABELS[model], str(seed),
                *(f"{number('arp', both.loc[(m, model, seed), 'arp'])} / "
                  f"{number('popreo', both.loc[(m, model, seed), 'popreo'])}" for m in labels),
            ])
    return markdown(["Model", "Seed", *(NAMES.get(m, m) for m in labels)], rows)


def coverage_levels(table: pd.DataFrame) -> str:
    wide = table.set_index(["phase", "group", "loss", "method", "model", "seed"])["lt_distinct_share"]
    wide = wide.unstack("method")
    rows = []
    records = []
    for phase in PHASES:
        for group in GROUP_TITLES:
            for level in LEVELS:
                part = wide.xs((phase, group, level), level=("phase", "group", "loss"))
                part = part[list(LABELS.values())]
                both = part.dropna()
                row = {"phase": phase, "group": group, "loss": level, "checkpoints": len(both)}
                row.update({m: both[m].mean() for m in both})
                for m in ("x095", "A0", "A1"):
                    row[f"x084_above_{m}"] = int((both.x084 > both[m]).sum())
                for model, sub in both.groupby(level="model"):
                    row[f"x084_above_x095_{model}"] = int((sub.x084 > sub.x095).sum())
                records.append(row)
                rows.append([
                    phase, GROUP_TITLES[group], f"{selected_points.number(level, 1 if level % 1 else 0)}%",
                    *(selected_points.number(100 * both[m].mean(), 1) for m in LABELS.values()),
                    *(f"{row[f'x084_above_{m}']}/{len(both)}" for m in ("x095", "A0", "A1")),
                ])
    harness.write_table(pd.DataFrame(records), OUT / "levels_by_dataset.tsv")
    header = ["Phase", "Dataset", "Loss", "`x084`", "`x095`", "A0", "additive raw",
              "`x084` above `x095`", "`x084` above A0", "`x084` above additive raw"]
    return markdown(header, rows)


def report(table: pd.DataFrame, zero: pd.DataFrame, selected: pd.DataFrame) -> None:
    groups = tuple(GROUP_TITLES)
    parts = [
        "# Coverage, ARP, PopREO, TV and replaced items along the strength",
        "Generated by `scripts/exposure/coverage_curves.py summary`. Every value is a mean over the 20 checkpoints of "
        "the dataset (4 models, 5 seeds). At equal loss the values are interpolated linearly between the two grid "
        "points around the loss. Lower ARP, PopREO, Gini and TV mean lists that are less popular, fairer between "
        "short-head and long-tail, more uniform and closer to the history.",
        "## Long-tail coverage at equal loss",
        "Percentage of the long-tail items in the top-10 of at least one evaluated user. The last columns count the "
        "checkpoints where `x084` covers more.",
        coverage_levels(table),
    ]
    for phase in PHASES:
        own_zero = zero[zero.phase == phase]
        for level in (5.0, 1.0):
            frame = table[(table.phase == phase) & (table.loss == level)]
            extra = (
                ". At 1% only the methods with curves are listed" if level == 1 else ". On the random split the "
                "methods are those with published list measures: R3 only in validation"
            )
            parts += [
                f"## {phase.capitalize()}, {level:.0f}% loss",
                "The last six columns count the checkpoints where the method has a better value than `x084`" + extra + ".",
                measure_table(frame, own_zero, groups),
            ]
        frame = selected[selected.phase == phase]
        parts += [
            f"## {phase.capitalize()}, α* chosen in validation with a 5% budget",
            "Same α* as `selected_points/` and `popularity_bonus/`, on the three datasets.",
            measure_table(frame, own_zero, groups[:3]),
        ]
    for phase in PHASES:
        for group in groups:
            frame = table[(table.phase == phase) & (table.loss == 5.0)]
            parts += [
                f"## ARP / PopREO per checkpoint at 5%, {GROUP_TITLES[group]}, {phase}",
                checkpoint_table(frame, zero[zero.phase == phase], group),
            ]
    (OUT / "TABLES.md").write_text("\n\n".join(parts) + "\n")


# --------------------------------------------------------------------------
# Figures


PLOTS = {
    "coverage": ("item_coverage", "Item Coverage@10 (% of the catalogue)", 100),
    "lt_distinct_share": ("coverage", "Long-tail coverage (%)", 100),
    "arp": ("arp", "ARP@10", 1),
    "gini": ("gini", "Gini@10", 1),
    "popreo": ("popreo", "PopREO@10", 1),
    "tv": ("tv", "Personal total variation", 1),
    "replaced": ("replaced", "Replaced top-10 items (%)", 100),
}
# Which value is better, written in the title of every figure.
DIRECTION = {
    "coverage": "higher is better",
    "lt_distinct_share": "higher is better",
    "arp": "lower is better",
    "gini": "lower is better",
    "popreo": "lower is better",
    "tv": "lower is better",
    "replaced": "how much the lists change, no better direction",
}
# Measures whose axis starts at zero; the others use their own range.
FROM_ZERO = ("lt_distinct_share", "replaced")


def visible(case: pd.DataFrame, metric: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    case = case.sort_values("grid_index")
    ndcg, values = case["ndcg"].to_numpy(), scale * case[metric].to_numpy()
    loss = 100 * (1 - ndcg / ndcg[0])
    above = np.flatnonzero(loss > MAX_LOSS)
    if not len(above):
        return ndcg, values
    i = above[0]
    w = (MAX_LOSS - loss[i - 1]) / (loss[i] - loss[i - 1])
    return tuple(np.append(v[:i], v[i - 1] + w * (v[i] - v[i - 1])) for v in (ndcg, values))


def draw(means: pd.DataFrame, metric: str, panels: list, output: str, title: str) -> None:
    """``panels`` is a list of rows: (group, phase, row label)."""
    _, ylabel, scale = PLOTS[metric]
    figure, axes = plt.subplots(
        len(panels), 4, figsize=(17, 3.9 * len(panels) + 0.6), constrained_layout=True
    )
    for row, (group, phase, label) in enumerate(panels):
        for column, model in enumerate(plot_curves.MODELS):
            axis = axes[row, column]
            case = means[(means.group == group) & (means.phase == phase) & (means.model == model)]
            for name in METHODS:
                text, color, style = STYLE[name]
                x, y = visible(case[case.method == LABELS[name]], metric, scale)
                axis.plot(x, y, color=color, linestyle=style, linewidth=1.8, marker="o",
                          markersize=2.8, label=text)
            base = case[case.alpha == 0].iloc[0]
            if metric == "tv":
                axis.axhline(base[metric], color="black", linewidth=0.9, linestyle="--", zorder=0)
            axis.plot(base["ndcg"], scale * base[metric], "o", color="black",
                      markersize=6, markeredgecolor="white", zorder=5, label="no intervention")
            for budget in (1, 5):
                x = base["ndcg"] * (1 - budget / 100)
                axis.axvline(x, color="#6b7280", linewidth=0.9, linestyle="--", zorder=0)
                axis.text(x, 0.985, f"{budget}%", transform=axis.get_xaxis_transform(), fontsize=8,
                          color="#4b5563", ha="center", va="top",
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
            axis.margins(y=0.1)
            if metric in FROM_ZERO:
                axis.set_ylim(bottom=0)
            axis.set_title(f"{label}, {plot_curves.MODEL_LABELS[model]}")
            axis.locator_params(axis="x", nbins=5)
            axis.grid(alpha=0.25)
            if column == 0:
                axis.set_ylabel(ylabel)
            if row == len(panels) - 1:
                axis.set_xlabel("nDCG@10")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False)
    figure.suptitle(title)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    figure.savefig(OUT / "figures" / output, dpi=150)
    plt.close(figure)


def figures() -> None:
    means = pd.read_csv(OUT / "mean_curves.tsv", sep="\t", float_precision="round_trip")
    note = "mean over 5 seeds. Dashed lines: 1% and 5% nDCG@10 loss; curves cut at 15%"
    for metric, (stem, ylabel, _) in PLOTS.items():
        what = f"{ylabel.split(' (%')[0]} ({DIRECTION[metric]})"
        for phase in PHASES:
            rows = [(g, phase, plot_curves.GROUP_LABELS[g]) for g in plot_curves.GROUPS]
            draw(means, metric, rows, f"{stem}_{phase}.png", f"{what}, {phase}, {note}")
        rows = [(RANDOM, phase, phase) for phase in PHASES]
        draw(means, metric, rows, f"{stem}_random_split.png",
             f"{what}, MovieLens100K random split, {note}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("lists", "summary", "figures"))
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.step == "lists":
        lists(args.groups, args.workers)
    elif args.step == "summary":
        summary()
    else:
        figures()


if __name__ == "__main__":
    main()
