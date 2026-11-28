"""Write TABLES.md, the full tables of the transfer check, from the saved TSVs.

The README discusses the results with a few numbers; this file holds every
summary so that no number is copied by hand. It reads the tables written by
``prepare_data.py shares``, ``train.py collect`` and ``summarize.py`` and
formats them as Markdown with decimal commas. Datasets whose tables are not
there yet are skipped.
"""

from __future__ import annotations

import pandas as pd

from scripts.exposure import plot_curves
from scripts.exposure.transfer import (
    common,
    evaluate,
    popularity_compensation,
    summarize,
    uniform_candidates,
)

OUT = common.OUT / "TABLES.md"
NEW = (common.ML_GROUP,)
STEPS = {value: key for key, value in summarize.LADDER.items()}
BUDGET_TITLES = {0: "at 0%", 1: "at 1%", 5: "at 5%"}


def number(value, digits: int) -> str:
    if pd.isna(value):
        return "–"
    return f"{value:.{digits}f}".replace("-", "−")


def markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|")
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def read(name: str) -> pd.DataFrame | None:
    path = common.OUT / name
    return pd.read_csv(path, sep="\t") if path.exists() else None


def method_label(name: str) -> str:
    return f"{STEPS[name]} `{name}`" if name in STEPS else f"`{name}`"


def shares_section() -> str:
    table = read("tail_shares.tsv")
    rows = [
        [
            common.LABELS[r.group],
            str(r.items),
            str(r.tail_items),
            number(100 * r.train_tail_share, 1),
            number(100 * r.validation_tail_share, 1),
            number(100 * r.test_tail_share, 1),
        ]
        for r in table.itertuples()
    ]
    header = ["Dataset and split", "Items", "Long-tail items", "Train (%)", "Validation (%)", "Test (%)"]
    return "## Long-tail shares of the interactions\n\n" + markdown(header, rows) + "\n"


def training_section() -> str:
    table = read("training_summary.tsv")
    parts = ["## Trained checkpoints"]
    for group, frame in table.groupby("group", sort=False):
        rows = []
        for model, case in frame.groupby("model", sort=False):
            rows.append(
                [
                    plot_curves.MODEL_LABELS[model],
                    ", ".join(str(v) for v in case.best_epoch),
                    ", ".join(str(v) for v in case.last_epoch),
                    number(case.validation_ndcg.mean(), 4),
                ]
            )
        header = ["Model", "Chosen epoch (seeds 42, 123, 2026, 7, 99)", "Last epoch", "Validation nDCG@10"]
        parts.append(f"{common.LABELS[group]}, five seeds:\n\n" + markdown(header, rows) + "\n")
    return "\n".join(parts)


def baseline_section(tag: str, title: str) -> str:
    table = read(f"baseline_{tag}.tsv")
    if table is None:
        return ""
    rows = [
        [
            common.LABELS[r.group],
            plot_curves.MODEL_LABELS[r.model],
            number(r.nDCG_binary_mean, 4),
            number(r.APLT_mean, 4),
        ]
        for r in table.itertuples()
    ]
    header = ["Dataset", "Model", "nDCG@10", "APLT@10"]
    return f"### Baseline, {title}\n\n" + markdown(header, rows) + "\n"


def summary_section(tag: str, title: str, groups) -> str:
    table = read(f"summary_{tag}_cases.tsv")
    if table is None:
        return ""
    parts = []
    for group in groups:
        frame = table[table.group == group]
        if frame.empty:
            continue
        for model in plot_curves.MODELS:
            case = frame[frame.model == model].set_index("method").loc[list(evaluate.METHODS)]
            rows = [
                [
                    method_label(name),
                    number(r.V0, 1),
                    number(r.V1, 1),
                    number(r.V5, 1),
                    number(r.I5, 1),
                    number(r.area, 1),
                    number(r.abs0_measured, 4),
                    number(r.abs5, 4),
                    number(r.max_loss, 1),
                ]
                for name, r in case.iterrows()
            ]
            header = [
                "Method",
                "V0 (%)",
                "V1 (%)",
                "V5 (%)",
                "I5 (%)",
                "Area 0–5 (%)",
                "Δ APLT at V0",
                "Δ APLT at I5",
                "Max loss (%)",
            ]
            base = case.iloc[0]
            heading = (
                f"{common.LABELS[group]} · {plot_curves.MODEL_LABELS[model]}, {title}, "
                f"mean over 5 seeds (baseline nDCG@10 {number(base.nDCG_0, 4)}, "
                f"APLT@10 {number(base.APLT_0, 4)}):"
            )
            parts.append(heading + "\n\n" + markdown(header, rows) + "\n")
    return "\n".join(parts)


def paired_section(tag: str, title: str, groups) -> str:
    table = read(f"paired_{tag}_cases.tsv")
    if table is None:
        return ""
    parts = []
    for group in groups:
        frame = table[table.group == group]
        if frame.empty:
            continue
        rows = []
        for r in frame.itertuples():
            rows.append(
                [
                    r.pair,
                    plot_curves.MODEL_LABELS[r.model],
                    number(r.abs5_A, 4),
                    number(r.abs5_B, 4),
                    f"{int(r.wins_abs5)}/{int(r.n)}",
                    number(r.rel_abs5, 1),
                ]
            )
        header = [
            "Pair A vs B",
            "Model",
            "Δ APLT at I5 of A",
            "Δ APLT at I5 of B",
            "Seeds in favour of A",
            "Mean relative difference (%)",
        ]
        parts.append(
            f"{common.LABELS[group]}, {title}, seed-by-seed comparisons:\n\n"
            + markdown(header, rows)
            + "\n"
        )
    return "\n".join(parts)


def gate_section() -> str:
    parts = ["## Switch of `x057`"]
    for name, title in (("x057_gate.tsv", "new datasets"), ("x057_gate_original.tsv", "original datasets")):
        table = read(name)
        if table is None:
            continue
        rows = []
        for (group, model), case in table.groupby(["group", "model"], sort=False):
            rows.append(
                [
                    common.LABELS[group],
                    plot_curves.MODEL_LABELS[model],
                    f"{int(case.gate.sum())}/{len(case)}",
                    number(100 * case.train_tail_share.mean(), 1),
                    number(100 * case.list_tail_share_baseline.mean(), 1),
                    number(100 * case.list_tail_share_lambda1.mean(), 1),
                ]
            )
        header = [
            "Dataset",
            "Model",
            "Seeds with the switch on",
            "Long-tail share of the train (%)",
            "Train lists, baseline (%)",
            "Train lists, λ = 1 (%)",
        ]
        parts.append(f"{title.capitalize()}:\n\n" + markdown(header, rows) + "\n")
    return "\n".join(parts)


def signed(value, digits: int) -> str:
    text = number(value, digits)
    return text if text.startswith("−") or text == "–" else f"+{text}"


def uniform_pair_cell(
    checkpoints: pd.DataFrame,
    reference: str,
    budget: int,
    model: str | None,
    step: str = uniform_candidates.STEP,
) -> str:
    """Checkpoints in favor of the step, ties, mean difference, relative difference at 5%."""
    column = f"abs{budget}"
    a = checkpoints[checkpoints.method == step].set_index(["model", "seed"])[column]
    b = checkpoints[checkpoints.method == reference].set_index(["model", "seed"])[column]
    if model is not None:
        a = a[a.index.get_level_values("model") == model]
    b = b.loc[a.index]
    ties = int((a == b).sum())
    text = f"{int((a > b).sum())}/{len(a)}" + (f" [{ties}]" if ties else "")
    text += f", {signed((a - b).mean(), 4)}"
    if budget == 5:
        text += f" ({signed(100 * (a / b - 1).mean(), 1)}%)"
    return text


def uniform_section() -> str:
    """x084 next to the other methods on the random split, from the saved TSVs."""
    summary = read("x084_summary_cases.tsv")
    if summary is None:
        return ""
    exposure = read("x084_exposure.tsv")
    models = [m for m in plot_curves.MODELS if m in set(summary.model)]
    methods = {"`x084`": uniform_candidates.STEP, **uniform_candidates.REFERENCES}
    parts = [
        "## `x084` on the random split",
        "`x084_fair_audience_uniform_candidates` is A4 without softmax. It was evaluated after the nine methods, on "
        "the same 20 checkpoints and with its own grid. The summary columns are those of the per-case tables, on "
        "the seed-averaged curves. In the gains and comparisons every value is computed on the curve of each "
        "checkpoint, with the absolute APLT@10 gain interpolated at 0%, 1% and 5% nDCG@10 loss, then "
        "averaged.\n",
    ]
    rows = [
        [
            "validation" if r.phase == "validation" else "test",
            plot_curves.MODEL_LABELS[r.model],
            number(r.V0, 1),
            number(r.V1, 1),
            number(r.V5, 1),
            number(r.I5, 1),
            number(r.area, 1),
            number(r.abs0_measured, 4),
            number(r.abs5, 4),
            number(r.max_loss, 1),
        ]
        for phase in uniform_candidates.PHASES
        for r in summary[summary.phase == phase].set_index("model", drop=False).loc[models].itertuples()
    ]
    header = ["Phase", "Model", "V0 (%)", "V1 (%)", "V5 (%)", "I5 (%)", "Area 0–5 (%)", "Δ APLT at V0", "Δ APLT at I5", "Max loss (%)"]
    parts.append("### Summary of `x084` per model\n\n" + markdown(header, rows) + "\n")
    for phase in uniform_candidates.PHASES:
        checkpoints = read(f"x084_{phase}_checkpoints.tsv")
        rows = []
        for label, name in methods.items():
            frame = checkpoints[checkpoints.method == name]
            cells = [label]
            for model in (*models, None):
                part = frame if model is None else frame[frame.model == model]
                cells.append(" / ".join(number(part[f"abs{b}"].mean(), 4) for b in (0, 1, 5)))
            rows.append(cells)
        header = ["Method", *(plot_curves.MODEL_LABELS[m] for m in models), "20 checkpoints"]
        parts.append(
            f"### Absolute APLT@10 gains, {phase}\n\nAt 0% / 1% / 5% loss, mean over the seeds:\n\n"
            + markdown(header, rows) + "\n"
        )
        for budget in (5, 1, 0):
            rows = [
                [label, *(uniform_pair_cell(checkpoints, name, budget, m) for m in (*models, None))]
                for label, name in uniform_candidates.REFERENCES.items()
            ]
            header = ["`x084` against", *(plot_curves.MODEL_LABELS[m] for m in models), "20 checkpoints"]
            parts.append(
                f"### Paired comparisons {BUDGET_TITLES[budget]} loss, {phase}\n\nCheckpoints in favour of `x084` "
                "(ties in square brackets), mean difference of the absolute gain"
                + (", mean relative difference in round brackets" if budget == 5 else "")
                + ":\n\n" + markdown(header, rows) + "\n"
            )
    rows = []
    for phase in uniform_candidates.PHASES:
        e5 = exposure[(exposure.phase == phase) & (exposure.budget == 5.0)].set_index(["method", "model", "seed"])
        for label, key in (("`x084`", "x084"), ("A4", "A4"), ("A0", "A0"), ("additive raw", "A1"), ("baseline", "baseline")):
            part = e5.loc[key]
            own = e5.loc["x084"].loc[part.index]
            more = "–" if key == "x084" else f"{int((own['lt_distinct_share'] > part['lt_distinct_share']).sum())}/20"
            rows.append(
                [
                    phase,
                    label,
                    number(100 * part["lt_distinct_share"].mean(), 1),
                    number(part["lt_distinct"].mean(), 0),
                    number(part["gini"].mean(), 3),
                    number(100 * part["lt_top100_share"].mean(), 0),
                    more,
                ]
            )
    header = ["Phase", "Method", "LT coverage %", "LT items", "Gini", "Top 100 %", "`x084` higher"]
    parts.append(
        "### Long-tail exposure at 5% loss\n\nFrom `cohort_metrics.py`, lists recomputed at the two ends of "
        "the segment that reaches 5% and interpolated. \"LT coverage\" is the fraction of the long-tail items "
        "that appear in the top-10 of at least one user, \"Top 100\" the part of the long-tail appearances that "
        "goes to the 100 most recommended long-tail items. The last column counts the checkpoints where the "
        "coverage of `x084` is above that of the method. The baseline lists have no loss:\n\n" + markdown(header, rows) + "\n"
    )
    return "\n".join(parts)


def compensation_section() -> str:
    """x095 next to x084, A0 and the raw additive on the random split."""
    summary = read("x095_summary_cases.tsv")
    if summary is None:
        return ""
    exposure = read("x095_exposure.tsv")
    step = popularity_compensation.STEP
    models = [m for m in plot_curves.MODELS if m in set(summary.model)]
    labels = [*(plot_curves.MODEL_LABELS[m] for m in models), "20 checkpoint"]
    parts = [
        "## `x095` on the random split",
        "`x095_popularity_compensation_b0` is Popularity Compensation with $\\beta = 0$, evaluated after `x084` on "
        "the same 20 checkpoints. The readings are those of the previous section.\n",
    ]
    for phase in popularity_compensation.PHASES:
        checkpoints = read(f"x095_{phase}_checkpoints.tsv")
        rows = []
        for label, name in {"`x095`": step, **popularity_compensation.REFERENCES}.items():
            frame = checkpoints[checkpoints.method == name]
            cells = [label]
            for model in (*models, None):
                part = frame if model is None else frame[frame.model == model]
                cells.append(" / ".join(number(part[f"abs{b}"].mean(), 4) for b in (0, 1, 5)))
            rows.append([*cells, f"{int(frame.reaches5.sum())}/20"])
        parts.append(
            f"### `x095`, absolute APLT@10 gains, {phase}\n\nAt 0% / 1% / 5% loss, mean over the seeds. The last "
            "column counts the checkpoints whose curve reaches 5%:\n\n"
            + markdown(["Method", *labels, "At 5%"], rows) + "\n"
        )
        rows = [
            [label, f"{b}%",
             *(uniform_pair_cell(checkpoints, name, b, m, step) for m in (*models, None))]
            for b in (5, 1, 0)
            for label, name in popularity_compensation.REFERENCES.items()
        ]
        parts.append(
            f"### `x095`, paired comparisons, {phase}\n\nCheckpoints in favour of `x095` (ties in square brackets), "
            "mean difference of the absolute gain, at 5% the mean relative difference in round brackets:\n\n"
            + markdown(["`x095` against", "Loss", *labels], rows) + "\n"
        )
    rows = []
    for phase in popularity_compensation.PHASES:
        for budget in (5.0, 1.0):
            at = exposure[(exposure.phase == phase) & (exposure.budget == budget)].set_index(
                ["method", "model", "seed"]
            )
            for label, key in (("`x084`", "x084"), ("A0", "A0"), ("additive raw", "A1"), ("`x095`", "x095")):
                part = at.loc[key]
                own = at.loc["x084"].loc[part.index]
                above = int((own["lt_distinct_share"] > part["lt_distinct_share"]).sum())
                lower = int((own["gini"] < part["gini"]).sum())
                rows.append(
                    [
                        phase,
                        f"{number(budget, 0)}%",
                        label,
                        number(100 * part["lt_distinct_share"].mean(), 1),
                        number(part["lt_distinct"].mean(), 0),
                        number(part["gini"].mean(), 3),
                        number(100 * part["lt_top100_share"].mean(), 0),
                        "–" if key == "x084" else f"{above}/20",
                        "–" if key == "x084" else f"{lower}/20",
                    ]
                )
    header = ["Phase", "Loss", "Method", "LT coverage %", "LT items", "Gini", "Top 100 %", "`x084` covers more", "Gini of `x084` lower"]
    parts.append(
        "### `x095`, long-tail exposure at 1% and 5% loss\n\nThe columns are those of the same table of "
        "`x084`. The last two count the checkpoints where `x084` covers more long-tail than the method and where "
        "its Gini is lower:\n\n" + markdown(header, rows) + "\n"
    )
    return "\n".join(parts)


def main() -> None:
    sections = [
        "# Tables of the transfer check",
        "This file is generated by `scripts/exposure/transfer/tables.py` from the TSVs of the folder. "
        "$V_b$ is the largest relative APLT@10 gain among the measured points of the mean curve with a relative "
        "nDCG@10 loss of at most $b$%. $I_5$ is the same maximum on the piecewise-linear curve, with the exact point "
        "at 5%. The area is the mean of $I_b$ for $b$ from 0 to 5. Δ APLT is the absolute APLT@10 gain against the "
        "baseline, at the point of $V_0$ and at the point of $I_5$. In the paired comparisons the absolute gain at "
        "$I_5$ is computed on the curve of each checkpoint and the seeds are paired. The original datasets appear "
        "only in validation, because their test stays closed.",
        shares_section(),
        training_section(),
        "## Summaries per case",
        baseline_section("validation", "validation"),
        baseline_section("test", "test"),
        baseline_section("original_validation", "original datasets in validation"),
    ]
    for group in NEW:
        for phase, title in (("validation", "validation"), ("test", "test")):
            text = summary_section(phase, title, [group])
            if text:
                sections.append(f"### {common.LABELS[group]}, {title}\n" + text)
    for group in common.ORIGINAL_GROUPS:
        text = summary_section("original_validation", "validation", [group])
        sections.append(f"### {common.LABELS[group]}, validation\n" + text)
    sections.append("## Paired comparisons of the ladder A0–A4")
    for phase, title in (("validation", "validation"), ("test", "test")):
        sections.append(paired_section(phase, title, NEW))
    sections.append(paired_section("original_validation", "validation", common.ORIGINAL_GROUPS))
    sections.append(gate_section())
    sections.append(uniform_section())
    sections.append(compensation_section())
    OUT.write_text("\n".join(s for s in sections if s).rstrip() + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
