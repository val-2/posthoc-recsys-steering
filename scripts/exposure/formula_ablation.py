"""Ablation of the final formula (x084, A4 without softmax), validation and test.

The methods are x084 and the controls of ``registry.FORMULA_CONTROLS``, each
x084 with one change. For every control and dataset the script reports, in
validation and on the test, I5 and the absolute APLT@10 gain at 5% relative
nDCG@10 loss (from ``aggregate_curves.py``), the checkpoints (out of 20) where
the control has the larger absolute gain than x084 (from ``paired_seeds.py``
with tag ``formula``) and the long-tail coverage at 5% loss.

``coverage`` recomputes, for every checkpoint and method, the top-10 lists at
the two grid points around 5% loss of the saved curve (the bracket of
``cohort_metrics.py``) with ``selected_points.coverage_checkpoint``, which
checks nDCG@10 and APLT@10 against the saved curve, and interpolates the
long-tail coverage with the weight that brings the loss to 5%. ``report``
writes ``formula_ablation/TABLES.md``. Nothing is chosen on the test.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from scripts.exposure import cohort_metrics, harness, registry, selected_points

OUT = harness.OUT / "formula_ablation"
BASE = registry.ADDENDUM[0]
PHASES = ("validation", "test")
GROUP_LABELS = selected_points.GROUP_LABELS
KEY = ["group", "model", "seed"]


def controls() -> list[str]:
    return list(registry.FORMULA_CONTROLS)


def brackets(phase: str) -> pd.DataFrame:
    rows = []
    for name in [BASE, *controls()]:
        for job in harness.jobs():
            curve = selected_points.read(name, phase, job)
            b = cohort_metrics.bracket(curve, 5.0)
            for end in ("lo", "hi"):
                rows.append(
                    {
                        "name": name,
                        "group": job["group"],
                        "model": job["model"],
                        "seed": int(job["seed"]),
                        "end": end,
                        "grid_index": b[end],
                        "weight": b["weight"],
                        "reached": b["reached"],
                    }
                )
    return pd.DataFrame(rows)


def run_coverage(phase: str) -> None:
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    harness.check_ranking_kernel()
    points = brackets(phase)
    folder = OUT / "coverage" / phase
    folder.mkdir(parents=True, exist_ok=True)
    harness.write_table(points, OUT / f"brackets_{phase}.tsv")
    jobs = harness.jobs()
    for done, job in enumerate(jobs, 1):
        path = folder / f"{job['group']}__{job['model']}__s{job['seed']}.tsv"
        if path.exists():
            continue
        started = time.monotonic()
        frame = selected_points.coverage_checkpoint(job, points, phase)
        harness.write_table(frame, path)
        print(f"[{done}/{len(jobs)}] {phase} {path.stem} {time.monotonic() - started:.1f}s", flush=True)


def coverage(phase: str) -> pd.DataFrame:
    points = pd.read_csv(OUT / f"brackets_{phase}.tsv", sep="\t")
    lists = pd.concat(
        [pd.read_csv(p, sep="\t") for p in sorted((OUT / "coverage" / phase).glob("*.tsv"))],
        ignore_index=True,
    )
    merged = points.merge(
        lists[["name", *KEY, "grid_index", "lt_distinct", "lt_distinct_share"]],
        on=["name", *KEY, "grid_index"],
        how="left",
        validate="many_to_one",
    )
    if merged["lt_distinct"].isna().any():
        raise ValueError(f"{phase}: a bracket end has no recomputed list")
    wide = merged.pivot_table(
        index=["name", *KEY, "weight", "reached"], columns="end", values="lt_distinct_share"
    ).reset_index()
    wide["lt_share"] = wide["lo"] + wide["weight"] * (wide["hi"] - wide["lo"])
    wide["phase"] = phase
    return wide


def report() -> None:
    names = controls()
    summary = {
        phase: pd.read_csv(harness.OUT / "aggregations" / f"{phase}_groups.tsv", sep="\t")
        for phase in PHASES
    }
    pairs = {
        phase: pd.read_csv(
            harness.OUT / "aggregations" / f"paired_{phase}_formula_groups.tsv", sep="\t"
        )
        for phase in PHASES
    }
    cover = pd.concat([coverage(phase) for phase in PHASES], ignore_index=True)
    harness.write_table(cover, OUT / "coverage_5.tsv")
    cover_means = cover.groupby(["phase", "name", "group"])["lt_share"].mean()
    cover_wins = {}
    for phase in PHASES:
        part = cover[cover.phase == phase].set_index(["name", *KEY])["lt_share"]
        for name in names:
            diff = part.loc[name] - part.loc[BASE]
            for group in GROUP_LABELS:
                cover_wins[(phase, name, group)] = int((diff.loc[group] > 0).sum())
    label = lambda n: n.split("_")[0]  # noqa: E731
    number = selected_points.number
    lines = [
        "| Control | Dataset | I5 val. | I5 test | Abs. val. | Abs. test | In favour val. | In favour test "
        "| Diff. val. % | Diff. test % | LT coverage val. % | LT coverage test % | Higher coverage val. | Higher coverage test |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in [BASE, *names]:
        for group, glabel in GROUP_LABELS.items():
            cells = [label(name), glabel]
            row = {
                ph: summary[ph][(summary[ph].method == name) & (summary[ph].group == group)].iloc[0]
                for ph in PHASES
            }
            cells += [number(row[ph]["I5"], 0) for ph in PHASES]
            cells += [number(row[ph]["abs5"], 3) for ph in PHASES]
            if name == BASE:
                cells += ["–"] * 4
            else:
                pair = {
                    ph: pairs[ph][
                        (pairs[ph].A == name) & (pairs[ph].B == BASE) & (pairs[ph].group == group)
                    ].iloc[0]
                    for ph in PHASES
                }
                cells += [f"{int(pair[ph]['wins_abs5'])}/20" for ph in PHASES]
                cells += [number(pair[ph]["rel_abs5"], 1) for ph in PHASES]
            cells += [number(100 * cover_means.loc[(ph, name, group)], 1) for ph in PHASES]
            cells += (
                ["–", "–"]
                if name == BASE
                else [f"{cover_wins[(ph, name, group)]}/20" for ph in PHASES]
            )
            lines.append("| " + " | ".join(cells) + " |")
    overall = {
        phase: pd.read_csv(
            harness.OUT / "aggregations" / f"paired_{phase}_formula_overall.tsv", sep="\t"
        ).set_index("A")
        for phase in PHASES
    }
    total = [
        "| Control | In favour val. | In favour test | Diff. val. % | Diff. test % "
        "| Higher coverage val. | Higher coverage test |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        cells = [label(name)]
        cells += [f"{int(overall[ph].loc[name, 'wins_abs5'])}/60" for ph in PHASES]
        cells += [number(overall[ph].loc[name, "rel_abs5"], 1) for ph in PHASES]
        cells += [
            f"{sum(cover_wins[(ph, name, g)] for g in GROUP_LABELS)}/60" for ph in PHASES
        ]
        total.append("| " + " | ".join(cells) + " |")
    text = "\n\n".join(
        [
            "# Ablation of the formula without softmax",
            "Generated by `scripts/exposure/formula_ablation.py report`. Every control is "
            "`x084` with one change (`registry.FORMULA_CONTROLS`). I5 and the absolute "
            "APLT@10 gain at 5% loss are means per dataset of the seed-averaged curves. "
            "\"In favour\" counts the checkpoints where the control has a larger absolute gain "
            "at 5% than `x084`, \"Diff.\" is the mean relative difference of the absolute "
            "gain. The long-tail coverage is the fraction of the long-tail items that appear "
            "in the top-10 of at least one user. It is interpolated at 5% loss on the first "
            "segment of the curve of each checkpoint that reaches 5%, or read at the last grid "
            "point if the curve does not reach it. \"Higher coverage\" counts the checkpoints "
            "where the coverage is above that of `x084`.",
            "## Per dataset",
            "\n".join(lines),
            "## Over the 60 checkpoints",
            "\n".join(total),
        ]
    )
    (OUT / "TABLES.md").write_text(text + "\n")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("coverage", "report"))
    parser.add_argument("--phase", choices=PHASES, default="validation")
    args = parser.parse_args()
    if args.step == "coverage":
        run_coverage(args.phase)
    else:
        report()


if __name__ == "__main__":
    main()
