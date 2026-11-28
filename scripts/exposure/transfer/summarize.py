"""Summaries, paired comparisons and figures of the transfer check.

The curves come from ``evaluate.py``, one per method and checkpoint. For every
case (dataset and model) the curves are averaged over the five seeds and read
with the functions of ``aggregate_curves.py``: ``V0``, ``V1`` and ``V5`` on the
measured points, ``I5`` on the polyline, the area under the frontier between
0% and 5% of relative nDCG@10 loss and the absolute APLT@10 gain at the point
of ``I5`` (``abs5``), next to the absolute gains at the points of ``V0`` and
``V5`` and to the baseline values.

The ladder A0-A4 is compared seed by seed with the definitions of
``paired_seeds.py``: on every checkpoint the absolute APLT@10 gain at 5%
interpolated loss, how many of the five seeds favor the first method and the
mean relative difference of that gain. No statistical test is computed.

``originals`` writes the same tables for the validation curves of the frozen
checkpoints saved by the harness, so the new split can be read next to the
original ones; their test stays closed. ``gates`` reads, for every checkpoint
(``--original`` for the frozen ones), whether the control of x057 switches on:
the long-tail share of the train-masked top-10 lists after the full oracle
decorrelation of the short-head (lambda = 1) against the long-tail share of
the train interactions. ``figures`` draws the seed-averaged curves with the
layout of ``plot_curves.py``, one panel per dataset and model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.exposure import aggregate_curves, harness, paired_seeds, plot_curves
from scripts.exposure.methods._exposure import (
    oracle_head_decorrelation_scalars,
    train_list_tail_share,
)
from scripts.exposure.transfer import common, evaluate

PLAN = common.STORE / "evaluation_plan.json"
LADDER = paired_seeds.LADDER
PAIRS = paired_seeds.DEFAULT_PAIRS[:8]
NAMES = {value: key for key, value in LADDER.items()}


def plan_jobs(groups: list[str] | None = None) -> list[dict]:
    jobs = common.read_json(PLAN)["jobs"]
    return [j for j in jobs if groups is None or j["group"] in groups]


def curves(name: str, phase: str, jobs: list[dict]) -> pd.DataFrame:
    frames = [
        pd.read_csv(evaluate.output_path(common.OUT, name, phase, job), sep="\t")
        for job in jobs
    ]
    return pd.concat(frames, ignore_index=True)


def mean_curves(frame: pd.DataFrame) -> pd.DataFrame:
    """Seed-averaged curve of each case, as in aggregate_curves.mean_curves."""
    mean = (
        frame.groupby(["group", "model", "alpha"], sort=False)[["nDCG_binary", "APLT"]]
        .mean()
        .reset_index()
    )
    base = mean[mean["alpha"] == 0].set_index(["group", "model"])
    mean = mean.join(base[["nDCG_binary", "APLT"]], on=["group", "model"], rsuffix="_0")
    mean["loss"] = 100 * (1 - mean["nDCG_binary"] / mean["nDCG_binary_0"])
    mean["gain"] = 100 * (mean["APLT"] / mean["APLT_0"] - 1)
    mean["absolute"] = mean["APLT"] - mean["APLT_0"]
    return mean


def case_summary(case: pd.DataFrame) -> dict:
    case = case.sort_values("alpha")
    row = aggregate_curves.case_summary(case)
    loss = case["loss"].to_numpy()
    gain = case["gain"].to_numpy()
    absolute = case["absolute"].to_numpy()
    for budget in (0, 5):
        feasible = np.flatnonzero(loss <= budget + 1e-12)
        best = feasible[np.argmax(gain[feasible])]
        row[f"abs{budget}_measured"] = float(absolute[best]) if gain[best] > 0 else 0.0
        row[f"alpha{budget}"] = float(case["alpha"].iloc[best])
    row["max_loss"] = float(loss.max())
    row["nDCG_0"] = float(case["nDCG_binary_0"].iloc[0])
    row["APLT_0"] = float(case["APLT_0"].iloc[0])
    return row


def checkpoint_summaries(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """The per-checkpoint summaries of paired_seeds.checkpoint_summaries."""
    rows = []
    for (group, model, seed), curve in frame.groupby(["group", "model", "seed"]):
        curve = curve.sort_values("alpha")
        ndcg, aplt = curve["nDCG_binary"].to_numpy(), curve["APLT"].to_numpy()
        loss = 100 * (1 - ndcg / ndcg[0])
        gain = 100 * (aplt / aplt[0] - 1)
        absolute = aplt - aplt[0]
        i5, abs5 = aggregate_curves.frontier(loss, gain, absolute, 5)
        rows.append(
            {
                "method": name,
                "group": group,
                "model": model,
                "seed": seed,
                "I1": aggregate_curves.frontier(loss, gain, absolute, 1)[0],
                "I5": i5,
                "abs5": abs5,
                "area": float(
                    np.mean(
                        [
                            aggregate_curves.frontier(loss, gain, absolute, b)[0]
                            for b in aggregate_curves.BUDGETS
                        ]
                    )
                ),
                "reaches5": bool(loss.max() >= 5),
            }
        )
    return pd.DataFrame(rows)


def compare(table: pd.DataFrame, first: str, second: str) -> pd.DataFrame:
    """paired_seeds.compare without its check of the 60 frozen checkpoints."""
    key = ["group", "model", "seed"]
    a = table[table["method"] == first].set_index(key)
    b = table[table["method"] == second].set_index(key)
    if len(a) != len(b) or set(a.index) != set(b.index):
        raise ValueError(f"{first} and {second} cover different checkpoints")
    b = b.loc[a.index]
    paired = pd.DataFrame(index=a.index)
    for column in paired_seeds.SUMMARIES:
        paired[f"{column}_A"] = a[column]
        paired[f"{column}_B"] = b[column]
    paired["rel_abs5"] = 100 * (a["abs5"] / b["abs5"].where(b["abs5"] != 0) - 1)
    paired["wins_abs5"] = (a["abs5"] > b["abs5"]).astype(int)
    paired["wins_area"] = (a["area"] > b["area"]).astype(int)
    paired["ties_abs5"] = (a["abs5"] == b["abs5"]).astype(int)
    paired = paired.reset_index()
    paired.insert(0, "B", second)
    paired.insert(0, "A", first)
    return paired


def summaries(phase: str, groups: list[str] | None) -> None:
    jobs = plan_jobs(groups)
    frames = {name: curves(name, phase, jobs) for name in evaluate.METHODS}
    write_summaries(frames, phase)


def originals() -> None:
    """The same tables for the validation curves the harness saved."""
    frames = {name: harness.curves(name, "validation") for name in evaluate.METHODS}
    write_summaries(frames, "original_validation")


def write_summaries(frames: dict, tag: str) -> None:
    means, cases, checkpoints = [], [], []
    for name, frame in frames.items():
        mean = mean_curves(frame)
        means.append(mean.assign(method=name))
        for (group, model), case in mean.groupby(["group", "model"], sort=False):
            cases.append(
                {"method": name, "group": group, "model": model, **case_summary(case)}
            )
        checkpoints.append(checkpoint_summaries(frame, name))
    out = common.OUT
    pd.concat(means).to_csv(
        out / f"mean_curves_{tag}.tsv", sep="\t", index=False, float_format="%.6f"
    )
    table = pd.DataFrame(cases)
    table.insert(1, "step", table["method"].map(NAMES).fillna(""))
    table.to_csv(out / f"summary_{tag}_cases.tsv", sep="\t", index=False, float_format="%.4f")
    baseline = (
        frames[evaluate.METHODS[0]]
        .query("alpha == 0")
        .groupby(["group", "model"], sort=False)[["nDCG_binary", "APLT"]]
        .agg(["mean", "std"])
    )
    baseline.columns = [f"{a}_{b}" for a, b in baseline.columns]
    baseline.reset_index().to_csv(
        out / f"baseline_{tag}.tsv", sep="\t", index=False, float_format="%.6f"
    )
    per_checkpoint = pd.concat(checkpoints)
    ladder = per_checkpoint[per_checkpoint["method"].isin(LADDER.values())]
    ladder.to_csv(
        out / f"paired_{tag}_checkpoints.tsv", sep="\t", index=False, float_format="%.6f"
    )
    paired = pd.concat(
        [compare(ladder, LADDER[a], LADDER[b]) for a, b in PAIRS], ignore_index=True
    )
    paired_cases = paired_seeds.reduce(paired, ["group", "model"])
    paired_groups = paired_seeds.reduce(paired, ["group"])
    for frame in (paired_cases, paired_groups):
        frame.insert(0, "pair", frame["A"].map(NAMES) + " vs " + frame["B"].map(NAMES))
    paired_cases.to_csv(
        out / f"paired_{tag}_cases.tsv", sep="\t", index=False, float_format="%.4f"
    )
    paired_groups.to_csv(
        out / f"paired_{tag}_groups.tsv", sep="\t", index=False, float_format="%.4f"
    )
    columns = ["step", "group", "model", "V0", "V1", "V5", "I5", "area", "abs5", "max_loss"]
    with pd.option_context("display.width", 220, "display.max_rows", 200):
        print(table[["method", *columns]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        short = ["pair", "group", "model", "abs5_A", "abs5_B", "rel_abs5", "wins_abs5", "n"]
        print(paired_cases[short].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# --------------------------------------------------------------------------
# Control of x057


def gates(groups: list[str] | None, original: bool = False) -> None:
    if original:
        plan = evaluate.original_plan(
            [(j["group"], j["model"], j["seed"]) for j in harness.jobs()]
        )
        jobs, receipts = plan["jobs"], harness.OUT
    else:
        plan = common.read_json(PLAN)
        jobs, receipts = plan_jobs(groups), common.OUT
    rows = []
    for job in jobs:
        spec = plan["groups"][job["group"]]
        context, *_ = evaluate.load_context(spec, job, "validation")
        scalars = oracle_head_decorrelation_scalars(context)
        data_share = float(context.counts[context.tail_mask].sum() / context.counts.sum())
        full = train_list_tail_share(context, scalars, 1.0)
        receipt = evaluate.output_path(
            receipts, evaluate.GATED, "validation", job
        ).with_suffix(".json")
        recorded = (
            common.read_json(receipt).get("gate") if receipt.exists() else None
        )
        gate = full >= data_share
        if recorded is not None and recorded != gate:
            raise ValueError("The recorded control of x057 differs from its rule")
        rows.append(
            dict(
                group=job["group"],
                model=job["model"],
                seed=job["seed"],
                train_tail_share=data_share,
                list_tail_share_baseline=train_list_tail_share(context, scalars, 0.0),
                list_tail_share_lambda1=full,
                gate=gate,
            )
        )
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    name = "x057_gate_original.tsv" if original else "x057_gate.tsv"
    table.to_csv(common.OUT / name, sep="\t", index=False, float_format="%.6f")


# --------------------------------------------------------------------------
# Figures


def plot(phase: str, names: list[str], groups: list[str], output: Path, max_loss: float):
    jobs = plan_jobs(groups)
    curves_by_method = {name: mean_curves(curves(name, phase, jobs)) for name in names}
    lowest = min(float(frame["loss"].min()) for frame in curves_by_method.values())
    figure, axes = plt.subplots(
        len(groups),
        len(plot_curves.MODELS),
        figsize=(18, 4.4 * len(groups) + 1.8),
        constrained_layout=True,
        squeeze=False,
    )
    for row, group in enumerate(groups):
        for column, model in enumerate(plot_curves.MODELS):
            axis = axes[row, column]
            for index, name in enumerate(names):
                case = curves_by_method[name]
                case = case[(case["group"] == group) & (case["model"] == model)]
                case = case.sort_values("alpha")
                visible = case[case["loss"] <= max_loss]
                label = f"{NAMES[name]} {name}" if name in NAMES else name
                axis.plot(
                    visible["loss"],
                    visible["gain"],
                    color=plot_curves.PALETTE[index % len(plot_curves.PALETTE)],
                    linestyle="--" if name.startswith("ref_") else "-",
                    linewidth=1.6,
                    label=label,
                )
            for budget in harness.BUDGETS:
                axis.axvline(budget, color="#6b7280", linewidth=0.8, linestyle=":")
            axis.set_xlim(min(-1.0, lowest - 0.2), max_loss)
            axis.set_title(f"{common.LABELS[group]} · {plot_curves.MODEL_LABELS[model]}")
            if row == len(groups) - 1:
                axis.set_xlabel("nDCG@10 loss vs baseline (%)")
            if column == 0:
                axis.set_ylabel("APLT@10 gain vs baseline (%)")
            axis.grid(alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3)
    figure.suptitle(f"Seed-averaged {phase} curves, transfer check")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    plt.close(figure)


def figures(groups: list[str]) -> None:
    for phase in ("validation", "test"):
        plot(
            phase,
            list(evaluate.METHODS),
            groups,
            common.OUT / "figures" / f"transfer_{phase}_all.png",
            10.0,
        )
        plot(
            phase,
            list(LADDER.values()),
            groups,
            common.OUT / "figures" / f"transfer_{phase}_ladder.png",
            10.0,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("summaries", "originals", "gates", "figures"))
    parser.add_argument("--original", action="store_true", help="gates of the frozen checkpoints")
    parser.add_argument("--phase", choices=("validation", "test"), default="validation")
    parser.add_argument("--groups", nargs="*")
    args = parser.parse_args()
    groups = args.groups or [common.ML_GROUP]
    if args.step == "summaries":
        summaries(args.phase, groups)
    elif args.step == "originals":
        originals()
    elif args.step == "gates":
        gates(groups, args.original)
    else:
        figures(groups)


if __name__ == "__main__":
    main()
