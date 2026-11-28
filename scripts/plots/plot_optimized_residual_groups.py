#!/usr/bin/env python3
"""Aggregate audited cohort metrics and show before/after, not new selections."""

from __future__ import annotations

import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from scripts import script_path
from scripts.common.report_paths import REPORT, copy_to_report, report_enabled
from scripts.analysis import analyze_optimized_residual_groups as analysis

OUT, ROOT, old = analysis.OUT, analysis.ROOT, analysis.old
HEADING = "## Residual on the tuned backbones: niche, intermediate and mainstream users"
THEORY = "## Evaluation of the residual by user group"
LABELS = {
    "niche": "Niche",
    "intermediate": "Intermediate",
    "mainstream": "Mainstream",
    "all": "All",
}
DATASETS = analysis.matched.variants.DATASETS
SPLITS = {
    "temporal": "temporal holdout per user",
    "global_temporal": "global temporal holdout",
    "provided_test_random_validation": "provided test, random validation",
}


def load_runs(provider=None):
    engine = provider or analysis
    output = engine.OUT
    tables = {name: [] for name in ("group_metrics", "decile_exposure", "item_deciles")}
    selections, audits = [], []
    for group, model in engine.GROUPS:
        first_profiles = None
        for seed in engine.matched.SEEDS:
            directory = output / "runs" / f"{group}_{model}_s{seed}"
            audit = engine.matched.read(directory / "complete.json")
            if (
                audit["new_training"]
                or not all(
                    audit[k]
                    for k in (
                        "baseline_replayed",
                        "residual_curve_replayed",
                        "no_seen_items",
                        "no_duplicates",
                        "selection_frozen_before_test",
                    )
                )
                or audit["device"] != "cpu"
                or audit["system"]
                != getattr(engine, "RUNTIME", {"system": "Darwin"})["system"]
                or (
                    hasattr(engine, "RUNTIME")
                    and audit.get("runtime") != engine.RUNTIME
                )
            ):
                raise ValueError("Incomplete cohort audit")
            for name, digest in audit["outputs"].items():
                if old.digest(directory / name) != digest:
                    raise ValueError(f"Changed cohort output: {directory}/{name}")
            path, meta = engine.matched.source_for(group, model, seed)
            if meta != audit["identity"]["meta"]:
                raise ValueError("Backbone metadata differs")
            if any(
                old.digest(path / n) != h
                for n, h in audit["identity"]["source"].items()
            ):
                raise ValueError("Frozen backbone inputs changed")
            if (
                old.digest(engine.matched.OUT / "train_partitions.json")
                != audit["identity"]["partitions_sha256"]
            ):
                raise ValueError("Frozen item partition changed")
            for name, digest in audit["identity"]["code"].items():
                if old.digest(script_path(name)) != digest:
                    raise ValueError("Cohort calculation code changed")
            if old.digest(output / "README.md") != audit["identity"]["protocol_sha256"]:
                raise ValueError("Frozen protocol changed")
            selection = engine.matched.read(directory / "selection.json")
            validation = pd.read_csv(
                directory / "validation_metrics.tsv",
                sep="\t",
                float_precision="round_trip",
            )
            chosen, decisions = engine.select_alpha(validation, engine.configs())
            if (
                chosen != selection["configs"]
                or decisions != selection["decisions"]
                or selection["test_used"]
            ):
                raise ValueError("Validation selection does not reproduce")
            source = audit["identity"]["validation_source"]
            if (
                old.digest(ROOT / source["path"]) != source["sha256"]
                or old.digest(directory / "validation_metrics.tsv")
                != selection["validation_sha256"]
            ):
                raise ValueError("Reused validation sweep changed")
            spec = next(v for k, v in chosen.items() if k != "baseline")
            selections.append(
                dict(
                    **{k: v for k, v in meta.items() if k != "hyperparameters"},
                    alpha=spec["alpha"],
                    noop=spec.get("noop", False),
                )
            )
            profiles = pd.read_csv(directory / "user_profiles.tsv", sep="\t")[
                ["user_index", "user_group"]
            ]
            if first_profiles is not None:
                pd.testing.assert_frame_equal(first_profiles, profiles)
            first_profiles = profiles
            for name in tables:
                tables[name].append(pd.read_csv(directory / f"{name}.tsv", sep="\t"))
            audits.append(
                dict(run=directory.name, sha256=old.digest(directory / "complete.json"))
            )
    return (
        {k: pd.concat(v, ignore_index=True) for k, v in tables.items()},
        pd.DataFrame(selections),
        audits,
    )


def aggregate(table, keys, values):
    counts = table.groupby(keys, dropna=False).seed.nunique()
    if not counts.eq(5).all():
        raise ValueError("Expected exactly five seeds per cohort/cutoff")
    if table.duplicated([*keys, "seed"]).any():
        raise ValueError("Duplicate seed")
    result = table.groupby(keys, as_index=True, dropna=False)[values].agg(
        ["mean", "std", "count"]
    )
    result.columns = ["_".join(column) for column in result.columns]
    return result.reset_index()


def plot_top10(
    exposure, metrics, selections, definitions, *, output_dir=None, filename_suffix=""
):
    exposure = exposure[exposure.top_k.eq(10)]
    metrics = metrics[metrics.top_k.eq(10)]
    meta = exposure.iloc[0]
    fig, axes = plt.subplots(
        3, 1, figsize=(9, 11.8), sharex=True, sharey=True, squeeze=False
    )
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.07, top=0.765, hspace=0.43)
    maximum = (
        max(
            float((exposure[c + "_mean"] + exposure[c + "_std"].fillna(0)).max())
            for c in ("train_share_pct", "baseline_share_pct", "steered_share_pct")
        )
        * 1.12
    )
    boundary, _ = analysis.groups.head_tail_boundary(definitions)
    for ax, cohort in zip(axes[:, 0], analysis.COHORTS):
        frame = exposure[exposure.cohort.eq(cohort)].sort_values("decile")
        m = metrics[metrics.cohort.eq(cohort)].iloc[0]
        x = frame.decile.to_numpy()
        for shift, column, color in (
            (-0.27, "baseline_share_pct", "#94a3b8"),
            (0, "steered_share_pct", "#8950c6"),
            (0.27, "train_share_pct", "#16a34a"),
        ):
            ax.bar(
                x + shift,
                frame[column + "_mean"],
                width=0.27,
                color=color,
                yerr=frame[column + "_std"].fillna(0),
                capsize=2,
                linewidth=0.5,
            )
        ax.set_title(
            f"{LABELS[cohort]} - Top-10\n"
            f"nDCG {m.ndcg_gain_pct_mean:+.2f}% +/- {m.ndcg_gain_pct_std:.2f}; "
            f"TV {m.tv_before_pp_mean:.1f} -> {m.tv_after_pp_mean:.1f} pp\n"
            f"{m.changed_items_mean:.2f}/10 positions replaced",
            fontsize=10,
        )
        ax.axvline(boundary, color="#dc2626", linestyle="--", linewidth=1)
        ax.set_xticks(np.arange(1, 11))
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_ylim(0, maximum)
        analysis.groups.attenuation.configure(ax)
        ax.set_ylabel("Share (%)")
    axes[-1, 0].set_xlabel("Item decile: 1 most popular, 10 least popular")
    name = f"report-{meta['group']}-{meta['model']}-optimized-residual-user-groups{filename_suffix}.png"
    path = (output_dir or OUT) / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    title = f"{DATASETS[meta.dataset]} - {meta.model.upper()}\nResidual by user group - Top-10"
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.932,
        f"{SPLITS[meta.split]}; five seeds\n"
        f"Maximum APLT without validation nDCG loss; no intervention in {int(selections.noop.sum())}/5 seeds",
        ha="center",
        va="top",
        fontsize=9,
    )
    fig.legend(
        handles=[
            Patch(color="#94a3b8", label="Tuned baseline"),
            Patch(color="#8950c6", label="After the residual"),
            Patch(color="#16a34a", label="Train history"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.895),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.852,
        "Bars: mean +/- SD; red line: short-head/long-tail boundary\n(possibly inside a mixed decile).",
        ha="center",
        va="top",
        fontsize=9,
        color="#64748b",
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)
    copy_to_report(path, name)
    return dict(
        group=meta["group"],
        model=meta.model,
        dataset=meta.dataset,
        split=meta.split,
        filename=name,
        sha256=old.digest(path),
        rows=3,
        columns=1,
        cohorts=list(analysis.COHORTS),
        cutoffs=[10],
        common_ylim=[0, maximum],
        bar_order=["baseline_share_pct", "steered_share_pct", "train_share_pct"],
    )


def conclusion(metrics, selections):
    top = metrics[metrics.top_k.eq(10)]
    n = top[top.cohort.eq("niche")].set_index(["group", "model"])
    m = top[top.cohort.eq("mainstream")].set_index(["group", "model"])
    stronger = int((n.changed_items_mean > m.changed_items_mean).sum())
    improved = int((n.tv_improvement_pp_mean > 1e-10).sum())
    personal = int((n.personal_tv_improvement_pp_mean > 1e-10).sum())
    hurt = int((n.ndcg_gain_pct_mean < -1e-10).sum())
    return (
        f"At top-10, averaged over the five seeds, the niche group receives more replacements than the "
        f"mainstream group in {stronger} of the nine comparisons; "
        f"the aggregate distance from the history decreases for the niche group in {improved}, "
        f"while the mean personal distance decreases in {personal}. "
        f"The nDCG of the niche group nevertheless decreases in {hurt} comparisons: closer alignment does "
        "not guarantee higher accuracy. "
        f"The validation rule keeps no intervention in {int(selections.noop.sum())} of the 45 checkpoints. "
        "These checks separate how much the list changes, accuracy and alignment with the history: "
        "none of the three implies the others. Differences between groups are descriptive "
        "and do not prove a causal effect or preferences free of exposure bias."
    )


def section(metrics, selections, figures):
    lines = [
        HEADING,
        "The section checks whether the personal residual realigns above all the recommendations of the "
        "niche group, changing those of mainstream users less. The evaluation by group separates "
        "accuracy, exposure and distance from the history.",
        "### Protocol and reading of the results",
        "The nine groups of tuned backbones are used, with five seeds 42/123/2026/7/99 and the same "
        "splits: at most 150 epochs for BPR on MovieLens 1M, 300 otherwise. The original temperature and "
        r"the grid $\alpha\in\{0,0.01,0.025,0.05,0.1,0.2,0.4,0.8\}$ are kept. "
        "For each checkpoint the global top-10 validation picks the maximum APLT among the points with "
        "binary nDCG at least equal to the baseline. Ties in APLT prefer higher coverage, "
        "then higher nDCG and finally smaller alpha. Coverage is not an admissibility constraint. "
        "If no point improves APLT while respecting nDCG, there is no intervention. "
        "The choice is frozen before the test and is the same for every group: it is not a comparison at a 5% loss. "
        "The no-loss constraint on nDCG holds on validation and does not guarantee the same outcome on test "
        "or within single groups.",
        "The analysis covers top-10 only. The tables report before/after means over the five seeds; "
        "nDCG is binary, coverage counts distinct items and APLT is a percentage. The figures show "
        "mean and sample standard deviation: green train history, grey baseline, purple residual. "
        "Niche, intermediate and mainstream users are on three vertical panels with equal axes. "
        "The titles give the nDCG change, the aggregate TV before/after and the replaced positions.",
        "No intervention stays in the means. The replicates share the split and the test had already been "
        "explored: this analysis is neither a prospective confirmation nor a significance test. "
        "The aggregate train distribution weights interactions, so long profiles count more; "
        "the mean personal TV, given in the conclusion, weights users equally.",
        "### Metrics and exposure",
    ]

    def value(x, digits=3):
        return f"{x:.{digits}f}" if np.isfinite(x) else "n/a"

    for figure in figures:
        data = metrics[
            metrics["group"].eq(figure["group"])
            & metrics.model.eq(figure["model"])
            & metrics.top_k.eq(10)
        ]
        chosen = selections[
            selections["group"].eq(figure["group"])
            & selections.model.eq(figure["model"])
        ]
        label = f"{DATASETS[figure['dataset']]} — {SPLITS[figure['split']]}, {figure['model'].upper()}"
        alphas = ", ".join(f"{a:g}" for a in chosen.sort_values("seed").alpha)
        sizes = "/".join(
            str(int(data[data.cohort.eq(c)].n_users_mean.iloc[0]))
            for c in analysis.COHORTS
        )
        lines += [
            "",
            f"{label}. Niche/intermediate/mainstream users: {sizes}. "
            f"Alpha per seed in the order 7/42/99/123/2026: {alphas}.",
            "",
            f"| {label}, five seeds, top-10 — Group | nDCG before → after | APLT (%) before → after | "
            "ARP before → after | Coverage before → after | Gini before → after | PopREO before → after |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for cohort in analysis.COHORTS:
            row = data[data.cohort.eq(cohort)].iloc[0]
            cells = [LABELS[cohort]]
            for metric, digits, scale in (
                ("nDCG_binary", 4, 1),
                ("APLT", 2, 100),
                ("ARP", 1, 1),
                ("ItemCoverage", 0, 1),
                ("Gini", 3, 1),
                ("PopREO", 3, 1),
            ):
                cells.append(
                    f"{value(scale * row[f'before_{metric}_mean'], digits)} → "
                    f"{value(scale * row[f'after_{metric}_mean'], digits)}"
                )
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", f"![[img/{figure['filename']}]]"]
    lines += ["", "### Conclusion", conclusion(metrics, selections)]
    return "\n".join(lines) + "\n"


def publish(text):
    if not report_enabled():
        print(f"Report {REPORT} not found: section not written.")
        return
    before = REPORT.read_text()
    theory = (
        THEORY + "\nExperiments: [[" + "#" + HEADING[3:] + "|Residual by group]].\n"
        "This descriptive check verifies who receives the changes of the residual; it does not introduce "
        "a new calibration algorithm. Users are ordered by the mean logarithm of the train counts of the "
        "items in their history, without weighting ratings, and split into three groups of nearly equal "
        "size: niche, intermediate and mainstream. Ties are broken by user index. "
        "Groups, model and selected strength stay fixed in the before/after comparison.\n"
        "Items are split into ten deciles of nearly equal size by train popularity. "
        "For the percentage shares of the history $H_d$ and of the recommendations $R_d$, the distance is:\n"
        "$$\n\\operatorname{TV}(H,R)=\\frac12\\sum_{d=1}^{10}|H_d-R_d|.\n$$\n"
        "It is measured in percentage points: a decrease means closer alignment. The aggregate TV uses "
        "the train interactions of the users of the group, giving more weight to long profiles; "
        "the mean personal TV compares the history and the list of each user separately. "
        "The number of replaced items in the list is measured too; it does not coincide with the "
        "distance from the history. Popularity, profiles and deciles use the train split only; the "
        "observed consumption can reflect exposure bias, not only preferences.\n"
    )
    updated = before
    if THEORY not in updated:
        updated = updated.replace(
            "## Training of the tuned backbones",
            theory + "\n\n## Training of the tuned backbones",
            1,
        )
    else:
        updated = re.sub(
            re.escape(THEORY) + r"\n.*?(?=\n\n\n## )",
            lambda _: theory.rstrip(),
            updated,
            count=1,
            flags=re.S,
        )
    if HEADING in updated:
        prefix, rest = updated.split(HEADING, 1)
        following = re.search(r"\n## ", rest)
        suffix = rest[following.start() :] if following else ""
        updated = (
            prefix.rstrip()
            + "\n\n\n"
            + text.rstrip()
            + ("\n\n\n" + suffix.lstrip("\n") if suffix else "\n")
        )
    else:
        updated = updated.rstrip() + "\n\n\n" + text
    if REPORT.read_text() != before:
        raise ValueError("Report changed concurrently")
    REPORT.write_text(updated)


def main():
    tables, selections, audits = load_runs()
    metrics = tables["group_metrics"]
    keys = ["group", "dataset", "split", "model", "cohort", "top_k"]
    numeric = [
        c
        for c in metrics.select_dtypes(include="number")
        if c not in ("seed", "epoch_budget", "top_k")
    ]
    summary = aggregate(metrics, keys, numeric)
    exposure = aggregate(
        tables["decile_exposure"],
        keys + ["decile"],
        ["train_share_pct", "baseline_share_pct", "steered_share_pct"],
    )
    for name, table in [
        ("group_metrics", metrics),
        ("group_summary", summary),
        ("decile_summary", exposure),
        ("decile_exposure", tables["decile_exposure"]),
        ("selections", selections),
    ]:
        table.to_csv(OUT / f"{name}.tsv", sep="\t", index=False)
    figures = []
    for group, model in analysis.GROUPS:
        pick = lambda frame: frame[frame["group"].eq(group) & frame.model.eq(model)]
        definitions = (
            pick(tables["item_deciles"]).drop_duplicates("decile").sort_values("decile")
        )
        figures.append(
            plot_top10(pick(exposure), pick(summary), pick(selections), definitions)
        )
    publish(section(summary, selections, figures))
    old.save_json(
        OUT / "complete.json",
        dict(
            runs=45,
            seed_count=5,
            cohorts=list(analysis.COHORTS),
            audits=audits,
            figures=figures,
            new_training=False,
            device="cpu",
            publisher_sha256=old.digest(Path(__file__)),
            baseline_reference_sha256=old.digest(
                analysis.matched.OUT / "local_baseline_reference.tsv"
            ),
            results_sha256=old.digest(OUT / "group_metrics.tsv"),
            summary_sha256=old.digest(OUT / "group_summary.tsv"),
            conclusion=conclusion(summary, selections),
            report_sha256=old.digest(REPORT) if report_enabled() else None,
        ),
    )
    print(conclusion(summary, selections))


if __name__ == "__main__":
    main()
