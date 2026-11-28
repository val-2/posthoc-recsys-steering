"""Which user cohort pays the nDCG@10 loss of an exposure step.

``cohort_metrics.py`` stores, for every checkpoint, method and loss budget (1%
and 5% relative nDCG@10 loss, interpolated on the saved curve), the nDCG@10 of
the three cohorts of Chapter 4: niche, intermediate and mainstream users by
the mean log train popularity of their history. This script reads those
points, in validation and on the test, for A0 (uniform long-tail bonus), A4,
x084 (A4 without softmax), the residual R3 and the user-side step x001, and
compares every cohort with the baseline of the same checkpoint:

- ``rel_<cohort>``: relative nDCG@10 change of the cohort, in percent;
- ``share_<cohort>``: share of the total nDCG@10 loss that falls on the
  cohort, (n_c (nDCG_c0 - nDCG_c)) / sum_c n_c (nDCG_c0 - nDCG_c), with n_c the
  users of the cohort. A cohort that gains has a negative share.

Per dataset it reports the mean over the 20 checkpoints, the number of
checkpoints where each cohort loses and the share computed on the summed
losses. Nothing is recomputed: the lists behind these points were checked
against the saved curves by ``cohort_metrics.py``. No statistical test is
computed.
"""

from __future__ import annotations

import pandas as pd

from scripts.exposure import harness

SOURCE = harness.OUT / "cohort_metrics"
OUT = harness.OUT / "loss_by_cohort"
METHODS = ("A0", "A4", "x084", "R3", "user")
COHORTS = ("niche", "intermediate", "mainstream")
KEY = ["group", "model", "seed"]
GROUP_LABELS = {
    "amazon_temporal": "Amazon",
    "lastfm_provided": "LastFM",
    "ml100k_temporal": "MovieLens100K",
}
METHOD_LABELS = {"A0": "A0", "A4": "A4", "x084": "x084", "R3": "R3", "user": "x001"}
COHORT_LABELS = {"niche": "niche", "intermediate": "intermediate", "mainstream": "mainstream"}


def points(phase: str) -> pd.DataFrame:
    folder = SOURCE if phase == "validation" else SOURCE / "test"
    main = pd.read_csv(folder / "budget_points.tsv", sep="\t")
    added = pd.read_csv(SOURCE / "addendum" / phase / "budget_points.tsv", sep="\t")
    frame = pd.concat([main, added[added.method == "x084"]], ignore_index=True)
    sizes = pd.read_csv(folder / "cohort_sizes.tsv", sep="\t")
    sizes[KEY] = sizes["checkpoint"].str.extract(r"(.+)__(.+)__s(\d+)")
    sizes["seed"] = sizes["seed"].astype(int)
    return frame.merge(sizes[[*KEY, *COHORTS]].rename(columns={c: f"n_{c}" for c in COHORTS}), on=KEY)


def compare(phase: str) -> pd.DataFrame:
    frame = points(phase)
    base = frame[frame.method == "baseline"].drop_duplicates([*KEY, "budget"]).set_index([*KEY, "budget"])
    rows = []
    for method in METHODS:
        part = frame[frame.method == method].set_index([*KEY, "budget"])
        if len(part) != 120:
            raise ValueError(f"{method} {phase}: {len(part)} points instead of 120")
        b = base.loc[part.index]
        out = pd.DataFrame(index=part.index)
        out["rel_all"] = 100 * (part["ndcg"] / b["ndcg"] - 1)
        losses = {}
        for c in COHORTS:
            out[f"rel_{c}"] = 100 * (part[f"ndcg_{c}"] / b[f"ndcg_{c}"] - 1)
            losses[c] = part[f"n_{c}"] * (b[f"ndcg_{c}"] - part[f"ndcg_{c}"])
            out[f"loss_{c}"] = losses[c]
        total = sum(losses.values())
        for c in COHORTS:
            out[f"share_{c}"] = losses[c] / total
            out[f"base_{c}"] = b[f"ndcg_{c}"]
        out["method"] = method
        out["phase"] = phase
        rows.append(out.reset_index())
    return pd.concat(rows, ignore_index=True)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["phase", "budget", "method", "group"], sort=False)
    table = grouped[["rel_all", *[f"rel_{c}" for c in COHORTS], *[f"base_{c}" for c in COHORTS]]].mean()
    for c in COHORTS:
        table[f"loses_{c}"] = grouped[f"rel_{c}"].apply(lambda x: int((x < 0).sum()))
    losses = grouped[[f"loss_{c}" for c in COHORTS]].sum()
    total = losses.sum(axis=1)
    for c in COHORTS:
        table[f"share_{c}"] = losses[f"loss_{c}"] / total
    table["n"] = grouped.size()
    return table.reset_index()


def paired(frame: pd.DataFrame, first: str, second: str) -> pd.DataFrame:
    """Checkpoints where the niche bears a larger share of the loss with ``first``."""
    rows = []
    for (phase, budget, group), part in frame.groupby(["phase", "budget", "group"], sort=False):
        a = part[part.method == first].set_index(KEY).sort_index()
        b = part[part.method == second].set_index(KEY).sort_index()
        row = {"phase": phase, "budget": budget, "group": group, "A": first, "B": second}
        for c in COHORTS:
            row[f"share_more_{c}"] = int((a[f"share_{c}"] > b[f"share_{c}"]).sum())
            row[f"rel_lower_{c}"] = int((a[f"rel_{c}"] < b[f"rel_{c}"]).sum())
        row["n"] = len(a)
        rows.append(row)
    return pd.DataFrame(rows)


def number(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace("-", "−")


def tables(summary: pd.DataFrame, pairs: pd.DataFrame) -> str:
    parts = [
        "# Who pays the nDCG@10 loss",
        "Generated by `scripts/exposure/loss_by_cohort.py`. Means over the 20 checkpoints of "
        "each dataset. \"Change\" is the relative change of the nDCG@10 of the cohort against the "
        "baseline, \"loses\" the number of checkpoints out of 20 where the cohort loses, \"share\" "
        "the part of the total nDCG@10 loss that falls on the cohort, computed on the losses "
        "summed over the 20 checkpoints.",
    ]
    for phase, title in (("validation", "Validation"), ("test", "Test")):
        for budget in (1.0, 5.0):
            parts.append(f"## {title}, {number(budget, 0)}% loss")
            header = "| Method | Dataset | Total change % | " + " | ".join(
                f"Change {COHORT_LABELS[c]} % | loses | share" for c in COHORTS
            ) + " |"
            lines = [header, "|---|---|---:|" + "---:|---:|---:|" * len(COHORTS)]
            part = summary[(summary.phase == phase) & (summary.budget == budget)]
            for method in METHODS:
                for group, label in GROUP_LABELS.items():
                    row = part[(part.method == method) & (part.group == group)].iloc[0]
                    cells = [METHOD_LABELS[method], label, number(row.rel_all, 2)]
                    for c in COHORTS:
                        cells += [
                            number(row[f"rel_{c}"], 2),
                            str(int(row[f"loses_{c}"])),
                            f"{number(100 * row[f'share_{c}'], 0)}%",
                        ]
                    lines.append("| " + " | ".join(cells) + " |")
            parts.append("\n".join(lines))
    parts.append("## Step and uniform bonus compared")
    parts.append(
        "Checkpoints out of 20 where the cohort bears a larger share of the loss with the first "
        "method than with the second."
    )
    lines = [
        "| Comparison | Phase | Loss | Dataset | niche | intermediate | mainstream |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for row in pairs.itertuples():
        lines.append(
            f"| {METHOD_LABELS[row.A]} against {METHOD_LABELS[row.B]} | {row.phase} "
            f"| {number(row.budget, 0)}% | {GROUP_LABELS[row.group]} "
            f"| {row.share_more_niche}/{row.n} | {row.share_more_intermediate}/{row.n} "
            f"| {row.share_more_mainstream}/{row.n} |"
        )
    parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n"


def main() -> None:
    frame = pd.concat([compare("validation"), compare("test")], ignore_index=True)
    summary = summarize(frame)
    pairs = pd.concat(
        [paired(frame, "x084", "A0"), paired(frame, "A4", "A0"), paired(frame, "x084", "A4")],
        ignore_index=True,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    harness.write_table(frame, OUT / "checkpoints.tsv")
    harness.write_table(summary, OUT / "datasets.tsv")
    harness.write_table(pairs, OUT / "pairs.tsv")
    (OUT / "TABLES.md").write_text(tables(summary, pairs))
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        cols = ["phase", "budget", "method", "group", "rel_all"]
        for c in COHORTS:
            cols += [f"rel_{c}", f"loses_{c}", f"share_{c}"]
        print(summary[cols].round(3).to_string(index=False))
        print(pairs.to_string(index=False))


if __name__ == "__main__":
    main()
