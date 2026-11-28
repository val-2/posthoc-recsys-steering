"""Validation and test side by side for the methods of the final evaluation.

Reads the per-dataset summaries written by ``aggregate_curves.py`` and the
paired comparisons written by ``paired_seeds.py --tag final`` for both phases
and writes ``aggregations/final_report.md``:

- per method and dataset, I5 (interpolated relative APLT@10 gain at 5%
  relative nDCG@10 loss), the absolute APLT@10 gain at that point, the area
  under the frontier between 0% and 5% and V1, in validation and in test;
- per pair and dataset, the checkpoints (out of 20) where the first method has
  the larger absolute gain at 5% and the mean relative difference, in both
  phases, with a flag where the test reverses or weakens the validation
  result;
- per pair and dataset, the same counts at 0% and 1% relative nDCG@10 loss;
- for the residual R3 against its control -m_u, per case (dataset and model)
  and phase, the checkpoints (out of 5) that favor R3 and the mean absolute
  gains of both methods at 0%, 1% and 5% loss;
- a separate section for the methods added to the test after the final list
  (``registry.ADDENDUM``), when the paired comparisons of
  ``paired_seeds.py --tag addendum`` exist for both phases.

A comparison reverses when the majority of the 20 checkpoints changes side
or the sign of the mean relative difference changes. It weakens when the
side stays the same but the count of checkpoints moves at least 5 towards 10
or the mean relative difference halves. Two methods that give the same
lists on every checkpoint of a dataset are marked as identical. No
statistical test is computed.
"""

from pathlib import Path

import pandas as pd

from scripts.exposure import harness, registry

OUT = harness.OUT / "aggregations"
LABELS = {
    "x063_uniform_tail_bonus_control": "A0, uniform bonus",
    "ref_item_additive_raw": "A1, additive raw",
    "x069_unweighted_audience_alone": "A2, direction without weight",
    "x068_log_audience_alone": "A3, weight (1-P)/P",
    "x067_fair_audience_alone": "A4, weight (1-P)/P^2",
    "ref_attenuation_norm_preserve": "norm-preserving attenuation",
    "ref_calib_residual_r3": "residual R3",
    "ref_user_dense": "Dense Steering",
    "x001_tail_mass_gradient": "user-side step",
    "x048_oracle_head_decorrelation": "oracle decorrelation",
    "x057_oracle_decorrelation_fair": "x057",
    "x082_negative_candidates_control": "-m_u",
    "x084_fair_audience_uniform_candidates": "x084, without softmax",
}
ADDENDUM = (
    "x084_fair_audience_uniform_candidates",
    "x067_fair_audience_alone",
    "x063_uniform_tail_bonus_control",
    "x069_unweighted_audience_alone",
    "ref_item_additive_raw",
)
GROUPS = {
    "amazon_temporal": "Amazon",
    "lastfm_provided": "LastFM",
    "ml100k_temporal": "MovieLens100K",
}
MODELS = {
    "bpr": "BPR",
    "mf_softmax": "MF softmax",
    "lightgcn": "LightGCN",
    "lightgcn_softmax": "LightGCN softmax",
}
CASE_PAIR = ("ref_calib_residual_r3", "x082_negative_candidates_control")


def methods() -> list[str]:
    return list(registry.FINAL_METHODS)


def number(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}"


def summaries(names: list[str] | None = None) -> str:
    frames = {
        phase: pd.read_csv(OUT / f"{phase}_groups.tsv", sep="\t")
        for phase in ("validation", "test")
    }
    lines = [
        "| Method | Dataset | I5 val. | I5 test | Abs. val. | Abs. test | Area val. | Area test | V1 val. | V1 test |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names or methods():
        for group, label in GROUPS.items():
            row = {}
            for phase, frame in frames.items():
                match = frame[(frame["method"] == name) & (frame["group"] == group)]
                if match.empty:
                    raise ValueError(f"{name} {group} missing in {phase}")
                row[phase] = match.iloc[0]
            v, t = row["validation"], row["test"]
            lines.append(
                f"| {LABELS.get(name, name)} | {label} | {number(v['I5'], 0)} | {number(t['I5'], 0)} "
                f"| {number(v['abs5'], 3)} | {number(t['abs5'], 3)} | {number(v['area'], 0)} "
                f"| {number(t['area'], 0)} | {number(v['V1'], 0)} | {number(t['V1'], 0)} |"
            )
    return "\n".join(lines)


def verdict(val: pd.Series, test: pd.Series) -> str:
    if val["ties_abs5"] == val["n"] and test["ties_abs5"] == test["n"]:
        return "identical"
    side_val = val["wins_abs5"] - 10
    side_test = test["wins_abs5"] - 10
    if side_val * side_test < 0 or val["rel_abs5"] * test["rel_abs5"] < 0:
        return "**reverses**"
    if abs(side_test) <= abs(side_val) - 5 or abs(test["rel_abs5"]) < abs(val["rel_abs5"]) / 2:
        return "weakens"
    return "holds"


def pairs(tag: str = "final") -> str:
    frames = {
        phase: pd.read_csv(OUT / f"paired_{phase}_{tag}_groups.tsv", sep="\t")
        for phase in ("validation", "test")
    }
    lines = [
        "| Comparison | Dataset | In favour val. | Diff. val. | In favour test | Diff. test | Outcome |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    val = frames["validation"].set_index(["A", "B", "group"])
    test = frames["test"].set_index(["A", "B", "group"])
    for key in val.index:
        a, b, group = key
        v, t = val.loc[key], test.loc[key]
        lines.append(
            f"| {LABELS.get(a, a)} against {LABELS.get(b, b)} | {GROUPS[group]} "
            f"| {int(v['wins_abs5'])}/20 | {number(v['rel_abs5'])}% "
            f"| {int(t['wins_abs5'])}/20 | {number(t['rel_abs5'])}% | {verdict(v, t)} |"
        )
    return "\n".join(lines)


def count(row: pd.Series, column: str) -> str:
    text = f"{int(row[f'wins_{column}'])}/{int(row['n'])}"
    ties = int(row[f"ties_{column}"])
    return f"{text} ({ties} ties)" if ties else text


def pairs_low_loss() -> str:
    frames = {
        phase: pd.read_csv(OUT / f"paired_{phase}_final_groups.tsv", sep="\t").set_index(
            ["A", "B", "group"]
        )
        for phase in ("validation", "test")
    }
    lines = [
        "| Comparison | Dataset | 0% val. | 0% test | 1% val. | 1% test |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key in frames["validation"].index:
        a, b, group = key
        v, t = frames["validation"].loc[key], frames["test"].loc[key]
        lines.append(
            f"| {LABELS.get(a, a)} against {LABELS.get(b, b)} | {GROUPS[group]} "
            f"| {count(v, 'abs0')} | {count(t, 'abs0')} | {count(v, 'abs1')} | {count(t, 'abs1')} |"
        )
    return "\n".join(lines)


def case_table(phase: str) -> str:
    frame = pd.read_csv(OUT / f"paired_{phase}_final_cases.tsv", sep="\t")
    frame = frame[(frame["A"] == CASE_PAIR[0]) & (frame["B"] == CASE_PAIR[1])]
    frame = frame.set_index(["group", "model"])
    a, b = (LABELS[name] for name in CASE_PAIR)
    header = ["Dataset", "Model"]
    for budget in ("0%", "1%", "5%"):
        header += [f"{budget} in favour", f"{budget} {a}", f"{budget} {b}"]
    lines = ["| " + " | ".join(header) + " |", "|---|---|" + "---:|" * 9]
    for group, glabel in GROUPS.items():
        for model, mlabel in MODELS.items():
            row = frame.loc[(group, model)]
            cells = [glabel, mlabel]
            for column in ("abs0", "abs1", "abs5"):
                cells += [
                    count(row, column),
                    number(row[f"{column}_A"], 3),
                    number(row[f"{column}_B"], 3),
                ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def addendum() -> list[str]:
    if not all((OUT / f"paired_{phase}_addendum_groups.tsv").exists() for phase in ("validation", "test")):
        return []
    return [
        "## Later addition: x084",
        "`x084_fair_audience_uniform_candidates` is not in the final method list "
        "(`registry.FINAL_METHODS`): it was added to the test after the main run, in a "
        "separate run (`registry.ADDENDUM`). It is A4 with uniform weights on the 200 "
        "candidates instead of the softmax.",
        "### Summaries per dataset",
        summaries(list(ADDENDUM)),
        "### Paired comparisons over the seeds",
        "Absolute APLT@10 gain interpolated at 5% loss, as above.",
        pairs("addendum"),
    ]


def main() -> None:
    text = "\n\n".join(
        [
            "# Validation and test of the methods of the final test",
            "Generated by `scripts/exposure/final_report.py`. The values are means over the "
            "four models of each dataset, on the curves averaged over the 5 seeds. The "
            "absolute gain is that of APLT@10 at the point of I5.",
            "## Summaries per dataset",
            summaries(),
            "## Paired comparisons over the seeds",
            "Absolute APLT@10 gain interpolated at 5% loss on every checkpoint: how many "
            "checkpoints out of 20 favour the first method and the mean relative difference.",
            pairs(),
            "## Paired comparisons at zero and 1% loss",
            "The same counts on the absolute APLT@10 gain interpolated at 0% and 1% loss. "
            "Apart from x057 on Amazon and LastFM, where the lists are identical to those "
            "of A4, every tie at 0% is a checkpoint where neither method raises APLT@10 "
            "without losing nDCG@10.",
            pairs_low_loss(),
            "## Residual R3 against -m_u per case",
            "For every dataset and model: how many seeds out of 5 favour R3 and the mean "
            "absolute APLT@10 gain of both methods at 0%, 1% and 5% loss.",
            "### Validation",
            case_table("validation"),
            "### Test",
            case_table("test"),
            *addendum(),
        ]
    )
    path = Path(OUT / "final_report.md")
    path.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
