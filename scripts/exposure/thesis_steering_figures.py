"""Thesis figures of steering with the audience step added, and the same figures for its ablation.

``steering``: the ten figures of Section 5.1 of the thesis (``curves_steering_<loss>_<metric>.pdf``),
drawn by ``tradeoff`` of the thesis figure script on the thesis data, with one more curve: the
audience step (``x084``) on the test, mean of the five seeds.

``ablation``: the same ten panels for the five steps of the ablation ladder of
``audience_ablation.py``, from the uniform bonus (A0) to the audience step (A4), without the
thesis curves (``audience_ablation/figures/curves_ablation_<loss>_<metric>.pdf``).

Inputs are read from ``--study`` (the exposure search folder, by default ``harness.OUT``; the saved
copy is ``results/thesis/exposure``); figures go under ``--out`` (default: the study folder), in
``thesis_steering_figures/`` and ``audience_ablation/figures/``.

- APLT@10: the dense curves of ``runs/<method>/test`` and, for MovieLens 1M, of
  ``ml1m_audience_step/runs/`` (``ml1m_audience_step.py``).
- ARP, Item Coverage, Gini and PopREO: the points of ``coverage_curves/mean_curves.tsv``
  (A0, A1 and x084), ``audience_ablation/mean_curves.tsv`` (A2 and A3) and
  ``ml1m_audience_step/mean_curves.tsv``, the only ones whose lists were recomputed (zero, two
  points below 0.5% and the points closest to 0.5-15% loss). Item Coverage is the share of the
  catalogue times its size, read from ``--catalog-sizes`` (columns dataset, n_items, n_users).

Before drawing, the point at strength 0 of every curve must equal the thesis model without
intervention on every measure, in all 16 cases. Nothing is evaluated here.

    PYTHONPATH=. python -m scripts.exposure.thesis_steering_figures [steering] [ablation] \
        [--study results/thesis/exposure] [--out <folder>] \
        [--curves results/thesis/curves/curves_means.tsv] \
        [--catalog-sizes results/thesis/exposure/catalog_sizes.tsv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.exposure import audience_ablation, harness, ml1m_audience_step
from scripts.thesis import figures as thesis_figures

# Means of the thesis curves on the four datasets (the curves block), and the catalog sizes.
CURVES = harness.ROOT / "results/thesis/curves/curves_means.tsv"
CATALOG_SIZES = harness.ROOT / "results/thesis/exposure/catalog_sizes.tsv"
GROUPS = ("ml100k_temporal", "ml1m_temporal", "amazon_temporal", "lastfm_provided")
FIGURE_SETS = ("steering", "ablation")
METRICS = ("APLT", "ARP", "ItemCoverage", "Gini", "PopREO")
STEP = "audience_step"
STEP_STYLE = dict(color="#E69F00", linewidth=1.6, label_text="audience step")
LADDER_STYLES = {
    "A0": dict(color="#8c8c8c", label_text="A0: uniform bonus"),
    "A1": dict(color="#0072B2", label_text="A1: additive raw"),
    "A2": dict(color="#74c476", label_text="A2: audience, no weight"),
    "A3": dict(color="#238b45", label_text=r"A3: weight $(1 - P_u)/P_u$"),
    "x084": {**STEP_STYLE, "label_text": r"A4: weight $(1 - P_u)/P_u^2$ (audience step)"},
}
SPARSE_COLUMNS = {"alpha": "param", "ndcg": "nDCG_binary", "aplt": "APLT", "arp": "ARP",
                  "gini": "Gini", "popreo": "PopREO"}
TOLERANCE = 1e-9


def thesis_frame(curves: Path = CURVES) -> pd.DataFrame:
    """The curves means of `scripts.thesis.curves`, as the thesis figures prepare them."""
    frame = pd.read_csv(curves, sep="\t")
    frame["is_base"] = frame.param.eq(0) & frame.method.eq("residual")
    parts = [frame[~frame.method.str.startswith("angular")].assign(curve=lambda f: f.method)]
    for method in ("angular_raw", "angular_normalized"):
        x = frame[frame.method.eq(method)]
        parts.append(x[x.param.ge(0)].assign(curve=method + "+"))
        parts.append(x[x.param.le(0)].assign(curve=method + "-"))
    return pd.concat(parts, ignore_index=True)


def run_folders(study: Path) -> tuple[Path, Path]:
    return study / "runs", study / ml1m_audience_step.OUT.name / "runs"


def sparse_files(study: Path) -> tuple[Path, ...]:
    return (study / "coverage_curves/mean_curves.tsv", study / audience_ablation.OUT.name / "mean_curves.tsv",
            study / ml1m_audience_step.OUT.name / "mean_curves.tsv")


def dense_curves(curves: dict, study: Path = harness.OUT) -> pd.DataFrame:
    """nDCG@10 and APLT@10 on the test, mean of the five seeds; ``curves`` maps method to curve."""
    frames = []
    for name, curve in curves.items():
        runs = pd.concat([pd.read_csv(f, sep="\t") for folder in run_folders(study)
                          for f in sorted((folder / name / "test").glob("*.tsv"))])
        if len(runs[["group", "model", "seed"]].drop_duplicates()) != 80:
            raise ValueError(f"{name} needs the 80 test curves")
        seeds = runs.groupby(["group", "model", "alpha"]).seed.transform("nunique")
        runs = runs[seeds.eq(5)]
        means = runs.groupby(["group", "model", "alpha"], as_index=False)[["nDCG_binary", "APLT"]].mean()
        frames.append(means.rename(columns={"alpha": "param"}).assign(curve=curve, is_base=False))
    return pd.concat(frames, ignore_index=True)


def catalog_sizes(path: Path = CATALOG_SIZES) -> dict:
    """Number of items of each dataset."""
    sizes = pd.read_csv(path, sep="\t").set_index("dataset").n_items.to_dict()
    missing = set(GROUPS) - set(sizes)
    if missing:
        raise ValueError(f"No catalog size for {sorted(missing)}")
    return sizes


def sparse_curves(curves: dict, catalog: dict, study: Path = harness.OUT) -> pd.DataFrame:
    """List measures on the test, mean of the five seeds; ``curves`` maps label to curve."""
    frame = pd.concat([pd.read_csv(path, sep="\t") for path in sparse_files(study)], ignore_index=True)
    frame = frame[frame.phase.eq("test") & frame.method.isin(curves) & frame.seeds.eq(5)]
    frame = frame[frame.group.isin(GROUPS)]
    if frame.duplicated(["group", "model", "method", "grid_index"]).any():
        raise ValueError("A point appears in two files")
    out = frame[["group", "model", *SPARSE_COLUMNS]].rename(columns=SPARSE_COLUMNS)
    out["ItemCoverage"] = frame.coverage * frame.group.map(catalog)
    return out.assign(curve=frame.method.map(curves), is_base=False)


def check_base(thesis: pd.DataFrame, curves: pd.DataFrame, metrics) -> None:
    """Every curve at strength 0 equals the thesis model without intervention, in the 16 cases."""
    base = thesis[thesis.is_base]
    for curve, part in curves.groupby("curve"):
        zero = part[part.param.eq(0)].merge(base, on=["group", "model"], suffixes=("", "_thesis"),
                                            validate="one_to_one")
        if len(zero) != 16:
            raise ValueError(f"{curve}: {len(zero)} cases share the point at strength 0")
        for metric in ("nDCG_binary", *metrics):
            relative = ((zero[metric] - zero[f"{metric}_thesis"]) / zero[f"{metric}_thesis"]).abs().max()
            if relative > TOLERANCE:
                raise ValueError(f"{curve} {metric}: relative difference {relative} at strength 0")


def draw(figures, thesis, dense, sparse, styles, folder, prefix, legend_cols=4) -> None:
    check_base(thesis, dense, ["APLT"])
    check_base(thesis, sparse, METRICS)
    folder.mkdir(parents=True, exist_ok=True)
    for metric in METRICS:
        frame = pd.concat([thesis, dense if metric == "APLT" else sparse], ignore_index=True)
        for loss, models in figures.GROUPS.items():
            figures.tradeoff(frame, "curve", styles, models, folder / f"{prefix}_{loss}_{metric}.pdf",
                             metric=metric, param="param", legend_cols=legend_cols, keep_panels=True)
    print(f"10 figures in {folder}")


def steering(figures, thesis, catalog, study, out) -> None:
    styles = {**figures.with_baselines(figures.FAMILIES["steering"]), STEP: STEP_STYLE}
    dense = dense_curves({audience_ablation.LADDER["x084"]: STEP}, study)
    sparse = sparse_curves({"x084": STEP}, catalog, study)
    draw(figures, thesis, dense, sparse, styles, out / "thesis_steering_figures", "curves_steering")


def ablation(figures, thesis, catalog, study, out) -> None:
    dense = dense_curves({name: label for label, name in audience_ablation.LADDER.items()}, study)
    sparse = sparse_curves({label: label for label in audience_ablation.LADDER}, catalog, study)
    # Only the model without intervention is kept from the thesis curves.
    folder = out / audience_ablation.OUT.name / "figures"
    draw(figures, thesis[thesis.is_base], dense, sparse, LADDER_STYLES, folder, "curves_ablation",
         legend_cols=3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", nargs="*", choices=FIGURE_SETS, help="figure sets (default: both)")
    parser.add_argument("--study", type=Path, default=harness.OUT, help="folder of the exposure search")
    parser.add_argument("--out", type=Path, help="output folder (default: the study folder)")
    parser.add_argument("--curves", type=Path, default=CURVES)
    parser.add_argument("--catalog-sizes", type=Path, default=CATALOG_SIZES)
    args = parser.parse_args()
    thesis = thesis_frame(args.curves)
    catalog = catalog_sizes(args.catalog_sizes)
    for name in args.which or FIGURE_SETS:
        {"steering": steering, "ablation": ablation}[name](thesis_figures, thesis, catalog, args.study,
                                                          args.out or args.study)


if __name__ == "__main__":
    main()
