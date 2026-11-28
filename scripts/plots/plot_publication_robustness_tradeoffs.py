#!/usr/bin/env python3
"""Alpha sweeps for residual, robustness, fold-in, and calibration controls.

Reuse the measured final-replica curves and the thesis plotting style. The
equal-movement diagnostics remain separate; these curves compare the methods
over the same alpha grid, not at an identical effective step length.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts import script_path
from scripts.common.report_paths import REPORT, REPORT_IMAGES, report_enabled
from scripts.plots import plot_publication_variant_tradeoffs as curves

ROOT = curves.old.ROOT
OUT = curves.study.OUT / "report_view/robustness_tradeoffs"
REUSED_SOURCE = curves.OUT / "all_results.tsv"
SOURCE = OUT / "all_results.tsv"
REUSED_METHODS = ("residual", "robust", "margin05")
ADDED_METHODS = (
    "fold_uniform1",
    "fold_hard1",
    "calibration_independent",
    "calibration_joint",
)
METHODS = (*REUSED_METHODS, *ADDED_METHODS)
LABELS = {
    "residual": "base residual",
    "robust": "confidence-aware residual",
    "margin05": "margin protection",
    "fold_uniform1": "BPR fold-in (uniform negatives)",
    "fold_hard1": "BPR fold-in (high-score negatives)",
    "calibration_independent": "separate calibration",
    "calibration_joint": "joint calibration",
}
COLORS = {
    **{method: curves.COLORS[method] for method in REUSED_METHODS},
    "fold_uniform1": "#38a6bd",
    "fold_hard1": "#087f8c",
    "calibration_independent": "#e59b35",
    "calibration_joint": "#be5a16",
}
HEADING = "## Robustness checks and interpretation\n"
FOLLOWING = "\n\n\n## "


def additional_configs() -> dict:
    configs = {"baseline": {"method": "baseline", "alpha": 0.0}}
    for method in ADDED_METHODS:
        for alpha in curves.ALPHAS:
            configs[f"{method}:{alpha:g}"] = {
                "method": method,
                "alpha": alpha,
                **({"noop": True} if alpha == 0 else {}),
            }
    return configs


def frozen_sources(source: Path) -> dict:
    previous = curves.study.OUT / "runs" / source.name
    hashes = {
        name: curves.old.digest(source / name)
        for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    }
    hashes.update(
        {
            name: curves.old.digest(previous / name)
            for name in (
                "selected.json",
                "grid.json",
                "validation_metrics.tsv",
                "test_metrics.tsv",
                "test_recommendations.npz",
            )
        }
    )
    return hashes


def check_selected_rankings(ranks: dict, selection: dict, previous: Path) -> int:
    verified = set()
    with np.load(previous / "test_recommendations.npz", allow_pickle=False) as saved:
        if not np.array_equal(ranks["baseline"], saved["baseline"]):
            raise ValueError("Baseline ranking differs from the frozen final run")
        for key, spec in selection["configs"].items():
            method = spec["method"]
            if method not in ADDED_METHODS:
                continue
            curve_key = (
                "baseline" if spec.get("noop", False) else f"{method}:{spec['alpha']:g}"
            )
            if not np.array_equal(ranks[curve_key], saved[key]):
                raise ValueError(f"Selected ranking regression: {key}")
            verified.add(method)
    if verified != set(ADDED_METHODS):
        raise ValueError("Incomplete replay of selected controls")
    return len(verified)


def compute_additional(source: Path) -> pd.DataFrame:
    """Extend only the missing grids and replay their original selected lists."""
    destination = OUT / "runs" / source.name
    destination.mkdir(parents=True, exist_ok=True)
    previous = curves.study.OUT / "runs" / source.name
    selection = json.loads((previous / "selected.json").read_text())
    hashes = frozen_sources(source)
    configs = additional_configs()
    identity = {
        "sources": hashes,
        "configs": configs,
        "code": {
            name: curves.old.digest(script_path(name))
            for name in (
                Path(__file__).name,
                "run_publication_study.py",
                "run_posthoc_discovery.py",
            )
        },
    }
    complete = destination / "complete.json"
    if complete.exists():
        if json.loads(complete.read_text())["identity"] != identity:
            raise ValueError("Cached controls have different frozen sources or code")
        return pd.read_csv(destination / "results.tsv", sep="\t")
    if selection["checkpoint_sha256"] != hashes["checkpoint.pt"]:
        raise ValueError("Selected checkpoint changed")
    if selection["validation_sha256"] != hashes["validation_metrics.tsv"]:
        raise ValueError("Validation data changed after selection")
    start = time.monotonic()
    case = curves.study.Case(source)
    with torch.no_grad():
        case.make_context("test", selection["kappa"])
        ranks, moves, times = curves.study.recommend(case, configs, destination, "test")
    replayed = check_selected_rankings(ranks, selection, previous)
    target = pd.read_csv(source / "test.tsv", sep="\t")
    result, _ = curves.study.evaluate_rankings(
        case, ranks, target, configs, moves, times
    )
    for name in ("dataset", "split", "model", "seed"):
        result[name] = case.manifest[name]
    result["epochs"] = case.manifest["epochs"]
    result["checkpoint_epoch"] = case.state["epoch"]
    result["run_id"] = source.name
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    if frozen_sources(source) != hashes:
        raise ValueError("Frozen inputs changed while computing controls")
    result.to_csv(destination / "results.tsv", sep="\t", index=False)
    curves.old.save_json(
        complete,
        {
            "identity": identity,
            "seconds": time.monotonic() - start,
            "selected_methods_replayed": replayed,
            "baseline_matches": True,
            "sources_unchanged": True,
            "no_seen_items": True,
            "no_duplicates": True,
            "new_parameter_selection": False,
        },
    )
    print(
        "DONE",
        source.name,
        len(result),
        "rows",
        round(time.monotonic() - start, 1),
        "seconds",
        flush=True,
    )
    return result


def combine_curves(reused: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    base = reused[reused.method.isin(("baseline", *REUSED_METHODS))].copy()
    new_baseline = added[added.method.eq("baseline")].set_index(["run_id", "top_k"])
    old_baseline = base[base.method.eq("baseline")].set_index(["run_id", "top_k"])
    if (
        set(new_baseline.index) != set(old_baseline.index)
        or new_baseline.index.has_duplicates
    ):
        raise ValueError("Added controls cover different final replicas")
    for metric in curves.old.RELATIVE:
        if not np.allclose(
            new_baseline.loc[old_baseline.index, metric],
            old_baseline[metric],
            rtol=1e-7,
            atol=1e-10,
        ):
            raise ValueError(f"Baseline metric regression: {metric}")
    return pd.concat([base, added[added.method.isin(ADDED_METHODS)]], ignore_index=True)


def load_curves(source: Path = SOURCE) -> pd.DataFrame:
    data = pd.read_csv(source, sep="\t")
    data = data[data.method.isin(("baseline", *METHODS))].copy()
    if data.run_id.nunique() != 45 or set(data.top_k) != {10, 20}:
        raise ValueError("Expected all 45 final runs and both cutoffs")
    if set(data.groupby(["dataset", "split", "model"]).groups) != set(
        curves.FIGURE_GROUPS
    ):
        raise ValueError("Expected nine final dataset/split/model groups")
    if data.duplicated(["run_id", "top_k", "method", "alpha"]).any():
        raise ValueError("Duplicate measured curve point")
    for _, group in data.groupby(["run_id", "top_k"]):
        baseline = group[group.method.eq("baseline")]
        if len(baseline) != 1:
            raise ValueError("Expected one baseline per run and cutoff")
        baseline = baseline.iloc[0]
        for method in METHODS:
            part = group[group.method.eq(method)]
            if set(part.alpha) != set(curves.ALPHAS):
                raise ValueError(f"Incomplete alpha grid: {method}")
        for absolute, relative in curves.old.RELATIVE.items():
            sign = -1 if relative.endswith("reduction_pct") else 1
            expected = sign * 100 * (group[absolute] / baseline[absolute] - 1)
            if not np.allclose(group[relative], expected, rtol=1e-7, atol=1e-7):
                raise ValueError(f"Incorrect baseline-relative metric: {relative}")
            if not np.allclose(
                group.loc[group.alpha.eq(0), absolute], baseline[absolute]
            ):
                raise ValueError("Zero alpha must reproduce the baseline")
    if not np.allclose(data.ndcg_binary_loss_pct, -data.ndcg_gain_pct):
        raise ValueError("Incorrect accuracy-loss sign")
    primary = data[data.method.isin((*REUSED_METHODS, "fold_uniform1", "fold_hard1"))]
    if not np.isfinite(primary.mean_relative_move).all():
        raise ValueError("Embedding controls must report their movement")
    if (primary.mean_relative_move > primary.alpha + 1e-6).any():
        raise ValueError("Step exceeds the specified relative radius")
    base = primary[primary.method.eq("residual")]
    if not np.allclose(base.mean_relative_move, base.alpha, rtol=2e-5, atol=1e-7):
        raise ValueError("Base residual step differs from alpha")
    curves.summarize(data)
    return data


def render_figures(data: pd.DataFrame) -> dict:
    targets = {}
    primary = data[data.top_k.eq(10) & data.method.isin(METHODS)]
    for (dataset, split, model), group in primary.groupby(
        ["dataset", "split", "model"], sort=True
    ):
        if set(group.seed) != curves.SEEDS or group.epochs.nunique() != 1:
            raise ValueError("Inconsistent seeds or epoch cap")
        target = curves.six.plot_group(
            group,
            dataset,
            split,
            int(group.epochs.iloc[0]),
            methods=METHODS,
            output_dir=OUT,
            suffix=f"{model}_robustness_tradeoffs",
            show_notes=False,
            title=f"{curves.DATASETS[dataset]} - {model.upper()} - robustness controls",
            subtitle=f"{curves.SPLITS[split]}; five training seeds; alpha sweep; binary nDCG@10",
            labels=LABELS,
            colors=COLORS,
            legend_columns=4,
            legend_order=(
                "residual",
                "robust",
                "fold_uniform1",
                "fold_hard1",
                "calibration_independent",
                "calibration_joint",
                "margin05",
            ),
        )
        targets[dataset, split, model] = REPORT_IMAGES / f"report-{target.name}"
    return targets


def report_lines() -> list[str]:
    metadata = json.loads((OUT / "figures.json").read_text())
    if metadata["source_sha256"] != curves.old.digest(SOURCE):
        raise ValueError("Stale robustness curves: regenerate the figures")
    lines = [
        HEADING.rstrip(),
        "The curves compare the residual with its confidence and margin variants and with the fold-in and calibration controls, as the strength varies.",
        "- **Base residual:** moves the user embedding from the mean of the candidates towards the mean of the history.",
        "- **Personal confidence:** keeps the direction but shortens the step when the signal is weak or unstable.",
        "- **Margin protection:** changes the step to limit the change of some pairs in the initial ranking.",
        "- **BPR fold-in:** an update of the user only, with train items and uniform or high-score negatives. It applies to LightGCN embeddings too, without retraining the model.",
        "- **Calibration:** corrects the scores towards the shares of the history; clusters and popularity are treated separately or in their combinations.",
        r"Same 45 checkpoints, full train history and $\alpha=0,0.01,0.025,0.05,0.1,0.2,0.4,0.8$; means over five seeds at top-10. In the embedding-based methods $\alpha$ bounds the step; in calibration it scales a score bonus. These curves do not impose equal movement: the comparison is read at equal nDCG loss.",
        "X axis: binary nDCG loss; left of zero accuracy improves. Y axis: beyond-accuracy benefit; higher is better. The red line at `5%` is only a reference.",
    ]
    for row in metadata["figures"]:
        title = f"{curves.DATASETS[row['dataset']]} - {curves.SPLITS[row['split']]}, {row['model'].upper()}, five seeds"
        lines += ["", f"**{title}.**", f"![[img/{Path(row['path']).name}]]"]
    return lines


def replace_report_section(text: str) -> str:
    prefix, rest = text.split(HEADING, 1)
    _, suffix = rest.split(FOLLOWING, 1)
    return prefix + "\n".join(report_lines()).rstrip() + FOLLOWING + suffix


def main(
    update_report: bool = False, skip_compute: bool = False, run: str | None = None
) -> None:
    if not skip_compute:
        torch.set_num_threads(2)
        paths = curves.replicas()
        if len(paths) != 45:
            raise ValueError("Expected all 45 frozen final replicas")
        if run:
            compute_additional(next(path for path in paths if path.name == run))
            return
        reused_hash = curves.old.digest(REUSED_SOURCE)
        added = pd.concat(
            [compute_additional(path) for path in paths], ignore_index=True
        )
        data = combine_curves(pd.read_csv(REUSED_SOURCE, sep="\t"), added)
        if curves.old.digest(REUSED_SOURCE) != reused_hash:
            raise ValueError("Existing curve results changed")
        data.to_csv(SOURCE, sep="\t", index=False)
    source_hash = curves.old.digest(SOURCE)
    data = load_curves()
    targets = render_figures(data)
    curves.summarize(data).to_csv(OUT / "grouped_curves.tsv", sep="\t", index=False)
    if curves.old.digest(SOURCE) != source_hash:
        raise ValueError("Measured source results changed during plotting")
    curves.old.save_json(
        OUT / "figures.json",
        {
            "source_sha256": source_hash,
            "methods": METHODS,
            "alphas": curves.ALPHAS,
            "runs": 45,
            "alpha_sweep": True,
            "equal_movement": False,
            "reused_source_sha256": curves.old.digest(REUSED_SOURCE),
            "reused_methods": REUSED_METHODS,
            "added_methods": ADDED_METHODS,
            "rankings_recomputed": True,
            "reused_rankings_recomputed": False,
            "new_parameter_selection": False,
            "figures": [
                {"dataset": key[0], "split": key[1], "model": key[2], "path": str(path)}
                for key, path in targets.items()
            ],
        },
    )
    if update_report:
        if report_enabled():
            REPORT.write_text(replace_report_section(REPORT.read_text()))
        else:
            print(f"Report {REPORT} not found: section not written.")
    print(
        f"Generated {len(targets)} seven-method alpha-sweep figures; existing results unchanged."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update-report",
        action="store_true",
        help="Replace only the robustness section, preserving all other text.",
    )
    parser.add_argument(
        "--skip-compute", action="store_true", help="Only replot the measured grids."
    )
    parser.add_argument(
        "--run",
        help="Compute the additional controls for one named replica, then exit.",
    )
    args = parser.parse_args()
    main(update_report=args.update_report, skip_compute=args.skip_compute, run=args.run)
