#!/usr/bin/env python3
"""Temperature-only residual curves on the 45 frozen publication checkpoints.

Reuse the scoring, masks and metrics of the current residual comparisons. Only
the weights of the same 200 baseline candidates change; see the output README.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap, to_hex

from scripts import script_path
from scripts.common.report_paths import REPORT, REPORT_IMAGES, report_enabled
from scripts.plots import plot_publication_variant_tradeoffs as curves

study, old = curves.study, curves.old
OUT = study.OUT / "temperature_tradeoffs"
TEMPERATURES = {
    "residual_t05": 0.5,
    "residual": 1.0,
    "residual_t15": 1.5,
    "residual_t2": 2.0,
    "residual_t25": 2.5,
    "residual_t3": 3.0,
    "residual_t4": 4.0,
    "residual_uniform": None,
}
METHODS = tuple(TEMPERATURES)
LABELS = {
    method: "uniform candidate weights"
    if value is None
    else f"temperature x{value:g}" + (" (original)" if value == 1.0 else "")
    for method, value in TEMPERATURES.items()
}
TEMPERATURE_CMAP = LinearSegmentedColormap.from_list(
    "residual_temperature", ["#f5d36a", "#f28c28", "#d62828", "#7f101b", "#101010"]
)
COLORS = {
    method: to_hex(TEMPERATURE_CMAP(position))
    for method, position in zip(METHODS, np.linspace(0.0, 1.0, len(METHODS)))
}
# Matplotlib fills legend columns first; interleave to show ascending rows.
LEGEND_ORDER = tuple(
    method for column in zip(METHODS[:4], METHODS[4:]) for method in column
)
HEADING = "### Sensitivity to the temperature\n"
FOLLOWING = "### Which approach to support\n"


def candidate_mean(
    scores: torch.Tensor, embeddings: torch.Tensor, multiplier: float | None
) -> torch.Tensor:
    """Floor the population score SD before scaling; None is the uniform limit."""
    if multiplier is None:
        return embeddings.mean(1)
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Temperature multiplier must be positive and finite")
    temperature = scores.std(1, unbiased=False).clamp_min(0.05) * multiplier
    weights = (scores / temperature[:, None]).softmax(1)
    return (weights[:, :, None] * embeddings).sum(1)


class TemperatureCase(study.Case):
    def make_context(self, phase, kappa=None):
        # Leave the original context untouched, including its exact t=1/2 paths.
        value = super().make_context(phase, kappa)
        additions = {
            m[9:]: []
            for m in METHODS
            if m not in ("residual", "residual_t05", "residual_t2")
        }
        with torch.no_grad():
            for start in range(0, self.shape[0], 256):
                end = min(start + 256, self.shape[0])
                scores = self.users[start:end] @ self.items.T
                ids = self.ctx["top"][start:end, :200]
                scores = scores.gather(1, ids)
                embeddings = self.items[ids]
                for key in additions:
                    additions[key].append(
                        candidate_mean(
                            scores, embeddings, TEMPERATURES[f"residual_{key}"]
                        )
                    )
        self.ctx["means"].update(
            {key: torch.cat(value) for key, value in additions.items()}
        )
        return value


def curve_configs() -> dict:
    configs = {"baseline": {"method": "baseline", "alpha": 0.0}}
    for method in METHODS:
        for alpha in curves.ALPHAS:
            configs[f"{method}:{alpha:g}"] = {
                "method": method,
                "alpha": alpha,
                "noop": alpha == 0.0,
            }
    return configs


def check_replay(ranks: dict, selection: dict, previous: Path) -> int:
    verified = 0
    with np.load(previous / "test_recommendations.npz", allow_pickle=False) as saved:
        if not np.array_equal(ranks["baseline"], saved["baseline"]):
            raise ValueError("Baseline ranking differs from the frozen run")
        for key, spec in selection["configs"].items():
            if spec["method"] not in ("residual", "residual_t2"):
                continue
            curve_key = (
                "baseline"
                if spec.get("noop", False)
                else f"{spec['method']}:{spec['alpha']:g}"
            )
            if not np.array_equal(ranks[curve_key], saved[key]):
                raise ValueError(f"Selected residual ranking regression: {key}")
            verified += 1
    if verified != 2:
        raise ValueError("Expected both original and double-temperature replays")
    for method in METHODS:
        if not np.array_equal(ranks[f"{method}:0"], ranks["baseline"]):
            raise ValueError("Zero intensity is not baseline")
    return verified


def check_previous_curves(result: pd.DataFrame, source: Path) -> float:
    previous = pd.read_csv(curves.OUT / "runs" / source.name / "results.tsv", sep="\t")
    columns = [
        *old.RELATIVE,
        *old.RELATIVE.values(),
        "tail_recall_micro",
        "mean_relative_move",
        "changed_items",
    ]
    keys = ["method", "alpha", "top_k"]
    maximum = 0.0
    for method in ("baseline", "residual", "residual_t2"):
        actual = result[result.method.eq(method)].sort_values(keys)
        expected = previous[previous.method.eq(method)].sort_values(keys)
        if actual[keys].to_dict("records") != expected[keys].to_dict("records"):
            raise ValueError("Previous residual grid differs")
        a, b = actual[columns].to_numpy(), expected[columns].to_numpy()
        if not np.allclose(a, b, rtol=1e-7, atol=1e-10, equal_nan=True):
            raise ValueError(f"Previous curve metric regression: {method}")
        maximum = max(maximum, float(np.nanmax(np.abs(a - b))))
    return maximum


def run_one(source: Path) -> pd.DataFrame:
    destination = OUT / "runs" / source.name
    destination.mkdir(parents=True, exist_ok=True)
    previous = study.OUT / "runs" / source.name
    selection = json.loads((previous / "selected.json").read_text())
    files = {
        f"source/{name}": source / name
        for name in (
            "manifest.json",
            "checkpoint.pt",
            "train.tsv",
            "validation.tsv",
            "test.tsv",
        )
    }
    files.update(
        {
            f"previous/{name}": previous / name
            for name in (
                "selected.json",
                "validation_metrics.tsv",
                "test_metrics.tsv",
                "test_recommendations.npz",
            )
        }
    )
    files["previous_curves"] = curves.OUT / "runs" / source.name / "results.tsv"
    sources = {key: old.digest(path) for key, path in files.items()}
    configs = curve_configs()
    identity = {
        "version": 1,
        "sources": sources,
        "configs": configs,
        "temperatures": TEMPERATURES,
        "code": {
            name: old.digest(script_path(name))
            for name in (
                Path(__file__).name,
                "run_publication_study.py",
                "run_posthoc_discovery.py",
                "run_covariance_aware_attenuation.py",
            )
        },
    }
    complete = destination / "complete.json"
    if complete.exists():
        if json.loads(complete.read_text())["identity"] != identity:
            raise ValueError("Cached temperature study uses different inputs or code")
        return pd.read_csv(destination / "results.tsv", sep="\t")
    if selection["checkpoint_sha256"] != sources["source/checkpoint.pt"]:
        raise ValueError("Checkpoint differs from final selection")
    if selection["validation_sha256"] != sources["previous/validation_metrics.tsv"]:
        raise ValueError("Frozen validation metrics changed")
    start = time.monotonic()
    case = TemperatureCase(source)
    case.make_context("test", selection["kappa"])
    with torch.no_grad():
        ranks, moves, times = study.recommend(
            case, configs, destination, "test", batch_size=256
        )
    replayed = check_replay(ranks, selection, previous)
    result, _ = study.evaluate_rankings(
        case, ranks, pd.read_csv(source / "test.tsv", sep="\t"), configs, moves, times
    )
    replay_error = check_previous_curves(result, source)
    for name in ("dataset", "split", "model", "seed", "epochs"):
        result[name] = case.manifest[name]
    result["checkpoint_epoch"] = case.state["epoch"]
    result["run_id"] = source.name
    result["temperature_multiplier"] = result.method.map(TEMPERATURES)
    result["uniform_weights"] = result.method.eq("residual_uniform")
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    for method in METHODS:
        for alpha in curves.ALPHAS:
            if alpha and not np.allclose(
                moves[f"{method}:{alpha:g}"], alpha, rtol=2e-5, atol=1e-7
            ):
                raise ValueError("Temperature changed the relative step length")
    if {key: old.digest(path) for key, path in files.items()} != sources:
        raise ValueError("Frozen inputs changed during computation")
    result.to_csv(destination / "results.tsv", sep="\t", index=False)
    old.save_json(
        complete,
        {
            "identity": identity,
            "seconds": time.monotonic() - start,
            "selected_methods_replayed": replayed,
            "previous_curve_max_error": replay_error,
            "sources_unchanged": True,
            "same_step_length": True,
            "same_candidates": True,
            "zero_is_baseline": True,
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


def render_figures(data: pd.DataFrame) -> dict:
    targets = {}
    primary = data[data.top_k.eq(10) & data.method.isin(METHODS)]
    groups = list(primary.groupby(["dataset", "split", "model"], sort=True))
    if {key for key, _ in groups} != set(curves.FIGURE_GROUPS):
        raise ValueError("Expected the same nine figure groups")
    for (dataset, split, model), group in groups:
        cap = int(group.epochs.iloc[0])
        target = curves.six.plot_group(
            group,
            dataset,
            split,
            cap,
            methods=METHODS,
            output_dir=OUT,
            suffix=f"{model}_temperature",
            show_notes=False,
            title=f"{curves.DATASETS[dataset]} - {model.upper()} - residual temperature",
            subtitle=f"{curves.SPLITS[split]}; five seeds; alpha sweep; yellow = low / red to black = high temperature",
            labels=LABELS,
            colors=COLORS,
            legend_columns=4,
            legend_order=LEGEND_ORDER,
        )
        targets[dataset, split, model] = REPORT_IMAGES / f"report-{target.name}"
    old.save_json(
        OUT / "figures.json",
        {
            "figures": [
                {"dataset": k[0], "split": k[1], "model": k[2], "path": str(v)}
                for k, v in targets.items()
            ],
            "runs": 45,
            "alphas": curves.ALPHAS,
            "temperatures": TEMPERATURES,
            "source_sha256": old.digest(OUT / "all_results.tsv"),
            "method_colors": COLORS,
            "legend_order": LEGEND_ORDER,
            "palette": "light yellow through red to black; uniform is the infinite-temperature limit",
        },
    )
    return targets


def report_lines() -> list[str]:
    if not (OUT / "figures.json").exists():
        return []
    index = json.loads((OUT / "figures.json").read_text())
    lines = [
        HEADING.rstrip(),
        "Does a higher temperature keep improving the residual, or is there a useful limit? "
        "Only the weighting of the same 200 candidates changes: multipliers "
        "`0.5/1/1.5/2/2.5/3/4` and uniform weights, i.e. the plain mean of the candidates.",
        "History, checkpoint and step length stay fixed. Each curve varies the strength "
        r"$\alpha$ on the same grid and uses the same five seeds as the previous figures; "
        "axes and metrics read the same way.",
    ]
    for row in index["figures"]:
        title = f"{curves.DATASETS[row['dataset']]} — {curves.SPLITS[row['split']]}, {row['model'].upper()}"
        lines += [
            "",
            f"**{title}, five seeds.**",
            f"![[img/{Path(row['path']).name}]]",
        ]
    findings = OUT / "findings.json"
    if findings.exists():
        lines += ["", *json.loads(findings.read_text())["report_paragraphs"]]
    return lines


def update_report() -> None:
    if not report_enabled():
        print(f"Report {REPORT} not found: section not written.")
        return
    path = REPORT
    text = path.read_text()
    before, after = text.split(FOLLOWING, 1)
    if HEADING in before:
        before = before.split(HEADING, 1)[0]
    section = "\n".join(report_lines()) + "\n"
    if path.read_text() != text:
        raise ValueError("Report changed before writing")
    path.write_text(before + section + FOLLOWING + after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Compute one final replica, then exit")
    parser.add_argument("--skip-compute", action="store_true")
    parser.add_argument("--update-report", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    paths = curves.replicas()
    if len(paths) != 45:
        raise ValueError("Expected all 45 frozen checkpoints")
    if args.run:
        run_one(next(p for p in paths if p.name == args.run))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.concat(
        [
            pd.read_csv(OUT / "runs" / p.name / "results.tsv", sep="\t")
            if args.skip_compute
            else run_one(p)
            for p in paths
        ],
        ignore_index=True,
    )
    data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
    curves.summarize(data).to_csv(OUT / "grouped_curves.tsv", sep="\t", index=False)
    render_figures(data)
    if args.update_report:
        update_report()
    print("COMPLETE", len(data), "metric rows; nine temperature PNGs", flush=True)


if __name__ == "__main__":
    main()
