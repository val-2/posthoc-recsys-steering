#!/usr/bin/env python3
"""Descriptive test curves for five residual controls on MovieLens 1M temporal.

Reuse the original discovery transformations and six-method plotting. Compare
the full alpha grid, not just validation-selected points. Do not edit the report.
Protocol and limitations: posthoc_discovery/residual_variant_tradeoffs/README.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.plots import plot_posthoc_six_methods as six

discovery = six.discovery
OUT = discovery.OUT / "residual_variant_tradeoffs"
METHODS = (
    "profile_euclidean",
    "profile_metric",
    "profile_protected",
    "profile_tail",
    "moment_metric",
)
LABELS = {
    "profile_euclidean": "personal history-candidate residual",
    "profile_metric": "preconditioned residual",
    "profile_protected": "residual with local constraint",
    "profile_tail": "tail-only residual",
    "moment_metric": "moment calibration",
}
COLORS = {
    "profile_euclidean": "#7c3aed",
    "profile_metric": "#2563eb",
    "profile_protected": "#0f766e",
    "profile_tail": "#d97706",
    "moment_metric": "#c23b62",
}


def sources(directory: Path, reference_dir: Path | None = None) -> dict:
    reference_dir = reference_dir or directory
    names = (
        "manifest.json",
        "checkpoint.pt",
        "train.tsv",
        "validation.tsv",
        "test.tsv",
    )
    return {
        **{name: discovery.digest(directory / name) for name in names},
        **{
            f"reference/{name}": discovery.digest(reference_dir / name)
            for name in ("selected.json", "test_metrics.tsv")
        },
        "runner": discovery.digest(Path(__file__)),
        "transforms": discovery.digest(
            discovery.ROOT / "scripts/steering/run_posthoc_discovery.py"
        ),
        "metrics": discovery.digest(
            discovery.ROOT / "scripts/steering/run_covariance_aware_attenuation.py"
        ),
    }


def run_curve(
    directory: Path,
    skip_compute: bool,
    *,
    methods: tuple = METHODS,
    output_dir: Path = OUT,
    reference_dir: Path | None = None,
    expected_case: tuple = ("movielens_1m", "temporal", 100),
) -> pd.DataFrame:
    reference_dir = reference_dir or directory
    destination = output_dir / "runs" / directory.name
    source_hashes = sources(directory, reference_dir)
    if skip_compute:
        checks = json.loads((destination / "checks.json").read_text())
        if checks["source_sha256"] != source_hashes:
            raise ValueError("Cached curve has different sources")
        if checks["methods"] != list(methods):
            raise ValueError("Cached curve has different methods")
        return pd.read_csv(destination / "results.tsv", sep="\t")
    destination.mkdir(parents=True, exist_ok=True)
    manifest, _, train_seen = discovery.load_train(directory)
    if (
        manifest["dataset"],
        manifest["split"],
        manifest["epochs"],
    ) != expected_case or manifest["objective"] != "paired":
        raise ValueError("Expected the requested original paired checkpoint")
    selection = json.loads((reference_dir / "selected.json").read_text())
    if selection["checkpoint_sha256"] != source_hashes["checkpoint.pt"]:
        raise ValueError("Checkpoint changed after validation selection")
    state = torch.load(
        directory / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    users, items = state["users"].detach(), state["items"].detach()
    if (len(users), len(items)) != train_seen.shape:
        raise ValueError("Checkpoint and split dimensions disagree")
    counts = torch.from_numpy(np.asarray(train_seen.sum(0)).ravel())
    head, tail = discovery.original.compute_head_tail(counts, 0.8)
    logpop = counts.clamp_min(1).log()
    item_pop = (logpop - logpop.mean()) / logpop.std(unbiased=False).clamp_min(1e-8)
    history_size = np.asarray(train_seen.sum(1)).ravel()
    profile = torch.from_numpy(
        np.asarray(train_seen @ items.numpy()) / history_size[:, None]
    ).float()
    profile_pop = torch.from_numpy(
        np.asarray(train_seen @ item_pop.numpy()).ravel() / history_size
    ).float()
    validation = pd.read_csv(directory / "validation.tsv", sep="\t")
    seen = train_seen + sparse.csr_matrix(
        (
            np.ones(len(validation), dtype=np.float32),
            (validation.uidx, validation.iidx),
        ),
        shape=train_seen.shape,
    )
    target = pd.read_csv(directory / "test.tsv", sep="\t")
    if np.asarray(seen[target.uidx.to_numpy(), target.iidx.to_numpy()]).sum() != 0:
        raise ValueError("Test targets intersect observed mask")
    configs = {"baseline": {"method": "baseline", "alpha": 0.0}}
    configs.update(
        {
            f"{method}:{alpha:g}": {"method": method, "alpha": alpha}
            for method in methods
            for alpha in discovery.ALPHAS
        }
    )
    print("computing", directory.name, len(configs), "configurations", flush=True)
    with torch.no_grad():
        recommendations, constraint_error = discovery.recommend_configs(
            users, items, seen, profile, profile_pop, item_pop, head, tail, configs
        )
    for key, ranks in recommendations.items():
        if (
            ranks.shape != (len(users), 20)
            or ranks.sort(1).values.diff(dim=1).eq(0).any()
        ):
            raise ValueError(f"Invalid recommendation list: {key}")
        if (
            np.asarray(
                seen[np.repeat(np.arange(len(users)), 20), ranks.numpy().ravel()]
            ).sum()
            != 0
        ):
            raise ValueError(f"Observed item recommended: {key}")
    result = discovery.score_recommendations(
        recommendations, target, counts, head, tail, seen.shape, profile_pop, item_pop
    )
    result["method"] = result.config.map(lambda key: configs[key]["method"])
    result["alpha"] = result.config.map(lambda key: configs[key]["alpha"])
    result = result[result.top_k == 10].copy()
    baseline = result[result.method == "baseline"].iloc[0]
    zero = [dict(baseline, method=method, config=f"{method}:0") for method in methods]
    result = pd.concat(
        [result[result.method != "baseline"], pd.DataFrame(zero)], ignore_index=True
    )
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    result["run_id"] = directory.name
    for key in ("dataset", "split", "seed", "epochs"):
        result[key] = manifest[key]
    result["checkpoint_epoch"] = state["epoch"]
    metrics = [*discovery.RELATIVE, *discovery.RELATIVE.values()]
    # Reproduce every saved selected point and the complete historical residual.
    previous = pd.read_csv(reference_dir / "test_metrics.tsv", sep="\t")
    selected = previous[(previous.top_k == 10) & previous.method.isin(methods)]
    pairs = selected.merge(result, on=["method", "alpha"], suffixes=("_old", "_new"))
    if len(pairs) != len(selected):
        raise ValueError("A selected point is missing from the grid")
    historical = pd.read_csv(
        six.OUT / "runs" / directory.name / "results.tsv", sep="\t"
    )
    historical = historical[historical.method == "profile_euclidean"]
    residual_pairs = historical.merge(
        result, on=["method", "alpha"], suffixes=("_old", "_new")
    )
    if len(residual_pairs) != len(historical):
        raise ValueError("Historical residual curve is incomplete")
    maximum_error = 0.0
    for comparisons in (pairs, residual_pairs):
        for metric in metrics:
            before, after = comparisons[f"{metric}_old"], comparisons[f"{metric}_new"]
            maximum_error = max(maximum_error, float((before - after).abs().max()))
            if not np.allclose(before, after, atol=1e-10, rtol=1e-7):
                raise ValueError(f"Historical metric regression: {metric}")
    old_base = previous[(previous.top_k == 10) & (previous.method == "baseline")].iloc[
        0
    ]
    if not np.allclose(
        baseline[metrics].astype(float),
        old_base[metrics].astype(float),
        atol=1e-10,
        rtol=1e-7,
    ):
        raise ValueError("Historical baseline regression")
    if sources(directory, reference_dir) != source_hashes:
        raise ValueError("Source files changed during evaluation")
    result.to_csv(destination / "results.tsv", sep="\t", index=False)
    discovery.save_json(
        destination / "checks.json",
        {
            "source_sha256": source_hashes,
            "alphas": [0.0, *discovery.ALPHAS],
            "methods": methods,
            "no_seen_items": True,
            "no_duplicates": True,
            "baseline_matches_saved": True,
            "selected_points_checked": len(pairs),
            "historical_residual_points_checked": len(residual_pairs),
            "maximum_historical_metric_error": maximum_error,
            "maximum_local_constraint_error": constraint_error,
            "test_curves_are_descriptive": True,
            "sources_unchanged": True,
        },
    )
    print(
        "completed",
        directory.name,
        len(result),
        "points; regression error",
        maximum_error,
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-compute", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = pd.concat(
        [
            run_curve(
                discovery.OUT
                / f"movielens_1m_temporal_split20261006_seed{seed}_paired",
                args.skip_compute,
            )
            for seed in (42, 123)
        ],
        ignore_index=True,
    )
    data.to_csv(OUT / "all_results.tsv", sep="\t", index=False)
    summary = data.groupby(["method", "alpha"], as_index=False)[
        ["ndcg_binary_loss_pct", *discovery.RELATIVE.values()]
    ].mean()
    summary.to_csv(OUT / "mean_curve_points.tsv", sep="\t", index=False)
    six.LABELS.update(LABELS)
    six.COLORS.update(COLORS)
    path = six.plot_group(
        data,
        "movielens_1m",
        "temporal",
        100,
        methods=METHODS,
        output_dir=OUT,
        suffix="residual_variants",
        show_notes=False,
        copy_to_report=False,
    )
    print(path, flush=True)


if __name__ == "__main__":
    main()
