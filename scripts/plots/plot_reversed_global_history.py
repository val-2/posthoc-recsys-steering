#!/usr/bin/env python3
"""Reverse only the global-history ablation for a side comparison outside the report.

Reuse discovery ranking/metrics and the saved five other curves. A negative
internal alpha on (mean history - candidates) gives the opposite direction;
the exported alpha is its positive magnitude. Never write to the report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from scripts.plots import plot_posthoc_direction_ablation as ablation

discovery = ablation.curves.discovery
ORIGINAL = "profile_global_history"
REVERSED = "candidate_minus_global_history"
OUT = ablation.OUT / "reversed_global_history"


def run_case(
    directory: Path,
    output_dir: Path,
    expected_case: tuple,
    old: pd.DataFrame | None = None,
) -> pd.DataFrame:
    protected = [
        ablation.OUT / "all_results.tsv",
        ablation.OUT
        / "figures/movielens_100k_temporal_max300_direction_ablation_seed42.png",
        directory / "manifest.json",
        directory / "checkpoint.pt",
        *[directory / name for name in ("train.tsv", "validation.tsv", "test.tsv")],
        directory / "ablation/selected.json",
        directory / "ablation/test_metrics.tsv",
        ablation.curves.six.OUT / "runs" / directory.name / "results.tsv",
    ]
    hashes = {
        str(path.relative_to(discovery.ROOT)): discovery.digest(path)
        for path in protected
    }
    manifest, _, train = discovery.load_train(directory)
    if (
        manifest["dataset"],
        manifest["split"],
        manifest["seed"],
        manifest["objective"],
        manifest["epochs"],
    ) != (*expected_case[:3], "paired", expected_case[3]):
        raise ValueError("Expected the unchanged original ablation checkpoint")
    state = torch.load(
        directory / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    users, items = state["users"].detach(), state["items"].detach()
    if train.shape != (len(users), len(items)):
        raise ValueError("Checkpoint/split mismatch")
    counts = torch.from_numpy(np.asarray(train.sum(0)).ravel())
    head, tail = discovery.original.compute_head_tail(counts, 0.8)
    logpop = counts.clamp_min(1).log()
    item_pop = (logpop - logpop.mean()) / logpop.std(unbiased=False).clamp_min(1e-8)
    sizes = np.asarray(train.sum(1)).ravel()
    profile = torch.from_numpy(
        np.asarray(train @ items.numpy()) / sizes[:, None]
    ).float()
    profile_pop = torch.from_numpy(
        np.asarray(train @ item_pop.numpy()).ravel() / sizes
    ).float()
    validation = pd.read_csv(directory / "validation.tsv", sep="\t")
    seen = train + sparse.csr_matrix(
        (
            np.ones(len(validation), dtype=np.float32),
            (validation.uidx, validation.iidx),
        ),
        shape=train.shape,
    )
    target = pd.read_csv(directory / "test.tsv", sep="\t")
    if np.asarray(seen[target.uidx.to_numpy(), target.iidx.to_numpy()]).sum() != 0:
        raise ValueError("Test target leakage into mask")
    configs = {"baseline": {"method": "baseline", "alpha": 0.0}}
    # Recompute the original gray curve as a regression check; invert only its
    # sign for the new curve, with candidate selection and temperature frozen.
    configs.update(
        {
            f"{label}:{alpha:g}": {"method": ORIGINAL, "alpha": sign * alpha}
            for label, sign in ((ORIGINAL, 1), (REVERSED, -1))
            for alpha in discovery.ALPHAS
        }
    )
    if old is None:
        configs.update(
            {
                f"{method}:{alpha:g}": {"method": method, "alpha": alpha}
                for method in ablation.METHODS
                if method != ORIGINAL
                for alpha in discovery.ALPHAS
            }
        )
    print("computing", directory.name, len(configs), "configurations", flush=True)
    with torch.no_grad():
        ranks, _ = discovery.recommend_configs(
            users, items, seen, profile, profile_pop, item_pop, head, tail, configs
        )
    for key, recs in ranks.items():
        if (
            recs.shape != (len(users), 20)
            or recs.sort(1).values.diff(dim=1).eq(0).any()
        ):
            raise ValueError(f"Invalid list: {key}")
        if (
            np.asarray(
                seen[np.repeat(np.arange(len(users)), 20), recs.numpy().ravel()]
            ).sum()
            != 0
        ):
            raise ValueError(f"Observed item recommended: {key}")
    result = discovery.score_recommendations(
        ranks, target, counts, head, tail, seen.shape, profile_pop, item_pop
    )
    result = result[result.top_k == 10].copy()
    result["method"] = result.config.str.split(":").str[0]
    result["alpha"] = result.config.map(lambda key: abs(configs[key]["alpha"]))
    baseline = result[result.method == "baseline"].iloc[0]
    output_methods = (
        (ORIGINAL, REVERSED) if old is not None else (*ablation.METHODS, REVERSED)
    )
    zeros = [
        dict(baseline, method=method, config=f"{method}:0") for method in output_methods
    ]
    result = pd.concat(
        [result[result.method != "baseline"], pd.DataFrame(zeros)], ignore_index=True
    )
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    result["run_id"] = directory.name
    for key in ("dataset", "split", "seed", "epochs"):
        result[key] = manifest[key]
    result["checkpoint_epoch"] = state["epoch"]
    if old is not None:
        expected = old[old.method == ORIGINAL]
    else:
        saved = pd.read_csv(directory / "ablation/test_metrics.tsv", sep="\t")
        historical = pd.read_csv(
            ablation.curves.six.OUT / "runs" / directory.name / "results.tsv", sep="\t"
        )
        expected = pd.concat(
            [
                saved[(saved.top_k == 10) & saved.method.isin(ablation.METHODS)],
                historical[historical.method == "profile_euclidean"],
            ],
            ignore_index=True,
        )
        saved_base = saved[(saved.top_k == 10) & (saved.method == "baseline")].iloc[0]
        metrics = [*discovery.RELATIVE, *discovery.RELATIVE.values()]
        if not np.allclose(
            baseline[metrics].astype(float),
            saved_base[metrics].astype(float),
            atol=1e-10,
            rtol=1e-7,
        ):
            raise ValueError("Historical baseline regression")
    reference = expected.merge(
        result,
        on=["method", "alpha"],
        suffixes=("_old", "_new"),
        validate="many_to_one",
    )
    if len(reference) != len(expected) or reference.empty:
        raise ValueError("Missing historical point")
    errors = []
    for metric in (*discovery.RELATIVE, *discovery.RELATIVE.values()):
        before, after = reference[f"{metric}_old"], reference[f"{metric}_new"]
        if not np.allclose(before, after, atol=1e-10, rtol=1e-7):
            raise ValueError(f"Original curve regression: {metric}")
        errors.append(float((before - after).abs().max()))
    data = (
        pd.concat(
            [old[old.method != ORIGINAL], result[result.method == REVERSED]],
            ignore_index=True,
        )
        if old is not None
        else result[result.method != ORIGINAL].copy()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result[result.method.isin((ORIGINAL, REVERSED))].to_csv(
        output_dir / "gray_direction_comparison.tsv", sep="\t", index=False
    )
    data.to_csv(output_dir / "all_results.tsv", sep="\t", index=False)
    if any(
        discovery.digest(path) != hashes[str(path.relative_to(discovery.ROOT))]
        for path in protected
    ):
        raise ValueError("Original experiment changed")
    discovery.save_json(
        output_dir / "checks.json",
        {
            "source_sha256": hashes,
            "script_sha256": discovery.digest(Path(__file__)),
            "transform_sha256": discovery.digest(
                discovery.ROOT / "scripts/steering/run_posthoc_discovery.py"
            ),
            "historical_points_checked": len(reference),
            "maximum_original_metric_error": max(errors),
            "no_seen_items": True,
            "no_duplicates": True,
            "original_sources_unchanged": True,
            "other_five_curves_reused": old is not None,
            "checkpoint_epoch": state["epoch"],
            "methods": output_methods,
            "positive_alpha_grid": [0.0, *discovery.ALPHAS],
            "test_is_descriptive": True,
        },
    )
    print("completed", directory.name, "historical error", max(errors), flush=True)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--additional-temporal",
        action="store_true",
        help="Plot ML1M temporal seeds42/123 and Amazon temporal seed42, without report edits",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.additional_temporal:
        output_dir = OUT / "additional_temporal"
        cases = (
            ("movielens_1m", 42),
            ("movielens_1m", 123),
            ("amazon_video_games_2014_5core", 42),
        )
        data = pd.concat(
            [
                run_case(
                    discovery.OUT
                    / f"{dataset}_temporal_split20261006_seed{seed}_paired",
                    output_dir / "runs" / f"{dataset}_seed{seed}",
                    (dataset, "temporal", seed, 100),
                )
                for dataset, seed in cases
            ],
            ignore_index=True,
        )
        epochs = 100
    else:
        output_dir = OUT
        data = run_case(
            discovery.OUT / ablation.RUN,
            output_dir,
            ("movielens_100k", "temporal", 42, 300),
            pd.read_csv(ablation.OUT / "all_results.tsv", sep="\t"),
        )
        epochs = 300
    data.to_csv(output_dir / "all_results.tsv", sep="\t", index=False)
    summary = data.groupby(["dataset", "method", "alpha"], as_index=False)[
        ["ndcg_binary_loss_pct", *discovery.RELATIVE.values()]
    ].mean()
    summary.to_csv(output_dir / "mean_curve_points.tsv", sep="\t", index=False)
    methods = tuple(
        REVERSED if method == ORIGINAL else method for method in ablation.METHODS
    )
    ablation.curves.six.LABELS.update(
        {**ablation.LABELS, REVERSED: "candidates - mean user history"}
    )
    ablation.curves.six.COLORS.update(
        {**ablation.COLORS, REVERSED: ablation.COLORS[ORIGINAL]}
    )
    for dataset in data.dataset.unique():
        display = {
            "movielens_100k": "MovieLens 100K",
            "movielens_1m": "MovieLens 1M",
            "amazon_video_games_2014_5core": "Amazon Video Games 2014 5-core",
        }[dataset]
        figure = ablation.curves.six.plot_group(
            data,
            dataset,
            "temporal",
            epochs,
            methods=methods,
            output_dir=output_dir,
            suffix="reversed_global_history",
            show_notes=False,
            copy_to_report=False,
            title=f"{display} - ablation with reversed global-history direction",
        )
        print(
            summary[
                (summary.dataset == dataset) & (summary.method == REVERSED)
            ].to_string(index=False)
        )
        print(figure, flush=True)


if __name__ == "__main__":
    main()
