#!/usr/bin/env python3
"""Diagnose where exposure moves on frozen BPR runs, not a new steering method.

Reuse existing transformations, full-catalog ranking, sparse metrics and plotting
styles. Calibrate real configurations near 5% binary nDCG loss separately per
seed and cutoff; targets not observed on the tested grid remain unmatched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.steering import run_covariance_aware_attenuation as attenuation
import matplotlib.pyplot as plt
from scripts.common.thesis_recsys_common import cleanup_files
from scripts.analysis.analyze_train_exposure_alignment import refresh_train_alignment

ROOT = attenuation.ROOT
OUT = ROOT / "experiments/steering/popularity_decile_exposure"
USER_OUT = ROOT / "experiments/steering/user_profile_exposure"
USER_GROUPS = {
    "niche": "Niche users",
    "intermediate": "Intermediate users",
    "mainstream": "Mainstream users",
}
RUNS = [
    run for run in attenuation.RANDOM_HOLDOUT_RUNS if run["dataset"] == "movielens_1m"
] + [attenuation.AMAZON_RUN]
USER_RUNS = (attenuation.TEMPORAL_RUN, attenuation.AMAZON_RUN)
TARGET = 5.0
TOLERANCE = 0.02  # Percentage points, not a relative percentage of the target.
RANGE_CHECK_FILENAME = "amazon_parameter_range_check.tsv"
ADDITIVE_CHECK_GRID = tuple(round(i * 0.25, 2) for i in range(129)) + (
    40.0,
    48.0,
    64.0,
    96.0,
    128.0,
    256.0,
    512.0,
    1024.0,
    4096.0,
    16384.0,
    1_000_000.0,
)
ATTENUATION_CHECK_GRID = tuple(round(i * 0.01, 2) for i in range(101))
METHOD_LABELS = attenuation.LABELS | attenuation.NORMALIZED_OVERLAY_LABELS
METHOD_COLORS = attenuation.COLORS | attenuation.NORMALIZED_OVERLAY_COLORS
METHOD_ORDER = tuple(
    method for method in attenuation.TOPK_METHOD_ORDER if method != "additive_raw"
)


def popularity_deciles(counts: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Equal-size catalog bins, most popular first; item index breaks ties."""
    if counts.ndim != 1 or len(counts) < 10 or np.any(counts <= 0):
        raise ValueError("Need at least ten train-observed items")
    order = np.lexsort((np.arange(len(counts)), -counts))
    assignments = np.empty(len(counts), dtype=np.int64)
    rows = []
    for decile, ids in enumerate(np.array_split(order, 10), start=1):
        assignments[ids] = decile
        rows.append(
            {
                "decile": decile,
                "n_items": len(ids),
                "min_train_interactions": int(counts[ids].min()),
                "max_train_interactions": int(counts[ids].max()),
            }
        )
    return assignments, pd.DataFrame(rows)


def exposure(recs: np.ndarray, assignments: np.ndarray) -> np.ndarray:
    return np.bincount(assignments[recs].ravel(), minlength=11)[1:11]


def head_tail_boundary(definitions: pd.DataFrame) -> tuple[float, str]:
    """Mark the mixed decile, or the gap when groups align with decile edges."""
    tail_deciles = definitions[definitions.n_long_tail_items.gt(0)].sort_values(
        "decile"
    )
    if tail_deciles.empty:
        raise ValueError("No long-tail items in the saved decile definitions")
    first = tail_deciles.iloc[0]
    decile = int(first.decile)
    if first.n_long_tail_items < first.n_items:
        return float(decile), f"SH/LT boundary\n(mixed decile {decile})"
    return decile - 0.5, "Short-head / Long-tail"


def calibrate(
    grid: pd.DataFrame,
    evaluate,
    target: float = TARGET,
    tolerance: float = TOLERANCE,
    max_steps: int = 16,
) -> dict[str, object]:
    """Refine the first rising crossing; never interpolate exposure counts."""
    grid = grid.sort_values("parameter_value")
    values = grid.parameter_value.to_numpy()
    losses = grid.ndcg_binary_loss_pct.to_numpy()
    crossing = next(
        (j for j in range(1, len(grid)) if losses[j - 1] <= target <= losses[j]), None
    )
    if crossing is None:
        parameter = float(values[-1])
        loss = float(evaluate(parameter))
        return {
            "parameter_value": parameter,
            "actual_loss_pct": loss,
            "status": "unmatched_endpoint",
            "target_gap_pp": abs(loss - target),
        }
    lo, hi = float(values[crossing - 1]), float(values[crossing])
    flo, fhi = float(evaluate(lo)), float(evaluate(hi))
    if not flo <= target <= fhi:
        raise AssertionError("Recomputed endpoints no longer bracket the target")
    best = min(((lo, flo), (hi, fhi)), key=lambda pair: abs(pair[1] - target))
    for _ in range(max_steps):
        if abs(best[1] - target) <= tolerance:
            break
        fraction = np.clip((target - flo) / (fhi - flo), 0.1, 0.9) if fhi > flo else 0.5
        parameter = lo + float(fraction) * (hi - lo)
        loss = float(evaluate(parameter))
        best = min((best, (parameter, loss)), key=lambda pair: abs(pair[1] - target))
        if loss <= target:
            lo, flo = parameter, loss
        else:
            hi, fhi = parameter, loss
    gap = abs(best[1] - target)
    return {
        "parameter_value": best[0],
        "actual_loss_pct": best[1],
        "target_gap_pp": gap,
        "status": "matched" if gap <= tolerance else "outside_tolerance",
    }


class FrozenRun:
    def __init__(self, run: dict[str, object]):
        self.run = run
        directory = attenuation.TOPK_OUT_DIR / "runs" / str(run["run_id"])
        self.metadata = json.loads((directory / "metadata.json").read_text())
        self.source = pd.read_csv(directory / "results.tsv", sep="\t")
        self.train, test, raw_users, raw_items = attenuation.steering.load_split(
            Path(self.metadata["train_split"]), Path(self.metadata["test_split"])
        )
        state = torch.load(
            self.metadata["checkpoint"], map_location="cpu", weights_only=False
        )["state_dict"]
        self.users = state["user_embedding.weight"].float()
        self.items = state["item_embedding.weight"][:-1].float()
        if (len(self.users), len(self.items)) != (len(raw_users), len(raw_items)):
            raise ValueError("Checkpoint/split mismatch")
        self.counts = torch.bincount(
            torch.as_tensor(self.train.iidx.to_numpy().copy()),
            minlength=len(self.items),
        ).float()
        self.head, self.tail = attenuation.steering.compute_head_tail(
            self.counts, attenuation.steering.POP_RATIO
        )
        self.axis = attenuation.popularity_axis(self.items, self.head, self.tail)
        geom = attenuation.geometry(self.items, self.counts, self.axis.double())
        u, b, x, c, w = (
            self.users.double(),
            self.axis.double(),
            geom["x"],
            geom["c"],
            geom["w"],
        )
        pc = u @ c
        self.specs = {
            "axis_original": (u @ b, x @ b, b),
            "axis_matched": (pc / geom["bc"], x @ b, b),
            "covariance_aware": (pc / geom["d"], x @ w, w),
        }
        self.contexts = {
            k: attenuation.sparse_eval_context(
                test, len(self.users), len(self.items), k
            )
            for k in (10, 20)
        }
        self.valid = self.contexts[20]["valid"]
        self.seen = attenuation.sparse.csr_matrix(
            (np.ones(len(self.train)), (self.train.uidx, self.train.iidx)),
            shape=(len(self.users), len(self.items)),
        )[self.valid]
        self.weights = torch.zeros(len(self.items), 1)
        self.weights[self.tail] = 1
        self.cache: dict[
            tuple[str, float], tuple[torch.Tensor, dict[int, dict[str, float]]]
        ] = {}
        self.trace = []
        _, self.baselines = self.evaluate("axis_original", 0.0)
        for k in (10, 20):
            cached = self.source[
                (self.source.method == "axis_original")
                & (self.source.parameter_value == 0)
                & (self.source.top_k == k)
            ].iloc[0]
            for metric, value in self.baselines[k].items():
                if not np.isclose(value, cached[metric], rtol=1e-5, atol=1e-4):
                    raise AssertionError(f"Historical baseline mismatch: {metric}")

    def evaluate(self, method: str, parameter: float):
        key = method, parameter
        if key in self.cache:
            return self.cache[key]
        random = self.run["split"] == "random_holdout"
        batch = len(self.users) if random else 256
        if method in self.specs:
            recs = attenuation.batched_topk(
                self.users,
                self.items,
                self.train,
                self.valid,
                {method: self.specs[method]},
                batch_size=batch,
                top_k=20,
                strengths=(parameter,),
            )[key]
        elif method in {"axis_attenuation_norm_preserve", "additive_normalized"}:
            if method == "additive_normalized" and np.isposinf(parameter):
                # Positive-alpha limit: tail directions approach b; norms stay fixed.
                transformed = self.items.clone()
                transformed[self.tail] = (
                    self.items[self.tail].norm(dim=1, keepdim=True) * self.axis
                )
            else:
                transformed = (
                    attenuation.attenuate_axis(
                        self.items, self.axis, parameter, preserve_norm=True
                    )
                    if method == "axis_attenuation_norm_preserve"
                    else attenuation.steering.apply_additive_transform(
                        self.items,
                        parameter,
                        self.weights,
                        self.axis,
                        "tail_only_additive_norm_preserve",
                    )
                )
            if not torch.allclose(
                transformed.norm(dim=1), self.items.norm(dim=1), rtol=1e-5, atol=1e-6
            ):
                raise AssertionError("Norm preservation failed")
            recs = attenuation.batched_transformed_topk(
                self.users,
                self.items,
                self.train,
                self.valid,
                {key: transformed},
                batch_size=batch,
                top_k=20,
            )[key]
        else:
            raise ValueError(
                f"Method outside the current exposure comparison: {method}"
            )
        rec_array = recs.numpy()
        if self.seen[np.arange(len(recs))[:, None].copy(), rec_array.copy()].sum() != 0:
            raise AssertionError("Train item in ranking")
        if np.any(np.diff(np.sort(rec_array, axis=1), axis=1) == 0):
            raise AssertionError("Duplicate item in ranking")
        metrics = {
            k: attenuation.corrected_metrics_sparse(
                recs[:, :k],
                self.contexts[k],
                self.counts,
                self.head,
                self.tail,
                len(self.users),
                len(self.items),
            )
            for k in (10, 20)
        }
        self.cache[key] = recs, metrics
        for k in (10, 20):
            self.trace.append(
                {
                    "method": method,
                    "parameter_value": parameter,
                    "top_k": k,
                    **metrics[k],
                }
            )
        return self.cache[key]

    def loss(self, method: str, parameter: float, k: int) -> float:
        _, metrics = self.evaluate(method, parameter)
        return 100 * (1 - metrics[k]["nDCG_binary"] / self.baselines[k]["nDCG_binary"])


def verify_amazon_range(out: Path) -> None:
    """Check finite positive grids and the additive limit; not a global proof."""
    frozen = FrozenRun(attenuation.AMAZON_RUN)
    rows = []
    for method, grid in (
        ("additive_normalized", ADDITIVE_CHECK_GRID),
        ("axis_attenuation_norm_preserve", ATTENUATION_CHECK_GRID),
    ):
        historical = frozen.source[frozen.source.method.eq(method)]
        for parameter in grid:
            cached = historical[historical.parameter_value.eq(parameter)]
            if cached.empty:
                _, metrics = frozen.evaluate(method, parameter)
                computed = [{"top_k": k, **metrics[k]} for k in (10, 20)]
            else:
                computed = cached.to_dict("records")
            for record in computed:
                k = int(record["top_k"])
                row = {
                    **record,
                    "method": method,
                    "parameter_value": parameter,
                    "evaluation_kind": "finite_grid",
                    "source": "new" if cached.empty else "historical",
                }
                attenuation.ablation.add_relative_metrics(row, frozen.baselines[k])
                row["ndcg_binary_loss_pct"] = 100 * (
                    1 - record["nDCG_binary"] / frozen.baselines[k]["nDCG_binary"]
                )
                rows.append(row)
            print(f"  range check {method}: {parameter:g}", flush=True)
    _, metrics = frozen.evaluate("additive_normalized", float("inf"))
    for k, record in metrics.items():
        row = {
            **record,
            "method": "additive_normalized",
            "parameter_value": float("inf"),
            "top_k": k,
            "evaluation_kind": "positive_limit",
            "source": "new",
        }
        attenuation.ablation.add_relative_metrics(row, frozen.baselines[k])
        row["ndcg_binary_loss_pct"] = 100 * (
            1 - record["nDCG_binary"] / frozen.baselines[k]["nDCG_binary"]
        )
        rows.append(row)
    frame = pd.DataFrame(rows)
    for field, value in (
        ("dataset", attenuation.AMAZON_RUN["dataset"]),
        ("run_id", attenuation.AMAZON_RUN["run_id"]),
        ("seed", attenuation.AMAZON_RUN["seed"]),
        ("test_splitting_strategy", attenuation.AMAZON_RUN["split"]),
        ("test_splitting_ratio", attenuation.AMAZON_RUN["ratio"]),
    ):
        frame[field] = value
    frame["parameter_name"] = np.where(
        frame.method.eq("additive_normalized"), "alpha", "lambda"
    )
    frame.to_csv(out / RANGE_CHECK_FILENAME, sep="\t", index=False)
    summary = []
    for (method, k), group in frame[frame.evaluation_kind.eq("finite_grid")].groupby(
        ["method", "top_k"]
    ):
        peak = group.loc[group.ndcg_binary_loss_pct.idxmax()]
        summary.append(
            {
                "method": method,
                "top_k": int(k),
                "n_parameters": len(group),
                "parameter_min": float(group.parameter_value.min()),
                "parameter_max": float(group.parameter_value.max()),
                "max_binary_loss_pct": float(peak.ndcg_binary_loss_pct),
                "parameter_at_max_loss": float(peak.parameter_value),
            }
        )
    metadata = {
        "run_id": attenuation.AMAZON_RUN["run_id"],
        "summary": summary,
        "additive_positive_limit": frame[frame.evaluation_kind.eq("positive_limit")][
            ["top_k", "ndcg_binary_loss_pct"]
        ].to_dict("records"),
        "interpretation": "No claim about every real parameter between samples; finite grids and a limiting configuration.",
        "attenuation_domain": "lambda in [0,1]; values above 1 reverse the centered coordinate, not compression",
    }
    (out / "amazon_parameter_range_check.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata, indent=2), flush=True)


def run_one(run: dict[str, object], out: Path) -> None:
    print(f"[{run['run_id']}] loading frozen run", flush=True)
    frozen = FrozenRun(run)
    recs_baseline = frozen.cache[("axis_original", 0.0)][0].numpy()
    assignments, definitions = popularity_deciles(frozen.counts.numpy())
    tail_mask = np.zeros(len(assignments), dtype=bool)
    tail_mask[frozen.tail.numpy()] = True
    definitions["n_long_tail_items"] = [
        int(tail_mask[assignments == d].sum()) for d in range(1, 11)
    ]
    top_head, _ = attenuation.steering.compute_head_tail(frozen.counts, 0.2)
    bands = np.full(len(assignments), 2, dtype=np.int64)
    bands[frozen.head.numpy()] = 1
    bands[top_head.numpy()] = 0
    directory = out / "runs" / str(run["run_id"])
    directory.mkdir(parents=True, exist_ok=True)
    definitions.to_csv(directory / "decile_definitions.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "item_index": np.arange(len(assignments)),
            "decile": assignments,
            "train_interactions": frozen.counts.numpy(),
            "long_tail": tail_mask,
            "cumulative_band": bands,
        }
    ).to_csv(directory / "item_groups.tsv", sep="\t", index=False)
    selected, decile_rows, band_rows = [], [], []
    saved_rankings = {
        "valid_user_indices": frozen.valid,
        "baseline_top20": recs_baseline,
    }
    for method in METHOD_ORDER:
        data = frozen.source[frozen.source.method == method]
        if data.empty:
            continue
        for k in (20, 10):
            grid = data[data.top_k == k]
            choice = calibrate(
                grid, lambda parameter: frozen.loss(method, parameter, k)
            )
            parameter = float(choice["parameter_value"])
            recs, metrics = frozen.evaluate(method, parameter)
            actual = recs.numpy()[:, :k]
            baseline = recs_baseline[:, :k]
            prefix = {
                "dataset": run["dataset"],
                "run_id": run["run_id"],
                "seed": run["seed"],
                "test_splitting_strategy": run["split"],
                "test_splitting_ratio": run["ratio"],
                "method": method,
                "top_k": k,
                **choice,
            }
            row = {
                **prefix,
                "parameter_name": "alpha"
                if method.startswith("additive")
                else "lambda",
                **metrics[k],
            }
            attenuation.ablation.add_relative_metrics(row, frozen.baselines[k])
            selected.append(row)
            saved_rankings[f"{method}_target_top{k}"] = recs.numpy()
            totals, base_totals = (
                exposure(actual, assignments),
                exposure(baseline, assignments),
            )
            if totals.sum() != actual.size or base_totals.sum() != baseline.size:
                raise AssertionError("Exposure conservation failed")
            for d in range(1, 11):
                before, after = (
                    100 * base_totals[d - 1] / actual.size,
                    100 * totals[d - 1] / actual.size,
                )
                decile_rows.append(
                    {
                        **prefix,
                        "decile": d,
                        "baseline_positions": int(base_totals[d - 1]),
                        "steered_positions": int(totals[d - 1]),
                        "baseline_share_pct": before,
                        "steered_share_pct": after,
                        "delta_share_pp": after - before,
                    }
                )
            for band, label in enumerate(
                ("top_20pct_mass", "remaining_short_head", "long_tail")
            ):
                before = int(np.count_nonzero(bands[baseline] == band))
                after = int(np.count_nonzero(bands[actual] == band))
                band_rows.append(
                    {
                        **prefix,
                        "band": label,
                        "baseline_positions": before,
                        "steered_positions": after,
                        "baseline_share_pct": 100 * before / actual.size,
                        "steered_share_pct": 100 * after / actual.size,
                        "delta_share_pp": 100 * (after - before) / actual.size,
                    }
                )
            print(
                f"  {method}, top-{k}: parameter={parameter:.6f}, loss={choice['actual_loss_pct']:.4f}% ({choice['status']})",
                flush=True,
            )
    pd.DataFrame(selected).to_csv(
        directory / "selected_configurations.tsv", sep="\t", index=False
    )
    pd.DataFrame(decile_rows).to_csv(
        directory / "decile_exposure.tsv", sep="\t", index=False
    )
    pd.DataFrame(band_rows).to_csv(
        directory / "band_exposure.tsv", sep="\t", index=False
    )
    pd.DataFrame(frozen.trace).to_csv(
        directory / "calibration_evaluations.tsv", sep="\t", index=False
    )
    np.savez_compressed(directory / "rankings.npz", **saved_rankings)
    metadata = {
        **frozen.metadata,
        "purpose": __doc__,
        "target_binary_ndcg_loss_pct": TARGET,
        "tolerance_percentage_points": TOLERANCE,
        "decile_definition": "10 equal-size item groups, descending train count; ties by item index",
        "selection": "Real evaluated rankings, first rising grid crossing refined; no exposure interpolation",
        "methods": list(METHOD_ORDER),
        "parameter_range_verification": RANGE_CHECK_FILENAME
        if run == attenuation.AMAZON_RUN
        else None,
        "unmatched_controls": "Largest parameter in original grid; extended Amazon range check saved separately",
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def plot_exposure(
    group: pd.DataFrame,
    selections: pd.DataFrame,
    figures: Path,
    definitions: pd.DataFrame,
) -> Path | None:
    group = group[group.status.eq("matched") & group.method.isin(METHOD_ORDER)]
    if group.empty:
        return None
    boundary, boundary_label = head_tail_boundary(definitions)
    methods = [method for method in METHOD_ORDER if method in set(group.method)]
    by_user = "user_group" in group.columns
    rows = (
        [(method, cohort) for method in methods for cohort in ("niche", "mainstream")]
        if by_user
        else [(method, None) for method in methods]
    )
    fig, axes = plt.subplots(
        len(rows),
        2,
        figsize=(15, 3.4 * len(rows) + 1.4),
        squeeze=False,
        sharex=True,
        sharey="row",
    )
    for pair, (method, cohort) in zip(axes, rows):
        for ax, k in zip(pair, (20, 10)):
            data = group[(group.method == method) & (group.top_k == k)]
            if by_user:
                data = data[data.user_group.eq(cohort)]
            data = data.sort_values("decile")
            if data.empty:
                ax.set_visible(False)
                continue
            x = data.decile.to_numpy()
            ax.bar(
                x - 0.27,
                data.train_share_pct_mean,
                color="#16a34a",
                width=0.27,
                label="Observed train history",
            )
            ax.bar(
                x,
                data.baseline_share_pct_mean,
                color="#94a3b8",
                width=0.27,
                label="BPR without steering",
                yerr=data.baseline_share_pct_std.fillna(0)
                if data.n_seeds.max() > 1
                else None,
                capsize=2,
            )
            ax.bar(
                x + 0.27,
                data.steered_share_pct_mean,
                color=METHOD_COLORS[method],
                width=0.27,
                label="After steering",
                yerr=data.steered_share_pct_std.fillna(0)
                if data.n_seeds.max() > 1
                else None,
                capsize=2,
            )
            values = selections[
                (selections.method == method)
                & (selections.top_k == k)
                & selections.status.isin(data.status.unique())
            ]
            pmin, pmax = values.parameter_value.min(), values.parameter_value.max()
            parameter = (
                f"{pmin:.3f}" if np.isclose(pmin, pmax) else f"{pmin:.3f} to {pmax:.3f}"
            )
            symbol = "α" if method.startswith("additive") else "λ"
            losses = values.actual_loss_pct
            loss = (
                f"{losses.mean():.3f}%"
                if len(losses) == 1
                else f"{losses.min():.3f}% to {losses.max():.3f}%"
            )
            seed_info = (
                f"; seed {int(values.seed.iloc[0])}"
                if len(values) == 1
                else f"; {len(values)} seeds"
            )
            if by_user:
                loss = f"{data.group_ndcg_loss_pct_mean.iloc[0]:.3f}%"
                group_name = USER_GROUPS[cohort]
                ax.set_title(
                    f"{METHOD_LABELS[method]} - {group_name} (n={int(data.n_users_mean.iloc[0])})"
                    f"\nTop-{k}: {symbol}={parameter}; group nDCG loss={loss}",
                    fontsize=10,
                )
            else:
                ax.set_title(
                    f"{METHOD_LABELS[method]}\nTop-{k}: {symbol}={parameter}; nDCG loss={loss}{seed_info}",
                    fontsize=10,
                )
            ax.set_xticks(np.arange(1, 11))
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_xlabel("Popularity decile: 1 = most popular, 10 = least popular")
            ax.axvline(
                boundary, color="#dc2626", linestyle="--", linewidth=1.5, zorder=4
            )
            ax.text(
                boundary + 0.12,
                0.97,
                boundary_label,
                transform=ax.get_xaxis_transform(),
                va="top",
                color="#dc2626",
                fontsize=9,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                    "pad": 2,
                },
            )
            attenuation.configure(ax)
        pair[0].set_ylabel("Share (%)")
        pair[0].set_ylim(bottom=0)
    if by_user:
        # All four panels of a method need the same scale to compare cohorts.
        for start in range(0, len(rows), 2):
            panels = axes[start : start + 2].ravel()
            upper = max(ax.get_ylim()[1] for ax in panels)
            for ax in panels:
                ax.set_ylim(0, upper)
    dataset, split = group.dataset.iloc[0], group.test_splitting_strategy.iloc[0]
    display = (
        "Amazon Video Games 2014 5-core"
        if dataset == attenuation.AMAZON_RUN["dataset"]
        else dataset
    )
    title = (
        "exposure for niche and mainstream users"
        if by_user
        else "exposure by popularity"
    )
    # Reserve header space in inches so short figures do not overlap text.
    height = fig.get_figheight()
    fig.suptitle(
        f"{display} - {title}", fontsize=17, fontweight="bold", y=1 - 0.16 / height
    )
    seeds = (
        "seed counts in panels; std only with 2 seeds"
        if group.n_seeds.max() == 2
        else "single seed"
    )
    subtitle = (
        f"{split}, ratio=0.1; {seeds}. Global binary nDCG loss near 5%; group losses in panels."
        if by_user
        else f"{split}, ratio=0.1; {seeds}. Binary nDCG loss near 5%."
    )
    fig.text(
        0.5, 1 - 0.55 / height, subtitle, ha="center", color="#64748b", fontsize=10
    )
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Patch(color="#16a34a", label="Observed train history"),
            Patch(color="#94a3b8", label="BPR without steering"),
            Patch(color="#334155", label="After steering (method color)"),
            Line2D(
                [],
                [],
                color="#dc2626",
                linestyle="--",
                linewidth=1.5,
                label="Short-head / Long-tail boundary",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.72 / height),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.15 / height), h_pad=2, w_pad=1)
    name = (
        f"{dataset}_{split}_user_groups.png"
        if by_user
        else f"{dataset}_{split}_exposure_matched.png"
    )
    path = figures / name
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return path


def user_profile_groups(
    train: pd.DataFrame, counts: np.ndarray, valid: np.ndarray, tail_mask: np.ndarray
) -> pd.DataFrame:
    """Train-only mean log popularity; equal-sized evaluation cohorts, index tie-break."""
    counts, valid = np.asarray(counts), np.asarray(valid)
    if (
        counts.ndim != 1
        or not np.isfinite(counts).all()
        or np.any(counts <= 0)
        or len(valid) < 3
        or len(np.unique(valid)) != len(valid)
        or np.asarray(tail_mask).shape != counts.shape
    ):
        raise ValueError("Invalid train counts, tail mask or evaluation users")
    u, i = train.uidx.to_numpy(), train.iidx.to_numpy()
    if train.duplicated(["uidx", "iidx"]).any():
        raise ValueError("Profiles require unique observed user-item pairs")
    if np.any(valid < 0) or np.any(valid > u.max()):
        raise ValueError("Evaluation user outside training index")
    lengths = np.bincount(u)
    if np.any(lengths[valid] == 0):
        raise ValueError("Evaluation user without a train profile")
    means = (
        np.bincount(u, weights=np.log(counts[i]), minlength=len(lengths))[valid]
        / lengths[valid]
    )
    groups = np.empty(len(valid), dtype=object)
    order = np.lexsort((valid, means))
    for name, rows in zip(USER_GROUPS, np.array_split(order, 3)):
        groups[rows] = name
    tail_share = (
        np.bincount(u, weights=tail_mask[i], minlength=len(lengths))[valid]
        / lengths[valid]
    )
    return pd.DataFrame(
        {
            "user_index": valid,
            "user_group": groups,
            "n_train_items": lengths[valid],
            "profile_log_popularity": means,
            "profile_geometric_popularity": np.exp(means),
            "train_long_tail_share": tail_share,
        }
    )


def subset_context(context: dict, mask: np.ndarray) -> dict:
    """Restrict users without changing targets, catalog groups or per-user IDCG."""
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != context["valid"].shape or not mask.any():
        raise ValueError("Need a nonempty evaluation-user mask")
    return {
        key: value if key == "discounts" else value[mask]
        for key, value in context.items()
    }


def run_user_groups(run: dict, source: Path, out: Path) -> None:
    """Reuse saved matched rankings: no retraining, new steering or recalibration."""
    run_id = str(run["run_id"])
    print(f"[{run_id}] grouping users from train", flush=True)
    directory, destination = source / "runs" / run_id, out / "runs" / run_id
    destination.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((directory / "metadata.json").read_text())
    train, test, raw_users, raw_items = attenuation.steering.load_split(
        Path(metadata["train_split"]), Path(metadata["test_split"])
    )
    n_users, n_items = len(raw_users), len(raw_items)
    counts = np.bincount(train.iidx.to_numpy(), minlength=n_items)
    saved_items = pd.read_csv(directory / "item_groups.tsv", sep="\t").sort_values(
        "item_index"
    )
    np.testing.assert_array_equal(saved_items.item_index, np.arange(n_items))
    np.testing.assert_array_equal(counts, saved_items.train_interactions)
    tail_mask = saved_items.long_tail.to_numpy(dtype=bool)
    head, tail = attenuation.steering.compute_head_tail(
        torch.tensor(counts), attenuation.steering.POP_RATIO
    )
    np.testing.assert_array_equal(np.flatnonzero(tail_mask), np.sort(tail.numpy()))
    contexts = {
        k: attenuation.sparse_eval_context(test, n_users, n_items, k) for k in (20, 10)
    }
    valid = contexts[20]["valid"]
    np.testing.assert_array_equal(valid, contexts[10]["valid"])
    profiles = user_profile_groups(train, counts, valid, tail_mask)
    profiles["user_id"] = np.asarray(raw_users)[valid]
    profiles.to_csv(destination / "user_profiles.tsv", sep="\t", index=False)
    definitions = []
    for name in USER_GROUPS:
        members = profiles[profiles.user_group.eq(name)]
        definitions.append(
            {
                "user_group": name,
                "n_users": len(members),
                "min_profile_log_popularity": members.profile_log_popularity.min(),
                "max_profile_log_popularity": members.profile_log_popularity.max(),
                "min_geometric_popularity": members.profile_geometric_popularity.min(),
                "max_geometric_popularity": members.profile_geometric_popularity.max(),
                "mean_train_items": members.n_train_items.mean(),
                "mean_train_long_tail_share": members.train_long_tail_share.mean(),
            }
        )
    pd.DataFrame(definitions).to_csv(
        destination / "group_definitions.tsv", sep="\t", index=False
    )
    selections = pd.read_csv(directory / "selected_configurations.tsv", sep="\t")
    selections = selections[selections.method.isin(METHOD_ORDER)].copy()
    selections.to_csv(
        destination / "selected_configurations.tsv", sep="\t", index=False
    )
    seen = attenuation.sparse.csr_matrix(
        (np.ones(len(train)), (train.uidx, train.iidx)), shape=(n_users, n_items)
    )[valid]
    groups = {name: profiles.user_group.eq(name).to_numpy() for name in USER_GROUPS}
    count_tensor = torch.tensor(counts).float()
    baselines, exposures, rows, checks = {}, [], [], []

    def evaluate(recs, context):
        return attenuation.corrected_metrics_sparse(
            torch.from_numpy(recs.copy()),
            context,
            count_tensor,
            head,
            tail,
            n_users,
            n_items,
        )

    def validate(recs):
        if recs.shape != (len(valid), 20) or np.any(
            np.diff(np.sort(recs, axis=1), axis=1) == 0
        ):
            raise AssertionError("Incomplete or duplicated saved ranking")
        indices = np.broadcast_to(np.arange(len(valid))[:, None], recs.shape).copy()
        if seen[indices, recs.copy()].sum() != 0:
            raise AssertionError("Train item in saved ranking")

    with np.load(directory / "rankings.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["valid_user_indices"], valid)
        baseline = archive["baseline_top20"]
        validate(baseline)
        for k in (20, 10):
            full_base = evaluate(baseline[:, :k], contexts[k])
            for name, mask in groups.items():
                baselines[(name, k)] = evaluate(
                    baseline[mask, :k], subset_context(contexts[k], mask)
                )
            for metric in ("nDCG_binary", "APLT", "ARP", "Recall"):
                weighted = sum(
                    mask.sum() * baselines[(name, k)][metric]
                    for name, mask in groups.items()
                ) / len(valid)
                np.testing.assert_allclose(
                    weighted, full_base[metric], rtol=1e-6, atol=1e-12
                )
        for choice in selections.itertuples():
            if choice.status != "matched":
                continue
            if abs(choice.actual_loss_pct - TARGET) > TOLERANCE + 1e-10:
                raise AssertionError(
                    "Matched status violates global accuracy tolerance"
                )
            k, method = int(choice.top_k), choice.method
            ranking = archive[f"{method}_target_top{k}"]
            validate(ranking)
            full = evaluate(ranking[:, :k], contexts[k])
            full_base = evaluate(baseline[:, :k], contexts[k])
            global_loss = 100 * (1 - full["nDCG_binary"] / full_base["nDCG_binary"])
            np.testing.assert_allclose(
                global_loss, choice.actual_loss_pct, atol=1e-10, rtol=0
            )
            error = abs(full["nDCG_binary"] - choice.nDCG_binary)
            if error > 1e-12:
                raise AssertionError(
                    "Saved ranking no longer reproduces its selected accuracy"
                )
            check = {
                "method": method,
                "top_k": k,
                "global_binary_ndcg_abs_error": error,
                "global_loss_pct": global_loss,
            }
            for name, mask in groups.items():
                before, after = baseline[mask, :k], ranking[mask, :k]
                metrics = evaluate(after, subset_context(contexts[k], mask))
                base = baselines[(name, k)]
                prefix = {
                    "dataset": run["dataset"],
                    "run_id": run_id,
                    "seed": run["seed"],
                    "test_splitting_strategy": run["split"],
                    "test_splitting_ratio": run["ratio"],
                    "method": method,
                    "top_k": k,
                    "status": "matched",
                    "user_group": name,
                    "n_users": int(mask.sum()),
                    "parameter_value": choice.parameter_value,
                    "global_ndcg_loss_pct": global_loss,
                    "group_ndcg_loss_pct": 100
                    * (1 - metrics["nDCG_binary"] / base["nDCG_binary"]),
                }
                record = {
                    **prefix,
                    **metrics,
                    **{f"baseline_{key}": value for key, value in base.items()},
                }
                attenuation.ablation.add_relative_metrics(record, base)
                rows.append(record)
                assignments = saved_items.decile.to_numpy()
                old_counts, new_counts = (
                    exposure(before, assignments),
                    exposure(after, assignments),
                )
                if old_counts.sum() != before.size or new_counts.sum() != after.size:
                    raise AssertionError("Group exposure conservation failed")
                for decile in range(1, 11):
                    exposures.append(
                        {
                            **prefix,
                            "decile": decile,
                            "baseline_positions": int(old_counts[decile - 1]),
                            "steered_positions": int(new_counts[decile - 1]),
                            "baseline_share_pct": 100
                            * old_counts[decile - 1]
                            / before.size,
                            "steered_share_pct": 100
                            * new_counts[decile - 1]
                            / after.size,
                        }
                    )
            for metric in ("nDCG_binary", "APLT", "ARP", "Recall"):
                current = rows[-len(groups) :]
                weighted = sum(
                    record["n_users"] * record[metric] for record in current
                ) / len(valid)
                np.testing.assert_allclose(
                    weighted, full[metric], rtol=1e-6, atol=1e-12
                )
            recent_exposure = pd.DataFrame(exposures[-10 * len(groups) :])
            combined = recent_exposure.groupby("decile")[
                ["baseline_positions", "steered_positions"]
            ].sum()
            np.testing.assert_array_equal(
                combined.baseline_positions, exposure(baseline[:, :k], assignments)
            )
            np.testing.assert_array_equal(
                combined.steered_positions, exposure(ranking[:, :k], assignments)
            )
            checks.append({**check, "global_exposure_count_abs_error": 0})
    pd.DataFrame(rows).to_csv(destination / "group_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(exposures).to_csv(
        destination / "decile_exposure.tsv", sep="\t", index=False
    )
    pd.DataFrame(checks).to_csv(
        destination / "historical_checks.tsv", sep="\t", index=False
    )
    metadata = {
        **metadata,
        "purpose": "Train-only user cohorts and before/after exposure at a fixed global budget",
        "ranking_source": str(directory / "rankings.npz"),
        "rankings_sha256": hashlib.sha256(
            (directory / "rankings.npz").read_bytes()
        ).hexdigest(),
        "user_group_definition": "Mean log train item counts per profile; bottom/middle/top thirds of evaluation users",
        "tie_break": "user index; tied values may cross group boundaries",
        "n_evaluation_users": len(valid),
        "group_scope": "Relative profiles, not exclusively long-tail consumers; ratings unweighted",
        "global_budget": "Reuse matched configurations; no recalibration within user groups",
        "omissions": exclusion_notes(selections, source),
        "limitations": [
            "One training seed per dataset",
            "Global 5% loss does not imply a 5% loss in each cohort",
            "Test-calibrated descriptive configurations; no significance or causal inference",
            "Intermediate users retained in data, extreme groups shown in PNGs",
            "Group coverage/Gini/PopREO are not averages of per-user metrics",
        ],
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def summarize_user_groups(source: Path, out: Path) -> None:
    history_parts, alignment_parts = [], []
    for run in USER_RUNS:
        directory = out / "runs" / str(run["run_id"])
        history_parts.append(
            refresh_train_alignment(
                source / "runs" / str(run["run_id"]), directory, grouped=True
            )
        )
        alignment_parts.append(pd.read_csv(directory / "train_alignment.tsv", sep="\t"))
    histories = pd.concat(history_parts, ignore_index=True)
    histories.to_csv(out / "train_distribution.tsv", sep="\t", index=False)
    pd.concat(alignment_parts, ignore_index=True).to_csv(
        out / "train_alignment.tsv", sep="\t", index=False
    )
    names = (
        "group_metrics",
        "decile_exposure",
        "selected_configurations",
        "group_definitions",
        "historical_checks",
    )
    frames = {}
    for name in names:
        pieces = []
        for run in USER_RUNS:
            piece = pd.read_csv(
                out / "runs" / str(run["run_id"]) / f"{name}.tsv", sep="\t"
            )
            if "run_id" not in piece:
                piece.insert(0, "run_id", run["run_id"])
            pieces.append(piece)
        frames[name] = pd.concat(pieces, ignore_index=True)
        frames[name].to_csv(out / f"{name}.tsv", sep="\t", index=False)
    keys = [
        "dataset",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "method",
        "top_k",
        "status",
        "user_group",
        "decile",
    ]
    aggregates = attenuation.ablation.aggregate_seed_statistics(
        frames["decile_exposure"],
        keys,
        ["baseline_share_pct", "steered_share_pct", "group_ndcg_loss_pct", "n_users"],
    )
    history_keys = ["dataset", "test_splitting_strategy", "user_group", "decile"]
    history_aggregate = histories.groupby(
        history_keys, as_index=False
    ).train_share_pct.mean()
    aggregates = aggregates.merge(
        history_aggregate.rename(columns={"train_share_pct": "train_share_pct_mean"}),
        on=history_keys,
        validate="many_to_one",
    )
    figures = cleanup_files(out / "figures", ("*_user_groups.png",))
    lines = [
        "# User-profile exposure",
        "",
        "Descriptive follow-up to item-decile exposure: who receives the changes? No new steering or training.",
        "Both active datasets use temporal_holdout=0.1, seed 42: MovieLens 1M and Amazon Video Games 2014 5-core.",
        "The earlier MovieLens random cohort data remain under runs/, excluded from active aggregates and figures.",
        "Groups use only observed train pairs: mean log item train counts, then equal-sized niche/intermediate/mainstream thirds.",
        "Niche means relatively less popular profiles, not exclusively long-tail consumption. Ratings are unweighted.",
        "Users with evaluation targets are grouped once; ties break by user index. Memberships are saved per run.",
        "Reuse the same globally calibrated 5% +/-0.02-point binary nDCG configurations and ranking archives.",
        "Do not recalibrate by user group. Each panel reports group loss; it need not equal the global 5%.",
        "X: ten train-popularity item deciles. Y: shares (%), each of the three distributions summing to 100.",
        "Green: observed train pairs pooled within the same evaluation users, ratings ignored; longer profiles contribute more pairs.",
        "Gray: BPR without steering. Method color: after steering. Top-20 left, top-10 right; same scales across cohorts.",
        "train_alignment.tsv: TV = half the absolute percentage-point gaps across deciles; smaller means closer to the pooled history.",
        "Aggregate alignment is not a per-user calibration result. Historical consumption is not an unbiased measure of preference.",
        "Only the two extreme groups are plotted. Intermediate users are included in metrics and global recombination checks.",
        "Long-tail definitions and the red boundary are unchanged. Only globally matched current methods are plotted.",
        "No duplicated gain plots; no historical raw additive substitute. Original outputs remain untouched.",
        "Metrics are recomputed within each group, against its own baseline; coverage counts unique exposed items.",
        "User-averaged metrics (nDCG, APLT, ARP, Recall) recombine by group size; exposure counts sum exactly to historical counts.",
        "Global relative nDCG loss is not a size-weighted mean of group relative losses.",
        "One seed per dataset, descriptive test calibration; no significance or causal claims.",
        "Run: `uv run python -m scripts.analysis.run_popularity_decile_exposure --user-groups`; replot with `--skip-compute`.",
        "Output: runs/*/user_profiles.tsv, group_definitions.tsv, group_metrics.tsv, decile_exposure.tsv, historical_checks.tsv and metadata.json.",
        "",
        "## Figures",
    ]
    for run in USER_RUNS:
        group = aggregates[
            aggregates.dataset.eq(run["dataset"])
            & aggregates.test_splitting_strategy.eq(run["split"])
        ]
        selections = frames["selected_configurations"][
            frames["selected_configurations"].run_id.eq(run["run_id"])
        ]
        definitions = pd.read_csv(
            source / "runs" / str(run["run_id"]) / "decile_definitions.tsv", sep="\t"
        )
        image = plot_exposure(group, selections, figures, definitions)
        if image is not None:
            lines.extend(
                [
                    f"![{image.name}]({image.relative_to(out)})",
                    *exclusion_notes(selections, source),
                    "",
                ]
            )
    (out / "README.md").write_text("\n".join(lines).rstrip() + "\n")


def exclusion_notes(selections: pd.DataFrame, out: Path) -> list[str]:
    """Explain missing configurations below each figure, not in extra plots."""
    audit_path = out / "amazon_parameter_range_check.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    notes = []
    for row in selections[selections.status.ne("matched")].itertuples():
        peak = next(
            (
                record
                for record in audit.get("summary", [])
                if row.run_id == audit.get("run_id")
                and record["method"] == row.method
                and record["top_k"] == row.top_k
            ),
            None,
        )
        context = f"{METHOD_LABELS[row.method]}, top-{row.top_k}, seed {row.seed}"
        if row.status == "unmatched_endpoint":
            detail = (
                f"maximum loss in the extended check: {peak['max_binary_loss_pct']:.3f}%"
                if peak
                else f"endpoint loss: {row.actual_loss_pct:.3f}%"
            )
            notes.append(
                f"{context} omitted: no tested configuration reaches the 5% loss target ({detail})."
            )
        else:
            notes.append(
                f"{context} omitted: nearest measured loss {row.actual_loss_pct:.3f}% "
                f"is outside the +/-{TOLERANCE:.2f} percentage-point tolerance."
            )
    return notes


def summarize(out: Path) -> None:
    history_parts, alignment_parts = [], []
    for run in RUNS:
        directory = out / "runs" / str(run["run_id"])
        history_parts.append(refresh_train_alignment(directory, directory))
        alignment_parts.append(pd.read_csv(directory / "train_alignment.tsv", sep="\t"))
    histories = pd.concat(history_parts, ignore_index=True)
    histories.to_csv(out / "train_distribution.tsv", sep="\t", index=False)
    pd.concat(alignment_parts, ignore_index=True).to_csv(
        out / "train_alignment.tsv", sep="\t", index=False
    )
    frames = {
        name: pd.concat(
            [
                pd.read_csv(out / "runs" / str(run["run_id"]) / f"{name}.tsv", sep="\t")
                for run in RUNS
            ],
            ignore_index=True,
        )
        for name in ("selected_configurations", "decile_exposure", "band_exposure")
    }
    for name, frame in frames.items():
        frame.to_csv(out / f"{name}.tsv", sep="\t", index=False)
    keys = [
        "dataset",
        "test_splitting_strategy",
        "test_splitting_ratio",
        "method",
        "top_k",
        "status",
    ]
    shares = ["baseline_share_pct", "steered_share_pct", "delta_share_pp"]
    deciles = attenuation.ablation.aggregate_seed_statistics(
        frames["decile_exposure"], keys + ["decile"], shares
    )
    history_keys = ["dataset", "test_splitting_strategy", "decile"]
    history_aggregate = histories.groupby(
        history_keys, as_index=False
    ).train_share_pct.mean()
    deciles = deciles.merge(
        history_aggregate.rename(columns={"train_share_pct": "train_share_pct_mean"}),
        on=history_keys,
        validate="many_to_one",
    )
    bands = attenuation.ablation.aggregate_seed_statistics(
        frames["band_exposure"], keys + ["band"], shares
    )
    deciles.to_csv(out / "aggregate_decile_exposure.tsv", sep="\t", index=False)
    bands.to_csv(out / "aggregate_band_exposure.tsv", sep="\t", index=False)
    figures = cleanup_files(
        out / "figures",
        (
            "*_delta_*.png",
            "*_exposure_unmatched.png",
            "movielens_100k_*_exposure_matched.png",
        ),
    )
    plotted = []
    for (dataset, split), group in deciles.groupby(
        ["dataset", "test_splitting_strategy"]
    ):
        selections = frames["selected_configurations"]
        selections = selections[
            (selections.dataset == dataset)
            & (selections.test_splitting_strategy == split)
        ]
        run_ids = selections.run_id.unique()
        if len(run_ids) != 1:
            raise ValueError(
                "A figure needs a single train partition to mark its head/tail boundary"
            )
        definitions = pd.read_csv(
            out / "runs" / run_ids[0] / "decile_definitions.tsv", sep="\t"
        )
        path = plot_exposure(group, selections, figures, definitions)
        if path is not None:
            plotted.append((path, exclusion_notes(selections, out)))
    lines = [
        "# Popularity-decile exposure",
        "",
        "Diagnostic: which popularity bands gain exposure?",
        "Frozen MovieLens 1M random run and Amazon temporal; no retraining or changes to historical outputs.",
        "Methods: the three existing attenuation controls, norm-preserving attenuation and additive normalized; no raw additive substitution.",
        "Run: `uv run python -m scripts.analysis.run_popularity_decile_exposure`. Replot: append `--skip-compute`.",
        "Range audit: append `--verify-amazon-range` (Amazon only, no retraining).",
        "Deciles contain approximately equal numbers of items, ordered by train counts; ties break by item index.",
        "Long-tail still uses the canonical cumulative 80% partition, not decile 10.",
        "Red dashed lines mark the short-head/long-tail boundary. If a decile is mixed, the line marks that decile, not an exact split of its exposure bars.",
        "Real configurations are calibrated separately per seed and cutoff to 5% binary nDCG loss +/-0.02 percentage points.",
        "Selection uses the first rising crossing of the saved parameter grid. Histograms are NOT interpolated.",
        "Only matched configurations are plotted. Unreachable targets and out-of-tolerance configurations remain in data, not in supplementary plots.",
        "The Amazon audit checks 140 positive alphas through 1,000,000 and the infinite-alpha limit, plus 101 lambdas in [0,1].",
        "This is evidence on tested values and a limit, not a proof about every real-valued parameter.",
        "A discrete jump may prevent +/-0.02 matching: the nearest actually measured point is outside_tolerance and omitted.",
        "Decile shares count recommendation positions (repeat exposure), not unique items. Each distribution sums to 100%.",
        "Each panel now includes train history (green), baseline (gray) and steering (method color), each summing to 100%.",
        "Train counts pool observed pairs for the same evaluation users, ignoring ratings; longer profiles contribute more pairs.",
        "train_alignment.tsv reports aggregate TV distance to that history in percentage points, not per-user calibration.",
        "No duplicate plots of percentage gains or differences.",
        "The 5% threshold refers to binary nDCG accuracy loss, not a popularity-decile or long-tail boundary.",
        "Omission reasons appear immediately below each figure link; historical methods are never substituted to reach the target.",
        "Baseline uses the same cutoff. Different cutoffs can use different calibrated parameters.",
        "Top-20 is left; top-10 is right. At any fixed parameter the rankings are nested.",
        "One training seed per dataset; no estimate of between-seed variability.",
        "Calibration uses test accuracy for descriptive diagnostics, not unbiased final parameter selection.",
        "Statistical significance and causal explanations are not established by these plots.",
        "",
        "## Files",
        "`selected_configurations.tsv`: actual parameters, losses, status and metrics.",
        "`decile_exposure.tsv`, `band_exposure.tsv`: per-run counts and percentages.",
        "`aggregate_*_exposure.tsv`: compatible-seed mean/std.",
        "`runs/*/calibration_evaluations.tsv`: all actual evaluations.",
        "`runs/*/item_groups.tsv`, `decile_definitions.tsv`: reproducible memberships and train-count bounds.",
        "`runs/*/rankings.npz`: valid user indices and complete selected top-20 rankings.",
        "",
        "## Figures",
    ]
    if (out / RANGE_CHECK_FILENAME).exists():
        lines[-2:-2] = [
            f"`{RANGE_CHECK_FILENAME}`, `amazon_parameter_range_check.json`: extended range audit and maxima."
        ]
    for path, notes in plotted:
        lines += [f"![{path.name}]({path.relative_to(out)})", *notes, ""]
    (out / "README.md").write_text("\n".join(lines).rstrip() + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--skip-compute", action="store_true")
    parser.add_argument(
        "--verify-amazon-range",
        action="store_true",
        help="Check larger alpha values, a denser lambda grid and the positive-alpha limit",
    )
    parser.add_argument(
        "--user-groups",
        action="store_true",
        help="Reuse matched item-exposure rankings for train-only user-profile groups",
    )
    args = parser.parse_args()
    if args.user_groups:
        if args.verify_amazon_range:
            parser.error(
                "User grouping does not rerun the Amazon parameter range audit"
            )
        destination = USER_OUT if args.out_dir == OUT else args.out_dir
        destination.mkdir(parents=True, exist_ok=True)
        if not args.skip_compute:
            torch.set_num_threads(1)
            for run in USER_RUNS:
                # Calibrate the new split once; keep existing item-decile summaries unchanged.
                if not (OUT / "runs" / str(run["run_id"]) / "rankings.npz").exists():
                    with torch.inference_mode():
                        run_one(run, OUT)
                run_user_groups(run, OUT, destination)
        summarize_user_groups(OUT, destination)
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.verify_amazon_range:
        with torch.inference_mode():
            verify_amazon_range(args.out_dir)
        return
    if not args.skip_compute:
        with torch.inference_mode():
            for run in RUNS:
                run_one(run, args.out_dir)
    summarize(args.out_dir)


if __name__ == "__main__":
    main()
