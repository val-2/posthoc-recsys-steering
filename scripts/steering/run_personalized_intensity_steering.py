#!/usr/bin/env python3
"""Evaluate user-conditioned steering intensity on MovieLens 1M.

The global steering direction and angular plane remain fixed. Only the control
strength changes by user according to the percentile of long-tail interactions
in the training profile. The gate is centered on one, so personalization does
not change the mean control strength by construction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch

ROOT = Path(__file__).resolve().parents[2]

from scripts.steering.item_steering_mvp import (  # noqa: E402
    EPS,
    K,
    POP_RATIO,
    add_relative_summary,
    build_eval_tensors,
    compute_additive_steering_vector,
    compute_angular_plane,
    compute_head_tail,
    evaluate_topk,
    load_split,
)
from scripts.steering.run_personalized_direction_steering import (  # noqa: E402
    personalized_angular_topk,
    personalized_norm_preserving_topk,
    ranking_overlap,
)
from scripts.common.thesis_recsys_common import (  # noqa: E402
    MOVIELENS_1M_SEED_42,
    X_AXIS_TICKS,
    X_AXIS_VIEW,
    cleanup_static_figures,
    run_paths,
)

OUT_DIR = ROOT / "experiments/steering/personalized_intensity_steering"
DIRECTION_DIR = ROOT / "experiments/steering/personalized_direction_steering"
ALPHAS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 1.00]
DEGREES = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0]
GAMMAS = [0.0, 0.25, 0.50, 0.75, 1.00]
BATCH_SIZE = 256
NDCG_LOSS_LIMIT = 5.0
FIXED_CONTROLS = {"additive_normalized": 0.40, "angular_normalized": 30.0}

PLOT_METRICS = [
    ("aplt_gain_pct", "APLT gain (%)", "aplt_gain_pct"),
    ("coverage_gain_pct", "Coverage gain (%)", "coverage_gain_pct"),
    ("arp_reduction_pct", "ARP reduction (%)", "arp_reduction_pct"),
    ("gini_reduction_pct", "Gini reduction (%)", "gini_reduction_pct"),
    ("popreo_reduction_pct", "PopREO reduction (%)", "popreo_reduction_pct"),
]



def markdown_table(data: pd.DataFrame) -> str:
    """Render a compact Markdown table without optional pandas dependencies."""
    columns = list(data.columns)
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for values in data.itertuples(index=False, name=None):
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in values]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--direction-dir", type=Path, default=DIRECTION_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    parser.add_argument("--degrees", nargs="+", type=float, default=DEGREES)
    parser.add_argument("--gammas", nargs="+", type=float, default=GAMMAS)
    return parser.parse_args()


def build_user_profile_gate(
    train_mask: torch.Tensor,
    long_tail: torch.Tensor,
) -> pd.DataFrame:
    """Build a rank-based, mean-centered long-tail propensity per user."""
    interactions = train_mask.sum(dim=1).float()
    tail_interactions = train_mask[:, long_tail].sum(dim=1).float()
    tail_ratio = tail_interactions / interactions.clamp(min=1)
    ranks = pd.Series(tail_ratio.numpy()).rank(method="average").to_numpy(float)
    percentile = (ranks - 1.0) / max(1, len(ranks) - 1)
    centered_percentile = 2.0 * percentile - 1.0
    if abs(float(centered_percentile.mean())) > 1e-12:
        raise AssertionError("Rank gate is not centered on zero")
    quartile = pd.cut(
        percentile,
        bins=[-np.inf, 0.25, 0.50, 0.75, np.inf],
        labels=["Q1 lowest tail", "Q2", "Q3", "Q4 highest tail"],
        include_lowest=True,
    )
    return pd.DataFrame(
        {
            "user_index": np.arange(len(ranks)),
            "n_train_interactions": interactions.numpy().astype(int),
            "n_tail_interactions": tail_interactions.numpy().astype(int),
            "train_tail_ratio": tail_ratio.numpy(),
            "tail_propensity_percentile": percentile,
            "centered_tail_propensity": centered_percentile,
            "tail_propensity_quartile": quartile.astype(str),
        }
    )


def choose_configurations(summary: pd.DataFrame) -> pd.DataFrame:
    selected: list[pd.Series] = []
    for (family, gamma), data in summary.groupby(["family", "gamma"]):
        feasible = data[
            data["control_value"].gt(0)
            & data["ndcg_loss_pct"].between(0.0, NDCG_LOSS_LIMIT)
        ]
        if feasible.empty:
            continue
        row = (
            feasible.sort_values(
                ["aplt_gain_pct", "ndcg_loss_pct"], ascending=[False, True]
            )
            .iloc[0]
            .copy()
        )
        row["selection_rule"] = "max APLT gain with 0 <= nDCG loss <= 5%"
        selected.append(row)
    return pd.DataFrame(selected)


def plot_tradeoff(
    summary: pd.DataFrame,
    selected: pd.DataFrame,
    y_column: str,
    y_label: str,
    suffix: str,
    figures_dir: Path,
) -> Path:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    palette = sns.color_palette("crest", n_colors=len(GAMMAS))
    colors = {
        gamma: palette[idx]
        for idx, gamma in enumerate(sorted(summary["gamma"].unique()))
    }
    for ax, family, title in zip(
        axes,
        ["additive_normalized", "angular_normalized"],
        ["Additive normalized", "Angular normalized"],
        strict=True,
    ):
        family_data = summary[summary["family"].eq(family)]
        for gamma, data in family_data.groupby("gamma", sort=True):
            data = data.sort_values("control_value")
            is_global = abs(float(gamma)) <= EPS
            ax.plot(
                data["ndcg_loss_pct"],
                data[y_column],
                marker="o",
                markersize=5,
                linewidth=2.5 if is_global else 2,
                linestyle="--" if is_global else "-",
                color=colors[gamma],
                label="global intensity" if is_global else f"gated gamma={gamma:g}",
            )
        ax.axvline(
            NDCG_LOSS_LIMIT,
            color="#dc2626",
            linestyle="--",
            linewidth=1.5,
            label="5% nDCG loss target",
        )
        ax.axhline(0, color="#94a3b8", linewidth=1)
        ax.scatter([0], [0], color="#334155", s=70, zorder=8, label="BPR baseline")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("nDCG@10 loss (%)")
        ax.set_xlim(*X_AXIS_VIEW)
        ax.set_xticks(X_AXIS_TICKS)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, ncol=2, loc="upper left")

        labels = selected[selected["family"].eq(family)]
        offsets = {0.0: (-8, 24), 0.5: (8, 12), 1.0: (8, -18)}
        for row in labels.itertuples():
            gamma = float(row.gamma)
            if (
                gamma not in offsets
                or not X_AXIS_VIEW[0] <= row.ndcg_loss_pct <= X_AXIS_VIEW[1]
            ):
                continue
            control = (
                f"a={row.control_value:.2f}"
                if family.startswith("additive")
                else f"{row.control_value:.0f} deg"
            )
            ax.annotate(
                f"gamma={gamma:g}, {control}",
                (row.ndcg_loss_pct, getattr(row, y_column)),
                xytext=offsets[gamma],
                textcoords="offset points",
                fontsize=7.5,
                color=colors[gamma],
                weight="bold",
                horizontalalignment="right" if gamma == 0 else "left",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.75,
                    "pad": 1,
                },
            )

    visible = summary[summary["ndcg_loss_pct"].between(*X_AXIS_VIEW)][y_column].dropna()
    if not visible.empty:
        y_min = min(0.0, float(visible.min()))
        y_max = max(0.0, float(visible.max()))
        pad = max(1.0, (y_max - y_min) * 0.10)
        axes[0].set_ylim(y_min - pad, y_max + pad)
    axes[0].set_ylabel(y_label)
    fig.suptitle(
        f"movielens_1m - personalized intensity - {y_label}",
        fontsize=18,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.93,
        "Preference-aligned gate; random_holdout, ratio=0.1; seed=42.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.89])
    path = figures_dir / f"movielens_1m_personalized_intensity_{suffix}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_gate_diagnostics(profile: pd.DataFrame, figures_dir: Path) -> Path:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    sns.histplot(profile["train_tail_ratio"], bins=35, ax=axes[0, 0], color="#0f766e")
    axes[0, 0].set_title("Long-tail propensity in train", fontweight="bold")
    axes[0, 0].set_xlabel("Long-tail interaction ratio")
    sns.histplot(
        1 + profile["centered_tail_propensity"], bins=35, ax=axes[0, 1], color="#2563eb"
    )
    axes[0, 1].set_title("Gate distribution at gamma=1", fontweight="bold")
    axes[0, 1].set_xlabel("User gate g_u")
    sample = profile.sample(min(2500, len(profile)), random_state=42)
    sns.scatterplot(
        data=sample,
        x="n_train_interactions",
        y="train_tail_ratio",
        alpha=0.45,
        s=18,
        color="#0f766e",
        ax=axes[1, 0],
    )
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_title("Profile activity vs tail propensity", fontweight="bold")
    counts = (
        profile["tail_propensity_quartile"]
        .value_counts()
        .reindex(["Q1 lowest tail", "Q2", "Q3", "Q4 highest tail"], fill_value=0)
    )
    axes[1, 1].bar(counts.index, counts.values, color=sns.color_palette("crest", 4))
    axes[1, 1].set_title("Users by propensity quartile", fontweight="bold")
    axes[1, 1].tick_params(axis="x", rotation=15)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "movielens_1m - personalized intensity diagnostics",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.94,
        "The gate uses training interactions only and has mean 1 for every gamma.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.91])
    path = figures_dir / "movielens_1m_personalized_intensity_diagnostics.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def build_direction_comparison(
    intensity_summary: pd.DataFrame,
    direction_dir: Path,
) -> pd.DataFrame:
    direction_path = direction_dir / "summary.tsv"
    if not direction_path.exists():
        raise FileNotFoundError(direction_path)
    direction = pd.read_csv(direction_path, sep="\t")
    rows: list[pd.DataFrame] = []
    for family in FIXED_CONTROLS:
        gated = intensity_summary[intensity_summary["family"].eq(family)].copy()
        gated["personalization_method"] = "intensity gate"
        gated["personalization_strength"] = gated["gamma"]
        local = direction[direction["family"].eq(family)].copy()
        local["personalization_method"] = "local direction"
        local["personalization_strength"] = local["eta"]
        rows.extend([gated, local])
    comparison = pd.concat(rows, ignore_index=True, sort=False)
    return comparison


def matched_loss_comparison(
    comparison: pd.DataFrame,
    targets: tuple[float, ...] = (4.0, 5.0),
) -> pd.DataFrame:
    """Interpolate reported metrics at common observed nDCG-loss targets."""
    metrics = [column for column, _, _ in PLOT_METRICS]
    rows: list[dict[str, float | str]] = []
    for (family, method, strength), data in comparison.groupby(
        ["family", "personalization_method", "personalization_strength"]
    ):
        data = data.sort_values("ndcg_loss_pct").drop_duplicates("ndcg_loss_pct")
        for target in targets:
            if not data["ndcg_loss_pct"].min() <= target <= data["ndcg_loss_pct"].max():
                continue
            row: dict[str, float | str] = {
                "family": family,
                "personalization_method": method,
                "personalization_strength": strength,
                "target_ndcg_loss_pct": target,
            }
            for metric in metrics:
                row[metric] = float(
                    np.interp(target, data["ndcg_loss_pct"], data[metric])
                )
            rows.append(row)
    return pd.DataFrame(rows)


def plot_fixed_control_comparison(
    comparison: pd.DataFrame,
    family: str,
    figures_dir: Path,
) -> Path:
    metrics = [
        ("ndcg_loss_pct", "nDCG loss (%)"),
        ("aplt_gain_pct", "APLT gain (%)"),
        ("coverage_gain_pct", "Coverage gain (%)"),
        ("arp_reduction_pct", "ARP reduction (%)"),
        ("gini_reduction_pct", "Gini reduction (%)"),
        ("popreo_reduction_pct", "PopREO reduction (%)"),
    ]
    data = comparison[
        comparison["family"].eq(family)
        & comparison["control_value"].eq(FIXED_CONTROLS[family])
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    colors = {"intensity gate": "#ea580c", "local direction": "#2563eb"}
    for ax, (column, label) in zip(axes.flat, metrics, strict=True):
        for method, group in data.groupby("personalization_method"):
            group = group.sort_values("personalization_strength")
            ax.plot(
                group["personalization_strength"],
                group[column],
                marker="o",
                linewidth=2.2,
                color=colors[method],
                label=method,
            )
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Personalization strength (gamma or eta)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="best")
    control = FIXED_CONTROLS[family]
    control_label = (
        f"alpha={control:.2f}"
        if family.startswith("additive")
        else f"degree={control:.0f}"
    )
    family_label = (
        "additive normalized" if family.startswith("additive") else "angular normalized"
    )
    fig.suptitle(
        f"movielens_1m - intensity gate vs local direction - {family_label}",
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.94,
        f"Same fixed control: {control_label}; seed=42.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.91])
    path = figures_dir / f"movielens_1m_intensity_vs_direction_{family}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_matched_loss_comparison(
    matched: pd.DataFrame,
    family: str,
    figures_dir: Path,
    target_loss: float = 5.0,
) -> Path:
    metrics = [(column, label) for column, label, _ in PLOT_METRICS]
    data = matched[
        matched["family"].eq(family) & matched["target_ndcg_loss_pct"].eq(target_loss)
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    colors = {"intensity gate": "#ea580c", "local direction": "#2563eb"}
    for ax, (column, label) in zip(axes.flat, metrics, strict=False):
        for method, group in data.groupby("personalization_method"):
            group = group.sort_values("personalization_strength")
            ax.plot(
                group["personalization_strength"],
                group[column],
                marker="o",
                linewidth=2.2,
                color=colors[method],
                label=method,
            )
        ax.set_title(label, fontweight="bold")
        ax.set_xlabel("Personalization strength (gamma or eta)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="best")
    axes[1, 2].axis("off")
    family_label = (
        "additive normalized" if family.startswith("additive") else "angular normalized"
    )
    fig.suptitle(
        f"movielens_1m - intensity gate vs local direction - {family_label}",
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.94,
        f"Metrics interpolated at the same nDCG@10 loss: {target_loss:.0f}%.",
        ha="center",
        color="#64748b",
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.91])
    path = (
        figures_dir
        / f"movielens_1m_intensity_vs_direction_{family}_matched_{target_loss:.0f}pct.png"
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def subgroup_metrics(
    topk_by_config: dict[tuple[str, float, float], torch.Tensor],
    profile: pd.DataFrame,
    valid_users: torch.Tensor,
    target: torch.Tensor,
    item_counts: torch.Tensor,
    short_head: torch.Tensor,
    long_tail: torch.Tensor,
    n_users: int,
    n_items: int,
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    valid_quartiles = (
        profile.set_index("user_index")
        .loc[valid_users.numpy(), "tail_propensity_quartile"]
        .to_numpy()
    )
    for family, control in FIXED_CONTROLS.items():
        for gamma in (0.0, 1.0):
            topk = topk_by_config[(family, gamma, control)]
            for quartile in ["Q1 lowest tail", "Q2", "Q3", "Q4 highest tail"]:
                mask = valid_quartiles == quartile
                user_indices = valid_users[torch.from_numpy(mask)]
                metrics = evaluate_topk(
                    topk[torch.from_numpy(mask)],
                    target[user_indices],
                    item_counts,
                    short_head,
                    long_tail,
                    n_users,
                    n_items,
                )
                rows.append(
                    {
                        "family": family,
                        "gamma": gamma,
                        "control_value": control,
                        "quartile": quartile,
                        "n_valid_users": int(mask.sum()),
                        **metrics,
                    }
                )
    result = pd.DataFrame(rows)
    baseline = result[result["gamma"].eq(0)].set_index(["family", "quartile"])
    for metric in ["nDCG", "APLT", "ARP", "ItemCoverage", "Gini", "PopREO"]:
        result[f"delta_{metric}_vs_global"] = result.apply(
            lambda row: row[metric]
            - baseline.loc[(row["family"], row["quartile"]), metric],
            axis=1,
        )
    return result


def write_readme(
    out_dir: Path,
    profile: pd.DataFrame,
    selected: pd.DataFrame,
    figures: list[Path],
) -> None:
    lines = [
        "# Personalized intensity steering",
        "This experiment keeps the global steering direction/plane fixed and changes only the control strength by user.",
        "## Gate",
        "- User propensity is the share of training interactions in the canonical long-tail.",
        "- Propensity is converted to a centered rank z_u in [-1, 1].",
        "- The preference-aligned gate is g_u(gamma) = 1 + gamma * z_u.",
        "- Mean g_u is exactly 1, so personalization preserves mean control strength.",
        "- Additive uses alpha_u = alpha * g_u; angular uses degree_u = degree * g_u.",
        "- No test label is used by the gate.",
        "## Diagnostics",
        f"- Mean train long-tail ratio: {profile['train_tail_ratio'].mean():.4f}.",
        f"- Median train long-tail ratio: {profile['train_tail_ratio'].median():.4f}.",
        f"- Gamma=1 gate range: {(1 + profile['centered_tail_propensity']).min():.4f} to {(1 + profile['centered_tail_propensity']).max():.4f}.",
        "## Selected configurations",
        "Selection is descriptive: maximum APLT gain per family/gamma with nDCG loss in [0%, 5%].",
        "",
        markdown_table(
            selected[
                [
                    "family",
                    "gamma",
                    "control_type",
                    "control_value",
                    "ndcg_loss_pct",
                    "aplt_gain_pct",
                    "coverage_gain_pct",
                    "arp_reduction_pct",
                    "gini_reduction_pct",
                    "popreo_reduction_pct",
                ]
            ]
        ),
        "## Figures",
        *[f"- `{path.relative_to(out_dir)}`" for path in figures],
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if sorted(args.gammas) != args.gammas or 0.0 not in args.gammas:
        raise ValueError("gammas must be sorted and include 0.0")
    if 0.0 not in args.alphas or 0.0 not in args.degrees:
        raise ValueError("Control grids must include zero")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = cleanup_static_figures(out_dir)
    checkpoint_path, train_path, test_path = run_paths(MOVIELENS_1M_SEED_42)
    train, test, raw_users, raw_items = load_split(train_path, test_path)
    n_users, n_items = len(raw_users), len(raw_items)
    train_mask, target, item_counts = build_eval_tensors(train, test, n_users, n_items)
    valid_users = torch.where((target > 0).any(dim=1))[0]

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]
    user_embeddings = state_dict["user_embedding.weight"].float()
    item_embeddings = state_dict["item_embedding.weight"][:-1].float()
    short_head, long_tail = compute_head_tail(item_counts, POP_RATIO)
    global_direction = compute_additive_steering_vector(
        item_embeddings, short_head, long_tail, normalize_items=True
    )
    plane = compute_angular_plane(
        item_embeddings,
        short_head,
        long_tail,
        strategy="item_pca_residual",
        normalize_items=True,
    )
    if not torch.allclose(global_direction, plane["b1"], atol=1e-7, rtol=1e-7):
        raise AssertionError("Additive direction and angular b1 differ")
    directions = global_direction.repeat(n_users, 1)
    b1 = plane["b1"].repeat(n_users, 1)
    b2 = plane["b2"].repeat(n_users, 1)

    profile = build_user_profile_gate(train_mask, long_tail)
    profile["user_id"] = [raw_users[idx] for idx in profile["user_index"]]
    profile.to_csv(out_dir / "user_intensity_profile.tsv", sep="\t", index=False)
    centered = torch.tensor(
        profile["centered_tail_propensity"].to_numpy(), dtype=torch.float32
    )

    baseline_scores, baseline_topk_all = personalized_norm_preserving_topk(
        user_embeddings,
        item_embeddings,
        train_mask,
        long_tail,
        directions,
        0.0,
        args.batch_size,
    )
    baseline_topk = baseline_topk_all[valid_users]
    baseline_metrics = evaluate_topk(
        baseline_topk, target, item_counts, short_head, long_tail, n_users, n_items
    )

    rows: list[dict[str, float | int | str]] = []
    overlaps: list[dict[str, float | int | str]] = []
    topk_by_config: dict[tuple[str, float, float], torch.Tensor] = {}
    scores_by_config: dict[tuple[str, float, float], torch.Tensor] = {}
    global_topk: dict[tuple[str, float], torch.Tensor] = {}

    for gamma in args.gammas:
        gate = 1.0 + gamma * centered
        if not torch.isclose(gate.mean(), torch.tensor(1.0), atol=1e-6):
            raise AssertionError("Gate mean differs from one")
        gate_stats = {
            "gate_mean": float(gate.mean().item()),
            "gate_std": float(gate.std(unbiased=False).item()),
            "gate_min": float(gate.min().item()),
            "gate_max": float(gate.max().item()),
        }
        for family, controls in (
            ("additive_normalized", args.alphas),
            ("angular_normalized", args.degrees),
        ):
            for control in controls:
                effective_control = control * gate
                if family == "additive_normalized":
                    scores_all, indices_all = personalized_norm_preserving_topk(
                        user_embeddings,
                        item_embeddings,
                        train_mask,
                        long_tail,
                        directions,
                        effective_control,
                        args.batch_size,
                    )
                    control_type = "alpha"
                    formula = "||q_i|| * normalize(q_i + alpha * g_u * v_global)"
                else:
                    scores_all, indices_all = personalized_angular_topk(
                        user_embeddings,
                        item_embeddings,
                        train_mask,
                        long_tail,
                        b1,
                        b2,
                        effective_control,
                        args.batch_size,
                    )
                    control_type = "degree"
                    formula = (
                        "rotate q_i on the global normalized plane by degree * g_u"
                    )
                indices = indices_all[valid_users]
                scores = scores_all[valid_users]
                metrics = evaluate_topk(
                    indices,
                    target,
                    item_counts,
                    short_head,
                    long_tail,
                    n_users,
                    n_items,
                )
                row: dict[str, float | int | str] = {
                    "dataset": "movielens_1m",
                    "run_id": "movielens_1m_seed_42",
                    "family": family,
                    "method": "global_intensity"
                    if abs(gamma) <= EPS
                    else "personalized_intensity",
                    "alpha": control if family.startswith("additive") else float("nan"),
                    "degree": control if family.startswith("angular") else float("nan"),
                    "control_type": control_type,
                    "control_value": control,
                    "gamma": gamma,
                    "n_users": n_users,
                    "n_valid_users": int(valid_users.numel()),
                    "n_items": n_items,
                    "n_short_head": int(short_head.numel()),
                    "n_long_tail": int(long_tail.numel()),
                    "effective_control_mean": float(effective_control.mean().item()),
                    "effective_control_std": float(
                        effective_control.std(unbiased=False).item()
                    ),
                    "effective_control_min": float(effective_control.min().item()),
                    "effective_control_max": float(effective_control.max().item()),
                    "formula": formula,
                    **gate_stats,
                    **metrics,
                }
                rows.append(row)
                key = (family, gamma, control)
                topk_by_config[key] = indices.clone()
                scores_by_config[key] = scores.clone()
                if abs(gamma) <= EPS:
                    global_topk[(family, control)] = indices.clone()
                overlaps.append(
                    {
                        "family": family,
                        "gamma": gamma,
                        "control_type": control_type,
                        "control_value": control,
                        **ranking_overlap(global_topk[(family, control)], indices),
                    }
                )

    results = pd.DataFrame(rows)
    summary = add_relative_summary(results, pd.Series(baseline_metrics))
    results.to_csv(out_dir / "results.tsv", sep="\t", index=False)
    summary.to_csv(out_dir / "summary.tsv", sep="\t", index=False)
    pd.DataFrame(overlaps).to_csv(
        out_dir / "ranking_overlap_vs_global.tsv", sep="\t", index=False
    )

    null_rows = summary[summary["control_value"].eq(0)]
    metric_columns = list(baseline_metrics)
    expected = np.tile(
        pd.Series(baseline_metrics)[metric_columns].to_numpy(float), (len(null_rows), 1)
    )
    if not np.allclose(
        null_rows[metric_columns].to_numpy(float), expected, atol=0, rtol=0
    ):
        raise AssertionError("Null controls do not reproduce BPR exactly")

    selected = choose_configurations(summary)
    selected.to_csv(out_dir / "selected_configurations.tsv", sep="\t", index=False)
    comparison = build_direction_comparison(summary, args.direction_dir)
    fixed_comparison = pd.concat(
        [
            comparison[
                comparison["family"].eq(family)
                & comparison["control_value"].eq(control)
            ]
            for family, control in FIXED_CONTROLS.items()
        ],
        ignore_index=True,
    )
    fixed_comparison.to_csv(
        out_dir / "intensity_vs_direction_same_control.tsv", sep="\t", index=False
    )
    matched = matched_loss_comparison(comparison)
    matched.to_csv(
        out_dir / "intensity_vs_direction_matched_loss.tsv", sep="\t", index=False
    )
    subgroups = subgroup_metrics(
        topk_by_config,
        profile,
        valid_users,
        target,
        item_counts,
        short_head,
        long_tail,
        n_users,
        n_items,
    )
    subgroups.to_csv(out_dir / "subgroup_results.tsv", sep="\t", index=False)

    recommendation_rows: list[dict[str, float | int | str]] = []
    keys = {
        (str(row.family), float(row.gamma), float(row.control_value))
        for row in selected.itertuples()
    }
    keys.update(
        {
            (family, gamma, control)
            for family, control in FIXED_CONTROLS.items()
            for gamma in (0.0, 1.0)
        }
    )
    for family, gamma, control in sorted(keys):
        indices = topk_by_config[(family, gamma, control)]
        scores = scores_by_config[(family, gamma, control)]
        for user_row, user_idx in enumerate(valid_users.tolist()):
            for rank in range(K):
                item_idx = int(indices[user_row, rank].item())
                recommendation_rows.append(
                    {
                        "family": family,
                        "gamma": gamma,
                        "control_type": "alpha"
                        if family.startswith("additive")
                        else "degree",
                        "control_value": control,
                        "user_id": int(raw_users[user_idx]),
                        "rank": rank + 1,
                        "item_id": int(raw_items[item_idx]),
                        "score": float(scores[user_row, rank].item()),
                    }
                )
    pd.DataFrame(recommendation_rows).to_csv(
        out_dir / "recommendations.tsv", sep="\t", index=False
    )

    figures = [
        plot_tradeoff(summary, selected, column, label, suffix, figures_dir)
        for column, label, suffix in PLOT_METRICS
    ]
    figures.append(plot_gate_diagnostics(profile, figures_dir))
    figures.extend(
        plot_fixed_control_comparison(fixed_comparison, family, figures_dir)
        for family in FIXED_CONTROLS
    )
    figures.extend(
        plot_matched_loss_comparison(matched, family, figures_dir)
        for family in FIXED_CONTROLS
    )

    metadata = {
        "purpose": "Test whether user-specific intensity is sufficient without changing the global direction.",
        "dataset": "movielens_1m",
        "seed": 42,
        "split": "random_holdout",
        "split_ratio": 0.1,
        "checkpoint": str(checkpoint_path),
        "train_split": str(train_path),
        "test_split": str(test_path),
        "alphas": args.alphas,
        "degrees": args.degrees,
        "gammas": args.gammas,
        "gate": "g_u = 1 + gamma * centered_rank(train long-tail interaction ratio)",
        "gate_mean": 1.0,
        "test_labels_used_for_gate": False,
        "fixed_comparison_controls": FIXED_CONTROLS,
        "sanity_check": "Every alpha=0 and degree=0 row exactly reproduces BPR; gamma=0 reproduces global normalized steering.",
        "outputs": {
            "results": str(out_dir / "results.tsv"),
            "summary": str(out_dir / "summary.tsv"),
            "profile": str(out_dir / "user_intensity_profile.tsv"),
            "overlap": str(out_dir / "ranking_overlap_vs_global.tsv"),
            "selected": str(out_dir / "selected_configurations.tsv"),
            "comparison": str(out_dir / "intensity_vs_direction_same_control.tsv"),
            "matched_loss_comparison": str(
                out_dir / "intensity_vs_direction_matched_loss.tsv"
            ),
            "subgroups": str(out_dir / "subgroup_results.tsv"),
            "recommendations": str(out_dir / "recommendations.tsv"),
            "figures": [str(path) for path in figures],
        },
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_readme(out_dir, profile, selected, figures)
    print(f"Wrote {len(summary)} configurations to {out_dir / 'summary.tsv'}")
    print(f"Generated {len(figures)} PNG figures in {figures_dir}")


if __name__ == "__main__":
    main()
