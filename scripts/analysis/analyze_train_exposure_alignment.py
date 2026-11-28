"""Add train-history references to saved exposure diagnostics, without new rankings.

Histories pool unweighted observed pairs for the same evaluation users as the
recommendations. TV is an aggregate descriptive distance, not per-user calibration.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.steering import run_covariance_aware_attenuation as attenuation


def percentage_distribution(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    if (
        counts.ndim != 1
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or not counts.sum()
    ):
        raise ValueError("Need a nonempty nonnegative histogram")
    return 100 * counts / counts.sum()


def total_variation_pp(history: np.ndarray, recommendations: np.ndarray) -> float:
    """Half the absolute percentage-point gaps, between normalized histograms."""
    history, recommendations = np.asarray(history), np.asarray(recommendations)
    if history.shape != recommendations.shape or history.ndim != 1:
        raise ValueError("Histogram shapes differ")
    for shares in (history, recommendations):
        if (
            not np.isfinite(shares).all()
            or np.any(shares < 0)
            or not np.isclose(shares.sum(), 100)
        ):
            raise ValueError("Each percentage distribution must sum to 100")
    return float(np.abs(history - recommendations).sum() / 2)


def history_counts(
    train: pd.DataFrame, users: np.ndarray, deciles: np.ndarray
) -> np.ndarray:
    """Count observed pairs, never rating magnitudes or all catalog items."""
    if len(np.unique(users)) != len(users) or train.duplicated(["uidx", "iidx"]).any():
        raise ValueError("Duplicate users or train interactions")
    items = train.loc[train.uidx.isin(users), "iidx"].to_numpy()
    if not len(items):
        raise ValueError("No history for the selected users")
    return np.bincount(deciles[items], minlength=11)[1:11]


def refresh_train_alignment(
    source: Path, destination: Path, *, grouped: bool = False
) -> pd.DataFrame:
    """Read frozen item groups, selections and rankings; write only new diagnostics."""
    metadata = json.loads((source / "metadata.json").read_text())
    train, _, _, raw_items = attenuation.steering.load_split(
        Path(metadata["train_split"]), Path(metadata["test_split"])
    )
    items = pd.read_csv(source / "item_groups.tsv", sep="\t").sort_values("item_index")
    np.testing.assert_array_equal(items.item_index, np.arange(len(raw_items)))
    np.testing.assert_array_equal(
        np.bincount(train.iidx, minlength=len(items)), items.train_interactions
    )
    deciles, tail = items.decile.to_numpy(), items.long_tail.to_numpy(dtype=bool)
    selections = pd.read_csv(source / "selected_configurations.tsv", sep="\t")
    ranking_path = source / "rankings.npz"
    original_hash = hashlib.sha256(ranking_path.read_bytes()).hexdigest()
    distributions, alignments = [], []
    with np.load(ranking_path, allow_pickle=False) as archive:
        valid = archive["valid_user_indices"]
        baseline = archive["baseline_top20"]
        groups = {"all": np.ones(len(valid), dtype=bool)}
        if grouped:
            profiles = pd.read_csv(destination / "user_profiles.tsv", sep="\t")
            np.testing.assert_array_equal(profiles.user_index, valid)
            groups = {
                name: profiles.user_group.eq(name).to_numpy()
                for name in ("niche", "intermediate", "mainstream")
            }
            np.testing.assert_array_equal(sum(groups.values()), np.ones(len(valid)))
        for name, mask in groups.items():
            users = valid[mask]
            train_items = train.loc[train.uidx.isin(users), "iidx"].to_numpy()
            counts = history_counts(train, users, deciles)
            train_shares = percentage_distribution(counts)
            train_tail = float(100 * tail[train_items].mean())
            prefix = {
                "dataset": selections.dataset.iloc[0],
                "run_id": selections.run_id.iloc[0],
                "seed": selections.seed.iloc[0],
                "test_splitting_strategy": selections.test_splitting_strategy.iloc[0],
                "user_group": name,
                "n_users": int(mask.sum()),
                "n_train_interactions": len(train_items),
            }
            for d in range(1, 11):
                distributions.append(
                    {
                        **prefix,
                        "decile": d,
                        "train_interactions": int(counts[d - 1]),
                        "train_share_pct": train_shares[d - 1],
                    }
                )
            for choice in selections[selections.status.eq("matched")].itertuples():
                if abs(choice.actual_loss_pct - 5) > 0.02 + 1e-10:
                    raise AssertionError("Saved selection violates the fixed budget")
                k = int(choice.top_k)
                before = baseline[mask, :k]
                after = archive[f"{choice.method}_target_top{k}"][mask, :k]
                old = percentage_distribution(
                    np.bincount(deciles[before].ravel(), minlength=11)[1:11]
                )
                new = percentage_distribution(
                    np.bincount(deciles[after].ravel(), minlength=11)[1:11]
                )
                tv_before, tv_after = (
                    total_variation_pp(train_shares, old),
                    total_variation_pp(train_shares, new),
                )
                alignments.append(
                    {
                        **prefix,
                        "method": choice.method,
                        "top_k": k,
                        "parameter_value": choice.parameter_value,
                        "global_ndcg_loss_pct": choice.actual_loss_pct,
                        "tv_before_pp": tv_before,
                        "tv_after_pp": tv_after,
                        "tv_improvement_pp": tv_before - tv_after,
                        "train_decile1_pct": train_shares[0],
                        "baseline_decile1_pct": old[0],
                        "steered_decile1_pct": new[0],
                        "train_long_tail_pct": train_tail,
                        "baseline_long_tail_pct": float(100 * tail[before].mean()),
                        "steered_long_tail_pct": float(100 * tail[after].mean()),
                    }
                )
    if hashlib.sha256(ranking_path.read_bytes()).hexdigest() != original_hash:
        raise AssertionError("Historical rankings changed")
    pd.DataFrame(distributions).to_csv(
        destination / "train_distribution.tsv", sep="\t", index=False
    )
    result = pd.DataFrame(alignments)
    result.to_csv(destination / "train_alignment.tsv", sep="\t", index=False)
    (destination / "train_alignment_metadata.json").write_text(
        json.dumps(
            {
                "ranking_source": str(ranking_path),
                "rankings_sha256": original_hash,
                "train_split": metadata["train_split"],
                "train_sha256": hashlib.sha256(
                    Path(metadata["train_split"]).read_bytes()
                ).hexdigest(),
                "history_weighting": "One count per observed train pair; pooled within the same evaluation users; ratings ignored",
                "distance": "TV in percentage points = half the sum of absolute gaps over the ten item deciles",
                "scope": "Aggregate group alignment only; longer histories contribute more train pairs",
                "no_new_rankings_or_parameter_selection": True,
                "limitations": "Observed consumption reflects exposure, not pure preference; no per-user calibration or significance claim",
            },
            indent=2,
        )
        + "\n"
    )
    return pd.DataFrame(distributions)
