#!/usr/bin/env python3
"""Check the item/user duality of the existing linear attenuations.

This is an algebraic audit, not a new method or an accuracy experiment. Frozen
checkpoints and the existing train-only geometry are reused. Compare explicit
item transforms with user transforms plus their per-user score offset, and
check top-10/top-20 on the same unseen candidates. The optional norm-preserving
audit checks the score rescaling and its limits in a separate output directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.steering import run_covariance_aware_attenuation as attenuation

OUT_DIR = attenuation.ROOT / "experiments/steering/item_user_equivalence"
STRENGTHS = (0.0, 0.1, 0.2, 0.5, 1.0)


def equivalent_transforms(
    users: torch.Tensor,
    items: torch.Tensor,
    read_direction: torch.Tensor,
    shift_direction: torch.Tensor,
    denominator: float | torch.Tensor,
    strength: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return both rank-one representations and the item-side score offset."""
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    if (
        not torch.isfinite(torch.as_tensor(denominator))
        or abs(float(denominator)) < 1e-10
    ):
        raise ValueError("Nonfinite or degenerate denominator")
    mean = items.mean(dim=0)
    item_factor = (items - mean) @ read_direction / denominator
    user_factor = users @ shift_direction / denominator
    transformed_items = items - strength * item_factor[:, None] * shift_direction
    transformed_users = users - strength * user_factor[:, None] * read_direction
    offset = strength * user_factor * (mean @ read_direction)
    return transformed_items, transformed_users, offset


def ranking_comparison(first, second, seen):
    """Compare order and item sets on identical unseen candidates."""
    first, second = (
        first.masked_fill(seen, -torch.inf),
        second.masked_fill(seen, -torch.inf),
    )
    first_top = first.topk(21, dim=1).indices
    second_top = second.topk(21, dim=1).indices
    values = first.gather(1, first_top)
    row = {}
    for k in (10, 20):
        a, b = first_top[:, :k], second_top[:, :k]
        row[f"top{k}_identical_order_users_pct"] = float(
            (a == b).all(1).double().mean() * 100
        )
        row[f"top{k}_shared_items_pct"] = float(
            (a[:, :, None] == b[:, None, :]).any(2).double().mean() * 100
        )
        row[f"top{k}_max_disagreement_score_gap"] = float(
            (first.gather(1, a) - first.gather(1, b)).abs().max()
        )
        row[f"top{k}_min_boundary_gap"] = float((values[:, k - 1] - values[:, k]).min())
    return row


def compare_scores(users, items, read, shift, denominator, strength, seen):
    transformed_items, transformed_users, offset = equivalent_transforms(
        users, items, read, shift, denominator, strength
    )
    item_scores = users @ transformed_items.T
    user_scores = transformed_users @ items.T
    error = item_scores - user_scores - offset[:, None]
    row = {
        "max_abs_score_identity_error": float(error.abs().max()),
        "max_abs_score_value": float(item_scores.abs().max()),
        "max_abs_offset": float(offset.abs().max()),
        "max_offset_spread_error": float(
            (
                (item_scores - user_scores).amax(dim=1)
                - (item_scores - user_scores).amin(dim=1)
            ).max()
        ),
    }
    # The offset is deliberately NOT added: constant per user, irrelevant to order.
    row.update(ranking_comparison(item_scores, user_scores, seen))
    for k in (10, 20):
        if (
            row[f"top{k}_max_disagreement_score_gap"]
            > 2 * float(error.abs().max()) + 1e-12
        ):
            raise AssertionError(
                "Ranking difference exceeds the numerical score-error bound"
            )
    return row


def norm_preserving_factors(items, axis, strength):
    """Reuse the production transform, including its near-zero safeguard."""
    linear_items = attenuation.attenuate_axis(
        items, axis, strength, preserve_norm=False
    )
    transformed = attenuation.attenuate_axis(items, axis, strength, preserve_norm=True)
    intermediate_norm = linear_items.norm(dim=1)
    scale = items.norm(dim=1) / intermediate_norm.clamp(min=attenuation.steering.EPS)
    # The production null transform is the identity, including zero embeddings.
    if abs(strength) <= attenuation.steering.EPS:
        scale = torch.ones_like(scale)
    return linear_items, transformed, scale, intermediate_norm


def compare_norm_preserving(users, items, axis, strength, seen):
    linear_items, transformed, scale, intermediate_norm = norm_preserving_factors(
        items, axis, strength
    )
    _, user_transform, offset = equivalent_transforms(
        users, items, axis, axis, 1.0, strength
    )
    actual = users @ transformed.T
    user_scores = user_transform @ items.T
    reconstructed = scale[None, :] * (user_scores + offset[:, None])
    coordinates = items @ axis
    intermediate_coordinates = linear_items @ axis
    original_residual = items - coordinates[:, None] * axis
    transformed_coordinates = transformed @ axis
    transformed_residual = transformed - transformed_coordinates[:, None] * axis
    # Compare to the old linear user formula, not to another equally valid NP representation.
    row = {
        f"linear_user_{key}": value
        for key, value in ranking_comparison(actual, user_scores, seen).items()
    }
    row.update(
        {
            f"full_formula_{key}": value
            for key, value in ranking_comparison(actual, reconstructed, seen).items()
        }
    )
    row.update(
        {
            f"offset_omitted_{key}": value
            for key, value in ranking_comparison(
                actual, scale[None, :] * user_scores, seen
            ).items()
        }
    )
    row.update(
        {
            "max_abs_full_score_identity_error": float(
                (actual - reconstructed).abs().max()
            ),
            "max_abs_norm_error": float(
                (transformed.norm(dim=1) - items.norm(dim=1)).abs().max()
            ),
            "min_intermediate_norm": float(intermediate_norm.min()),
            "items_below_epsilon": int(
                (intermediate_norm < attenuation.steering.EPS).sum()
            ),
            "scale_min": float(scale.min()),
            "scale_median": float(scale.median()),
            "scale_max": float(scale.max()),
            "max_variable_offset_spread": float(
                offset.abs().max() * (scale.max() - scale.min())
            ),
            "max_abs_linear_coordinate_compression_error": float(
                (
                    intermediate_coordinates
                    - ((1 - strength) * coordinates + strength * coordinates.mean())
                )
                .abs()
                .max()
            ),
            "max_abs_np_coordinate_compression_error": float(
                (
                    transformed_coordinates
                    - ((1 - strength) * coordinates + strength * coordinates.mean())
                )
                .abs()
                .max()
            ),
            "max_abs_orthogonal_change": float(
                (transformed_residual - original_residual).abs().max()
            ),
            "max_abs_scaled_orthogonal_identity_error": float(
                (transformed_residual - scale[:, None] * original_residual).abs().max()
            ),
            "coordinate_std_linear": float(
                intermediate_coordinates.std(unbiased=False)
            ),
            "coordinate_std_np": float(transformed_coordinates.std(unbiased=False)),
            "max_abs_linear_user_offset_identity_error": float(
                (users @ linear_items.T - user_scores - offset[:, None]).abs().max()
            ),
        }
    )
    if row["max_abs_full_score_identity_error"] > 1e-10:
        raise AssertionError("Norm-preserving score identity failed")
    return row


def run_one(run, sample_users, norm_preserving=False):
    source = attenuation.topk_source(run) / "metadata.json"
    metadata = json.loads(source.read_text())
    train, test, raw_users, raw_items = attenuation.steering.load_split(
        Path(metadata["train_split"]), Path(metadata["test_split"])
    )
    state = torch.load(metadata["checkpoint"], map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    users = state["user_embedding.weight"].float()
    items = state["item_embedding.weight"][:-1].float()
    if len(users) != len(raw_users) or len(items) != len(raw_items):
        raise ValueError("Checkpoint/split mismatch")
    counts = torch.bincount(
        torch.as_tensor(train.iidx.to_numpy().copy()), minlength=len(items)
    ).float()
    head, tail = attenuation.steering.compute_head_tail(
        counts, attenuation.steering.POP_RATIO
    )
    b = attenuation.popularity_axis(items, head, tail).double()
    if norm_preserving:
        # Enforce the theoretical unit-axis hypothesis in float64, without changing stored runs.
        b = b / b.norm()
    geom = attenuation.geometry(items, counts, b)
    valid = np.sort(test.uidx.unique())
    selected = np.sort(
        np.random.default_rng(42).choice(
            valid, min(sample_users, len(valid)), replace=False
        )
    )
    seen = torch.zeros((len(selected), len(items)), dtype=torch.bool)
    local = np.searchsorted(selected, train.uidx.to_numpy())
    included = np.isin(train.uidx.to_numpy(), selected)
    seen[local[included], train.iidx.to_numpy()[included]] = True
    if (len(items) - seen.sum(1) < 21).any():
        raise ValueError("Insufficient unseen candidates for cutoff checks")
    specs = {
        "axis_original": (b, b, 1.0),
        "axis_matched": (b, geom["c"], geom["bc"]),
        "covariance_aware": (geom["w"], geom["c"], geom["d"]),
    }
    rows = []
    for dtype in (
        (torch.float64,) if norm_preserving else (torch.float64, torch.float32)
    ):
        u, q = users[selected].to(dtype), items.to(dtype)
        for method, (read, shift, denominator) in (
            [("axis_attenuation_norm_preserve", specs["axis_original"])]
            if norm_preserving
            else specs.items()
        ):
            for strength in STRENGTHS:
                result = (
                    compare_norm_preserving(u, q, read, strength, seen)
                    if norm_preserving
                    else compare_scores(
                        u,
                        q,
                        read.to(dtype),
                        shift.to(dtype),
                        torch.as_tensor(denominator).to(dtype),
                        strength,
                        seen,
                    )
                )
                if (
                    not norm_preserving
                    and dtype == torch.float64
                    and result["max_abs_score_identity_error"] > 1e-10
                ):
                    raise AssertionError(
                        f"Algebraic score identity failed: {run['run_id']}, {method}"
                    )
                rows.append(
                    {
                        "run_id": run["run_id"],
                        "dataset": run["dataset"],
                        "split": run["split"],
                        "seed": run["seed"],
                        "method": method,
                        "lambda": strength,
                        "dtype": str(dtype),
                        "sample_users": len(selected),
                        "catalog_items": len(items),
                        **result,
                    }
                )
    return rows, {
        "run": run,
        "source_metadata": str(source),
        "checkpoint": metadata["checkpoint"],
        "train_split": metadata["train_split"],
        "test_split": metadata["test_split"],
        "sample_user_indices": selected.tolist(),
        "valid_users": len(valid),
        "axis_norm": float(b.norm()),
        "axis_float64_renormalized": norm_preserving,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--sample-users", type=int, default=128)
    parser.add_argument(
        "--norm-preserving",
        action="store_true",
        help="Audit norm-restoration score identities separately; leave the linear audit unchanged",
    )
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = OUT_DIR / "norm_preserving" if args.norm_preserving else OUT_DIR
    if args.sample_users < 1:
        parser.error("--sample-users must be positive")
    torch.set_num_threads(4)
    rows, metadata = [], []
    for run in [
        *attenuation.RANDOM_HOLDOUT_RUNS,
        attenuation.TEMPORAL_RUN,
        attenuation.AMAZON_RUN,
    ]:
        print(f"Checking {run['run_id']}", flush=True)
        values, info = run_one(
            run, args.sample_users, norm_preserving=args.norm_preserving
        )
        rows.extend(values)
        metadata.append(info)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "checks.tsv", sep="\t", index=False)
    (args.out_dir / "metadata.json").write_text(
        json.dumps(
            {
                "runs": metadata,
                "strengths": STRENGTHS,
                "float64_absolute_tolerance": 1e-10,
                "scope": "all catalog items, deterministic sample of validation users; no retraining",
                "norm_preserving": args.norm_preserving,
                "float32": (
                    None
                    if args.norm_preserving
                    else "precision sensitivity of explicit item/user forms, not historical ranking replication"
                ),
            },
            indent=2,
        )
        + "\n"
    )
    readme = (
        "# Norm-preserving score audit\n"
        "Checks the existing axis attenuation, not a new covariance-aware normalized method.\n"
        "Reproduce: `uv run python -m scripts.analysis.analyze_item_user_equivalence --norm-preserving`.\n"
        "Reuses five frozen checkpoints, all items and 128 deterministic evaluation users per run.\n"
        "The axis is renormalized in float64 solely to enforce the unit-vector assumption; historical results are unchanged.\n"
        "Checks lambda 0/0.1/0.2/0.5/1, norm restoration, score formula, coordinates and orthogonal residuals.\n"
        "Compare the full NP formula, the OLD linear user formula without norm restoration, and the diagnostic that omits the rescaled offset.\n"
        "Different rankings in the latter two controls are expected, not a failure of the full NP formula.\n"
        "These fixed-lambda diagnostics do not compare effectiveness at equal nDCG loss, and do not prove that no other user vector could realize a particular ranking.\n"
        "Results: `checks.tsv`; provenance: `metadata.json`. No training, new plots or historical artifact changes.\n"
        if args.norm_preserving
        else "# Item/user equivalence audit\n"
        "Checks the existing linear attenuations, not a new recommendation method.\n"
        "Reproduce: `uv run python -m scripts.analysis.analyze_item_user_equivalence`.\n"
        "Uses five frozen checkpoints, all items and 128 deterministic sampled evaluation users per run.\n"
        "The test split selects evaluable users only; directions and means use train/checkpoint data.\n"
        "Checks lambda 0/0.1/0.2/0.5/1, explicit item and user transforms, score offsets, and top-10/top-20.\n"
        "Float64 validates the algebra; float32 measures rounding sensitivity, not exact replication of historical score-update kernels.\n"
        "Results: `checks.tsv`; provenance and sampled users: `metadata.json`. No accuracy selection or new plots.\n"
    )
    (args.out_dir / "README.md").write_text(readme)
    columns = (
        [
            "max_abs_full_score_identity_error",
            "max_abs_norm_error",
            "linear_user_top10_shared_items_pct",
            "linear_user_top20_shared_items_pct",
        ]
        if args.norm_preserving
        else [
            "max_abs_score_identity_error",
            "top10_identical_order_users_pct",
            "top20_identical_order_users_pct",
        ]
    )
    print(frame.groupby("dtype")[columns].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
