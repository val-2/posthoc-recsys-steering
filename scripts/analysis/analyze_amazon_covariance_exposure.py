#!/usr/bin/env python3
"""Trace where Amazon top-10 exposure moves under covariance-aware steering.

This diagnostic tests whether lower ARP at lambda=0.50 represents new
long-tail exposure or a shift within the short-head. It reuses the frozen
checkpoint and split; popularity bands are defined using train counts only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.steering import item_steering_mvp as steering
from scripts.steering import run_covariance_aware_attenuation as experiment
from scripts.steering.run_popularity_axis_attenuation import popularity_axis


def main() -> None:
    out_dir = experiment.AMAZON_OUT_DIR
    run_dir = out_dir / "runs" / experiment.AMAZON_RUN_ID
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    train, test, _, _ = steering.load_split(
        Path(metadata["train_split"]), Path(metadata["test_split"])
    )
    state = torch.load(metadata["checkpoint"], map_location="cpu", weights_only=False)[
        "state_dict"
    ]
    users = state["user_embedding.weight"].float()
    items = state["item_embedding.weight"][:-1].float()
    counts = torch.bincount(
        torch.as_tensor(train.iidx.to_numpy().copy()), minlength=len(items)
    ).float()
    head, tail = steering.compute_head_tail(counts, steering.POP_RATIO)
    b = popularity_axis(items, head, tail).double()
    geometry = experiment.geometry(items, counts, b)
    user_factor = ((users.double() @ geometry["c"]) / geometry["d"]).float()
    item_factor = (geometry["x"] @ geometry["w"]).float()
    valid = experiment.sparse_eval_context(test, len(users), len(items))["valid"]

    seen = train.sort_values("uidx")
    seen_users = seen.uidx.to_numpy()
    seen_items = seen.iidx.to_numpy()
    boundaries = np.searchsorted(seen_users, np.arange(len(users) + 1))
    pieces = {0.0: [], 0.5: []}
    for start in range(0, len(users), 256):
        end = min(start + 256, len(users))
        scores = users[start:end] @ items.T
        lo, hi = boundaries[start], boundaries[end]
        scores[
            torch.as_tensor((seen_users[lo:hi] - start).copy()),
            torch.as_tensor(seen_items[lo:hi].copy()),
        ] = float("-inf")
        correction = user_factor[start:end, None] * item_factor[None, :]
        for strength in pieces:
            pieces[strength].append(
                torch.topk(scores - strength * correction, steering.K, dim=1).indices
            )
    topk = {
        strength: torch.cat(chunks)[torch.as_tensor(valid)].numpy()
        for strength, chunks in pieces.items()
    }

    # The first band crosses 20% of train interaction mass; the head crosses 80%.
    order = torch.argsort(counts, descending=True)
    cumulative = torch.cumsum(counts[order], dim=0)
    cutoff_20 = int(torch.where(cumulative > 0.20 * counts.sum())[0][0])
    bands = np.zeros(len(items), dtype=np.int8)
    bands[order[cutoff_20 + 1 : len(head)].numpy()] = 1
    bands[tail.numpy()] = 2
    names = ("top 20% interaction mass", "short-head 20-80%", "long-tail")

    baseline, steered = topk[0.0], topk[0.5]
    removed, added = [], []
    for before, after in zip(baseline, steered):
        before_set, after_set = set(before), set(after)
        removed.extend(before_set - after_set)
        added.extend(after_set - before_set)
    removed = np.asarray(removed, dtype=np.int64)
    added = np.asarray(added, dtype=np.int64)
    before_counts = np.bincount(bands[baseline.ravel()], minlength=3)
    after_counts = np.bincount(bands[steered.ravel()], minlength=3)
    removed_counts = np.bincount(bands[removed], minlength=3)
    added_counts = np.bincount(bands[added], minlength=3)
    assert np.array_equal(after_counts - before_counts, added_counts - removed_counts)

    cached = pd.read_csv(run_dir / "results.tsv", sep="\t")
    for strength, recs in topk.items():
        row = cached[
            cached.method.eq("covariance_aware") & cached["lambda"].eq(strength)
        ].iloc[0]
        assert np.isclose(np.mean(bands[recs] == 2), row.APLT, atol=1e-7)
        assert np.isclose(counts[torch.as_tensor(recs)].mean(), row.ARP, atol=1e-4)

    table = pd.DataFrame(
        {
            "band": names,
            "n_items": np.bincount(bands, minlength=3),
            "baseline_exposures": before_counts,
            "covariance_aware_w_lambda_0p50_exposures": after_counts,
            "net_exposure_change": after_counts - before_counts,
            "removed_from_top10": removed_counts,
            "added_to_top10": added_counts,
        }
    )
    path = out_dir / "covariance_aware_w_popularity_bands_lambda_0p50.tsv"
    table.to_csv(path, sep="\t", index=False)
    print(table.to_string(index=False))
    print(
        f"Users: {len(valid)}; recommendations: {baseline.size}; replaced: {len(removed)}"
    )
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
