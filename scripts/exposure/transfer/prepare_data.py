"""Data of the transfer check: a random MovieLens100K split.

The exposure search chose every method on the validation of three datasets. On
MovieLens100K the temporal per-user split makes the validation much less
popular than the train, so the gains there may come from the drift of the
split rather than from the methods. This script builds the split of the
check and never trains or evaluates anything.

``ml100k`` takes the interactions of the frozen temporal split of
MovieLens100K and reassigns them at random inside each user, keeping the same
users, the same items and the same number of train, validation and test
interactions per user. Only the order changes. A random permutation can leave
a rare item without train interactions, which the temporal split never does
(its preparation drops cold held-out items). Such an item gets one of its
held-out interactions swapped with a train interaction of the same user whose
item keeps at least one other train interaction, so per-user counts and the
item set do not change. The number of swaps is recorded.

``shares`` writes the long-tail share of the train, validation and test
interactions of the new split next to those of the original splits, with the
short-head computed on each train as in the evaluator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.exposure import harness
from scripts.exposure.transfer import common
from scripts.steering.item_steering_mvp import compute_head_tail

# --------------------------------------------------------------------------
# Random MovieLens100K split with the per-user counts of the temporal split


def matched_random_split(frames: dict, seed: int) -> tuple[dict, dict]:
    """Shuffle each user's interactions over the parts, keeping per-user counts."""
    rng = np.random.default_rng(seed)
    names = ("train", "validation", "test")
    pool = pd.concat([frames[n].assign(part=n) for n in names], ignore_index=True)
    pool = pool.sort_values(["uidx", "part"], kind="stable", ignore_index=True)
    counts = {n: frames[n].groupby("uidx").size() for n in names}
    order = []
    labels = []
    for user, group in pool.groupby("uidx", sort=True):
        index = group.index.to_numpy()[rng.permutation(len(group))]
        sizes = [int(counts[n].get(user, 0)) for n in names]
        order.append(index)
        labels.extend(np.repeat(names, sizes).tolist())
    order = np.concatenate(order)
    shuffled = pool.loc[order].reset_index(drop=True)
    shuffled["part"] = labels
    swaps = 0
    n_items = int(pool.iidx.max()) + 1
    while True:
        train_counts = np.bincount(
            shuffled.iidx[shuffled.part == "train"], minlength=n_items
        )
        cold = np.flatnonzero(train_counts == 0)
        if not len(cold):
            break
        item = int(rng.choice(cold))
        held = shuffled.index[(shuffled.iidx == item) & (shuffled.part != "train")]
        moved = False
        for row in rng.permutation(held.to_numpy()):
            user = shuffled.uidx[row]
            donors = shuffled.index[
                (shuffled.uidx == user)
                & (shuffled.part == "train")
                & (train_counts[shuffled.iidx] >= 2)
            ].to_numpy()
            if len(donors):
                donor = int(rng.choice(donors))
                shuffled.loc[[row, donor], "part"] = [
                    "train",
                    shuffled.part[row],
                ]
                swaps += 1
                moved = True
                break
        if not moved:
            raise ValueError(f"Item {item} cannot enter the train")
    result = {
        n: shuffled[shuffled.part == n].drop(columns="part").reset_index(drop=True)
        for n in names
    }
    for n in names:
        if not result[n].groupby("uidx").size().equals(counts[n]):
            raise AssertionError("Per-user counts changed")
    if result["train"].iidx.nunique() != n_items:
        raise AssertionError("An item has no train interaction")
    return result, {"swaps": swaps}


def ml100k() -> None:
    recipe = common.recipe("ml100k_temporal")
    source = Path(recipe["source"])
    frames, _ = common.read_split(source, recipe["inputs"], test=True)
    split, info = matched_random_split(frames, common.SPLIT_SEED)
    directory = common.SOURCES[common.ML_GROUP]
    if (directory / "manifest.json").exists():
        raise ValueError(f"{directory} exists; remove it to rebuild the split")
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in split.items():
        frame.to_csv(directory / f"{name}.tsv", sep="\t", index=False)
    original = json.loads((source / "manifest.json").read_text())
    manifest = {
        "dataset": "movielens_100k",
        "split": "random_matched_to_temporal",
        "split_seed": common.SPLIT_SEED,
        "temporal_source": recipe["source"],
        "temporal_split_sha256": recipe["inputs"],
        "n_users": original["n_users"],
        "n_items": original["n_items"],
        "sizes": {n: len(f) for n, f in split.items()},
        "rule": (
            "Per user, the interactions of the temporal train, validation and "
            "test are permuted at random and reassigned with the same counts. "
            "Items left without train interactions swap one held-out interaction "
            "with a train interaction of the same user whose item keeps another "
            "train interaction."
        ),
        "swaps": info["swaps"],
        "split_sha256": {n: harness.sha(directory / f"{n}.tsv") for n in split},
    }
    harness.write_json(directory / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


# --------------------------------------------------------------------------
# Long-tail shares of the interactions


def tail_shares(group: str, source: Path, partition: dict | None = None) -> dict:
    frames = {
        n: pd.read_csv(source / f"{n}.tsv", sep="\t")
        for n in ("train", "validation", "test")
    }
    n_items = int(json.loads((source / "manifest.json").read_text())["n_items"])
    counts = torch.from_numpy(
        np.bincount(frames["train"].iidx, minlength=n_items).astype(np.float64)
    )
    if partition is None:
        head, tail = compute_head_tail(counts, 0.8)
        tail = tail.numpy()
    else:
        tail = np.asarray(partition["tail"])
    mask = np.zeros(n_items, dtype=bool)
    mask[tail] = True
    row = {"group": group, "items": n_items, "tail_items": int(mask.sum())}
    for name, frame in frames.items():
        row[f"{name}_interactions"] = len(frame)
        row[f"{name}_tail_share"] = float(mask[frame.iidx.to_numpy()].mean())
    return row


def shares() -> None:
    rows = []
    for group in ("ml100k_temporal", "amazon_temporal", "lastfm_provided"):
        recipe = common.recipe(group)
        rows.append(
            tail_shares(group, Path(recipe["source"]), recipe["partition"])
        )
    rows.append(tail_shares(common.ML_GROUP, common.SOURCES[common.ML_GROUP]))
    table = pd.DataFrame(rows)
    harness.write_table(table, common.OUT / "tail_shares.tsv")
    print(table.to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("ml100k", "shares"))
    args = parser.parse_args()
    if args.step == "ml100k":
        ml100k()
    else:
        shares()


if __name__ == "__main__":
    main()
