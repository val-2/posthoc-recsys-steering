#!/usr/bin/env python3
"""Build the published Amazon Video Games 2014 5-core for temporal BPR tests.

The full ratings-only file is too sparse for full-catalog evaluation here.
Iterative 5-core filtering retains users and items with at least five ratings,
without using test outcomes to decide which remaining ratings are positive.
"""

from __future__ import annotations

import json
from pathlib import Path

import narwhals as nw
import pandas as pd
from warprec.data.filtering import IterativeKCore


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "datasets/raw/ratings_Video_Games_2014.csv"
OUTPUT = ROOT / "datasets/amazon_video_games_2014_5core.tsv"
METADATA = ROOT / "datasets/amazon_video_games_2014_5core.json"
USER_MAP = ROOT / "datasets/amazon_video_games_2014_5core_users.tsv"
ITEM_MAP = ROOT / "datasets/amazon_video_games_2014_5core_items.tsv"


def five_core(data: pd.DataFrame) -> pd.DataFrame:
    """Keep users and items with at least five ratings, repeating until stable."""
    frame = nw.from_native(data, eager_only=True)
    return nw.to_native(IterativeKCore(min_interactions=5)(frame))


def main() -> None:
    data = pd.read_csv(
        SOURCE,
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype={
            "user_id": "string",
            "item_id": "string",
            "rating": "float32",
            "timestamp": "int64",
        },
    )
    if data.isna().any().any() or data.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Unexpected missing value or duplicate user-item rating")
    original = {
        "ratings": len(data),
        "users": data.user_id.nunique(),
        "items": data.item_id.nunique(),
    }
    data = five_core(data)
    if data.user_id.value_counts().min() < 5 or data.item_id.value_counts().min() < 5:
        raise AssertionError("5-core property failed")
    if len(data) != 231_780:
        raise AssertionError(f"Expected published 5-core size, got {len(data)}")
    # WarpRec's local TSV reader infers numeric IDs, so store reversible maps.
    for column, map_path in (("user_id", USER_MAP), ("item_id", ITEM_MAP)):
        original_ids = sorted(data[column].unique())
        mapping = pd.DataFrame({column: original_ids, "original_id": original_ids})
        mapping[column] = range(len(mapping))
        data[column] = data[column].map(dict(zip(original_ids, mapping[column])))
        mapping.to_csv(map_path, sep="\t", index=False)
    data.to_csv(OUTPUT, sep="\t", index=False)
    metadata = {
        "purpose": "Keep full-catalog temporal evaluation feasible while retaining a standard published Amazon subset.",
        "source": "https://jmcauley.ucsd.edu/data/amazon/index_2014.html",
        "source_file": str(SOURCE),
        "filter": "Iteratively retain users and items with at least five ratings until convergence.",
        "id_mapping": "Original IDs sorted lexicographically and mapped to zero-based integers; reversible TSV maps are saved alongside this dataset.",
        "original": original,
        "filtered": {
            "ratings": len(data),
            "users": data.user_id.nunique(),
            "items": data.item_id.nunique(),
        },
        "caveat": "5-core selection uses the complete historical dataset; temporal splitting is applied afterward.",
    }
    METADATA.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
