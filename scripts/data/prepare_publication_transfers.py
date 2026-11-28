#!/usr/bin/env python3
"""Prepare a new music-domain transfer and a strictly global-time split.

The third LastFM column is retained as source_value but is not interpreted as
a timestamp or relevance grade. Like the official loader, only user/item IDs
define binary implicit interactions. No extra k-core filtering is applied.
"""

from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.steering import run_posthoc_discovery as old

OUT = old.ROOT / "experiments/steering/publication_study/transfer_sources"


def save_case(name, dataset, split, frames, source_metadata):
    out = OUT / name
    if (out / "manifest.json").exists():
        print("existing transfer", name)
        return out
    out.mkdir(parents=True, exist_ok=True)
    train = frames["train"]
    umap = {u: i for i, u in enumerate(sorted(train.user_id.unique()))}
    imap = {v: i for i, v in enumerate(sorted(train.item_id.unique()))}
    removed = {}
    sizes = {}
    pairs = []
    for part, frame in frames.items():
        if frame.duplicated(["user_id", "item_id"]).any():
            raise ValueError("Duplicate source pair")
        keep = frame.user_id.isin(umap) & frame.item_id.isin(imap)
        removed[part] = int((~keep).sum())
        frame = frame[keep].copy()
        frame["uidx"] = frame.user_id.map(umap)
        frame["iidx"] = frame.item_id.map(imap)
        if "rating" not in frame.columns:
            frame["rating"] = 1.0
        frame.to_csv(out / f"{part}.tsv", sep="\t", index=False)
        sizes[part] = len(frame)
        pairs.extend((frame.uidx * len(imap) + frame.iidx).tolist())
    if len(set(pairs)) != len(pairs):
        raise ValueError("Overlapping split")
    manifest = {
        "dataset": dataset,
        "split": split,
        "seed": 42,
        "split_seed": 20261006,
        "n_users": len(umap),
        "n_items": len(imap),
        "sizes": sizes,
        "cold_interactions_removed": removed,
        "objective": "paired",
        "epochs": 0,
        "embedding_dim": 64,
        "source": source_metadata,
        "split_sha256": {k: old.digest(out / f"{k}.tsv") for k in frames},
    }
    old.save_json(out / "manifest.json", manifest)
    print(name, json.dumps(manifest, indent=2), flush=True)
    return out


LASTFM_URL = "https://raw.githubusercontent.com/gusye1234/LightGCN-PyTorch/master/data/lastfm/"


def provenance(raw):
    """The saved provenance.json, or the same record built from data1.txt and test1.txt."""
    path = raw / "provenance.json"
    if path.exists():
        return json.loads(path.read_text())
    return [{"name": name, "url": LASTFM_URL + name, "sha256": old.digest(raw / name),
             "bytes": (raw / name).stat().st_size} for name in ("data1.txt", "test1.txt")]


def main():
    raw = old.ROOT / "datasets/raw/lastfm_lightgcn"
    train = pd.read_csv(
        raw / "data1.txt",
        sep="\t",
        header=None,
        names=["user_id", "item_id", "source_value"],
    )
    test = pd.read_csv(
        raw / "test1.txt",
        sep="\t",
        header=None,
        names=["user_id", "item_id", "source_value"],
    )
    rng = np.random.default_rng(20261006)
    tr = []
    va = []
    for _, g in train.groupby("user_id", sort=True):
        g = g.iloc[rng.permutation(len(g))]
        held = min(len(g) - 1, max(1, math.ceil(0.125 * len(g))))
        if held:
            tr.append(g.iloc[held:])
            va.append(g.iloc[:held])
        else:
            tr.append(g)
    save_case(
        "lastfm_official_random_validation20261006",
        "lastfm",
        "provided_test_random_validation",
        {"train": pd.concat(tr), "validation": pd.concat(va), "test": test},
        {
            "provenance": provenance(raw),
            "timestamp_available": False,
            "official_loader": "https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/dataloader.py",
        },
    )
    source = old.ROOT / "datasets/movielens_100k.tsv"
    df = pd.read_csv(source, sep="\t")
    cut1, cut2 = np.quantile(df.timestamp, [0.75, 0.85])
    frames = {
        "train": df[df.timestamp < cut1],
        "validation": df[(df.timestamp >= cut1) & (df.timestamp < cut2)],
        "test": df[df.timestamp >= cut2],
    }
    if not frames["train"].timestamp.max() < frames["validation"].timestamp.min():
        raise ValueError("Global time violation")
    if not frames["validation"].timestamp.max() < frames["test"].timestamp.min():
        raise ValueError("Global time violation")
    save_case(
        "movielens_100k_global_time_75_85",
        "movielens_100k",
        "global_temporal",
        frames,
        {
            "sha256": old.digest(source),
            "cutoffs": [float(cut1), float(cut2)],
            "timestamp_available": True,
        },
    )


if __name__ == "__main__":
    main()
