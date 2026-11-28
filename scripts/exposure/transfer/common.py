"""Paths and frozen inputs shared by the transfer check.

The transfer check evaluates the methods of the exposure search on a split the
search never saw: MovieLens100K with a random per-user split matched to the
temporal one.
Large files (downloads, splits, checkpoints) live in ``STORE``, the ``transfer/``
folder of the artifact root (``harness.ARTIFACTS``). Curves, tables and figures
live in ``OUT``, next to the results of the exposure search.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from scripts.exposure import harness
from scripts.common.softmax_gpu_common import matrix

STORE = harness.ARTIFACTS / "transfer"
RAW = STORE / "raw"
OUT = harness.OUT / "transfer"
SPLIT_SEED = 20261006
SEEDS = (42, 123, 2026, 7, 99)
MODELS = ("bpr", "mf_softmax", "lightgcn", "lightgcn_softmax")

ML_GROUP = "ml100k_random"
SOURCES = {ML_GROUP: STORE / "splits/movielens_100k_random_matched"}
# The new split reuses the frozen hyperparameters of the original dataset.
TEMPLATE = {ML_GROUP: "ml100k_temporal"}
ORIGINAL_GROUPS = ("ml100k_temporal", "lastfm_provided", "amazon_temporal")
LABELS = {
    "ml100k_temporal": "MovieLens100K temporal",
    "lastfm_provided": "LastFM",
    "amazon_temporal": "Amazon Video Games",
    ML_GROUP: "MovieLens100K random",
}


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def recipe(group: str) -> dict:
    """The frozen recipe (source, inputs, shape, partition) of an original group."""
    return harness.recipe(group)


def read_split(source: Path, inputs: dict | None, *, test: bool):
    """Read train, validation and optionally test, checking frozen hashes."""
    names = ("train", "validation", "test") if test else ("train", "validation")
    frames = {}
    for name in names:
        path = source / f"{name}.tsv"
        if inputs is not None and harness.sha(path) != inputs[name]:
            raise ValueError(f"Frozen split changed: {path}")
        frames[name] = pd.read_csv(path, sep="\t")
    manifest = read_json(source / "manifest.json")
    shape = (manifest["n_users"], manifest["n_items"])
    train = matrix(frames["train"], shape)
    if train.nnz != len(frames["train"]):
        raise ValueError("Duplicate train pair")
    return frames, train


def original_train_hashes() -> set[str]:
    """Train hashes of every original recipe, whose test phase stays closed."""
    groups = read_json(harness.MANIFEST)["datasets"]
    return {harness.recipe(group)["inputs"]["train"] for group in groups}
