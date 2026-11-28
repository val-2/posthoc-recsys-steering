#!/usr/bin/env python3
"""Freeze the best known validation configuration and verify full training caps."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from scripts.training import train_publication_backbones as train
from scripts.steering import run_posthoc_discovery as old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for name in args.source:
        source = Path(name) if Path(name).is_absolute() else old.OUT / name
        selection = json.loads(
            (train.OUT / f"{source.name}_bpr_selection.json").read_text()
        )
        plan = json.loads((train.OUT / f"{source.name}_bpr_plan.json").read_text())
        win = selection["winner"]
        hp = {key: win[key] for key in ("dim", "lr", "reg", "negative")}
        max_epochs = plan["max_epochs"]
        origin = "grid"
        if (source / "checkpoint.pt").exists():
            state = torch.load(
                source / "checkpoint.pt", map_location="cpu", weights_only=False
            )
            if state["validation_ndcg"] > win["validation_ndcg"]:
                hp = dict(train.BPR_GRID[0])
                origin = "original baseline retained by validation"
                max_epochs = max(
                    max_epochs,
                    json.loads((source / "manifest.json").read_text())["epochs"],
                )
        if origin == "grid":
            timing = json.loads(
                (Path(win["path"]) / "training_selection.json").read_text()
            )
            if timing["epoch"] >= 0.8 * max_epochs:
                max_epochs = max(300, max_epochs)
        hp["patience"] = max_epochs + 1
        locked = {
            "hyperparameters": hp,
            "max_epochs": max_epochs,
            "origin": origin,
            "source": source.name,
            "test_used": False,
            "seeds": list(train.SEEDS),
        }
        old.save_json(train.OUT / f"{source.name}_bpr_locked_plan.json", locked)
        runs = []
        for seed in train.SEEDS:
            path, _ = train.train(source, "bpr", hp, "locked", seed, max_epochs)
            runs.append(str(path))
        old.save_json(
            train.OUT / f"{source.name}_bpr_locked_replicas.json",
            {"runs": runs, **locked},
        )


if __name__ == "__main__":
    main()
