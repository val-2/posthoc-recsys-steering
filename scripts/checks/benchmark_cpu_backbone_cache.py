#!/usr/bin/env python3
"""Check exact real-data CPU ranking replay and time cached validation only.

No training, selection, test targets or report writes. This measures validation
speed, not an end-to-end training speedup.
"""

import json
import statistics
import time
from pathlib import Path

import pandas as pd
import torch

from scripts.training import run_extended_backbone_search as search
from scripts.training.cpu_backbone_cache import PreparedData


def main():
    torch.set_num_threads(2)
    rows = []
    for group in ("ml100k_temporal", "ml1m_temporal"):
        for model in ("bpr", "lightgcn"):
            table = pd.read_csv(
                search.ROOT
                / "experiments/steering/max100_backbone_search"
                / group
                / model
                / "final_training.tsv",
                sep="\t",
            )
            fit = Path(table[table.seed.eq(42)].iloc[0]["path"])
            if not fit.is_absolute() or not fit.exists():
                raise FileNotFoundError(fit)
            data = PreparedData(search.source_path(group), model)
            state = torch.load(
                fit / "checkpoint.pt", map_location="cpu", weights_only=False
            )
            users, items = state["users"].float(), state["items"].float()
            ref = lambda: search.backbone.validation_score(
                users, items, data.seen, data.context
            )
            fast = lambda: data.validation_score(users, items)
            with torch.no_grad():
                if not torch.equal(
                    data.rankings(users, items),
                    search.backbone.old.ranks(users, items, data.seen),
                ):
                    raise ValueError("Real-data ranking differs")
                expected = ref()
                if expected != fast():
                    raise ValueError("Real-data validation differs")
                timings = {"reference": [], "cached": []}
                for _ in range(5):
                    for name, fn in (("reference", ref), ("cached", fast)):
                        start = time.perf_counter()
                        if fn() != expected:
                            raise ValueError("Validation changed between repeats")
                        timings[name].append(time.perf_counter() - start)
            median = {
                name: statistics.median(values) for name, values in timings.items()
            }
            rows.append(
                dict(
                    group=group,
                    model=model,
                    seed=42,
                    device="cpu",
                    identical_rankings=True,
                    identical_validation=True,
                    validation_ndcg=expected,
                    median_seconds=median,
                    validation_speedup=median["reference"] / median["cached"],
                    checkpoint_sha256=search.backbone.old.digest(fit / "checkpoint.pt"),
                )
            )
    output = (
        search.ROOT
        / "experiments/steering/matched_backbone_search/cpu_equivalence.json"
    )
    search.save_json(
        output,
        dict(
            torch=torch.__version__,
            device="cpu",
            results=rows,
            test_read=False,
            new_training=False,
        ),
    )
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
