#!/usr/bin/env python3
"""Record all strict Linux/Mac baseline discrepancies without publishing curves.

This is diagnostic only: identical evaluator/tolerances, no relaxed acceptance,
no alpha selection or training, and no changes to official HPO artifacts.
"""

from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from scripts.steering import refresh_grid32_report_curves as curves


def main():
    torch.set_num_threads(2)
    output = curves.OUT / "diagnostics"
    output.mkdir(exist_ok=True)
    differences, inputs = [], []
    for group, model in curves.GROUPS:
        official = pd.read_csv(
            curves.BASELINES / group / model / "test_baselines.tsv", sep="\t"
        )
        for seed in curves.SEEDS:
            source, _ = curves.source_for(group, model, seed)
            _, _, train = curves.old.load_train(source)
            val = pd.read_csv(source / "validation.tsv", sep="\t")
            seen = train + sparse.csr_matrix(
                (np.ones(len(val), dtype=np.float32), (val.uidx, val.iidx)),
                shape=train.shape,
            )
            case = SimpleNamespace(
                path=source,
                shape=train.shape,
                counts=torch.from_numpy(np.asarray(train.sum(0)).ravel()).float(),
            )
            curves.use_frozen_train_partition(case, group)
            state = torch.load(
                source / "checkpoint.pt", map_location="cpu", weights_only=False
            )
            with torch.no_grad():
                ranks = curves.old.ranks(state["users"], state["items"], seen).numpy()
            frame, _ = curves.study.evaluate_rankings(
                case,
                {"baseline": ranks},
                pd.read_csv(source / "test.tsv", sep="\t"),
                {"baseline": dict(method="baseline", alpha=0.0)},
                {"baseline": np.zeros(len(ranks))},
                {"baseline": 0.0},
            )
            changed = []
            for _, row in frame.iterrows():
                original = official[
                    official.seed.eq(seed) & official.top_k.eq(row.top_k)
                ].iloc[0]
                for metric in curves.old.RELATIVE:
                    if not np.isclose(
                        original[metric],
                        row[metric],
                        rtol=1e-7,
                        atol=1e-10,
                        equal_nan=True,
                    ):
                        record = dict(
                            group=group,
                            model=model,
                            seed=seed,
                            top_k=int(row.top_k),
                            metric=metric,
                            original=float(original[metric]),
                            local=float(row[metric]),
                            strict_failure=bool(
                                row.top_k == 10 or metric == "nDCG_binary"
                            ),
                        )
                        differences.append(record)
                        changed.append(record)
            if changed:
                np.savez_compressed(
                    output / f"local_{group}_{model}_s{seed}_baseline.npz", ranks=ranks
                )
            inputs.append(
                dict(
                    group=group,
                    model=model,
                    seed=seed,
                    source=curves.source_hashes(source),
                )
            )
            print(group, model, seed, "discrepancies", len(changed), flush=True)
    pd.DataFrame(differences).to_csv(
        output / "baseline_differences.tsv", sep="\t", index=False
    )
    (output / "baseline_diagnosis.json").write_text(
        json.dumps(
            dict(
                checked=len(inputs),
                strict_failures=sum(d["strict_failure"] for d in differences),
                differences=differences,
                inputs=inputs,
                tolerances=dict(rtol=1e-7, atol=1e-10),
                diagnostic_only=True,
                acceptance_criteria_changed=False,
                new_training=False,
                device="cpu",
                threads=2,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
