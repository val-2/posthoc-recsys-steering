#!/usr/bin/env python3
"""CUDA-only temperature curves on the two frozen SASRec pilot checkpoints.

No training or validation selection. Reuse saved states, scoring, temperature
weights, step normalization and WarpRec metrics; replay every existing t=1 point.
"""

import fcntl
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from scripts.training import run_sasrec_gpu_pilot as pilot

common = pilot.common
OUT = pilot.OUT / "temperature_sweep"


@torch.no_grad()
def temperature_batches(users, items, window, observed):
    history = torch.sparse_csr_tensor(
        torch.tensor(window.indptr, device="cuda"),
        torch.tensor(window.indices, dtype=torch.long, device="cuda"),
        torch.ones(window.nnz, device="cuda"),
        size=window.shape,
    )
    profile = (
        torch.sparse.mm(history, items)
        / torch.tensor(np.diff(window.indptr), device="cuda")[:, None]
    )
    mask = common.SeenItems(observed, "cuda")
    batches = []
    for start in range(0, len(users), 128):
        ids = torch.arange(start, min(start + 128, len(users)), device="cuda")
        u = users[ids]
        base = u @ items.T
        mask.mask(base, ids)
        top = base.topk(200)
        if not top.values.isfinite().all():
            raise ValueError("Fewer than 200 eligible candidates")
        steps = {
            method: common.six.discovery.unit_step(
                profile[ids]
                - common.candidate_mean(top.values, items[top.indices], multiplier),
                u,
            )
            for method, multiplier in common.TEMPERATURES.items()
        }
        batches.append((base, steps))
    return batches


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / ".run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pilot.initialize()
    plan, _, _, _, _, _, window = pilot.prepared()
    selection = common.read(pilot.OUT / "selection.json")
    files = {
        str(Path(__file__).relative_to(pilot.ROOT)): common.sha(__file__),
        str((pilot.OUT / "plan.json").relative_to(pilot.ROOT)): common.sha(
            pilot.OUT / "plan.json"
        ),
        str((pilot.OUT / "analysis/curves.tsv").relative_to(pilot.ROOT)): common.sha(
            pilot.OUT / "analysis/curves.tsv"
        ),
        str(
            (pilot.OUT / "analysis/selections.json").relative_to(pilot.ROOT)
        ): common.sha(pilot.OUT / "analysis/selections.json"),
    }
    if (
        common.sha(pilot.__file__)
        != common.read(pilot.OUT / "analysis/complete.json")["code_sha256"]
    ):
        raise ValueError("The frozen SASRec runner changed")
    for module in (
        pilot,
        common,
        common.six,
        common.six.discovery,
        sys.modules[common.candidate_mean.__module__],
        sys.modules[common.GPUListEvaluator.__module__],
    ):
        source = Path(module.__file__)
        files[str(source.relative_to(pilot.ROOT))] = common.sha(source)
    for loss, row in selection.items():
        path = pilot.ROOT / row["path"] / "checkpoint.pt"
        if (
            common.sha(path)
            != common.read(path.parent / "complete.json")["outputs"]["checkpoint.pt"]
        ):
            raise ValueError("Selected checkpoint changed")
        files[str(path.relative_to(pilot.ROOT))] = common.sha(path)
    identity = dict(
        files=files,
        runtime=pilot.RUNTIME,
        temperatures=common.TEMPERATURES,
        alphas=list(common.six.PROFILE),
        no_training=True,
        no_selection=True,
    )
    if (OUT / "complete.json").exists():
        done = common.read(OUT / "complete.json")
        if done["identity"] != identity:
            raise ValueError("Existing temperature sweep has a different identity")
        for name, expected in done["outputs"].items():
            if common.sha(OUT / name) != expected:
                raise ValueError("Temperature output changed")
        print("Existing CUDA temperature sweep verified; no recomputation.")
        return
    started = time.monotonic()
    common.save(
        OUT / "execution.json",
        dict(
            pid=os.getpid(),
            started_utc=pd.Timestamp.now(tz="UTC").isoformat(),
            status="running",
            no_training=True,
        ),
    )
    frames, train = common.source_data(plan, test=True)
    observed = train + common.matrix(frames["validation"], train.shape)
    old = pd.read_csv(
        pilot.OUT / "analysis/curves.tsv", sep="\t", float_precision="round_trip"
    )
    rows, checks = [], []
    for loss in pilot.LOSSES:
        path = pilot.ROOT / selection[loss]["path"] / "checkpoint.pt"
        state = torch.load(path, map_location="cuda", weights_only=False)
        users, items = state["users"], state["items"]
        if users.dtype != torch.float32 or items.dtype != torch.float32:
            raise ValueError("Expected the saved FP32 checkpoint representations")
        batches = temperature_batches(users, items, window, observed)
        evaluator = common.GPUListEvaluator(
            frames["train"], frames["test"], frames["validation"], plan["partition"]
        )
        base_ranks = torch.cat([base.topk(20).indices for base, _ in batches])
        baselines = {r["top_k"]: r for r in evaluator.evaluate(base_ranks)}
        for method in common.TEMPERATURES:
            for alpha in common.six.PROFILE:
                ranks = (
                    base_ranks
                    if alpha == 0
                    else torch.cat(
                        [
                            (base + (alpha * steps[method]) @ items.T).topk(20).indices
                            for base, steps in batches
                        ]
                    )
                )
                values = (
                    list(baselines.values())
                    if alpha == 0
                    else evaluator.evaluate(ranks)
                )
                for row in values:
                    if method == "residual":
                        previous = old[
                            old.loss.eq(loss)
                            & old.alpha.eq(alpha)
                            & old.top_k.eq(row["top_k"])
                        ]
                        if len(previous) != 1:
                            raise ValueError(
                                "Missing original-temperature replay point"
                            )
                        for metric in common.METRICS:
                            np.testing.assert_allclose(
                                row[metric],
                                float(previous.iloc[0][metric]),
                                rtol=1e-12,
                                atol=1e-12,
                            )
                        checks.append(dict(loss=loss, alpha=alpha, top_k=row["top_k"]))
                    rows.append(
                        dict(
                            group="ml100k_temporal",
                            model="sasrec",
                            loss=loss,
                            seed=42,
                            epochs=300,
                            family="temperature",
                            method=method,
                            alpha=alpha,
                            **common.relative(row, baselines[row["top_k"]]),
                        )
                    )
            print(loss, method, "complete", flush=True)
        del state, users, items, batches, evaluator
        torch.cuda.empty_cache()
    result = pd.DataFrame(rows)
    expected = 2 * len(common.TEMPERATURES) * len(common.six.PROFILE) * 2
    if (
        len(result) != expected
        or result.duplicated(["loss", "method", "alpha", "top_k"]).any()
    ):
        raise ValueError("Incomplete or duplicated temperature grid")
    if not np.isfinite(result[list(common.METRICS)]).all().all():
        raise ValueError("Nonfinite metric")
    for name, expected_hash in files.items():
        if common.sha(pilot.ROOT / name) != expected_hash:
            raise ValueError("A frozen source changed during the sweep")
    result.to_csv(OUT / "results.tsv", sep="\t", index=False)
    common.save(
        OUT / "complete.json",
        dict(
            passed=True,
            identity=identity,
            rows=len(rows),
            replay_points=len(checks),
            replay_rtol=1e-12,
            replay_atol=1e-12,
            no_training=True,
            no_selection=True,
            seconds=time.monotonic() - started,
            outputs={"results.tsv": common.sha(OUT / "results.tsv")},
        ),
    )
    common.save(
        OUT / "execution.json",
        dict(
            pid=os.getpid(),
            status="complete",
            no_training=True,
            completed_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        ),
    )
    print(
        "CUDA temperature sweep complete:",
        len(rows),
        "metric rows;",
        len(checks),
        "replayed original points.",
        flush=True,
    )


if __name__ == "__main__":
    main()
