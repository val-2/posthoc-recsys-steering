#!/usr/bin/env python3
"""Five existing CUDA item controls plus the saved SASRec residual curve.

Only the two validation-selected checkpoints are used. The encoder state stays
fixed; item controls affect scoring only. No training or parameter selection.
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
OUT = pilot.OUT / "six_method_sweep"


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / ".run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pilot.initialize()
    plan = common.read(pilot.OUT / "plan.json")
    selection = common.read(pilot.OUT / "selection.json")
    if (
        common.sha(pilot.__file__)
        != common.read(pilot.OUT / "analysis/complete.json")["code_sha256"]
    ):
        raise ValueError("Frozen SASRec runner changed")
    sources = [
        Path(__file__),
        pilot.OUT / "plan.json",
        pilot.OUT / "selection.json",
        pilot.OUT / "analysis/curves.tsv",
        pilot.OUT / "analysis/selections.json",
    ]
    modules = (
        pilot,
        common,
        common.six,
        common.six.discovery,
        common.six.covariance,
        sys.modules[common.six.attenuate_axis.__module__],
        sys.modules[common.candidate_mean.__module__],
    )
    sources += [Path(m.__file__) for m in modules]
    for row in selection.values():
        checkpoint = pilot.ROOT / row["path"] / "checkpoint.pt"
        if (
            common.sha(checkpoint)
            != common.read(checkpoint.parent / "complete.json")["outputs"][
                "checkpoint.pt"
            ]
        ):
            raise ValueError("Selected checkpoint changed")
        sources.append(checkpoint)
    files = {str(p.relative_to(pilot.ROOT)): common.sha(p) for p in sources}
    identity = dict(
        files=files,
        runtime=pilot.RUNTIME,
        grids={m: list(common.six.GRIDS[m]) for m in common.six.METHODS},
        checkpoints=list(pilot.LOSSES),
        no_training=True,
        no_selection=True,
        encoder_state="frozen",
        residual_source="saved last-100 original-temperature curve",
    )
    if (OUT / "complete.json").exists():
        audit = common.read(OUT / "complete.json")
        if audit["identity"] != identity:
            raise ValueError("Existing six-method sweep has different inputs")
        for name, expected in audit["outputs"].items():
            if common.sha(OUT / name) != expected:
                raise ValueError("Existing six-method result changed")
        print("Existing six-method CUDA results verified; no recomputation.")
        return
    started = time.monotonic()
    common.save(
        OUT / "execution.json",
        dict(
            pid=os.getpid(),
            status="running",
            no_training=True,
            started_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        ),
    )
    frames, train = common.source_data(plan, test=True)
    observed = train + common.matrix(frames["validation"], train.shape)
    old = pd.read_csv(
        pilot.OUT / "analysis/curves.tsv", sep="\t", float_precision="round_trip"
    )
    rows, baseline_checks, residual_reused = [], 0, 0
    geometry_checks = {}
    for loss in pilot.LOSSES:
        checkpoint = pilot.ROOT / selection[loss]["path"] / "checkpoint.pt"
        state = torch.load(checkpoint, map_location="cuda", weights_only=False)
        users, items = state["users"], state["items"]
        if users.dtype != torch.float32 or items.dtype != torch.float32:
            raise ValueError("Expected frozen FP32 representations")
        # The shared generator supplies the five established item controls.
        # Discard its full-history residual and temperature outputs: the exact
        # SASRec last-100 residual is reused below from the published metrics.
        rankings, generated = common.generate_curves(
            users, items, train, observed, plan["partition"]
        )
        geometry_checks[loss] = {
            k: generated[k] for k in ("scoring_device", "geometry_device")
        }
        evaluator = common.GPUListEvaluator(
            frames["train"], frames["test"], frames["validation"], plan["partition"]
        )
        baselines = {r["top_k"]: r for r in evaluator.evaluate(rankings["baseline"])}
        for cutoff, baseline in baselines.items():
            previous = old[
                old.loss.eq(loss) & old.alpha.eq(0) & old.top_k.eq(cutoff)
            ].iloc[0]
            for metric in common.METRICS:
                np.testing.assert_allclose(
                    baseline[metric], float(previous[metric]), rtol=1e-12, atol=1e-12
                )
            baseline_checks += 1
        for method in common.six.METHODS:
            for alpha in common.six.GRIDS[method]:
                if method == "profile_euclidean":
                    cached = old[old.loss.eq(loss) & old.alpha.eq(alpha)]
                    if set(cached.top_k) != {10, 20} or len(cached) != 2:
                        raise ValueError("Missing frozen SASRec residual point")
                    values = [
                        dict(
                            top_k=int(r.top_k),
                            **{m: float(r[m]) for m in common.METRICS},
                        )
                        for _, r in cached.iterrows()
                    ]
                    residual_reused += len(values)
                elif alpha == 0:
                    values = list(baselines.values())
                else:
                    values = evaluator.evaluate(rankings[f"six/{method}:{alpha:g}"])
                for value in values:
                    rows.append(
                        dict(
                            group="ml100k_temporal",
                            model="sasrec",
                            loss=loss,
                            seed=42,
                            epochs=300,
                            family="six",
                            method=method,
                            alpha=alpha,
                            **common.relative(value, baselines[value["top_k"]]),
                        )
                    )
            print(loss, method, "complete", flush=True)
        del state, users, items, rankings, evaluator
        torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    expected = 4 * sum(len(common.six.GRIDS[m]) for m in common.six.METHODS)
    if (
        len(frame) != expected
        or frame.duplicated(["loss", "method", "alpha", "top_k"]).any()
    ):
        raise ValueError("Incomplete six-method grid")
    if not np.isfinite(frame[list(common.METRICS)]).all().all():
        raise ValueError("Nonfinite metric")
    for name, expected_hash in files.items():
        if common.sha(pilot.ROOT / name) != expected_hash:
            raise ValueError("Frozen input changed during analysis")
    frame.to_csv(OUT / "results.tsv", sep="\t", index=False)
    common.save(
        OUT / "complete.json",
        dict(
            passed=True,
            identity=identity,
            rows=len(rows),
            baseline_points_replayed=baseline_checks,
            residual_points_reused=residual_reused,
            replay_rtol=1e-12,
            replay_atol=1e-12,
            geometry=geometry_checks,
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
        "Six-method comparison complete:",
        len(rows),
        "rows; baseline replay passed; saved residual unchanged.",
        flush=True,
    )


if __name__ == "__main__":
    main()
