#!/usr/bin/env python3
"""Separate cache refresh from batch scoring; never inspect test relevance.

Run after experimental training has settled. This measures the current CPU
prototype, not production latency or matched-accuracy efficiency.
"""

from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.nn import functional as F

from scripts.steering import run_posthoc_discovery as old
from scripts.steering import run_publication_study as study


def timed(call, repeat=5):
    call()
    values = []
    result = None
    for _ in range(repeat):
        start = time.perf_counter()
        result = call()
        values.append(time.perf_counter() - start)
    return result, {
        "median_seconds": float(np.median(values)),
        "min_seconds": min(values),
        "max_seconds": max(values),
        "repetitions": repeat,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = Path(args.source)
    state = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=False)
    users, items = state["users"].float(), state["items"].float()
    manifest, train, seen = old.load_train(source)
    counts = torch.from_numpy(np.asarray(seen.sum(0)).ravel()).float()
    activity = np.asarray(seen.sum(1)).ravel()
    case = SimpleNamespace(
        users=users, items=items, counts=counts, seen_train=seen, shape=seen.shape
    )
    selection = json.loads(
        (study.OUT / "runs" / source.name / "selected.json").read_text()
    )
    kappa = selection["kappa"]
    known = seen.copy()
    val = pd.read_csv(source / "validation.tsv", sep="\t")
    known += sparse.csr_matrix(
        (np.ones(len(val), dtype=np.float32), (val.uidx, val.iidx)), shape=seen.shape
    )
    batch = min(512, len(users))
    u = users[:batch]
    un = u.norm(dim=1)
    measurements = []
    with torch.no_grad():
        profile, t = timed(
            lambda: torch.from_numpy(
                np.asarray(seen @ items.numpy()) / activity[:, None]
            ).float()
        )
        measurements.append({"phase": "preprocess", "method": "profile_cache", **t})
        bootstrap, t = timed(lambda: study.bootstrap_profiles(seen, items))
        epsilon = bootstrap[1][:batch]
        measurements.append(
            {"phase": "preprocess", "method": "profile_and_bootstrap_cache", **t}
        )
        refined, t = timed(lambda: study.reform_embeddings(case, 1.0, 0.5))
        measurements.append(
            {"phase": "preprocess", "method": "reform_global_refinement", **t}
        )

        def query(method):
            if method == "reform":
                a, b = refined
                scores = a[:batch] @ b.T
                old.mask_scores(scores, known, 0)
            else:
                scores = u @ items.T
                old.mask_scores(scores, known, 0)
                if method != "baseline":
                    top = scores.topk(200)
                    tau = top.values.std(1, unbiased=False).clamp_min(0.05)
                    # Include the temperature sensitivity candidate in the same
                    # end-to-end query benchmark, without reading relevance.
                    if method == "residual_t2":
                        tau = tau * 2
                    probability = (top.values / tau[:, None]).softmax(1)
                    mean = (probability[:, :, None] * items[top.indices]).sum(1)
                    residual = profile[:batch] - mean
                    if method == "rocchio":
                        delta = 0.1 * (profile[:batch] - mean)
                    elif method in ("robust", "magnitude"):
                        error = (
                            epsilon if method == "robust" else torch.zeros_like(epsilon)
                        )
                        delta = study.robust_step(
                            residual, error, 0.1 * un, torch.full_like(un, kappa / 0.1)
                        )
                    elif method == "margin05":
                        gaps = top.values[:, :19] - top.values[:, 1:20]
                        which = gaps.topk(5).indices
                        i = top.indices.gather(1, which)
                        j = top.indices.gather(1, which + 1)
                        normals = items[i] - items[j]
                        norm = normals.norm(dim=2).clamp_min(1e-10)
                        bounds = (
                            -0.5 * gaps.gather(1, which) / norm / (0.1 * un)[:, None]
                        )
                        x, _ = study.constrained_prox(
                            F.normalize(residual, dim=1),
                            torch.zeros_like(un),
                            torch.ones_like(un),
                            normals / norm[:, :, None],
                            bounds,
                        )
                        delta = x * (0.1 * un)[:, None]
                    else:
                        delta = 0.1 * old.unit_step(residual, u)
                    scores = scores + delta @ items.T
            top = scores.topk(20)
            if not torch.isfinite(top.values).all():
                raise ValueError("Nonfinite result")
            return top.indices

        for method in (
            "baseline",
            "residual",
            "residual_t2",
            "magnitude",
            "rocchio",
            "robust",
            "margin05",
            "reform",
        ):
            recs, t = timed(lambda: query(method))
            rows = np.repeat(np.arange(batch), 20)
            if np.asarray(known[rows, recs.numpy().ravel()]).sum():
                raise ValueError("Known item recommended")
            measurements.append({"phase": "query_batch", "method": method, **t})
    out = study.OUT / "runtime"
    out.mkdir(exist_ok=True)
    pd.DataFrame(measurements).to_csv(out / f"{source.name}.tsv", sep="\t", index=False)
    old.save_json(
        out / f"{source.name}.json",
        {
            "checkpoint": old.digest(source / "checkpoint.pt"),
            "source": str(source),
            "n_users": len(users),
            "n_items": len(items),
            "dimension": items.shape[1],
            "batch_users": batch,
            "torch_threads": 2,
            "test_relevance_read": False,
            "limits": "CPU prototype; disk loading excluded; no matched-accuracy comparison; no single-query latency claim",
            "measurements": measurements,
        },
    )
    print(pd.DataFrame(measurements).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
