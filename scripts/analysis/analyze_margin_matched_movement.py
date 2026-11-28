#!/usr/bin/env python3
"""Isolate the direction of selected margin steering at equal per-user norm.

No training, tuning, or new parameter selection. The reconstructed protected
rankings must reproduce the saved lists before the radial control is evaluated.
All final replica manifests are included; see publication_study/PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.nn import functional as F

from scripts.steering import run_posthoc_discovery as old
from scripts.steering import run_publication_study as study
from scripts.steering.run_covariance_aware_attenuation import (
    corrected_metrics_sparse,
    sparse_eval_context,
)


def matched_residual_step(
    residual: torch.Tensor, protected: torch.Tensor
) -> torch.Tensor:
    """Preserve each movement norm while removing the directional projection."""
    if residual.ndim != 2 or residual.shape != protected.shape:
        raise ValueError("Directions must have equal [users, dimension] shape")
    rn, pn = residual.norm(dim=1), protected.norm(dim=1)
    if ((rn <= 1e-12) & (pn > 1e-8)).any():
        raise ValueError("A nonzero protected step has no residual direction")
    return residual * (pn / rn.clamp_min(1e-12))[:, None]


def replicas() -> list[Path]:
    paths = []
    for file in sorted((study.OUT / "backbones").glob("*replicas.json")):
        if "locked" in file.name or "lightgcn" in file.name:
            paths.extend(Path(p) for p in json.loads(file.read_text())["runs"])
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate final replica")
    return paths


def run_one(source: Path) -> pd.DataFrame:
    previous = study.OUT / "runs" / source.name
    out = study.OUT / "margin_matched" / source.name
    out.mkdir(parents=True, exist_ok=True)
    selection = json.loads((previous / "selected.json").read_text())
    hashes = {
        name: old.digest(source / name)
        for name in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    }
    hashes["selected.json"] = old.digest(previous / "selected.json")
    if (out / "checks.json").exists():
        if json.loads((out / "checks.json").read_text())["sources"] != hashes:
            raise ValueError("Previously evaluated source changed")
        return pd.read_csv(out / "metrics.tsv", sep="\t")
    if selection["checkpoint_sha256"] != hashes["checkpoint.pt"]:
        raise ValueError("Selected checkpoint changed")
    chosen = [
        (key, spec)
        for key, spec in selection["configs"].items()
        if spec["method"] == "margin05"
    ]
    if len(chosen) != 1:
        raise ValueError("Expected exactly one selected margin method")
    key, spec = chosen[0]
    meta, _, train = old.load_train(source)
    state = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=False)
    users, items = state["users"].float(), state["items"].float()
    count = torch.from_numpy(np.asarray(train.sum(axis=0)).ravel()).float()
    head, tail = old.original.compute_head_tail(count, 0.8)
    activity = np.asarray(train.sum(axis=1)).ravel()
    history = torch.from_numpy(
        np.asarray(train @ items.numpy()) / activity[:, None]
    ).float()
    val = pd.read_csv(source / "validation.tsv", sep="\t")
    known = train + sparse.csr_matrix(
        (np.ones(len(val), dtype=np.float32), (val.uidx, val.iidx)), shape=train.shape
    )
    with np.load(previous / "test_recommendations.npz", allow_pickle=False) as saved:
        expected = saved[key].copy()
        baseline = saved["baseline"].copy()
    protected, radial = [], []
    max_norm_error = 0.0
    with torch.no_grad():
        for start in range(0, len(users), 256):
            end = min(start + 256, len(users))
            u = users[start:end]
            scores = u @ items.T
            old.mask_scores(scores, known, start)
            if not np.array_equal(scores.topk(20).indices.numpy(), baseline[start:end]):
                raise ValueError("Baseline reconstruction mismatch")
            if spec.get("noop", False):
                protected.append(baseline[start:end])
                radial.append(baseline[start:end])
                continue
            top = scores.topk(min(500, len(items)))
            tau = top.values[:, :200].std(1, unbiased=False).clamp_min(0.05)
            probability = (top.values[:, :200] / tau[:, None]).softmax(1)
            mean = (probability[:, :, None] * items[top.indices[:, :200]]).sum(1)
            r = history[start:end] - mean
            gaps = top.values[:, :19] - top.values[:, 1:20]
            which = gaps.topk(5).indices
            normals = (
                items[top.indices.gather(1, which)]
                - items[top.indices.gather(1, which + 1)]
            )
            norm = normals.norm(dim=2).clamp_min(1e-10)
            radius = float(spec["alpha"]) * u.norm(dim=1).clamp_min(1e-12)
            bounds = -0.5 * gaps.gather(1, which) / norm / radius[:, None]
            x, _ = study.constrained_prox(
                F.normalize(r, dim=1),
                torch.zeros_like(radius),
                torch.ones_like(radius),
                normals / norm[:, :, None],
                bounds,
            )
            delta = x * radius[:, None]
            matched = matched_residual_step(r, delta)
            error = float((delta.norm(dim=1) - matched.norm(dim=1)).abs().max())
            max_norm_error = max(max_norm_error, error)
            if not torch.allclose(
                delta.norm(dim=1), matched.norm(dim=1), rtol=2e-6, atol=1e-7
            ):
                raise ValueError("Unequal personal movement")
            protected.append((scores + delta @ items.T).topk(20).indices.numpy())
            radial.append((scores + matched @ items.T).topk(20).indices.numpy())
    protected, radial = np.concatenate(protected), np.concatenate(radial)
    if not np.array_equal(protected, expected):
        raise ValueError("Protected ranking differs from the selected saved result")
    rows = np.repeat(np.arange(len(users)), 20)
    if (
        np.asarray(known[rows, radial.ravel()]).sum()
        or (np.diff(np.sort(radial, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Invalid radial ranking")
    target = pd.read_csv(source / "test.tsv", sep="\t")
    result = []
    for k in (10, 20):
        context = sparse_eval_context(target, *train.shape, top_k=k)
        for method, ranking in [
            ("baseline", baseline),
            ("margin05", protected),
            ("matched_radial", radial),
        ]:
            values = corrected_metrics_sparse(
                torch.from_numpy(ranking[context["valid"], :k].astype(np.int64)),
                context,
                count,
                head,
                tail,
                *train.shape,
            )
            result.append(
                {
                    "run_id": source.name,
                    "dataset": meta["dataset"],
                    "split": meta["split"],
                    "model": meta["model"],
                    "seed": meta["seed"],
                    "top_k": k,
                    "method": method,
                    "selected_config": key,
                    "noop": spec.get("noop", False),
                    **values,
                }
            )
    data = pd.DataFrame(result)
    for k in (10, 20):
        mask = data.top_k.eq(k)
        base = data[mask & data.method.eq("baseline")].iloc[0]
        for absolute, relative in old.RELATIVE.items():
            sign = -1 if relative.endswith("reduction_pct") else 1
            data.loc[mask, relative] = (
                sign * 100 * (data.loc[mask, absolute] / base[absolute] - 1)
            )
    data.to_csv(out / "metrics.tsv", sep="\t", index=False)
    np.savez_compressed(
        out / "matched_radial_recommendations.npz", matched_radial=radial
    )
    old.save_json(
        out / "checks.json",
        {
            "sources": hashes,
            "personal_norm_max_error": max_norm_error,
            "saved_protected_lists_reproduced": True,
            "baseline_lists_reproduced": True,
            "no_seen_or_duplicate_items": True,
            "parameter_tuning_on_test": False,
        },
    )
    print("MATCHED", source.name, flush=True)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    sources = replicas()
    pending = [
        p
        for p in sources
        if not (study.OUT / "runs" / p.name / "complete.json").exists()
    ]
    if args.require_complete and pending:
        raise RuntimeError(f"{len(pending)} replica comparisons are still incomplete")
    frames = [run_one(p) for p in sources if p not in pending]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(study.OUT / "margin_matched_results.tsv", sep="\t", index=False)
    old.save_json(
        study.OUT / "margin_matched_status.json",
        {
            "expected_runs": len(sources),
            "completed_runs": len(frames),
            "pending_runs": [p.name for p in pending],
        },
    )
    primary = combined[combined.top_k.eq(10)]
    comparison = primary.pivot(
        index=["run_id", "dataset", "split", "model", "seed"],
        columns="method",
        values="ndcg_gain_pct",
    ).reset_index()
    comparison["geometry_advantage_pp"] = (
        comparison.margin05 - comparison.matched_radial
    )
    comparison.to_csv(
        study.OUT / "margin_matched_comparison.tsv", sep="\t", index=False
    )
    print(
        comparison.groupby(["dataset", "split", "model"])[
            ["margin05", "matched_radial", "geometry_advantage_pp"]
        ]
        .mean()
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    main()
