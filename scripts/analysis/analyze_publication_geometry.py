#!/usr/bin/env python3
"""Test whether selected corrections leave the three-vector Rocchio family.

This diagnostic uses frozen train embeddings, observed masks and selections.
It never evaluates relevance or chooses another parameter on test.
"""

from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.steering import run_publication_study as study
from scripts.steering import run_posthoc_discovery as old


def outside_fraction(delta, users, history, candidates):
    basis = torch.stack([users, history, candidates], dim=2).double()
    vectors, values, _ = torch.linalg.svd(basis, full_matrices=False)
    keep = values > values.amax(1, keepdim=True).clamp_min(1e-20) * 1e-10
    vectors = vectors * keep[:, None]
    d = delta.double()
    projection = torch.einsum(
        "udk,uk->ud", vectors, torch.einsum("udk,ud->uk", vectors, d)
    )
    n = d.norm(dim=1)
    return torch.where(
        n > 1e-10,
        (d - projection).norm(dim=1) / n.clamp_min(1e-30),
        torch.zeros_like(n),
    )


def main():
    torch.set_num_threads(2)
    destination = study.OUT / "geometry"
    destination.mkdir(exist_ok=True)
    frames = []
    methods = {"residual", "robust", "rocchio", "margin05", "robust_margin05"}
    for result in sorted((study.OUT / "runs").iterdir()):
        source = study.OUT / "backbones" / result.name
        if not source.exists() or not (result / "complete.json").exists():
            continue
        saved = destination / f"{source.name}.tsv"
        if saved.exists():
            frames.append(pd.read_csv(saved, sep="\t"))
            continue
        selection = json.loads((result / "selected.json").read_text())
        case = study.Case(source)
        case.make_context("test", selection["kappa"])
        records = []
        with torch.no_grad():
            for key, spec in selection["configs"].items():
                method = spec["method"]
                if method not in methods:
                    continue
                values = []
                angles = []
                active = []
                for start in range(0, len(case.users), 256):
                    end = min(start + 256, len(case.users))
                    if spec.get("noop", False):
                        delta = torch.zeros_like(case.users[start:end])
                    else:
                        delta, _ = case.correction(spec, start, end)
                    out = outside_fraction(
                        delta,
                        case.users[start:end],
                        case.profile[start:end],
                        case.ctx["means"]["default"][start:end],
                    )
                    nonzero = delta.norm(dim=1) > 1e-10
                    d64 = delta.double()
                    r64 = case.ctx["r"][start:end].double()
                    cosine = (
                        (d64 * r64).sum(1)
                        / (d64.norm(dim=1) * r64.norm(dim=1)).clamp_min(1e-30)
                    ).clamp(-1, 1)
                    values.append(out.numpy())
                    angles.append(torch.rad2deg(torch.acos(cosine)).numpy())
                    active.append(nonzero.numpy())
                outside = np.concatenate(values)
                angle = np.concatenate(angles)
                nonzero = np.concatenate(active)
                if method in ("residual", "robust", "rocchio") and outside.max() > 1e-4:
                    raise ValueError(
                        "A purported three-vector correction left its defining span"
                    )
                records.append(
                    {
                        "run_id": source.name,
                        "dataset": case.manifest["dataset"],
                        "model": case.manifest.get("model", "bpr"),
                        "split": case.manifest["split"],
                        "seed": case.manifest["seed"],
                        "method": method,
                        "config": key,
                        "noop": spec.get("noop", False),
                        "n_users": len(nonzero),
                        "active_fraction": float(nonzero.mean()),
                        "outside_family_fraction_all": float((outside > 1e-4).mean()),
                        "mean_outside_fraction_active": float(outside[nonzero].mean())
                        if nonzero.any()
                        else 0.0,
                        "mean_angle_degrees_active": float(angle[nonzero].mean())
                        if nonzero.any()
                        else 0.0,
                        "max_outside_fraction": float(outside.max()),
                    }
                )
        frame = pd.DataFrame(records)
        frame.to_csv(saved, sep="\t", index=False)
        frames.append(frame)
        print("GEOMETRY", source.name, flush=True)
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(study.OUT / "geometry_results.tsv", sep="\t", index=False)
    grouped = (
        combined.groupby(["dataset", "split", "model", "method"])
        .agg(
            runs=("seed", "size"),
            fraction_outside=("outside_family_fraction_all", "mean"),
            angle_degrees=("mean_angle_degrees_active", "mean"),
            active_fraction=("active_fraction", "mean"),
        )
        .reset_index()
    )
    grouped.to_csv(study.OUT / "geometry_summary.tsv", sep="\t", index=False)
    print(grouped.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
