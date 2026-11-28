#!/usr/bin/env python3
"""Export existing-grid rankings in the original scoring environment only.

No WarpRec dependency: Linux residuals and Mac LastFM item controls can keep
their verified runtime, while a separate process evaluates the saved lists.
"""

import argparse
from pathlib import Path
import platform

import numpy as np
import torch

from scripts.steering import refresh_grid32_report_curves as frozen
from scripts.steering.thesis_six_method_rankings import METHODS, generate_rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group")
    parser.add_argument("model", choices=("bpr", "lightgcn"))
    parser.add_argument("seed", type=int)
    parser.add_argument(
        "--component", choices=("all", "items", "residual"), default="all"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError("Refusing to overwrite a ranking archive")
    threads = 4 if platform.system() == "Linux" else 2
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    root = frozen.ROOT / "experiments/steering/grid32_report_curves_linux"
    source, meta = frozen.source_for(args.group, args.model, args.seed)
    name = f"{args.group}_{args.model}_s{args.seed}"
    hashes = {
        n: frozen.old.digest(source / n)
        for n in ("checkpoint.pt", "train.tsv", "validation.tsv", "test.tsv")
    }
    partition = frozen.read(root / "train_partitions.json")["partitions"][args.group]
    if partition["train_sha256"] != hashes["train.tsv"]:
        raise ValueError("Wrong frozen partition")
    methods = tuple(
        m
        for m in METHODS
        if (
            args.component == "all"
            or (args.component == "residual") == (m == "profile_euclidean")
        )
    )
    # Protect baseline replay before the more expensive full-grid export.
    _, _, seen = frozen.old.load_train(source)
    validation = frozen.pd.read_csv(source / "validation.tsv", sep="\t")
    seen += frozen.study.sparse.csr_matrix(
        (
            np.ones(len(validation), dtype=np.float32),
            (validation.uidx, validation.iidx),
        ),
        shape=seen.shape,
    )
    state = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=False)
    with torch.no_grad():
        baseline = frozen.old.ranks(
            state["users"].float(), state["items"].float(), seen
        ).numpy()[:, :10]
    with np.load(
        root / "runs" / name / "baseline_recommendations.npz", allow_pickle=False
    ) as saved:
        np.testing.assert_array_equal(baseline, saved["baseline"][:, :10])
    ranks, _ = generate_rankings(
        source, root / "cohorts/runs" / name, 256, partition, methods
    )
    np.testing.assert_array_equal(ranks["baseline"], baseline)
    if args.component != "items":
        choice = frozen.read(root / "cohorts/runs" / name / "selection.json")
        spec = next(v for k, v in choice["configs"].items() if k != "baseline")
        key = (
            "baseline" if spec["alpha"] == 0 else f"profile_euclidean:{spec['alpha']:g}"
        )
        with np.load(
            root / "cohorts/runs" / name / "rankings.npz", allow_pickle=False
        ) as saved:
            np.testing.assert_array_equal(ranks[key], saved["steered"][:, :10])
    assert all(frozen.old.digest(source / n) == sha for n, sha in hashes.items())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **ranks)
    frozen.old.save_json(
        args.output.with_suffix(".json"),
        dict(
            meta=meta,
            component=args.component,
            source_sha256=hashes,
            partition=partition,
            rankings_sha256=frozen.old.digest(args.output),
            runtime=dict(
                system=platform.system(), torch=torch.__version__, threads=threads
            ),
            code_sha256={
                p.name: frozen.old.digest(p)
                for p in (
                    Path(__file__),
                    Path(__file__).resolve().parents[1]
                    / "steering"
                    / "thesis_six_method_rankings.py",
                )
            },
            frozen_code_sha256=frozen.code_hashes(),
            exact_baseline_top10=True,
            new_training=False,
            new_selection=False,
        ),
    )
    print("EXPORTED", name, args.component, len(ranks), flush=True)


if __name__ == "__main__":
    main()
