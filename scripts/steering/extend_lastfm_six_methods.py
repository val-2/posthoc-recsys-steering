#!/usr/bin/env python3
"""Complete LastFM item controls only; reuse all existing residual curves.

Historical macOS and new Linux CPU checkpoints keep their original partitions and
runtime. Outputs are separate: never call training, validation or the 45-run
producer. The shared item kernel and evaluator remain unchanged.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import time
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["GRID32_ANALYSIS_PROFILE"] = "neo_cpu"
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from scripts.steering import harmonize_grid32_history as history

c = history.curves
OUT = c.OUT / "lastfm_six_methods_extension"
GROUP = "lastfm_provided"


def runtime(side):
    return dict(
        system="Darwin" if side == "historical" else "Linux",
        threads=2 if side == "historical" else 4,
        interop_threads=1,
        device="cpu",
    )


def configure(side):
    policy = runtime(side)
    if platform.system() != policy["system"]:
        raise ValueError("Historical controls require macOS; new controls require Linux")
    torch.set_num_threads(policy["threads"])
    torch.set_num_interop_threads(1)


def sources(side, model, seed):
    if side == "historical":
        source, meta, reference, _, _ = history.source_for(GROUP, model, seed)
        table = c.temperature.OUT / "runs" / source.name / "results.tsv"
        ranks = c.study.OUT / "runs" / source.name / "test_recommendations.npz"
        partition = history.MAC
    else:
        source, meta = c.source_for(GROUP, model, seed)
        folder = c.OUT / "runs" / f"{GROUP}_{model}_s{seed}"
        table, ranks = folder / "results.tsv", folder / "baseline_recommendations.npz"
        reference = pd.read_csv(table, sep="\t", float_precision="round_trip")
        reference = reference[reference.family.eq("temperature")]
        partition = c.OUT / "train_partitions.json"
        audit = c.read(folder / "complete.json")
        if (
            audit["identity"]["source"] != c.source_hashes(source)
            or audit["identity"]["code"] != c.code_hashes()
            or audit["outputs"]["results.tsv"] != c.old.digest(table)
        ):
            raise ValueError("Completed new source changed")
    reference = reference[reference.method.isin(("baseline", "residual"))].copy()
    if set(reference.top_k) != {10, 20} or set(reference.epochs) != {300}:
        raise ValueError("Expected both cutoffs and cap300 LastFM references")
    meta = {k: v for k, v in meta.items() if k != "hyperparameters"}
    files = {
        **{n: source / n for n in c.source_hashes(source)},
        "reference": table,
        "baseline_ranks": ranks,
        "partition": partition,
    }
    return source, meta, reference, files


def item_context(source, partition):
    """The item kernel needs only embeddings, train counts and the test mask."""
    _, train, seen = c.old.load_train(source)
    state = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=False)
    if train.duplicated(["uidx", "iidx"]).any():
        raise ValueError("Duplicate training pair")
    val = pd.read_csv(source / "validation.tsv", sep="\t")
    mask = seen + sparse.csr_matrix(
        (np.ones(len(val), dtype=np.float32), (val.uidx, val.iidx)), shape=seen.shape
    )
    case = SimpleNamespace(
        path=source,
        shape=seen.shape,
        state=state,
        users=state["users"].float(),
        items=state["items"].float(),
        counts=torch.from_numpy(np.asarray(seen.sum(0)).ravel()).float(),
        ctx={"seen": mask},
    )
    if case.users.shape[0] != seen.shape[0] or case.items.shape[0] != seen.shape[1]:
        raise ValueError("Checkpoint and train dimensions differ")
    history.set_partition(case, c.read(partition), GROUP)
    return case


def compare_baseline(actual, reference):
    diagnostics = []
    for cutoff in (10, 20):
        a, b = (
            f[f.method.eq("baseline") & f.top_k.eq(cutoff)].iloc[0]
            for f in (actual, reference)
        )
        for metric in c.old.RELATIVE:
            if not np.isclose(
                a[metric], b[metric], rtol=1e-7, atol=1e-10, equal_nan=True
            ):
                if cutoff == 10 or metric == "nDCG_binary":
                    raise ValueError(
                        f"Required baseline replay differs: {cutoff}/{metric}"
                    )
                diagnostics.append(
                    dict(
                        top_k=cutoff,
                        metric=metric,
                        actual=float(a[metric]),
                        reference=float(b[metric]),
                    )
                )
    return diagnostics


def run_one(job):
    side, model, seed = job
    started = time.monotonic()
    directory = OUT / side / f"{GROUP}_{model}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    source, meta, reference, files = sources(side, model, seed)
    hashes = {k: c.old.digest(p) for k, p in files.items()}
    identity = dict(
        side=side,
        meta=meta,
        inputs=hashes,
        runtime=runtime(side),
        grids=c.six.GRIDS,
        code={
            **c.code_hashes(),
            Path(__file__).name: c.old.digest(Path(__file__)),
            "harmonize_grid32_history.py": c.old.digest(Path(history.__file__)),
        },
    )
    identity = json.loads(json.dumps(identity))
    if c.check_cached(directory, identity):
        return
    c.old.save_json(
        directory / "status.json", dict(stage="baseline_replay", pid=os.getpid())
    )
    case = item_context(source, files["partition"])
    with torch.no_grad():
        baseline = c.old.ranks(case.users, case.items, case.ctx["seen"]).numpy()
    with np.load(files["baseline_ranks"], allow_pickle=False) as saved:
        np.testing.assert_array_equal(baseline, saved["baseline"])
    c.previous.check_rankings(case, {"baseline": baseline})
    target = pd.read_csv(source / "test.tsv", sep="\t")
    zero = {"baseline": np.zeros(len(baseline))}
    replay, _ = c.study.evaluate_rankings(
        case,
        {"baseline": baseline},
        target,
        {"baseline": dict(method="baseline", alpha=0.0)},
        zero,
        {"baseline": 0.0},
    )
    diagnostics = compare_baseline(replay, reference)
    c.old.save_json(
        directory / "status.json", dict(stage="item_controls", pid=os.getpid())
    )
    with torch.no_grad():
        items = c.previous.item_curves(case, target, directory)
    compare_baseline(items, replay)
    result = pd.concat(
        [reference, items[~items.method.eq("baseline")]], ignore_index=True
    )
    result = c.add_meta(result, meta)
    result["epochs"], result["checkpoint_epoch"] = 300, case.state["epoch"]
    result["family"], result["side"] = "six_methods", side
    result["ndcg_binary_loss_pct"] = -result.ndcg_gain_pct
    if result.duplicated(["method", "alpha", "top_k"]).any():
        raise ValueError("Duplicate curve point")
    c.old.save_json(
        directory / "baseline_replay.json",
        dict(
            exact_saved_ranking=True,
            all_six_top10_metrics=True,
            both_cutoffs_ndcg=True,
            top20_diagnostics=diagnostics,
            tolerance=dict(rtol=1e-7, atol=1e-10),
        ),
    )
    result.to_csv(directory / "results.tsv", sep="\t", index=False)
    if {k: c.old.digest(p) for k, p in files.items()} != hashes:
        raise ValueError("Read-only source changed")
    c.old.save_json(
        directory / "complete.json",
        dict(
            identity=identity,
            outputs={
                n: c.old.digest(directory / n)
                for n in ("results.tsv", "baseline_replay.json")
            },
            baseline_replayed=True,
            no_seen_items=True,
            no_duplicates=True,
            residual_reused=True,
            new_training=False,
            new_validation=False,
            new_residual_inference=False,
            test_used_for_parameter_selection=False,
            seconds=time.monotonic() - started,
            environment=dict(
                platform=platform.platform(),
                system=platform.system(),
                torch=torch.__version__,
                threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(),
                nice=os.getpriority(os.PRIO_PROCESS, 0),
                device="cpu",
            ),
        ),
    )
    c.old.save_json(directory / "status.json", dict(stage="complete"))
    print(
        "COMPLETE", side, model, seed, round(time.monotonic() - started, 1), flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("historical", "new"), required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--seed", type=int, choices=c.SEEDS)
    args = parser.parse_args()
    configure(args.side)
    os.nice(max(0, 10 - os.getpriority(os.PRIO_PROCESS, 0)))
    root = OUT / args.side
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = history.completed_new_snapshot()
        jobs = [
            (args.side, m, s)
            for m in ("bpr", "lightgcn")
            for s in ((args.seed,) if args.seed is not None else c.SEEDS)
        ]
        c.old.save_json(
            root / "execution_plan.json",
            dict(
                pid=os.getpid(),
                jobs=jobs,
                runtime=runtime(args.side),
                new_training=False,
                completed_new_outputs=snapshot,
            ),
        )
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=get_context("spawn"),
            initializer=configure,
            initargs=(args.side,),
        ) as pool:
            list(pool.map(run_one, jobs))
        if history.completed_new_snapshot() != snapshot:
            raise ValueError("A completed grid32 file changed")
        c.old.save_json(
            root / "execution_complete.json",
            dict(
                jobs=len(jobs),
                completed_new_files_preserved=len(snapshot),
                new_training=False,
                completed_at=time.time(),
            ),
        )


if __name__ == "__main__":
    main()
