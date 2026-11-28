"""Evaluate research methods on checkpoints outside the frozen inventory.

``harness.py`` evaluates a method on the 60 frozen checkpoints and compares
their baseline lists with the rankings saved by the R2b ablation. This module
applies the same arithmetic to any plan of checkpoints: the train mask in
validation and the train plus validation mask in test, the frozen short-head
(the smallest set of most popular train items that covers 80% of the train
interactions, ``compute_head_tail``), the FP32 scores and pruned replay of
``ranked_chunks``, the WarpRec nDCG@10 and APLT@10 in FP64 of
``block_metrics`` and the grid of each method. The only difference is the
baseline list: without saved rankings it is the top-20 of the masked
embedding scores, the same operation the harness checks against the saved
file. When saved rankings exist the check is kept.

A plan is a JSON file with ``groups`` (source folder, shape, split hashes and,
once frozen, the long-tail partition) and ``jobs`` (group, model, seed, loss,
tau, rho, setting, checkpoint and its hash). ``freeze`` computes the partition
of every new group on its train and writes it into the plan. ``run`` writes one
curve per method and checkpoint under ``--out``, with a receipt. ``reproduce``
evaluates the fixed checkpoints of the exposure search and compares the curves with
those the harness saved, value by value. The test phase is refused for the three
original datasets: their train hashes are those of the frozen recipes.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from warprec.evaluation.metrics.accuracy.ndcg import nDCGRendle2020
from warprec.evaluation.metrics.bias.aplt import APLT

from scripts.exposure import harness
from scripts.exposure.harness import (
    COLUMNS,
    TOP_K,
    BATCH_SIZE,
    Context,
    block_metrics,
    load_embeddings,
    load_method,
    mask_rows,
    ranked_chunks,
    sha,
)
from scripts.exposure import registry
from scripts.exposure.transfer import common
from scripts.common.softmax_gpu_common import matrix
from scripts.steering import residual_stationarity as geometry
from scripts.steering.item_steering_mvp import compute_head_tail

THREADS = 2
METHODS = registry.TRANSFER_METHODS
GATED = registry.TRANSFER_GATED


def test_is_closed(group: str, spec: dict) -> bool:
    return (
        group in common.ORIGINAL_GROUPS
        or spec["inputs"]["train"] in common.original_train_hashes()
    )


# --------------------------------------------------------------------------
# Plans


def original_plan(keys: list[tuple[str, str, int]]) -> dict:
    """Plan of the fixed checkpoints of the exposure search, for the reproduction."""
    groups, jobs = {}, []
    for job in harness.jobs():
        if (job["group"], job["model"], job["seed"]) not in keys:
            continue
        recipe = common.recipe(job["group"])
        groups[job["group"]] = dict(
            source=recipe["source"],
            shape=recipe["shape"],
            inputs=recipe["inputs"],
            partition=recipe["partition"],
            saved_rankings=True,
        )
        jobs.append(dict(job, checkpoint=str(harness.ARTIFACTS / job["checkpoint"])))
    return dict(groups=groups, jobs=jobs)


def freeze(plan_path: Path) -> None:
    """Write the long-tail partition of every group computed on its train."""
    plan = common.read_json(plan_path)
    for group, spec in plan["groups"].items():
        frames, train = common.read_split(Path(spec["source"]), spec["inputs"], test=False)
        counts = torch.from_numpy(np.asarray(train.sum(0)).ravel()).double()
        head, tail = compute_head_tail(counts, 0.8)
        partition = dict(head=head.tolist(), tail=tail.tolist())
        if "partition" in spec and spec["partition"] != partition:
            raise ValueError(f"{group}: refusing to change a frozen partition")
        spec["partition"] = partition
        print(group, "head", len(head), "tail", len(tail), flush=True)
    harness.write_json(plan_path, plan)


# --------------------------------------------------------------------------
# Context


def load_context(spec: dict, job: dict, phase: str):
    """The context of harness.load_context for a checkpoint of any plan."""
    if phase == "test" and test_is_closed(job["group"], spec):
        raise PermissionError(f"{job['group']}: the test of this dataset stays closed")
    frames, train = common.read_split(
        Path(spec["source"]), spec["inputs"], test=phase == "test"
    )
    if list(train.shape) != list(spec["shape"]):
        raise ValueError("Train shape differs from the plan")
    users, items = load_embeddings(job)
    geometry.validate_vectors(users, items, train, job["tau"])
    counts = torch.from_numpy(np.asarray(train.sum(0)).ravel()).double()
    head = torch.tensor(spec["partition"]["head"], dtype=torch.long)
    tail = torch.tensor(spec["partition"]["tail"], dtype=torch.long)
    check_head, _ = compute_head_tail(counts, 0.8)
    disagree = torch.tensor(sorted(set(head.tolist()) ^ set(check_head.tolist())))
    boundary = counts[check_head[-1]]
    if len(check_head) != len(head) or (
        len(disagree) and (counts[disagree] != boundary).any()
    ):
        raise ValueError("Frozen partition differs from the train popularity split")
    tail_mask = torch.zeros(len(items), dtype=torch.bool)
    tail_mask[tail] = True
    context = Context(
        group=job["group"],
        model=job["model"],
        seed=int(job["seed"]),
        loss=job["loss"],
        tau=float(job["tau"]),
        users=users,
        items=items,
        train=train,
        counts=counts,
        head=head,
        tail=tail,
        tail_mask=tail_mask,
        profile=geometry.history_mean(train, items),
    )
    observed = (
        train
        if phase == "validation"
        else train + matrix(frames["validation"], train.shape)
    )
    target = matrix(frames[phase], train.shape)
    if observed.multiply(target).nnz:
        raise ValueError("Held-out and observed items overlap")
    reference = None
    if spec.get("saved_rankings"):
        with np.load(harness.baseline_lists(job), allow_pickle=False) as archive:
            reference = archive[f"{phase}_baseline"]
    return context, observed, target, reference


# --------------------------------------------------------------------------
# Evaluation


def output_path(out: Path, name: str, phase: str, job: dict) -> Path:
    return (
        out
        / "runs"
        / name
        / phase
        / f"{job['group']}__{job['model']}__s{job['seed']}.tsv"
    )


def receipt_for(name: str, job: dict) -> dict:
    return {
        "method_sha256": sha(harness.method_file(name)),
        "harness_sha256": sha(Path(harness.__file__)),
        "evaluator_sha256": sha(Path(__file__)),
        "checkpoint_sha256": job["checkpoint_sha256"],
    }


def initialized():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def evaluate_job(spec: dict, job: dict, phase: str, names: list[str], out: Path):
    """harness.evaluate_job with the baseline list taken from the embeddings."""
    started = time.monotonic()
    pending = []
    for name in names:
        path = output_path(out, name, phase, job)
        receipt = path.with_suffix(".json")
        if receipt.exists():
            saved = common.read_json(receipt)
            expected = receipt_for(name, job)
            if all(saved.get(k) == v for k, v in expected.items()) and saved.get(
                "sha256"
            ) == sha(path):
                continue
        pending.append(name)
    if not pending:
        return {"job": job, "seconds": 0.0, "evaluated": []}
    context, observed, target, reference = load_context(spec, job, phase)
    methods = {name: load_method(name) for name in pending}
    states = {name: module.prepare(context) for name, (module, _) in methods.items()}
    target_counts = np.diff(target.indptr)
    valid_count = int((target_counts > 0).sum())
    n_users = len(context.users)
    ndcg = nDCGRendle2020(k=TOP_K, num_users=n_users).set_dtype(torch.float64)
    aplt = APLT(k=TOP_K, num_users=n_users, item_interactions=context.counts).set_dtype(
        torch.float64
    )
    aplt.long_tail = context.tail
    points = {
        name: np.empty((len(grid), valid_count, len(COLUMNS)))
        for name, (_, grid) in methods.items()
    }
    changed = {name: np.zeros(len(grid)) for name, (_, grid) in methods.items()}
    cursor = 0
    zero_checked = set()
    for start in range(0, n_users, BATCH_SIZE):
        block = context.users[start : start + BATCH_SIZE]
        ids = np.arange(start, start + len(block))
        scores = block @ context.items.T
        geometry.mask_scores(scores, observed, start)
        top = scores.topk(20)
        if not top.values.isfinite().all():
            raise ValueError("Fewer than 20 admissible items")
        baseline = top.indices
        if reference is not None:
            np.testing.assert_array_equal(baseline.numpy(), reference[ids])
        keep = target_counts[ids] > 0
        if not keep.any():
            continue
        rows, base, baseline = ids[keep], scores[keep], baseline[keep]
        ideal = torch.from_numpy(
            (np.arange(10)[None, :] < target_counts[rows, None]).astype(np.float64)
        )
        for name, (module, grid) in methods.items():
            state = states[name]
            if module.LINEAR:
                delta = module.block_delta(context, state, rows, base.clone())
                if delta.shape != base.shape or not delta.isfinite().all():
                    raise ValueError(
                        f"{name}: block_delta must be finite, users x items"
                    )
                ranked = [baseline, *ranked_chunks(base, delta.float(), list(grid[1:]))]
            else:
                ranked = [baseline]
                for strength in grid[1:]:
                    modified = module.block_scores(
                        context, state, rows, base.clone(), strength
                    )
                    if modified.shape != base.shape or not modified.isfinite().all():
                        raise ValueError(f"{name}: block_scores must be finite")
                    modified = modified.float()
                    mask_rows(modified, observed, rows)
                    ranked.append(modified.topk(20).indices)
                if name not in zero_checked:
                    zero = module.block_scores(context, state, rows, base.clone(), 0.0)
                    zero = zero.float()
                    mask_rows(zero, observed, rows)
                    if not torch.equal(zero.topk(10).indices, baseline[:, :10]):
                        raise ValueError(
                            f"{name}: strength 0 must reproduce the baseline"
                        )
                    zero_checked.add(name)
            ranks = torch.stack(ranked)
            seen = observed[
                np.broadcast_to(rows[None, :, None], ranks[..., :10].shape).ravel(),
                ranks[..., :10].numpy().ravel(),
            ]
            if seen.nnz if sparse.issparse(seen) else np.any(seen):
                raise ValueError(f"{name}: observed item in a ranking")
            values, overlap = block_metrics(
                ranks, baseline, rows, ideal, target, ndcg, aplt
            )
            points[name][:, cursor : cursor + len(rows)] = values
            changed[name] += overlap
        cursor += len(rows)
    if cursor != valid_count:
        raise ValueError("Not every user with held-out items was evaluated")
    for name, (_, grid) in methods.items():
        means = points[name].mean(axis=1)
        table = pd.DataFrame(
            {
                "group": job["group"],
                "model": job["model"],
                "seed": job["seed"],
                "phase": phase,
                "alpha": list(grid),
                "nDCG_binary": means[:, 0],
                "APLT": means[:, 1],
                "changed_top10": changed[name] / valid_count,
            }
        )
        if not np.isfinite(table[list(COLUMNS)].to_numpy()).all():
            raise ValueError(f"{name}: invalid metric rows")
        path = output_path(out, name, phase, job)
        harness.write_table(table, path)
        extra = {"gate": bool(states[name]["gate"])} if name == GATED else {}
        harness.write_json(
            path.with_suffix(".json"),
            {
                **receipt_for(name, job),
                "sha256": sha(path),
                "users": valid_count,
                "baseline_checked_against_saved_rankings": reference is not None,
                **extra,
            },
        )
    return {"job": job, "seconds": time.monotonic() - started, "evaluated": pending}


def run(plan: dict, phase: str, names: list[str], out: Path, workers: int) -> None:
    for name in names:
        load_method(name)
    harness.check_ranking_kernel()
    for job in plan["jobs"]:
        if phase == "test" and test_is_closed(job["group"], plan["groups"][job["group"]]):
            raise PermissionError(f"{job['group']}: the test of this dataset stays closed")
    failures = []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, initializer=initialized) as pool:
        futures = {
            pool.submit(
                evaluate_job, plan["groups"][job["group"]], job, phase, names, out
            ): job
            for job in plan["jobs"]
        }
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            label = f"{job['group']}/{job['model']}/s{job['seed']}"
            try:
                result = future.result()
                print(
                    f"[{done}/{len(futures)}] {phase} {label} {result['seconds']:.1f}s",
                    flush=True,
                )
            except Exception:  # noqa: BLE001 - reported after all jobs
                failures.append(label)
                print(f"[{done}/{len(futures)}] {label} FAILED", flush=True)
                traceback.print_exc()
    if failures:
        raise RuntimeError(f"{len(failures)} checkpoints failed: {failures[:3]}")
    print(f"evaluation_seconds: {time.monotonic() - started:.1f}", flush=True)


def reproduce(names: list[str], keys: list[tuple[str, str, int]], out: Path, workers: int):
    """Evaluate frozen checkpoints and compare with the curves of the harness."""
    plan = original_plan(keys)
    run(plan, "validation", names, out, workers)
    rows = []
    for name in names:
        for job in plan["jobs"]:
            mine = pd.read_csv(
                output_path(out, name, "validation", job),
                sep="\t",
                float_precision="round_trip",
            )
            saved = pd.read_csv(
                harness.output_path(name, "validation", job),
                sep="\t",
                float_precision="round_trip",
            )
            columns = ["alpha", *COLUMNS, "changed_top10"]
            equal = mine[columns].equals(saved[columns])
            difference = float(
                np.abs(mine[columns].to_numpy() - saved[columns].to_numpy()).max()
            )
            rows.append(
                dict(
                    method=name,
                    group=job["group"],
                    model=job["model"],
                    seed=job["seed"],
                    points=len(mine),
                    identical=equal,
                    max_abs_difference=difference,
                )
            )
    table = pd.DataFrame(rows)
    harness.write_table(table, common.OUT / "reproduction.tsv")
    print(table.to_string(index=False), flush=True)
    if not table["identical"].all():
        raise ValueError("The evaluator does not reproduce the saved curves")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--plan", type=Path, required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--plan", type=Path, required=True)
    runner.add_argument("--phase", choices=("validation", "test"), required=True)
    runner.add_argument("--methods", nargs="+", default=list(METHODS))
    runner.add_argument("--groups", nargs="*")
    runner.add_argument("--out", type=Path, default=common.OUT)
    runner.add_argument("--workers", type=int, choices=(1, 2), default=2)
    check = sub.add_parser("reproduce")
    check.add_argument("--methods", nargs="+", required=True)
    check.add_argument("--jobs", nargs="+", required=True, help="group/model/seed")
    check.add_argument("--out", type=Path, default=common.STORE / "reproduction")
    check.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.plan)
    elif args.command == "run":
        plan = common.read_json(args.plan)
        if args.groups:
            plan["jobs"] = [j for j in plan["jobs"] if j["group"] in args.groups]
        run(plan, args.phase, args.methods, args.out, args.workers)
    else:
        keys = []
        for item in args.jobs:
            group, model, seed = item.split("/")
            keys.append((group, model, int(seed)))
        reproduce(args.methods, keys, args.out, args.workers)


if __name__ == "__main__":
    main()
