"""Evaluator of the long-tail exposure search.

Every post-hoc steering method of the search lives in one file of
``scripts/exposure/methods``: the reference methods (``ref_*``), the literature
baselines (``lit_*``) and the exploratory methods of the exposure search
(``xNNN_*``), numbered in the order they were tried. This module evaluates a method on the 60 frozen
checkpoints of the R0-R3 ablation (MovieLens100K, LastFM and Amazon Video Games;
MF and LightGCN; BPR and softmax; five seeds) along the method's own strength
grid. Masks, long-tail partition, ranking arithmetic and WarpRec metrics are
those of the R2b ablation, so the reference curves reproduce the saved ones.

Each method produces one curve per checkpoint. The curves are averaged over the
five seeds of each dataset/model case. On the mean curve the score for a budget
``b`` is the largest APLT@10 gain, relative to the baseline, among the grid
points whose relative nDCG@10 loss is at most ``b`` percent. ``S0`` and ``S5``
are the means of these gains over the 12 cases. Methods are compared on the
validation phase; ``--phase test`` evaluates the test split.

Checkpoints, splits, long-tail partitions and baseline lists are those of the thesis manifest
``config/thesis/jobs.json``; its paths are relative to ``THESIS_ARTIFACTS`` (default:
``artifacts/`` in the repository, the layout described in the README). ``THESIS_EXPOSURE_DIR``
(default ``EXPOSURE_DIR``) is the folder of the results of the search.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from warprec.evaluation.metrics.accuracy.ndcg import nDCGRendle2020
from warprec.evaluation.metrics.bias.aplt import APLT

from scripts.common.softmax_gpu_common import matrix, source_data
from scripts.steering import residual_stationarity as geometry
from scripts.steering import run_residual_stationarity_local as original
from scripts.steering.item_steering_mvp import compute_head_tail

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "config/thesis/jobs.json"
ARTIFACTS = Path(os.environ.get("THESIS_ARTIFACTS", ROOT / "artifacts"))
# The three datasets of the search; MovieLens 1M is evaluated by ml1m_audience_step.py.
SEARCH_GROUPS = ("ml100k_temporal", "amazon_temporal", "lastfm_provided")
# Results of the exposure search inside the repository.
EXPOSURE_DIR = ROOT / "experiments/exposure/longtail_exposure"
OUT = Path(os.environ.get("THESIS_EXPOSURE_DIR", EXPOSURE_DIR))
RESULTS = OUT / "results.tsv"
CACHE = Path.home() / ".cache/thesis_exposure/embeddings"

# The 80 strengths of the R2b ablation and of the global user additive study.
_LOW = sorted(set(geometry.GRID) | {round(i * 0.02, 2) for i in range(1, 41)})
DENSE_GRID = (*_LOW, *(round(1 + i * 0.2, 1) for i in range(36)))
MAX_GRID = 81
BUDGETS = (0, 5)
BATCH_SIZE = 128
TOP_K = 10
KEY = ("group", "model", "seed")
COLUMNS = ("nDCG_binary", "APLT")
FAMILIES = ("exposure", "calibration")
RESULT_HEADER = (
    "timestamp",
    "commit",
    "method",
    "family",
    "S0",
    "S5",
    "cases_reaching_5",
    "status",
    "description",
)
COST = {"amazon_temporal": 0, "lastfm_provided": 1, "ml100k_temporal": 2}


@dataclass
class Context:
    """Train-only information a method may use for one checkpoint.

    ``profile`` holds the history centroids h_u of the train items. ``counts``
    are the train interactions per item. ``head`` and ``tail`` are the frozen
    80/20 popularity partition. Held-out interactions are never exposed.
    """

    group: str
    model: str
    seed: int
    loss: str
    tau: float
    users: torch.Tensor
    items: torch.Tensor
    train: sparse.csr_matrix
    counts: torch.Tensor
    head: torch.Tensor
    tail: torch.Tensor
    tail_mask: torch.Tensor
    profile: torch.Tensor


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, sep="\t", index=False)
    temp.replace(path)


def manifest_jobs(groups) -> list[dict]:
    """Jobs of the thesis manifest on ``groups``, with the manifest paths."""
    return [job for job in read_json(MANIFEST)["jobs"] if job["group"] in groups]


def jobs() -> list[dict]:
    plan = manifest_jobs(SEARCH_GROUPS)
    if len(plan) != 60 or len({tuple(job[k] for k in KEY) for job in plan}) != 60:
        raise ValueError("Invalid frozen checkpoint inventory")
    return sorted(plan, key=lambda job: (COST[job["group"]], job["model"], job["seed"]))


def recipe(group: str) -> dict:
    """Split folder (absolute), split hashes, shape and long-tail partition of ``group``."""
    spec = read_json(MANIFEST)["datasets"][group]
    return dict(group=group, source=str(ARTIFACTS / spec["split"]), inputs=spec["split_sha256"],
                shape=spec["shape"], partition=spec["partition"])


def baseline_lists(job: dict) -> Path:
    """Saved lists of the model without intervention (validation_baseline, test_baseline)."""
    return ARTIFACTS / job["baseline_lists"]


def git_commit() -> str:
    head = os.popen(f"git -C '{ROOT}' rev-parse --short=7 HEAD").read().strip()
    return head or "nogit"


# --------------------------------------------------------------------------
# Methods


def load_method(name: str):
    module = importlib.import_module(f"scripts.exposure.methods.{name}")
    grid = tuple(float(value) for value in module.GRID)
    if module.NAME != name:
        raise ValueError(f"{name}: NAME must equal the module name")
    if module.FAMILY not in FAMILIES:
        raise ValueError(f"{name}: FAMILY must be one of {FAMILIES}")
    if not isinstance(module.DESCRIPTION, str) or not module.DESCRIPTION.strip():
        raise ValueError(f"{name}: DESCRIPTION is required")
    if not module.__doc__ or len(module.__doc__.strip()) < 200:
        raise ValueError(f"{name}: the module docstring must hold the derivation")
    if not 2 <= len(grid) <= MAX_GRID or grid[0] != 0.0 or len(set(grid)) != len(grid):
        raise ValueError(f"{name}: GRID needs 0.0 first, unique values, at most 81")
    if module.LINEAR:
        if any(b <= a for a, b in itertools.pairwise(grid)):
            raise ValueError(f"{name}: a linear GRID must be strictly increasing")
        if not hasattr(module, "block_delta"):
            raise ValueError(f"{name}: a linear method needs block_delta")
    elif not hasattr(module, "block_scores"):
        raise ValueError(f"{name}: a nonlinear method needs block_scores")
    return module, grid


def method_file(name: str) -> Path:
    return ROOT / "scripts/exposure/methods" / f"{name}.py"


# --------------------------------------------------------------------------
# Ranking arithmetic copied from the R2b ablation runner, so that reference
# curves are recomputed with exactly the same FP32 operations.


def ranked_chunks(scores, delta, alphas):
    """Evaluate the same FP32 scores on an exact subset for each alpha interval.

    A candidate below all 20 witness items at both endpoints is below them
    throughout the interval in real arithmetic. An outward tolerance covers
    FP32 multiplication and addition. Ties affecting order or membership are
    recomputed on the original full row with the historical topk operation.
    """
    magnitude = (
        scores.masked_fill(scores.isneginf(), 0).abs().amax(1)
        + alphas[-1] * delta.abs().amax(1)
        + 1
    )
    margin = (16 * torch.finfo(scores.dtype).eps * magnitude)[:, None]
    for start in range(0, len(alphas), 16):
        grid = alphas[start : start + 16]
        lo, hi = grid[0], grid[-1]
        midpoint = (lo + hi) / 2
        witness = (scores + midpoint * delta).topk(20).indices
        lo_scores, hi_scores = scores + lo * delta, scores + hi * delta
        lo_floor = lo_scores.gather(1, witness).amin(1, keepdim=True) - margin
        hi_floor = hi_scores.gather(1, witness).amin(1, keepdim=True) - margin
        row, column = torch.where((lo_scores >= lo_floor) | (hi_scores >= hi_floor))
        counts = torch.bincount(row, minlength=len(scores))
        width = int(counts.max())
        if width > scores.shape[1] * 0.6:
            for alpha in grid:
                yield (scores + alpha * delta).topk(20).indices
            continue
        offset = (counts.cumsum(0) - counts)[row]
        position = torch.arange(len(row)) - offset
        packed_scores = scores.new_full((len(scores), width), -torch.inf)
        packed_delta = delta.new_zeros((len(scores), width))
        packed_ids = torch.zeros((len(scores), width), dtype=torch.long)
        packed_scores[row, position] = scores[row, column]
        packed_delta[row, position] = delta[row, column]
        packed_ids[row, position] = column
        for alpha in grid:
            top = (packed_scores + alpha * packed_delta).topk(min(21, width))
            tied = (
                (top.values[:, :20] == top.values[:, 1:21]).any(1)
                if width >= 21
                else (top.values[:, :19] == top.values[:, 1:20]).any(1)
            )
            ranks = packed_ids.gather(1, top.indices[:, :20])
            if tied.any():
                ranks[tied] = (scores[tied] + alpha * delta[tied]).topk(20).indices
            yield ranks


def check_ranking_kernel():
    generator = torch.Generator().manual_seed(42)
    scores = torch.randn(12, 515, generator=generator)
    delta = torch.randn(scores.shape, generator=generator)
    scores[:, 0] = -torch.inf
    scores[0, 50:] = 0
    delta[0] = 0
    scores[1, 2:50] = 10
    delta[1, 2:50] = 1
    alphas = list(DENSE_GRID[1:])
    for alpha, got in zip(alphas, ranked_chunks(scores, delta, alphas), strict=True):
        if not torch.equal(got, (scores + alpha * delta).topk(20).indices):
            raise ValueError(f"Pruned score replay differs at alpha={alpha}")


def block_metrics(ranks, baseline, user_ids, ideal, target, ndcg, aplt):
    lists = ranks[..., :10].numpy()
    hits = target[
        np.broadcast_to(user_ids[None, :, None], lists.shape).ravel(), lists.ravel()
    ]
    hits = torch.tensor(np.asarray(hits).reshape(-1, 10), dtype=torch.float64)
    ideals = ideal.repeat(len(ranks), 1)
    columns = {
        "top_10_indices": ranks[..., :10].reshape(-1, 10),
        "top_10_values": torch.zeros_like(hits),
    }
    values = (
        torch.stack(
            (
                ndcg.compute_scores(preds=hits, target=ideals, top_k_rel=hits),
                aplt.compute_scores(
                    preds=hits, target=ideals, top_k_rel=hits, **columns
                ),
            ),
            dim=1,
        )
        .numpy()
        .reshape(len(ranks), len(user_ids), 2)
    )
    shared = (lists[..., None] == baseline.numpy()[None, :, None, :10]).any(-1)
    return values, (1 - shared.mean(-1)).sum(1)


def mask_rows(scores: torch.Tensor, observed: sparse.csr_matrix, rows: np.ndarray):
    coo = observed[rows].tocoo()
    scores[
        torch.from_numpy(coo.row.astype(np.int64)),
        torch.from_numpy(coo.col.astype(np.int64)),
    ] = -torch.inf


# --------------------------------------------------------------------------
# Data


def load_embeddings(job: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Load the final user and item vectors, caching LightGCN propagation."""
    path = CACHE / f"{job['checkpoint_sha256']}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        return saved["users"], saved["items"]
    users, items, _ = original.load(
        {**job, "checkpoint": str(ARTIFACTS / job["checkpoint"])}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save({"users": users, "items": items}, temp)
    temp.replace(path)
    return users, items


def load_context(job: dict, phase: str):
    split = recipe(job["group"])
    frames, train = source_data(split, test=phase == "test")
    users, items = load_embeddings(job)
    geometry.validate_vectors(users, items, train, job["tau"])
    counts = torch.from_numpy(np.asarray(train.sum(0)).ravel()).double()
    head = torch.tensor(split["partition"]["head"], dtype=torch.long)
    tail = torch.tensor(split["partition"]["tail"], dtype=torch.long)
    # Items tied at the boundary count may fall on either side of the cut,
    # because the sort is not stable: the frozen partition decides them.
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
    with np.load(baseline_lists(job), allow_pickle=False) as archive:
        reference = archive[f"{phase}_baseline"]
    return context, observed, target, reference


# --------------------------------------------------------------------------
# Evaluation


def output_path(name: str, phase: str, job: dict) -> Path:
    return (
        OUT
        / "runs"
        / name
        / phase
        / f"{job['group']}__{job['model']}__s{job['seed']}.tsv"
    )


def receipt_for(name: str, job: dict, harness_digest: str) -> dict:
    return {
        "method_sha256": sha(method_file(name)),
        "harness_sha256": harness_digest,
        "checkpoint_sha256": job["checkpoint_sha256"],
    }


def initialized():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def evaluate_job(job: dict, phase: str, names: list[str], harness_digest: str):
    started = time.monotonic()
    pending = []
    for name in names:
        path = output_path(name, phase, job)
        receipt = path.with_suffix(".json")
        if receipt.exists():
            saved = read_json(receipt)
            expected = receipt_for(name, job, harness_digest)
            if all(saved.get(k) == v for k, v in expected.items()) and saved.get(
                "sha256"
            ) == sha(path):
                continue
        pending.append(name)
    if not pending:
        return {"job": job, "seconds": 0.0, "evaluated": []}
    context, observed, target, reference = load_context(job, phase)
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
        baseline = scores.topk(20).indices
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
    for name, (_, grid) in methods.items():
        if cursor != valid_count:
            raise ValueError("Not every user with held-out items was evaluated")
        means = points[name].mean(axis=1)
        rows = pd.DataFrame(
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
        if not np.isfinite(rows[list(COLUMNS)].to_numpy()).all():
            raise ValueError(f"{name}: invalid metric rows")
        path = output_path(name, phase, job)
        write_table(rows, path)
        write_json(
            path.with_suffix(".json"),
            {
                **receipt_for(name, job, harness_digest),
                "sha256": sha(path),
                "users": valid_count,
                "baseline_ranking_exact": True,
            },
        )
    return {"job": job, "seconds": time.monotonic() - started, "evaluated": pending}


def curves(name: str, phase: str) -> pd.DataFrame:
    frames = [pd.read_csv(output_path(name, phase, job), sep="\t") for job in jobs()]
    return pd.concat(frames, ignore_index=True)


def summarize(name: str, phase: str) -> tuple[pd.DataFrame, dict]:
    """Read S0 and S5 from the seed-averaged curve of each case."""
    frame = curves(name, phase)
    mean = frame.groupby(["group", "model", "alpha"], sort=False)[
        [*COLUMNS, "changed_top10"]
    ].mean()
    cases = []
    for (group, model), case in mean.groupby(level=[0, 1], sort=False):
        case = case.droplevel([0, 1])
        base = case.loc[0.0]
        loss = 100 * (1 - case["nDCG_binary"] / base["nDCG_binary"])
        gain = 100 * (case["APLT"] / base["APLT"] - 1)
        row = {"group": group, "model": model, "max_loss": float(loss.max())}
        for budget in BUDGETS:
            feasible = gain[loss <= budget + 1e-12]
            best = feasible.idxmax()
            row[f"V{budget}"] = float(feasible.max())
            row[f"alpha{budget}"] = float(best)
            row[f"loss{budget}"] = float(loss[best])
        cases.append(row)
    table = pd.DataFrame(cases)
    if len(table) != 12:
        raise ValueError("Expected 12 dataset/model cases")
    summary = {
        "S0": float(table["V0"].mean()),
        "S5": float(table["V5"].mean()),
        "median_V0": float(table["V0"].median()),
        "median_V5": float(table["V5"].median()),
        "cases_reaching_5": int((table["max_loss"] >= 5).sum()),
    }
    return table, summary


# --------------------------------------------------------------------------
# Record keeping


def results() -> pd.DataFrame:
    if not RESULTS.exists():
        return pd.DataFrame(columns=RESULT_HEADER)
    return pd.read_csv(RESULTS, sep="\t", keep_default_na=False)


def best_so_far(frame: pd.DataFrame) -> dict:
    bar = frame[frame["status"].isin(["reference", "keep_S0", "keep_S5", "keep_both"])]
    if bar.empty:
        return {"S0": None, "S5": None}
    return {
        "S0": float(bar["S0"].astype(float).max()),
        "S5": float(bar["S5"].astype(float).max()),
        "S0_method": bar.loc[bar["S0"].astype(float).idxmax(), "method"],
        "S5_method": bar.loc[bar["S5"].astype(float).idxmax(), "method"],
    }


def improves(new: float, best: float | None) -> bool:
    return best is None or new >= best + max(0.01 * abs(best), 0.1)


def status_for(name: str, family: str, summary: dict, best: dict) -> str:
    """Status of a validation result in results.tsv.

    A method is kept when it raises the best S0 or S5 recorded so far by at least
    1% (and at least 0.1 points), and discarded otherwise.
    """
    if family == "calibration":
        return "calibration_reference"
    if name.startswith("ref_"):
        return "reference"
    better0 = improves(summary["S0"], best["S0"])
    better5 = improves(summary["S5"], best["S5"])
    if better0 and better5:
        return "keep_both"
    if better0 or better5:
        return "keep_S0" if better0 else "keep_S5"
    return "discard"


def append_result(row: dict) -> None:
    frame = results()
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    write_table(frame[list(RESULT_HEADER)], RESULTS)


# --------------------------------------------------------------------------
# CLI


def harness_digest() -> str:
    """Digest of this file, stored in each curve receipt."""
    return sha(Path(__file__))


def run(names: list[str], phase: str, workers: int, harness_digest: str) -> None:
    for name in names:
        load_method(name)
    check_ranking_kernel()
    started = time.monotonic()
    todo = jobs()
    failures = []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialized) as pool:
        futures = {
            pool.submit(evaluate_job, job, phase, names, harness_digest): job
            for job in todo
        }
        for done, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            label = f"{job['group']}/{job['model']}/s{job['seed']}"
            try:
                result = future.result()
                print(
                    f"[{done}/{len(todo)}] {label} {result['seconds']:.1f}s",
                    flush=True,
                )
            except Exception:  # noqa: BLE001 - reported after all jobs
                failures.append(label)
                print(f"[{done}/{len(todo)}] {label} FAILED", flush=True)
                traceback.print_exc()
    if failures:
        raise RuntimeError(f"{len(failures)} checkpoints failed: {failures[:3]}")
    print(f"evaluation_seconds: {time.monotonic() - started:.1f}")


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def record_crash(name: str, error: Exception) -> None:
    module = sys.modules.get(f"scripts.exposure.methods.{name}")
    append_result(
        {
            "timestamp": now(),
            "commit": git_commit(),
            "method": name,
            "family": getattr(module, "FAMILY", ""),
            "S0": 0.0,
            "S5": 0.0,
            "cases_reaching_5": 0,
            "status": "crash",
            "description": f"{getattr(module, 'DESCRIPTION', '')} [{error}]"[:300],
        }
    )


def report(name: str, phase: str, record: bool) -> None:
    module, _ = load_method(name)
    table, summary = summarize(name, phase)
    write_table(table, OUT / "runs" / name / f"{phase}_summary.tsv")
    print(f"--- {name}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"S0: {summary['S0']:.4f}")
    print(f"S5: {summary['S5']:.4f}")
    print(f"cases_reaching_5: {summary['cases_reaching_5']}/12")
    if not record:
        return
    best = best_so_far(results())
    status = status_for(name, module.FAMILY, summary, best)
    append_result(
        {
            "timestamp": now(),
            "commit": git_commit(),
            "method": name,
            "family": module.FAMILY,
            "S0": round(summary["S0"], 4),
            "S5": round(summary["S5"], 4),
            "cases_reaching_5": summary["cases_reaching_5"],
            "status": status,
            "description": module.DESCRIPTION,
        }
    )
    print(f"status: {status}")
    print(f"best_before: S0 {best['S0']} S5 {best['S5']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--phase", choices=("validation", "test"), default="validation")
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args()
    digest = harness_digest()
    record = args.phase == "validation" and not args.no_record
    try:
        run(args.methods, args.phase, args.workers, digest)
    except Exception as error:  # noqa: BLE001 - every failure is recorded as a crash
        print(f"status: crash ({error})", flush=True)
        if record:
            for name in args.methods:
                record_crash(name, error)
        sys.exit(1)
    for name in args.methods:
        report(name, args.phase, record)


if __name__ == "__main__":
    main()
